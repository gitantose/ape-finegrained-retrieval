"""Build a versioned local NQ/SQuAD train and validation manifest."""

import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
from itertools import islice
import json
from math import prod
from pathlib import Path
import platform
import unicodedata

from pyarrow.parquet import ParquetFile

from ape_retrieval.benchmarks.data import answer_audit, json_lines, source_rows
from ape_retrieval.benchmarks.encoding import tokenizer_from_reference
from ape_retrieval.encode import atomic_json
from ape_retrieval.propsearch import sha256
from ape_retrieval.supportqa import text_hash, write_rows
from ape_retrieval.training_data import SETTINGS, SETTINGS_PATH
from ape_retrieval.training_data.overlap import (
    context_links, groups_and_paths, normalize, pair_scope, question_signals,
)

CONFIG = Path(SETTINGS['benchmark_config'])
POLICY = Path(SETTINGS['split_policy'])
POLICY_SHA256 = SETTINGS['split_policy_sha256']
SUPPORTQA = Path(json.loads(Path(SETTINGS['supportqa_config']).read_text())['dataset_dir'])
SELECTION = Path(SETTINGS['supportqa_selection'])
SOURCES = tuple(SETTINGS['sources'])
SEED = SETTINGS['seed']


def read_json(path):
    return json.loads(path.read_text())


def resolve_inputs():
    if sha256(POLICY) != POLICY_SHA256:
        raise ValueError('Training split v1 policy checksum changed')
    config = read_json(CONFIG)
    if sha256(SELECTION) != SETTINGS['frozen_sha256'][str(SELECTION)]:
        raise ValueError('Frozen SupportQA selection receipt checksum changed')
    selection = read_json(SELECTION)
    reference_path = Path(config['reference'])
    reference = read_json(reference_path)
    if reference['max_seq_len'] != 128 or selection['reference'] != reference:
        raise ValueError('Selection and reference tokenizer configuration differ')
    paths = [SETTINGS_PATH, CONFIG, POLICY, SELECTION, reference_path, Path('uv.lock')]
    specs = {}
    for dataset in SOURCES:
        spec = config['datasets'][dataset]
        directory = Path(spec['raw_dir'])
        hub_path = directory / 'hub-info.json'
        hub = read_json(hub_path)
        if (hub['dataset'], hub['revision']) != (spec['dataset_id'], spec['revision']):
            raise ValueError(f'Acquisition identity mismatch for {dataset}')
        paths.append(hub_path)
        files = {entry['path']: entry['bytes'] for entry in hub['files']}
        for filename in (name for names in spec['splits'].values() for name in names):
            path = directory / filename
            metadata = directory / '.cache/huggingface/download' / (filename + '.metadata')
            revision, digest, _ = metadata.read_text().splitlines()
            if (revision != spec['revision'] or path.stat().st_size != files[filename]
                    or digest != SETTINGS['native_sha256'][str(path)]
                    or digest != selection['source_files'][str(path)] or sha256(path) != digest):
                raise ValueError(f'Acquisition checksum, revision or size mismatch for {path}')
            paths.extend([path, metadata])
        specs[dataset] = spec
    for filename in ('documents.jsonl', 'queries.jsonl'):
        path = SUPPORTQA / filename
        if sha256(path) != selection['files'][filename]:
            raise ValueError(f'Frozen SupportQA checksum mismatch for {path}')
        paths.append(path)
    tokenizer = tokenizer_from_reference(reference)
    tokenizer_path = Path(tokenizer.name_or_path).relative_to(Path.cwd())
    tokenizer_files = [tokenizer_path / name for name in ('config.json', 'tokenizer.json',
                       'tokenizer_config.json', 'special_tokens_map.json', 'vocab.txt')]
    if tokenizer_path.name != reference['backbone_revision']:
        raise ValueError('Unexpected tokenizer snapshot')
    paths.extend(tokenizer_files)
    hashes = {str(path): sha256(path) for path in paths}
    return specs, tokenizer, {
        'input_sha256': hashes, 'ape_source_revision': reference['ape_source_revision'],
        'tokenizer': {'repo': reference['backbone_id'], 'revision': reference['backbone_revision'],
                      'class': type(tokenizer).__name__, 'special_tokens': tokenizer.num_special_tokens_to_add(),
                      'max_length': 128, 'tokenizer_files_sha256': {str(p): hashes[str(p)] for p in tokenizer_files}},
        'environment': {'python': platform.python_version(), 'unicode': unicodedata.unidata_version,
                        **{name: version(name) for name in ('transformers', 'tokenizers', 'pyarrow', 'huggingface-hub')}},
    }


def train_rows(specs):
    for dataset, spec in specs.items():
        for filename in spec['splits']['train']:
            directory = Path(spec['raw_dir'])
            for index, row in enumerate(source_rows(directory, [filename])):
                if (not isinstance(row['context'], str) or not isinstance(row['question'], str)
                        or set(row['answers']) != {'text', 'answer_start'}
                        or (dataset == 'squad' and not all(isinstance(row[k], str) and row[k]
                                                          for k in ('id', 'title')))):
                    raise ValueError(f'Unexpected source schema at {filename}:{index}')
                native = row.get('id')
                path = str(directory / filename)
                yield row, {
                    'row_id': f'{path}#{index}', 'dataset': dataset, 'dataset_id': spec['dataset_id'],
                    'revision': spec['revision'], 'source_file': path, 'row_index': index,
                    'native_id': native, 'identifier_kind': 'native_id' if native is not None else 'file_row_locator',
                    'article_title': row.get('title') if dataset == 'squad' else None,
                }


def frozen_supportqa(specs):
    documents, queries = {}, []
    for row in json_lines(SUPPORTQA / 'documents.jsonl'):
        document_id = row['document_id']
        digest = text_hash(row['document'])
        if document_id != 'd:' + digest or row['context_sha256'] != digest or document_id in documents:
            raise ValueError('Invalid or repeated SupportQA document')
        occurrences = row['source_occurrences']
        for occur in occurrences:
            spec = specs[occur['dataset']]
            if (occur['revision'] != spec['revision']
                    or occur['source_file'] not in spec['splits'][occur['split']]):
                raise ValueError('SupportQA source provenance differs from the benchmark configuration')
        titles = {occur['document_group'] for occur in occurrences
                  if occur['dataset'] == 'squad' and occur['split'] == 'validation' and occur['document_group']}
        documents[document_id] = {'document_id': document_id, 'dataset': row['dataset'],
                                  'context_sha256': digest, 'text': row['document'], 'squad_titles': titles,
                                  'source_occurrences': occurrences}
    for row in json_lines(SUPPORTQA / 'queries.jsonl'):
        document = documents[row['document_id']]
        if row['source'] not in document['source_occurrences']:
            raise ValueError('SupportQA query lacks matching document provenance')
        queries.append({'query_id': row['query_id'], 'node': 'supportqa:' + row['document_id'],
                        'question': row['query'], 'source': row['source']})
    if (len(documents) != 8967 or len(queries) != 10142
            or len({row['query_id'] for row in queries}) != len(queries)
            or len({row['node'] for row in queries}) != len(documents)):
        raise ValueError('Incomplete frozen SupportQA universe')
    return documents, queries


def inventory(specs, tokenizer):
    rows, contexts, schemas = [], {}, defaultdict(Counter)
    question_index = defaultdict(lambda: defaultdict(list))
    native_ids = defaultdict(set)
    for native, record in train_rows(specs):
        dataset, digest = record['dataset'], text_hash(native['context'])
        schemas[dataset][','.join(sorted(native))] += 1
        if record['native_id'] is not None:
            if record['native_id'] in native_ids[dataset]:
                raise ValueError(f"Repeated native ID in {dataset}: {record['native_id']}")
            native_ids[dataset].add(record['native_id'])
        node = f'{dataset}:{digest}'
        context = contexts.setdefault(node, {'dataset': dataset, 'context_sha256': digest,
                                             'text': native['context'], 'squad_titles': set()})
        if record['article_title']:
            context['squad_titles'].add(record['article_title'])
        question = native['question']
        normalized_question = normalize(question)
        if normalized_question:
            question_index[normalized_question][node].append(record['row_id'])
        rows.append({**record, 'node': node, 'context_sha256': digest, 'question_sha256': text_hash(question),
                     'question_key': (bool(normalized_question), normalized_question or question),
                     'nonempty_question': bool(question.strip()),
                     'valid_native_answer_offset': any(answer['valid'] for answer in answer_audit(native))})
    context_iterator = iter(contexts.values())
    while batch := list(islice(context_iterator, 128)):
        tokens = tokenizer([context['text'] for context in batch], truncation=False, padding=False,
                           add_special_tokens=True, return_attention_mask=False, return_token_type_ids=False,
                           verbose=False)['input_ids']
        for context, token_ids in zip(batch, tokens, strict=True):
            context['ape_tokens'] = len(token_ids)
    counts = defaultdict(Counter)
    eligible_contexts = defaultdict(set)
    preliminary = defaultdict(Counter)
    for row in rows:
        context = contexts[row['node']]
        row['ape_tokens'] = context['ape_tokens']
        reasons = []
        for good, reason in [(context['text'].strip(), 'empty_context'), (row['ape_tokens'] <= 128, 'over_128_tokens'),
                             (row['nonempty_question'], 'empty_question'),
                             (row['valid_native_answer_offset'], 'no_valid_native_offset')]:
            if not good:
                reasons.append(reason)
        row['eligibility_failures'] = reasons
        dataset = row['dataset']
        counts[dataset].update(reasons)
        counts[dataset]['input_rows'] += 1
        counts[dataset]['native_id_rows'] += row['native_id'] is not None
        counts[dataset]['locator_rows'] += row['native_id'] is None
        counts[dataset]['eligible_rows'] += not reasons
        counts[dataset]['ineligible_rows'] += bool(reasons)
        if not reasons:
            eligible_contexts[dataset].add(row['node'])
            preliminary[dataset][row['node']] += 1
    for dataset, spec in specs.items():
        counts[dataset]['raw_contexts'] = sum(c['dataset'] == dataset for c in contexts.values())
        counts[dataset]['eligible_raw_contexts'] = len(eligible_contexts[dataset])
        counts[dataset]['eligible_rows_capped_raw_without_dedup_or_leakage'] = sum(
            min(count, SETTINGS['questions_per_context']) for count in preliminary[dataset].values())
        paths = [Path(spec['raw_dir']) / f for f in spec['splits']['train']]
        counts[dataset]['schema_row_counts'] = dict(schemas[dataset])
        if dataset == 'squad':
            parquet = [ParquetFile(path) for path in paths]
            if sum(file.metadata.num_rows for file in parquet) != counts[dataset]['input_rows']:
                raise ValueError('SQuAD Parquet metadata row count mismatch')
            counts[dataset]['parquet_schema'] = str(parquet[0].schema_arrow.remove_metadata())
    return rows, contexts, question_index, dict(counts)


def passage_index(contexts):
    normalized = defaultdict(set)
    normalized_keys = {}
    for node, context in contexts.items():
        key = normalize(context['text'])
        normalized_keys[node] = key
        if key:
            normalized[key].add(node)
    return normalized, normalized_keys


def split_groups(available):
    totals = Counter()
    by_group = defaultdict(Counter)
    for row in available:
        source = row['dataset']
        totals[source] += 1
        by_group[row['group_id']][source] += 1
    targets = {source: (total * SETTINGS['validation_percent'] + 50) // 100 for source, total in totals.items()}
    order = sorted(by_group, key=lambda group: (-by_group[group].total(), text_hash(f'{SEED}|{group}'), group))
    validation = Counter()
    assignments = {}
    weights = {source: prod(total for other, total in totals.items() if other != source) for source in totals}
    for group in order:
        group_counts = by_group[group]
        change = sum(weights[source] * (abs(validation[source] + size - targets[source])
                                       - abs(validation[source] - targets[source]))
                     for source, size in group_counts.items())
        if change < 0:
            validation.update(group_counts)
        assignments[group] = 'validation' if change < 0 else 'train'
    return assignments, targets


def select_rows(rows, contexts, normalized_keys, membership, paths):
    ordered = sorted(rows, key=lambda row: (row['dataset'], row['source_file'],
                                            row['row_index'] if row['dataset'] == 'nq' else row['native_id'],
                                            row['row_index']))
    available = []
    seen_pairs, kept_by_passage = {}, defaultdict(list)
    for row in ordered:
        node = row['node']
        row['group_id'] = membership[node]
        row['assignment'] = 'excluded'
        if node in paths:
            next_hop = paths[node]
            direct = next_hop['node'].startswith('supportqa:')
            row['exclusion'] = {'reason': 'supportqa_direct' if direct else 'supportqa_inherited', **next_hop}
        elif row['eligibility_failures']:
            row['exclusion'] = {'reason': 'ineligible'}
        else:
            normalized = normalized_keys[node]
            passage = (bool(normalized), normalized or contexts[node]['text'])
            pair = (passage, row['question_key'])
            if pair in seen_pairs:
                row['exclusion'] = {'reason': 'duplicate_pair', 'row_id': seen_pairs[pair]}
            else:
                seen_pairs[pair] = row['row_id']
                kept = kept_by_passage[passage]
                if len(kept) == SETTINGS['questions_per_context']:
                    row['exclusion'] = {'reason': 'question_cap', 'row_ids': list(kept)}
                else:
                    kept.append(row['row_id'])
                    available.append(row)
    assignments, targets = split_groups(available)
    for row in available:
        row['assignment'] = assignments[row['group_id']]
        row['exclusion'] = None
    return targets


def assignment_counts(rows):
    counts = {}
    for scope in (*SOURCES, 'all'):
        scoped = [row for row in rows if scope == 'all' or row['dataset'] == scope]
        counts[scope] = {}
        for split in ('train', 'validation', 'excluded'):
            taken = [row for row in scoped if row['assignment'] == split]
            counts[scope][split] = {'rows': len(taken),
                                    'raw_contexts': len({row['context_sha256'] for row in taken}),
                                    'groups': len({row['group_id'] for row in taken})}
        counts[scope]['exclusions'] = dict(Counter(row['exclusion']['reason'] for row in scoped if row['exclusion']))
        counts[scope]['eligible_exclusions'] = dict(Counter(
            row['exclusion']['reason'] for row in scoped if row['exclusion'] and not row['eligibility_failures']))
    return counts


def reconciliation(rows, contexts, documents):
    result = {}
    for dataset, prior in [('nq', 42432), ('squad', 14374)]:
        hashes = {c['context_sha256'] for c in contexts.values() if c['dataset'] == dataset}
        own_heldout = [d for d in documents.values() if d['dataset'] == dataset]
        overlap = {d['context_sha256'] for d in own_heldout} & hashes
        eligible = [row for row in rows if row['dataset'] == dataset and not row['eligibility_failures']]
        by_context = Counter(row['context_sha256'] for row in eligible)
        capped = sum(min(2, count) for count in by_context.values())
        result[dataset] = {
            'historical_preliminary_query_count': prior, 'current_eligible_rows_before_cap': len(eligible),
            'current_capped_raw_context_rows_before_dedup_or_leakage': capped, 'capped_difference': capped - prior,
            'supportqa_own_selected_contexts': len(own_heldout),
            'own_selected_contexts_with_native_train_raw_match': len(overlap),
            'own_selected_contexts_with_eligible_native_train_raw_match': len(overlap & set(by_context)),
        }
    return result


def build(output):
    specs, tokenizer, receipt = resolve_inputs()
    documents, heldout_queries = frozen_supportqa(specs)
    rows, contexts, questions, inventory_counts = inventory(specs, tokenizer)
    reconciled = reconciliation(rows, contexts, documents)
    for document_id, context in documents.items():
        contexts['supportqa:' + document_id] = context
    for row in heldout_queries:
        if key := normalize(row['question']):
            questions[key][row['node']].append(row['query_id'])
    normalized, normalized_keys = passage_index(contexts)
    print(f'Auditing {len(contexts):,} context nodes and {len(rows) + len(heldout_queries):,} question rows',
          flush=True)
    statistics = {}
    edges = list(context_links(contexts, normalized, statistics))
    membership, paths = groups_and_paths(contexts, edges)
    targets = select_rows(rows, contexts, normalized_keys, membership, paths)
    near_pairs = {frozenset((e['left'], e['right'])) for e in edges if e['rule'] == 'trigram_overlap'}
    question_counts = Counter()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'policy.md').write_bytes(POLICY.read_bytes())
    write_rows(output / 'manifest.jsonl', ({k: v for k, v in r.items() if k != 'question_key'} for r in rows))
    write_rows(output / 'context-links.jsonl', edges)
    write_rows(output / 'context-index.jsonl', (
        {'node': node, **{k: v for k, v in c.items() if k not in ('text', 'squad_titles')},
         'squad_titles': sorted(c['squad_titles']), 'group_id': membership[node],
         'normalized_context_sha256': text_hash(normalized_keys[node]), 'next_hop_to_supportqa': paths.get(node)}
        for node, c in sorted(contexts.items())))
    write_rows(output / 'supportqa-questions.jsonl', (
        {**{k: v for k, v in r.items() if k != 'question'}, 'question_sha256': text_hash(r['question'])}
        for r in heldout_queries))
    write_rows(output / 'question-overlap.jsonl', question_signals(
        questions, contexts, normalized_keys, near_pairs, question_counts))
    counts = assignment_counts(rows)
    largest = Counter(row['group_id'] for row in rows if row['assignment'] != 'excluded')
    links = Counter((pair_scope(e['left'], e['right']), e['rule']) for e in edges)
    receipt.update({
        'version': 1, 'inventory': inventory_counts, 'reconciliation': reconciled, 'counts': counts,
        'supportqa_contexts': len(documents), 'supportqa_queries': len(heldout_queries),
        'coverage_by_source': {
            'contexts': dict(Counter(row['dataset'] for row in documents.values())),
            'queries': dict(Counter(row['source']['dataset'] for row in heldout_queries))},
        'lexical_search': statistics, 'link_counts': {' '.join(key): n for key, n in sorted(links.items())},
        'question_pair_counts': {' '.join(key): n for key, n in sorted(question_counts.items())},
        'validation_targets': targets, 'largest_retained_group_queries': max(largest.values(), default=0),
        'seed': SEED, 'reproduction_command':
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false '
            '.venv/bin/python -m ape_retrieval.training_data.split build ' + str(output),
        'implementation_sha256': {f: sha256(p) for f, p in implementation_paths().items()},
        'output_sha256': {p.name: sha256(p) for p in sorted(output.iterdir())},
    })
    atomic_json(output / 'manifest.json', receipt)
    return receipt


def implementation_paths():
    package = Path(__file__).parent.parent
    return {name: package / name for name in ('training_data/split.py', 'training_data/overlap.py',
            'supportqa/__init__.py', 'benchmarks/data.py', 'benchmarks/encoding.py', 'propsearch.py', 'encode.py')}


def acquire():
    """Acquire the pinned native split files and tokenizer for a future run."""
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.hf_api import RepoFile

    config = read_json(CONFIG)
    for source in SOURCES:
        spec = config['datasets'][source]
        directory = Path(spec['raw_dir'])
        names = [name for group in spec['splits'].values() for name in group]
        snapshot_download(spec['dataset_id'], revision=spec['revision'], repo_type='dataset',
                          local_dir=directory, allow_patterns=[*names, 'README.md'])
        for name in names:
            path = directory / name
            if sha256(path) != SETTINGS['native_sha256'][str(path)]:
                raise ValueError(f'Pinned source checksum differs: {path}')
        entries = HfApi().list_repo_tree(spec['dataset_id'], revision=spec['revision'],
                                        repo_type='dataset', recursive=True)
        atomic_json(directory / 'hub-info.json', {
            'dataset': spec['dataset_id'], 'revision': spec['revision'],
            'files': [{'path': entry.path, 'bytes': entry.size} for entry in entries if isinstance(entry, RepoFile)],
        })
    reference = read_json(Path(config['reference']))
    snapshot_download(reference['backbone_id'], revision=reference['backbone_revision'],
                      cache_dir=Path('.cache/huggingface').resolve(),
                      allow_patterns=['config.json', 'tokenizer.json', 'tokenizer_config.json',
                                      'special_tokens_map.json', 'vocab.txt', 'README.md'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('acquire', 'build', 'verify'))
    parser.add_argument('output', nargs='?', type=Path, default=Path(SETTINGS['split_output']))
    args = parser.parse_args()
    if args.action == 'acquire':
        acquire()
    elif args.action == 'build':
        build(args.output)
    else:
        from ape_retrieval.training_data.split_verify import verify
        verify(args.output)


if __name__ == '__main__':
    main()
