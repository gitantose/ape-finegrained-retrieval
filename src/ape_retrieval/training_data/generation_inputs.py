"""Resolve pinned inputs and validate saved proposition records."""

from collections import Counter
from importlib.metadata import version
from itertools import islice
from pathlib import Path

from transformers import AutoTokenizer

from ape_retrieval.benchmarks.data import json_lines
from ape_retrieval.propsearch import sha256
from ape_retrieval.supportqa import parse_decomposition, text_hash
from ape_retrieval.training_data import SETTINGS
from ape_retrieval.training_data.split import CONFIG, SOURCES, SUPPORTQA, read_json, train_rows
from ape_retrieval.training_data.split_verify import require

TEMPLATE = 'Title:\nSection:\nContent: {context}'
SUPPORTQA_DOCUMENTS = SUPPORTQA / 'documents.jsonl'


def split_inputs(split_path):
    paths = {name: split_path / name for name in ('manifest.json', 'manifest.jsonl', 'verification.json', 'context-index.jsonl')}
    if (split_path / 'rebuild-verification.json').exists():
        paths['rebuild-verification.json'] = split_path / 'rebuild-verification.json'
    hashes = {str(path): sha256(path) for path in paths.values()}
    receipt = read_json(paths['manifest.json'])
    verified = read_json(paths['verification.json'])
    require(verified['status'] == 'passed'
            and verified['manifest_sha256'] == hashes[str(paths['manifest.jsonl'])]
            and verified['recheck']['retained_to_supportqa_context_links'] == 0
            and verified['recheck']['retained_between_group_context_links'] == 0, 'Split verification failed')
    for name in ('manifest.jsonl', 'context-index.jsonl'):
        require(hashes[str(paths[name])] == receipt['output_sha256'][name], f'Split artifact differs: {name}')
    if 'rebuild-verification.json' in paths:
        repeat = read_json(paths['rebuild-verification.json'])
        require(repeat['status'] == 'passed' and all(hashes[str(paths[name])] == repeat['identical_files'][name]
                for name in ('manifest.json', 'manifest.jsonl', 'context-index.jsonl')), 'Repeated split build differs')
    return receipt, verified, hashes


def population(split_path, receipt, verification, hashes):
    config = read_json(CONFIG)
    require(sha256(CONFIG) == receipt['input_sha256'][str(CONFIG)], 'Benchmark configuration differs')
    specs = {source: config['datasets'][source] for source in SOURCES}
    for spec in specs.values():
        for filename in spec['splits']['train']:
            path = str(Path(spec['raw_dir']) / filename)
            hashes[path] = sha256(Path(path))
            require(hashes[path] == receipt['input_sha256'][path], f'Frozen source differs: {path}')
    path = str(SUPPORTQA_DOCUMENTS)
    hashes[path] = sha256(SUPPORTQA_DOCUMENTS)
    require(hashes[path] == receipt['input_sha256'][path], 'Frozen SupportQA documents differ')
    heldout = {row['context_sha256'] for row in json_lines(SUPPORTQA_DOCUMENTS)}
    require(len(heldout) == verification['supportqa_contexts'] == 8967, 'Incomplete SupportQA context protection')
    retained = {}
    for row in json_lines(split_path / 'manifest.jsonl'):
        if row['assignment'] == 'excluded':
            continue
        require(row['assignment'] in ('train', 'validation') and row['exclusion'] is None
                and not row['eligibility_failures'] and row['row_id'] not in retained,
                'Invalid retained row')
        retained[row['row_id']] = row
    require(len(retained) == verification['retained_queries_verified'], 'Retained query count differs')
    allowed_nodes = {}
    groups_touching_test = set()
    for entry in json_lines(split_path / 'context-index.jsonl'):
        if entry['node'].startswith('supportqa:') or entry['next_hop_to_supportqa'] is not None:
            groups_touching_test.add(entry['group_id'])
        else:
            allowed_nodes[entry['node']] = entry['group_id']
    documents = {}
    for native, locator in train_rows(specs):
        row = retained.pop(locator['row_id'], None)
        if row is None:
            continue
        digest = text_hash(native['context'])
        group = row['group_id']
        require(all(row[key] == value for key, value in locator.items())
                and digest == row['context_sha256'] and digest not in heldout
                and text_hash(native['question']) == row['question_sha256']
                and allowed_nodes.get(row['node']) == group and group not in groups_touching_test,
                f"Native source or holdout join failed for {row['row_id']}")
        split = row['assignment']
        document = documents.setdefault(digest, {
            'document_id': 'd:' + digest, 'context_sha256': digest, 'document': native['context'],
            'split': split, 'group_id': group, 'source_occurrences': [], 'retained_query_ids': [],
        })
        require((document['split'], document['group_id'], document['document']) == (split, group, native['context']),
                f'Context has incompatible split, group or text: {digest}')
        document['source_occurrences'].append(locator)
        document['retained_query_ids'].append(row['row_id'])
    require(not retained, 'Some retained query IDs were absent from the pinned sources')
    rows = [documents[digest] for digest in sorted(documents)]
    for scope in (*SOURCES, 'all'):
        for split in ('train', 'validation'):
            subset = [doc for doc in rows if doc['split'] == split
                      and any(scope == 'all' or src['dataset'] == scope for src in doc['source_occurrences'])]
            queries = sum(scope == 'all' or src['dataset'] == scope for doc in subset for src in doc['source_occurrences'])
            want = receipt['counts'][scope][split]
            require((len(subset), queries, len({doc['group_id'] for doc in subset}))
                    == (want['raw_contexts'], want['rows'], want['groups']), f'{scope}/{split} totals differ')
    expected_contexts = sum(receipt['counts']['all'][split]['raw_contexts'] for split in ('train', 'validation'))
    require(len(rows) == expected_contexts, 'Unique generation population differs')
    return rows


def generation_config():
    config = read_json(Path(SETTINGS['supportqa_config']))
    return {key: config[key] for key in ('reference', 'propositionizer')}


def verify_model_files(spec, directory):
    weights = SETTINGS['propositionizer_sha256']
    for name, digest in weights.items():
        metadata = directory / '.cache/huggingface/download' / (name + '.metadata')
        require(metadata.read_text().splitlines()[0] == spec['revision'] and sha256(directory / name) == digest,
                f'Propositionizer revision or checksum differs: {name}')


def acquire_model():
    from huggingface_hub import snapshot_download

    spec = generation_config()['propositionizer']
    directory = Path(spec['directory'])
    snapshot_download(spec['model_id'], revision=spec['revision'], local_dir=directory,
                      allow_patterns=list(SETTINGS['propositionizer_sha256']))
    verify_model_files(spec, directory)


def generation_inputs(device, *, archived=False):
    config = generation_config()
    spec = config['propositionizer']
    weights = SETTINGS['propositionizer_sha256']
    model = Path(spec['directory'])
    if archived:
        model = Path(SETTINGS['archived_propositionizer_tokenizer'])
        for name in ('config.json', 'generation_config.json', 'spiece.model',
                     'tokenizer_config.json', 'special_tokens_map.json', 'added_tokens.json'):
            require(sha256(model / name) == weights[name], f'Archived tokenizer checksum differs: {name}')
    else:
        verify_model_files(spec, model)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    defaults = read_json(model / 'generation_config.json')
    require(defaults['eos_token_id'] == tokenizer.eos_token_id and tokenizer.model_max_length == spec['max_input_tokens'],
            'Tokenizer or decoder configuration differs')
    reference = read_json(Path(config['reference']))
    identity = {'propositionizer': {**spec, 'device': device}, 'model_files_sha256': weights,
                'tokenizer_class': type(tokenizer).__name__, 'model_vocab_size': read_json(model / 'config.json')['vocab_size'],
                'eos_token_id': defaults['eos_token_id'], 'decoder_start_token_id': defaults['decoder_start_token_id'],
                'cpu_threads': reference['cpu_threads'], 'tf32': reference['tf32'], 'batch_size': 1,
                'versions': {name: version(name) for name in
                             ('torch', 'transformers', 'tokenizers', 'sentencepiece', 'protobuf', 'safetensors', 'pyarrow')}}
    return config, tokenizer, identity


def check_input_lengths(documents, tokenizer, spec):
    counts = Counter()
    pending = iter(documents)
    while batch := list(islice(pending, 128)):
        prompts = [spec['input_template'].format(context=doc['document']) for doc in batch]
        for ids in tokenizer(prompts, truncation=False, padding=False, verbose=False)['input_ids']:
            counts[len(ids)] += 1
    return {'checked': sum(counts.values()), 'max_tokens': max(counts, default=0),
            'over_limit': sum(n for size, n in counts.items() if size > spec['max_input_tokens'])}


def validate_output(saved, doc, tokenizer, identity):
    digest = doc['context_sha256']
    spec = identity['propositionizer']
    prompt = spec.get('input_template', TEMPLATE).format(context=doc['document'])
    require(saved['context_sha256'] == digest and saved['document_id'] == doc['document_id']
            and saved['spec'] == spec and saved['input_text'] == prompt,
            f'Generation input or configuration mismatch: {digest}')
    input_ids = tokenizer(prompt, truncation=False)['input_ids']
    require(saved['input_tokens'] == input_ids and len(input_ids) <= spec['max_input_tokens'],
            f'Input token IDs differ: {digest}')
    tokens = saved['output_token_ids']
    require(isinstance(tokens, list) and 1 < len(tokens) <= spec['max_new_tokens'] + 1
            and all(type(token) is int and 0 <= token < identity['model_vocab_size'] for token in tokens)
            and tokens[0] == identity['decoder_start_token_id'], f'Invalid output token record: {digest}')
    generated = tokens[1:]
    eos_id = identity['eos_token_id']
    eos = eos_id in generated
    require(eos_id not in generated[:-1], f'Output extends beyond its EOS: {digest}')
    raw = tokenizer.decode(tokens, skip_special_tokens=True)
    cap = len(generated) == spec['max_new_tokens']
    parsed = parse_decomposition(raw, eos, cap)
    require(raw == saved['raw_output'] and text_hash(raw) == saved['output_sha256']
            and saved['generated_tokens'] == len(generated)
            and saved['reference_n_atoms'] == len(parsed['reference_propositions'])
            and all(saved[key] == value for key, value in parsed.items())
            and saved['annotation_status'] == 'automatic_draft', f'Output, parser flags or hash mismatch: {digest}')


