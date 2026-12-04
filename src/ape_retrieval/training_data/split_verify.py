"""Verify a saved training split against pinned sources and fresh overlap search."""

from collections import Counter, defaultdict
from itertools import combinations, islice
from pathlib import Path

from ape_retrieval.benchmarks.data import answer_audit, json_lines, source_rows
from ape_retrieval.encode import atomic_json
from ape_retrieval.propsearch import sha256
from ape_retrieval.run_layout import receipt_hashes
from ape_retrieval.supportqa import text_hash
from ape_retrieval.training_data import SETTINGS, SETTINGS_PATH
from ape_retrieval.training_data.overlap import context_links, normalize, pair_scope, question_signals
from ape_retrieval.training_data.split import (
    POLICY, POLICY_SHA256, assignment_counts, frozen_supportqa, implementation_paths,
    passage_index, read_json, resolve_inputs, split_groups, train_rows,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_native_supportqa(specs, documents, questions):
    expected = defaultdict(lambda: defaultdict(list))
    for document in documents.values():
        for occurrence in document['source_occurrences']:
            key = occurrence['dataset'], occurrence['source_file']
            identifier = occurrence['original_query_id_or_row']
            expected[key][identifier].append((document['context_sha256'], occurrence['document_group'], None))
    for question in questions:
        occurrence = question['source']
        key = occurrence['dataset'], occurrence['source_file']
        expected[key][occurrence['original_query_id_or_row']].append(
            (documents[question['node'].removeprefix('supportqa:')]['context_sha256'],
             occurrence['document_group'], question['question']))
    checked = 0
    for (dataset, filename), pending in expected.items():
        for index, native in enumerate(source_rows(Path(specs[dataset]['raw_dir']), [filename])):
            identifier = native.get('id', index)
            if identifier not in pending:
                continue
            for digest, title, question in pending.pop(identifier):
                require(text_hash(native['context']) == digest and native.get('title') == title
                        and (question is None or native['question'] == question),
                        f'SupportQA native provenance mismatch at {filename}:{index}')
                checked += 1
        require(not pending, f'Unresolved SupportQA native records in {filename}')
    return checked


def verify_graph(saved_contexts, edges):
    # Reconstruct connected components with disjoint sets, independently of the builder's traversal.
    parent = {node: node for node in saved_contexts}

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    by_node = defaultdict(set)
    for edge in edges:
        left, right, rule = edge['left'], edge['right'], edge['rule']
        first, second = sorted((root(left), root(right)))
        parent[second] = first
        by_node[left].add((right, rule))
        by_node[right].add((left, rule))
    test_groups = {root(node) for node in saved_contexts if node.startswith('supportqa:')}
    for node, context in saved_contexts.items():
        component = root(node)
        require(context['group_id'] == 'g:' + text_hash(component), f'Connected group mismatch for {node}')
        hop = context['next_hop_to_supportqa']
        if node.startswith('supportqa:') or component not in test_groups:
            require(hop is None, f'Unexpected test path for {node}')
            continue
        direct = any(other.startswith('supportqa:') for other, _ in by_node[node])
        target = hop['node']
        require((target, hop['rule']) in by_node[node] and direct == target.startswith('supportqa:'),
                f'Invalid first test link for {node}')
    distance = {node: 0 for node in saved_contexts if node.startswith('supportqa:')}
    for node, context in saved_contexts.items():
        if context['next_hop_to_supportqa'] is None:
            continue
        path, seen = [], set()
        while node not in distance:
            require(node not in seen, f'Cyclic SupportQA path at {node}')
            path.append(node)
            seen.add(node)
            node = saved_contexts[node]['next_hop_to_supportqa']['node']
        for next_node in reversed(path):
            distance[next_node] = distance[node] + 1
            node = next_node
    for edge in edges:
        left, right = edge['left'], edge['right']
        if left in distance:
            require(abs(distance[left] - distance[right]) <= 1, 'Saved test path is not shortest')
    return {'components': len({root(node) for node in parent}), 'test_components': len(test_groups),
            'maximum_distance_to_supportqa': max(distance.values())}


def exact_pair_counts(contexts, field):
    buckets = defaultdict(list)
    for node, context in contexts.items():
        digest = context[field]
        if field == 'context_sha256' or digest != text_hash(''):
            buckets[digest].append(node)
    return dict(Counter(pair_scope(left, right) for nodes in buckets.values()
                        for left, right in combinations(nodes, 2)))


def verify(output):
    receipt = read_json(output / 'manifest.json')
    for name, digest in receipt['output_sha256'].items():
        require(sha256(output / name) == digest, f'Output hash mismatch for {name}')
    require(sha256(output / 'policy.md') == POLICY_SHA256, 'Policy copy differs from frozen policy')
    legacy_policy = '../private/TRAINING_SPLIT_V1.md'
    legacy = legacy_policy in receipt['input_sha256']
    if legacy:
        expected = SETTINGS['frozen_sha256'][SETTINGS['split_output'] + '/manifest.json']
        require(sha256(output / 'manifest.json') == expected, 'Unknown historical split manifest')
    else:
        for name, path in implementation_paths().items():
            require(sha256(path) == receipt['implementation_sha256'][name], f'Implementation drift for {name}')
    specs, tokenizer, input_receipt = resolve_inputs()
    observed = input_receipt['input_sha256']
    if legacy:
        observed.pop(str(SETTINGS_PATH))
        observed[legacy_policy] = observed.pop(str(POLICY))
    require(observed == receipt_hashes(receipt['input_sha256'])
            and input_receipt['tokenizer'] == receipt['tokenizer'], 'Input or tokenizer drift')
    documents, queries = frozen_supportqa(specs)
    supportqa_matches = verify_native_supportqa(specs, documents, queries)
    expected_queries = [{**{k: v for k, v in row.items() if k != 'question'},
                         'question_sha256': text_hash(row['question'])} for row in queries]
    require(list(json_lines(output / 'supportqa-questions.jsonl')) == expected_queries,
            'Incomplete held-out query index')
    saved_contexts = {row['node']: row for row in json_lines(output / 'context-index.jsonl')}
    edges = list(json_lines(output / 'context-links.jsonl'))
    graph = verify_graph(saved_contexts, edges)
    raw_matches = exact_pair_counts(saved_contexts, 'context_sha256')
    normalized_matches = exact_pair_counts(saved_contexts, 'normalized_context_sha256')
    rows = list(json_lines(output / 'manifest.jsonl'))
    require(len({row['row_id'] for row in rows}) == len(rows), 'Duplicate source row ID')
    heldout_contexts = {'supportqa:' + key: value for key, value in documents.items()}
    source_texts = {}
    train_groups, title_groups = defaultdict(set), defaultdict(set)
    question_index = defaultdict(lambda: defaultdict(list))
    retained_by_passage = defaultdict(set)
    retained_nodes = set()
    inventory = defaultdict(Counter)
    eligible_contexts = defaultdict(Counter)
    for row, (native, locator) in zip(rows, train_rows(specs), strict=True):
        source = locator['dataset']
        inventory[source]['input_rows'] += 1
        digest = text_hash(native['context'])
        node = f"{locator['dataset']}:{digest}"
        require(all(row[k] == value for k, value in locator.items()) and row['node'] == node
                and row['context_sha256'] == digest and row['question_sha256'] == text_hash(native['question']),
                f"Native row join failed for {row['row_id']}")
        context = saved_contexts[node]
        require(row['group_id'] == context['group_id'] and row['ape_tokens'] == context['ape_tokens'],
                f'Row and context index differ for {node}')
        source_texts.setdefault(node, native['context'])
        failures = []
        has_question = bool(native['question'].strip())
        has_offset = any(answer['valid'] for answer in answer_audit(native))
        if not native['context'].strip():
            failures.append('empty_context')
        if row['ape_tokens'] > 128:
            failures.append('over_128_tokens')
        if not has_question:
            failures.append('empty_question')
        if not has_offset:
            failures.append('no_valid_native_offset')
        require(failures == row['eligibility_failures'] and row['nonempty_question'] == has_question
                and row['valid_native_answer_offset'] == has_offset, f'Eligibility audit differs at {node}')
        inventory[source].update(failures)
        inventory[source]['eligible_rows'] += not failures
        inventory[source]['ineligible_rows'] += bool(failures)
        if not failures:
            eligible_contexts[source][node] += 1
        if title := locator['article_title']:
            require(title in context['squad_titles'], f'Missing SQuAD title for {node}')
            title_groups[title].add(row['group_id'])
        if hop := context['next_hop_to_supportqa']:
            wanted = 'supportqa_direct' if hop['node'].startswith('supportqa:') else 'supportqa_inherited'
            require(row['assignment'] == 'excluded' and row['exclusion'] == {'reason': wanted, **hop},
                    f'Test-linked row retained or misclassified at {node}')
        if row['assignment'] == 'excluded':
            require(row['exclusion'] is not None, f'Missing exclusion at {node}')
            continue
        require(row['assignment'] in ('train', 'validation') and row['exclusion'] is None
                and not failures, f'Ineligible retained row at {node}')
        train_groups[row['group_id']].add(row['assignment'])
        retained_nodes.add(node)
        normalized_passage = normalize(native['context'])
        passage = bool(normalized_passage), normalized_passage or native['context']
        normalized_question = normalize(native['question'])
        query = bool(normalized_question), normalized_question or native['question']
        seen = retained_by_passage[passage]
        require(query not in seen and len(seen) < SETTINGS['questions_per_context'], f'Retained duplicate or cap violation at {node}')
        seen.add(query)
        if normalized_question:
            question_index[normalized_question][node].append(row['row_id'])
    for node, context in heldout_contexts.items():
        for title in context['squad_titles']:
            title_groups[title].add(saved_contexts[node]['group_id'])
    require(set(saved_contexts) == source_texts.keys() | heldout_contexts.keys()
            and all(len(g) == 1 for g in title_groups.values()),
            'Incomplete context inventory or divided SQuAD article')
    require(all(len(splits) == 1 for splits in train_groups.values()), 'Retained group assigned to multiple splits')
    for source, counts in inventory.items():
        expected = receipt['inventory'][source]
        counts['raw_contexts'] = sum(node.startswith(source + ':') for node in source_texts)
        counts['eligible_raw_contexts'] = len(eligible_contexts[source])
        counts['eligible_rows_capped_raw_without_dedup_or_leakage'] = sum(
            min(size, SETTINGS['questions_per_context']) for size in eligible_contexts[source].values())
        require(all(count == expected.get(key, 0) for key, count in counts.items()),
                f'Inventory does not reconcile for {source}')
    require(assignment_counts(rows) == receipt['counts'], 'Assignment counts do not reconcile')
    heldout_hashes = {doc['context_sha256'] for doc in documents.values()}
    nq_hashes = {saved_contexts[node]['context_sha256'] for node in eligible_contexts['nq']}
    reconciliation = {}
    for source, candidates in eligible_contexts.items():
        capped = {saved_contexts[node]['context_sha256']: min(2, count) for node, count in candidates.items()}
        exact_free = capped.keys() - heldout_hashes
        nq_first = exact_free if source == 'nq' else exact_free - nq_hashes
        reconstruction = sum(capped[digest] for digest in nq_first)
        require(reconstruction == receipt['reconciliation'][source]['historical_preliminary_query_count'],
                f'Preliminary query total does not reproduce for {source}')
        reconciliation[source] = {'capped_before_exclusions': sum(capped.values()),
                                  'capped_after_raw_heldout_removal': sum(capped[h] for h in exact_free),
                                  'capped_after_additional_nq_first_raw_deduplication': reconstruction}
    retained = [row for row in rows if row['assignment'] != 'excluded']
    assignments, targets = split_groups(retained)
    require(targets == receipt['validation_targets']
            and all(assignments[row['group_id']] == row['assignment'] for row in retained),
            'Saved assignments differ from the policy')
    remaining = iter(source_texts)
    while batch := list(islice(remaining, 97)):
        tokens = tokenizer([source_texts[node] for node in batch], truncation=False, padding=False,
                           add_special_tokens=True, verbose=False)['input_ids']
        for node, token_ids in zip(batch, tokens, strict=True):
            require(len(token_ids) == saved_contexts[node]['ape_tokens'], f'Tokenizer length mismatch for {node}')
    # Re-index fresh retained native passages plus canonical SupportQA, without the full audit's edges.
    contexts = {**heldout_contexts,
                **{node: {**saved_contexts[node], 'text': source_texts[node]} for node in sorted(retained_nodes)}}
    normalized, keys = passage_index(contexts)
    recheck = {}
    counts = Counter()
    near_pairs = set()
    for edge in context_links(contexts, normalized, recheck):
        left, right = edge['left'], edge['right']
        if edge['rule'] == 'trigram_overlap':
            near_pairs.add(frozenset((left, right)))
        left_heldout, right_heldout = left.startswith('supportqa:'), right.startswith('supportqa:')
        require(left_heldout == right_heldout, f'Residual held-out link: {edge}')
        if not left_heldout:
            group = saved_contexts[left]['group_id']
            require(group == saved_contexts[right]['group_id'], f'Residual between-group link: {edge}')
            counts[edge['rule']] += 1
    for query in queries:
        if key := normalize(query['question']):
            question_index[key][query['node']].append(query['query_id'])
    query_assignments = {row['row_id']: row['assignment'] for row in retained}
    query_assignments.update({row['query_id']: 'supportqa' for row in queries})
    question_counts = Counter()
    boundary_signals = Counter()
    for evidence in question_signals(question_index, contexts, keys, near_pairs, question_counts):
        confirmed = {frozenset((left, right)) for left, right, _ in evidence['context_confirmed_node_pairs']}
        occurrences = [(node, query_assignments[query]) for node, records in evidence['records_by_node'].items()
                       for query in records]
        for (left, first), (right, second) in combinations(occurrences, 2):
            if first != second:
                require(frozenset((left, right)) not in confirmed,
                        f'Context-confirmed repeated question crosses {first}/{second}')
                boundary_signals['/'.join(sorted((first, second)))] += 1
    residual_questions = Counter()
    for (scope, kind), count in sorted(question_counts.items()):
        if 'supportqa' in scope.split('/') and scope != pair_scope('supportqa:', 'supportqa:'):
            require(kind == 'question_only', f'Residual held-out duplicate question–context pair: {scope}')
            residual_questions[scope] += count
    result = {
        'status': 'passed', 'native_train_rows_joined': len(rows),
        'retained_queries_verified': len(retained), 'supportqa_contexts': len(documents),
        'supportqa_queries': len(queries), 'supportqa_native_provenance_joins': supportqa_matches,
        'native_contexts_retokenized': len(source_texts),
        'retained_contexts_retokenized': len(retained_nodes),
        'graph': graph, 'squad_titles_verified': len(title_groups), 'manifest_sha256': sha256(output / 'manifest.jsonl'),
        'verification_code_sha256': sha256(Path(__file__)),
        'reconciliation': reconciliation, 'raw_exact_context_node_pairs': raw_matches,
        'normalized_exact_context_node_pairs_including_raw_matches': normalized_matches,
        'recheck': {**recheck, 'retained_to_supportqa_context_links': 0, 'retained_between_group_context_links': 0,
                    'retained_to_supportqa_duplicate_question_context_pairs': 0,
                    'within_retained_group_links': dict(counts),
                    'retained_to_supportqa_question_only_pairs': dict(residual_questions),
                    'question_only_pairs_by_assignment_boundary': dict(boundary_signals)},
    }
    verification_path = output / 'verification.json'
    if verification_path.exists():
        previous = read_json(verification_path)
        if legacy:
            require(sha256(verification_path) == SETTINGS['frozen_sha256'][
                SETTINGS['split_output'] + '/verification.json'], 'Historical split verification changed')
            result['verification_code_sha256'] = previous['verification_code_sha256']
        require(previous == result, 'Rechecked split differs from its saved verification')
    else:
        require(not legacy, 'Supply the original verification receipt for the historical split')
        atomic_json(verification_path, result)
    print('Verified native joins, grouped assignments and fresh retained-vs-SupportQA overlap audit', flush=True)
    return result
