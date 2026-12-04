"""Lexical overlap links for the local training split."""

from array import array
from collections import Counter, defaultdict, deque
from itertools import combinations, product
import re
import unicodedata

from ape_retrieval.supportqa import text_hash
from ape_retrieval.training_data import SETTINGS


def normalize(text):
    return ' '.join(re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', text).casefold()))


def pair_scope(left, right):
    return '/'.join(sorted((left.split(':', 1)[0], right.split(':', 1)[0])))


def anchor(nodes):
    return min(nodes, key=lambda node: (not node.startswith('supportqa:'), node))


def star(buckets, rule):
    for key, nodes in sorted(buckets.items()):
        first = anchor(nodes)
        for other in sorted(nodes - {first}):
            yield {'rule': rule, 'left': first, 'right': other, 'key': key}


def trigram_matches(passages, statistics):
    """An exhaustive prefix filter for the declared lexical thresholds."""
    vocabulary = {}
    gram_sets = []
    for text in sorted(passages):
        words = [vocabulary.setdefault(word, len(vocabulary)) for word in text.split()]
        if len(vocabulary) > 2**21:
            raise ValueError('Word IDs exceed the packed trigram representation')
        grams = {(a << 42) | (b << 21) | c for a, b, c in zip(words, words[1:], words[2:])}
        if len(grams) >= SETTINGS['minimum_shared_trigrams']:
            gram_sets.append((text, grams))
    gram_sets.sort(key=lambda passage: len(passage[1]))
    frequencies = Counter()
    for _, grams in gram_sets:
        frequencies.update(grams)
    postings = {}
    statistics['indexed_passages'] = len(gram_sets)
    statistics['candidate_pairs_checked'] = 0
    for index, (text, grams) in enumerate(gram_sets):
        candidates = set()
        for gram in grams:
            candidates.update(postings.get(gram, ()))
        statistics['candidate_pairs_checked'] += len(candidates)
        for previous in sorted(candidates):
            shorter, smaller = gram_sets[previous]
            shared = len(smaller & grams)
            union = len(smaller) + len(grams) - shared
            jaccard = 100 * shared >= SETTINGS['jaccard_percent'] * union
            containment = 100 * shared >= SETTINGS['containment_percent'] * len(smaller)
            if shared >= SETTINGS['minimum_shared_trigrams'] and (jaccard or containment):
                yield shorter, text, {'shared': shared, 'union': union, 'smaller': len(smaller),
                                      'jaccard_pass': jaccard, 'containment_pass': containment}
        prefix_size = len(grams) - (min(SETTINGS['jaccard_percent'], SETTINGS['containment_percent']) * len(grams) + 99) // 100 + 1
        for gram in sorted(grams, key=lambda gram: (frequencies[gram], gram))[:prefix_size]:
            if gram not in postings:
                postings[gram] = array('I')
            postings[gram].append(index)


def context_links(contexts, normalized, statistics):
    raw, titles = defaultdict(set), defaultdict(set)
    for node, context in contexts.items():
        raw[context['context_sha256']].add(node)
        for title in context['squad_titles']:
            titles[title].add(node)
    yield from star(raw, 'raw_exact')
    yield from star({text_hash(text): nodes for text, nodes in normalized.items()}, 'normalized_exact')
    yield from star(titles, 'squad_title')
    for shorter, longer, evidence in trigram_matches(normalized, statistics):
        for left, right in product(sorted(normalized[shorter]), sorted(normalized[longer])):
            yield {'rule': 'trigram_overlap', 'left': left, 'right': right, **evidence}


def test_paths(adjacency):
    """Each reached node points to a neighbor one step closer to SupportQA."""
    roots = sorted(node for node in adjacency if node.startswith('supportqa:'))
    next_hop = dict.fromkeys(roots)
    pending = deque(roots)
    while pending:
        current = pending.popleft()
        for neighbor, rule in sorted(adjacency[current]):
            if neighbor not in next_hop:
                next_hop[neighbor] = {'node': current, 'rule': rule}
                pending.append(neighbor)
    return next_hop


def groups_and_paths(nodes, edges):
    adjacency = {node: [] for node in nodes}
    for edge in edges:
        left, right, rule = (edge[key] for key in ('left', 'right', 'rule'))
        adjacency[left].append((right, rule))
        adjacency[right].append((left, rule))
    membership = {}
    for node in sorted(nodes):
        if node in membership:
            continue
        group = 'g:' + text_hash(node)
        membership[node] = group
        pending = [node]
        while pending:
            for neighbor, _ in adjacency[pending.pop()]:
                if neighbor not in membership:
                    membership[neighbor] = group
                    pending.append(neighbor)
    return membership, test_paths(adjacency)


def question_signals(questions, contexts, normalized_keys, near_pairs, counts):
    """Emit occurrence IDs and context evidence for every repeated question."""
    for question, nodes in sorted(questions.items()):
        if sum(map(len, nodes.values())) < 2:
            continue
        matches = []
        for node, records in sorted(nodes.items()):
            if len(records) > 1:
                matches.append([node, node, 'raw_exact'])
                counts[pair_scope(node, node), 'raw_exact'] += len(records) * (len(records) - 1) // 2
        for left, right in combinations(sorted(nodes), 2):
            if contexts[left]['context_sha256'] == contexts[right]['context_sha256']:
                rule = 'raw_exact'
            elif normalized_keys[left] and normalized_keys[left] == normalized_keys[right]:
                rule = 'normalized_exact'
            elif frozenset((left, right)) in near_pairs:
                rule = 'trigram_overlap'
            else:
                rule = 'question_only'
            counts[pair_scope(left, right), rule] += len(nodes[left]) * len(nodes[right])
            if rule != 'question_only':
                matches.append([left, right, rule])
        yield {'normalized_question_sha256': text_hash(question), 'records_by_node': dict(sorted(nodes.items())),
               'context_confirmed_node_pairs': matches}
