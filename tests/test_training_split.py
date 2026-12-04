"""Known-answer checks for training split leakage and row selection."""

from collections import Counter, defaultdict
from itertools import combinations
import unittest

from ape_retrieval.supportqa import text_hash
from ape_retrieval.training_data.overlap import (
    context_links, groups_and_paths, normalize, question_signals, trigram_matches,
)
from ape_retrieval.training_data.split import passage_index, select_rows, split_groups


def context(text, titles=()):
    return {'text': text, 'context_sha256': text_hash(text), 'squad_titles': titles}


def candidate(dataset, node, index, question):
    return {'row_id': f'{dataset}:{index}', 'node': node, 'dataset': dataset,
            'source_file': dataset, 'row_index': index, 'native_id': str(index),
            'question_key': (True, question), 'eligibility_failures': []}


class TrainingSplitTests(unittest.TestCase):
    def test_trigram_search_matches_brute_force_with_containment_and_edits(self):
        def passage(words):
            return ' '.join(words)

        words = [f'word{i}' for i in range(30)]
        passages = [
            passage(words), passage(words[:12]), passage(words[:11]),
            passage(words + ['tail', 'different', 'longer'] * 3),
            passage(words[:10] + ['changed'] + words[11:]),
            passage(list(reversed(words))), passage(words[3:16]),
        ]
        grams = {p: set(zip(p.split(), p.split()[1:], p.split()[2:])) for p in passages}
        expected = set()
        for left, right in combinations(passages, 2):
            overlap = len(grams[left] & grams[right])
            if overlap >= 10 and (overlap / len(grams[left] | grams[right]) >= .80
                                  or overlap / min(len(grams[left]), len(grams[right])) >= .85):
                expected.add(frozenset((left, right)))
        actual = {frozenset((left, right)): score for left, right, score in trigram_matches(passages, {})}
        self.assertEqual(set(actual), expected)
        copied = actual[frozenset((passages[0], passages[1]))]
        self.assertTrue(copied['containment_pass'])
        self.assertFalse(copied['jaccard_pass'])
        self.assertTrue(actual[frozenset((passages[0], passages[4]))]['jaccard_pass'])

    def test_transitive_same_title_and_cross_source_exclusion(self):
        contexts = {
            'supportqa:test': context('original test paragraph'),
            'squad:direct': context('Original test paragraph!', ('Test linked article',)),
            'squad:sibling': context('separate sibling paragraph', ('Test linked article',)),
            'nq:inherited': context('separate sibling paragraph'),
            'squad:clean1': context('different clean paragraph', ('Clean article',)),
            'squad:clean2': context('a second clean paragraph', ('Clean article',)),
        }
        normalized, keys = passage_index(contexts)
        links = list(context_links(contexts, normalized, {}))
        groups, paths = groups_and_paths(contexts, links)
        inputs = [candidate(node.split(':')[0], node, i, f'question {i}')
                  for i, node in enumerate(contexts) if not node.startswith('supportqa:')]
        select_rows(inputs, contexts, keys, groups, paths)
        rows = {row['node']: row for row in inputs}
        self.assertEqual(rows['squad:direct']['exclusion']['reason'], 'supportqa_direct')
        self.assertEqual(rows['squad:sibling']['exclusion'],
                         {'reason': 'supportqa_inherited', 'node': 'squad:direct', 'rule': 'squad_title'})
        self.assertEqual(rows['nq:inherited']['exclusion']['node'], 'squad:sibling')
        self.assertEqual(rows['nq:inherited']['assignment'], 'excluded')
        self.assertEqual(groups['squad:clean1'], groups['squad:clean2'])
        self.assertEqual(rows['squad:clean1']['assignment'], rows['squad:clean2']['assignment'])
        self.assertIsNone(rows['squad:clean1']['exclusion'])

    def test_question_only_signal_and_deduplication_before_cap(self):
        contexts = {'nq:a': context('Éxact, passage'), 'squad:b': context('ÉXACT passage!'),
                    'supportqa:other': context('an unrelated paragraph', ('Irrelevant',))}
        normalized, keys = passage_index(contexts)
        groups, paths = groups_and_paths(contexts, list(context_links(contexts, normalized, {})))
        questions = defaultdict(dict, {normalize('The SAME question?'): {
            'nq:a': ['nq:row'], 'squad:b': ['squad:row'], 'supportqa:other': ['supportqa:q']}})
        counts = Counter()
        [evidence] = list(question_signals(questions, contexts, keys, set(), counts))
        self.assertEqual(evidence['context_confirmed_node_pairs'], [['nq:a', 'squad:b', 'normalized_exact']])
        self.assertEqual(counts['nq/supportqa', 'question_only'], 1)
        rows = [candidate('nq', 'nq:a', 0, 'first'), candidate('nq', 'nq:a', 1, 'second'),
                candidate('squad', 'squad:b', 0, 'first'), candidate('squad', 'squad:b', 1, 'third')]
        select_rows(rows, contexts, keys, groups, paths)
        self.assertEqual(rows[2]['exclusion'], {'reason': 'duplicate_pair', 'row_id': 'nq:0'})
        self.assertEqual(rows[3]['exclusion'], {'reason': 'question_cap', 'row_ids': ['nq:0', 'nq:1']})

    def test_split_is_deterministic_and_balances_query_counts(self):
        rows = [{'group_id': f'g:{source}:{i}', 'dataset': source}
                for source in ('nq', 'squad') for i in range(20)]
        assignments, targets = split_groups(rows)
        self.assertEqual((assignments, targets), split_groups(reversed(rows)))
        self.assertEqual(targets, {'nq': 2, 'squad': 2})
        self.assertEqual(Counter(row['dataset'] for row in rows
                                 if assignments[row['group_id']] == 'validation'), targets)
