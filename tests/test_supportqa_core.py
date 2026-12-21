"""Known-answer and recovery tests for the full SupportQA experiment."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ape_retrieval.benchmarks.data import json_lines
from ape_retrieval.benchmarks.dense import encode_index, encode_texts, open_vectors, rank_rows, replay_metrics, text_positions
from ape_retrieval.benchmarks.encoding import tokenizer_from_reference
from ape_retrieval.supportqa import parse_decomposition, select, selection_order, text_hash, write_rows
from ape_retrieval.supportqa.annotations import compact_prompt_batch, normalize_response, restore_review_ids, QUALITY_AXES


class SupportQADataTests(unittest.TestCase):
    def test_whole_context_selection_and_original_questions(self):
        class Tokenizer:
            def __call__(self, text):
                return {'input_ids': [1] * (129 if text.startswith('LONG') else 128)}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = {'reference': 'configs/reference.json', 'datasets': {}}
            for name in ('nq', 'squad'):
                raw = root / name
                raw.mkdir()
                rows = [{'context': f'Rome {name} {i}', 'question': f'original question {i}',
                         'answers': {'text': ['Rome'], 'answer_start': [0]}}
                        for i in range(27)]
                rows.append({'context': 'LONG Rome', 'question': 'kept?',
                             'answers': {'text': ['Rome'], 'answer_start': [5]}})
                path = raw / 'rows.json'
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                split = 'test' if name == 'nq' else 'validation'
                config['datasets'][name] = {'raw_dir': str(raw), 'revision': 'fixed', 'splits': {split: ['rows.json']}}
            result = select(config, root / 'out', Tokenizer(), quota=25)
            self.assertTrue(result['complete_quota'])
            self.assertEqual(result['datasets']['nq']['context_over_128_tokens'], 1)
            queries = [json.loads(s) for s in (root / 'out/queries.jsonl').read_text().splitlines()]
            self.assertEqual(len(queries), 50)
            self.assertTrue(all(q['query'].startswith('original question') and not q['query'].endswith('?') for q in queries))
            self.assertEqual(result, select(config, root / 'out', Tokenizer(), quota=25))
            docs = [json.loads(s) for s in (root / 'out/documents.jsonl').read_text().splitlines()]
            self.assertEqual(len({d['context_sha256'] for d in docs}), 50)
            expected = sorted([text_hash(f'Rome nq {i}') for i in range(27)], key=lambda h: selection_order('nq', h))[:25]
            self.assertEqual([d['context_sha256'] for d in docs[:25]], expected)
            (root / 'out/queries.jsonl').write_text('corrupt')
            with self.assertRaisesRegex(ValueError, 'corruption'):
                select(config, root / 'out', Tokenizer(), quota=25)

    def test_output_errors_are_not_repaired_or_accepted_as_complete(self):
        ok = parse_decomposition('["Rome is a city."]', True, False)
        self.assertTrue(ok['format_valid'])
        self.assertEqual(ok['semantic_completeness'], 'unreviewed')
        for raw, eos, cap in [('["partial', True, False), ('[]', True, False), ('["fact"]', False, True), ('["fact"]', False, False)]:
            result = parse_decomposition(raw, eos, cap)
            self.assertTrue(result['potentially_incomplete'])
        duplicate = parse_decomposition('["fact", "fact"]', True, False)
        self.assertEqual(len(duplicate['reference_propositions']), 2)


class SupportQADiagnosticTests(unittest.TestCase):
    def test_assignment_rectangular_ties_and_global_optimum(self):
        import numpy as np
        from ape_retrieval.supportqa.diagnostics import assignment
        self.assertEqual(assignment([[1, 1], [1, 1]]), [(0, 0), (1, 1)])
        self.assertEqual(assignment([[1], [1], [1]]), [(0, 0)])
        self.assertEqual(assignment([[0, 9], [8, 0], [0, 0]]), [(0, 1), (1, 0)])
        self.assertEqual(assignment(np.empty((0, 2))), [])
        from itertools import permutations, combinations
        rng = np.random.default_rng(42)
        for k, n in [(2, 3), (3, 2), (3, 3)]:
            for _ in range(8):
                matrix = rng.integers(-2, 3, (k, n)).astype(np.float32)
                candidates = []
                for rows in combinations(range(k), min(k, n)):
                    for cols in permutations(range(n), min(k, n)):
                        pairs = list(zip(rows, cols))
                        candidates.append((sum(float(matrix[r, c]) for r, c in pairs), pairs))
                best = max(v[0] for v in candidates)
                expected = min(v[1] for v in candidates if v[0] == best)
                self.assertEqual(assignment(matrix), expected)

    def test_unmatched_support_is_a_miss_and_alternatives_are_not_a_union(self):
        from ape_retrieval.supportqa.diagnostics import support_metrics
        active = support_metrics([['p1', 'p2'], ['p3']], {'p1': 4, 'p3': 0}, [4, 9, 0],
                                 [1, 5, 10, 20], success_ks=range(1, 9))['best_sufficient_set_per_metric']
        self.assertEqual([active[f'all_required_Success@{k}'] for k in range(1, 9)],
                         [0, 0, 1, 1, 1, 1, 1, 1])
        self.assertEqual(active['Recall@20'], 1)
        self.assertNotIn('all_required_Success@20', active)
        result = support_metrics([['p1', 'p2']], {'p1': 4}, [4, 0], [1, 3, 5])
        metric = result['best_sufficient_set_per_metric']
        self.assertEqual(metric['Recall@1'], .5)
        self.assertEqual(metric['all_required_Success@5'], 0)
        self.assertIsNone(metric['completion_rank'])
        result = support_metrics([['p1'], ['p2']], {'p1': 4, 'p2': 0}, [4, 0])
        self.assertEqual(result['best_sufficient_set_per_metric']['completion_rank'], 1)
        self.assertEqual(result['best_sufficient_set_per_metric']['Recall@1'], 1)


class SlotCapacityTests(unittest.TestCase):
    def test_feasibility_uses_any_whole_alternative_and_truncation_keeps_assignments(self):
        from ape_retrieval.benchmarks.slot_capacity import SUCCESS, paired_outcome, query_metrics

        alternatives = [["p1", "p2", "p3"], ["p4", "p5"]]
        row = {"ranked_slots": [2, 0, 1], "mapping": {"p1": 2, "p4": 0, "p5": 1}}
        self.assertEqual(paired_outcome(alternatives, 2, 0, 1), "gain_fits_but_mapping_incomplete")
        self.assertEqual(paired_outcome(alternatives, 1, 0, 1), "gain_no_alternative_fits")
        self.assertEqual(query_metrics(alternatives, row, 8)[SUCCESS[8]], 1)
        self.assertEqual(query_metrics(alternatives, row, 2)[SUCCESS[8]], 0)
        self.assertEqual(row["mapping"], {"p1": 2, "p4": 0, "p5": 1})


class SemanticSupportTests(unittest.TestCase):
    def test_proposition_units_and_alternative_cardinalities(self):
        from ape_retrieval.supportqa.annotations import derive_support
        proposal = {'document_answerability': 'answerable', 'mapping_status': 'supported',
            'support_sets': [['p007'], ['p002', 'p003']]}
        row = derive_support(proposal, {'p007', 'p002', 'p003'})
        self.assertEqual(row['support_cardinalities'], [1, 2])
        self.assertEqual(row['minimum_support_cardinality'], 1)
        self.assertEqual(row['support_type'], 'single_support')
        proposal['support_sets'] = [['p002', 'p003']]
        self.assertEqual(derive_support(proposal, {'p002', 'p003'})['support_type'], 'multi_support')

    def test_invalid_links_nonminimal_and_contradictory_sets_are_rejected(self):
        from ape_retrieval.supportqa.annotations import derive_support
        base = {'document_answerability': 'answerable', 'mapping_status': 'supported'}
        for sets in ([['missing']], [['p1', 'p1']], [['p1'], ['p1', 'p2']], []):
            with self.assertRaises(ValueError):
                derive_support({**base, 'support_sets': sets}, {'p1', 'p2'})
        with self.assertRaises(ValueError):
            derive_support({'document_answerability': 'insufficient_document',
                'mapping_status': 'supported', 'support_sets': [['p1']]}, {'p1'})

    def test_unknown_or_changed_cache_configuration_is_rejected(self):
        from ape_retrieval.supportqa import reuse_cached_outputs
        with tempfile.TemporaryDirectory() as temp:
            previous = Path(temp) / 'previous'; previous.mkdir()
            (previous / 'configuration.json').write_text(json.dumps({'reference': 'old'}))
            with self.assertRaisesRegex(ValueError, 'Incompatible prior cache'):
                reuse_cached_outputs({'reuse_from': str(previous), 'reference': 'new'}, Path(temp) / 'current')



class FullSelectionTests(unittest.TestCase):
    def test_global_precedence_cap_and_native_row_accounting(self):
        reference = 'configs/reference.json'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = {'nq': ['Rome', 'Rome', 'Rome', 'Rome prior', 'Rome long'],
                     'squad': ['Rome', 'Rome squad']}
            config = {'reference': reference, 'datasets': {}}
            for name, split in [('nq', 'test'), ('squad', 'validation')]:
                path = root / f'{name}.json'
                write_rows(path, [{'context': text, 'question': f'Native {i}',
                                   'answers': {'text': ['Rome'], 'answer_start': [0]}}
                                  for i, text in enumerate(files[name])])
                config['datasets'][name] = {'raw_dir': str(root), 'revision': 'fixed', 'splits': {split: [path.name]}}

            def tokenizer(text):
                return {'input_ids': [0] * (129 if text.endswith('long') else 5)}

            output = root / 'out'
            manifest = select(config, output, tokenizer, quota=None, excluded_hashes={text_hash('Rome prior')})
            self.assertTrue(manifest['complete_quota'])
            self.assertEqual([q['query'] for q in json_lines(output / 'queries.jsonl')], ['Native 0', 'Native 1', 'Native 1'])
            rows = [r for r in json_lines(output / 'exclusions.jsonl') if r.get('query_id')]
            self.assertEqual({r['reason'] for r in rows}, {'question_cap', 'excluded_reference_context',
                             'context_over_128_tokens', 'already_selected_other_dataset'})
            self.assertEqual(len(rows), 4)


class DenseBaselineTests(unittest.TestCase):
    def test_pooling_cosine_dot_and_segmentation(self):
        ref = json.loads(Path('configs/reference.json').read_text())
        tokenizer = tokenizer_from_reference(ref)

        def model(**inputs):
            ids = inputs['input_ids'].float()
            return SimpleNamespace(last_hidden_state=torch.stack((ids, torch.ones_like(ids)), dim=-1))

        spec = {'score': 'cosine', 'pooling': 'cls_before_pooler', 'max_tokens': 8}
        texts = ['Rome', 'Paris is in France. Rome is in Italy. The cities are capitals.']
        values, offsets = encode_texts(model, tokenizer, texts, spec, 3, torch.device('cpu'))
        self.assertGreater(len(offsets[1]), 1)
        self.assertEqual(''.join(texts[1][a:b] for a, b in offsets[1]), texts[1])
        cls = np.asarray([tokenizer.cls_token_id, 1], dtype=np.float32)
        np.testing.assert_allclose(values, np.tile(cls / np.linalg.norm(cls), (2, 1)), atol=1e-6)
        spec.update(score='dot_product', pooling='attention_masked_mean')
        values, offsets = encode_texts(model, tokenizer, texts, spec, 3, torch.device('cpu'))
        expected = [np.mean([np.mean(tokenizer(text[a:b])['input_ids']) for a, b in spans])
                    for text, spans in zip(texts, offsets)]
        np.testing.assert_allclose(values[:, 0], expected, rtol=1e-6)
        np.testing.assert_allclose(values[:, 1], 1)

    def test_dense_encoding_resume_discards_only_uncommitted_tail(self):
        config = {'reference': 'configs/reference.json',
                  'baselines': {'bge': {'score': 'cosine', 'dimension': 384, 'max_tokens': 512}},
                  'retrieval': {'encoding_shard_rows': 2, 'encoding_batch_size': 2}}
        model = SimpleNamespace(config=SimpleNamespace(hidden_size=384, max_position_embeddings=512))

        def fake_encode(_model, _tokenizer, texts, _spec, _batch_size, _device):
            vectors = np.zeros((len(texts), 384), dtype=np.float32)
            for index, text in enumerate(texts):
                vectors[index, ord(text)] = 1
            return vectors, [[(0, len(t))] for t in texts]

        with tempfile.TemporaryDirectory() as temp, patch('ape_retrieval.benchmarks.dense.configure_reference'), \
                patch('ape_retrieval.benchmarks.dense.load_encoder', return_value=(model, None)), \
                patch('ape_retrieval.benchmarks.dense.encode_texts', side_effect=fake_encode) as encode:
            root = Path(temp)
            (root / 'files.json').write_text('{}')
            directory = root / 'encoding'
            stops = iter([False, True, True])
            with self.assertRaises(InterruptedError):
                encode_index(config, directory, list('abc'), {}, 'bge', root, lambda force=False: next(stops))
            with (directory / 'vectors.f32').open('ab') as stream:
                stream.write(b'partial')
            encode.reset_mock()
            encode_index(config, directory, list('abc'), {}, 'bge', root, lambda force=False: False)
            self.assertEqual(encode.call_args.args[2], ['c'])
            vectors = open_vectors(directory)
            self.assertEqual(vectors.shape, (3, 384))
            np.testing.assert_array_equal(vectors.argmax(axis=1), [97, 98, 99])
            with self.assertRaisesRegex(ValueError, 'Resume identity changed'):
                encode_index(config, directory, list('abd'), {}, 'bge', root, lambda force=False: False)

    def test_exact_full_rank_ties_and_native_ineligibility(self):
        corpus = [("z", "x"), ("a", "x"), ("b", "y")]
        queries = [{"query_id": "q1", "query": "x", "split": "test", "positive_ids": ["z"]},
                   {"query_id": "q2", "query": "y", "split": "test", "positive_ids": []}]
        positions = text_positions(corpus, queries, None)
        vectors = np.array([[1, 0], [0, 1]], dtype=np.float32)
        rows = list(rank_rows(vectors, positions, corpus, queries, None, "dot_product",
                              {"scoring_query_batch_size": 2}, torch.device("cpu"), lambda: False))
        metrics = replay_metrics(rows, "nq", corpus, queries, None, "dot_product", None, None)
        self.assertEqual(metrics["eligible_queries"], 1)
        self.assertEqual(metrics["metrics"]["MRR"], .5)
        self.assertEqual(metrics["metrics"]["Recall@1"], 0)
        self.assertEqual(rows[0]["aggregations"]["dot_product"]["top_ids"], ["a", "z", "b"])

    def test_dense_support_preserves_complete_alternatives_and_ties(self):
        queries = [{"query_id": "q", "query": "x", "document_id": "d"}]
        props = {"d": [("p003", "y"), ("p002", "x"), ("p001", "x")]}
        positions = text_positions([], queries, props)
        vectors = np.array([[0, 1], [1, 0]], dtype=np.float32)
        rows = list(rank_rows(vectors, positions, [], queries, props, "cosine",
                              {}, torch.device("cpu"), lambda: False))
        self.assertEqual(rows[0]["ranked_ids"], ["p001", "p002", "p003"])
        metrics = replay_metrics(rows, "supportqa", [], queries, props, "cosine",
                                 {"primary": ["q"]}, {"q": {"support_sets": [["p001", "p003"], ["p002"]]}})
        self.assertEqual(metrics["primary"]["metrics"]["Success@1"], 0)
        self.assertEqual(metrics["primary"]["metrics"]["Success@2"], 1)
        self.assertEqual(metrics["primary"]["metrics"]["Mapped coverage"], 1)


class AnnotationSchemaTests(unittest.TestCase):
    def test_codex_response_id_membership_and_consistent_failure_axes(self):
        source = {'document_id': 'd1', 'document_sha256': 'doc', 'decomposition_version': 'raw',
                  'format_valid': True, 'eos_reached': True, 'token_cap_hit': False,
                  'propositions': [{'id': 'p001'}], 'previous_quality_review': None,
                  'queries': [{'query_id': 'q', 'query': 'Which city?', 'answers': ['Rome']}]}

        def result(answerability, mapping, supports):
            return {'contexts': [{'document_id': 'd1', 'quality_assessment': {k: 'Reviewed' for k in QUALITY_AXES},
                                  'quality_issues': [], 'quality_notes': '', 'queries': [{
                                      'query_id': 'q', 'document_answerability': answerability, 'mapping_status': mapping,
                                      'answerability_rationale': 'Source assessment', 'support_rationale': 'Set assessment',
                                      'minimality_notes': 'Alternative assessment', 'support_sets': supports}]}]}

        valid = normalize_response(result('answerable', 'supported', [['p001']]), [source])
        self.assertEqual(valid[0]['queries']['q']['native_answers'], ['Rome'])
        evidence, aliases = compact_prompt_batch([source])
        self.assertEqual(evidence[0]['document_id'], 'c01')
        coded = result('answerable', 'supported', [['p001']])
        coded['contexts'][0]['document_id'] = 'c01'
        coded['contexts'][0]['queries'][0]['query_id'] = 'q1'
        self.assertEqual(normalize_response(restore_review_ids(coded, aliases), [source]), valid)
        for invalid in [result('insufficient_document', 'decomposition_error', []),
                        result('answerable', 'supported', [['p999']]), {'contexts': []}]:
            with self.assertRaises(ValueError):
                normalize_response(invalid, [source])
