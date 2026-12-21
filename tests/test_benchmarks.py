"""Independent metric examples, adapter joins and upstream score parity."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from ape.propsearch.benchmark import _multi_vector_ranks, _rank, _retrieval_metrics
from unittest.mock import patch

import numpy as np
import torch
from ape import APEScore

from ape_retrieval.benchmarks.data import construct, json_lines
from ape_retrieval.benchmarks.encoding import segments, tokenizer_from_reference, verify_shards
from ape_retrieval.benchmarks.retrieval import relevant_ranks, top_positions
from ape_retrieval.benchmarks.scoring import block_scores, ExactScorer
from ape_retrieval.benchmarks.metrics import SUCCESS_KS, query_metrics, aggregate_metrics
from ape_retrieval.model import configure_reference
from ape_retrieval.benchmarks.runtime import run_context


class HeldOutTests(unittest.TestCase):
    def test_explicit_checkpoint_rejects_mismatched_weights(self):
        from ape_retrieval.checkpoints import checkpoint_identity
        from ape_retrieval.propsearch import sha256

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary)
            weights = checkpoint / "model.safetensors"
            weights.write_bytes(b"fixture weights")
            (checkpoint / "config.json").write_text("{}")
            digest = sha256(weights)
            self.assertEqual(checkpoint_identity(checkpoint, digest)["model_sha256"], digest)
            weights.write_bytes(b"other weights")
            with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
                checkpoint_identity(checkpoint, digest)

    def test_corpus_sharing_preserves_checkpoint_and_input_identity(self):
        from ape_retrieval.benchmarks.ape_evaluation import cache_specs

        native = {"interface": "native", "model_sha256": "weights", "input_sha256": "input"}
        fixed = {**native, "interface": "fixed"}
        corpus, queries = cache_specs(native, 5, 3, shared=True)
        other_corpus, other_queries = cache_specs(fixed, 5, 3, shared=True)
        self.assertEqual(corpus, other_corpus)
        self.assertNotEqual(queries, other_queries)
        for key in ("model_sha256", "input_sha256"):
            self.assertNotEqual(corpus, cache_specs({**native, key: "different"}, 5, 3, shared=True)[0])

    def test_reference_equals_context_matches_any_answer_literally(self):
        from ape_retrieval.benchmarks.evaluation_replay import exact_exclusions

        context = "Same text."
        queries = [
            {"query_id": "exact", "document_id": "a", "answers": ["different", context]},
            {"query_id": "space", "document_id": "a", "answers": [context + " "]},
            {"query_id": "case", "document_id": "a", "answers": [context.lower()]},
            {"query_id": "empty", "document_id": "a", "answers": []},
        ]
        self.assertEqual(exact_exclusions(queries, {"a": context}), ["exact"])


class ContinuationTests(unittest.TestCase):
    def test_expired_budget_stays_expired_and_completion_mode_is_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {"runs_dir": str(root), "storage_roots": [str(root)],
                      "limits": {"host_memory_bytes": 64 * 2**30, "cuda_allocated_bytes": 2 * 2**30,
                                 "storage_bytes": 2**30, "minimum_free_disk_bytes": 0}}
            budget = {"config": config, "started_epoch": 0, "deadline_epoch": 0}
            path = root / "budget.json"
            path.write_text(json.dumps(budget))
            with self.assertRaisesRegex(RuntimeError, "deadline expired"):
                with run_context(root / "run", config, 14400):
                    self.fail("An expired budget must not renew automatically")
            budget["deadline_epoch"] = None
            path.write_text(json.dumps(budget))
            with self.assertRaisesRegex(ValueError, "explicit recorded authorization"):
                with run_context(root / "run", config, None):
                    self.fail("Missing authorization must not remove the deadline")
            budget["continuation_mode"] = "until_complete"
            path.write_text(json.dumps(budget))
            with patch("torch.cuda.is_available", return_value=False):
                with run_context(root / "run", config, None) as should_stop:
                    self.assertFalse(should_stop())
            self.assertEqual(json.loads(path.read_text()), budget)


class MetricTests(unittest.TestCase):
    def test_single_multiple_missing_and_empty_retrieval(self):
        self.assertEqual(query_metrics([2])["MRR"], .5)
        self.assertEqual(query_metrics([1, 7])["Recall@5"], .5)
        self.assertEqual(query_metrics([1, 7])["Success@5"], 1)
        self.assertIsNone(query_metrics([]))
        self.assertEqual(query_metrics([None])["MRR"], 0)
        self.assertEqual(query_metrics([None])["Recall@20"], 0)
        active = query_metrics([2, 7], success_ks=SUCCESS_KS)
        self.assertEqual([active[f"Success@{k}"] for k in SUCCESS_KS], [0, 1, 1, 1, 1, 1, 1, 1])
        self.assertEqual(active["Recall@20"], 1)
        self.assertNotIn("Success@20", active)
        report = aggregate_metrics([{"positive_ranks": []}, {"positive_ranks": [2]}])
        self.assertEqual(report["queries_without_qrels"], 1)
        self.assertEqual(report["metrics"]["MRR"], .5)
        with self.assertRaises(ValueError):
            query_metrics([1, 1])

    def test_stable_ties_and_duplicate_document_identity(self):
        scores = np.array([.7, 1., 1., 0.], dtype=np.float32)
        # Document IDs sort b,a,c,d: tied IDs a before c.
        priority = np.array([1, 0, 2, 3])
        self.assertEqual(relevant_ranks(scores, [1, 2, 0], priority), [1, 2, 3])
        np.testing.assert_array_equal(top_positions(scores, priority, 2), [1, 2])
        self.assertEqual(len(top_positions(np.array([]), np.array([]), 20)), 0)


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = configure_reference({"dtype": "float32", "tf32": False, "seed": 42, "cpu_threads": 4},
                                         os.environ.get("APE_SUITE_TEST_DEVICE", "cpu"))

    def test_all_rules_against_official_pairwise_with_long_documents(self):
        generator = np.random.default_rng(42)
        documents = [generator.normal(size=(n, 7)).astype(np.float32) for n in (1, 2, 5, 17)]
        documents.append(np.empty((0, 7), dtype=np.float32))
        for count in (0, 1, 2, 4):
            query = generator.normal(size=(count, 7)).astype(np.float32)
            actual = block_scores(query, documents, self.device)
            for index, doc in enumerate(documents):
                oracle = APEScore(query, doc)
                for name, method in [("HA", "hungarian"), ("MaxSim", "maxsim"), ("H2P", "h_min_to_p")]:
                    self.assertAlmostEqual(float(actual[name][index]), oracle.score(method), places=6)

    def test_bounded_scoring_and_exact_positive_ranks(self):
        documents = [np.eye(2, dtype=np.float32), np.array([[1., 0.]], dtype=np.float32), -np.eye(2, dtype=np.float32)]
        offsets = np.array([0, 2, 3, 5])
        query = np.eye(2, dtype=np.float32)
        scorer = ExactScorer(offsets, np.concatenate(documents), self.device, 2, 256 * 2**20)
        actual = {rule: value[0] for rule, value in scorer.score_batch([query], lambda: False).items()}
        np.testing.assert_array_equal(actual["H2P"], [1, 0, 0])
        np.testing.assert_array_equal(actual["HA"], [1, 1, 0])
        np.testing.assert_array_equal(actual["MaxSim"], [1, .75, 0])
        self.assertEqual(relevant_ranks(actual["HA"], [1], np.arange(3)), [2])
        self.assertIsNone(scorer.score_batch([query], lambda: True))

    def test_streaming_and_resident_batches_are_bitwise_equal(self):
        rng = np.random.default_rng(13)
        offsets = np.array([0, 1, 3, 8, 25])
        corpus = rng.normal(size=(25, 7)).astype(np.float32)
        queries = [rng.normal(size=(n, 7)).astype(np.float32) for n in (1, 2, 3, 5)]
        resident = ExactScorer(offsets, corpus, self.device, 8, 256 * 2**20)
        streaming = ExactScorer(offsets, corpus, self.device, 8, 0)
        expected = resident.score_batch(queries, lambda: False)
        actual = streaming.score_batch(queries, lambda: False)
        for rule in expected:
            np.testing.assert_array_equal(actual[rule], expected[rule])
            for index, query in enumerate(queries):
                single = resident.score_batch([query], lambda: False)
                np.testing.assert_array_equal(single[rule][0], expected[rule][index])

    def test_two_slot_optimal_assignment_with_collisions_ties_and_negatives(self):
        from ape_retrieval.benchmarks.scoring import reduce_scores
        from scipy.optimize import linear_sum_assignment
        rng = np.random.default_rng(7)
        for length in (1, 2, 7, 31):
            # Discrete values deliberately produce many ties and negative scores.
            sim = rng.integers(-8, 9, size=(2, 100 * length)).astype(np.float32) / 8
            offsets = np.arange(0, sim.shape[1] + 1, length)
            actual = reduce_scores(sim, offsets)["HA"]
            expected = []
            for start, stop in zip(offsets, offsets[1:]):
                matrix = sim[:, start:stop]
                row, col = linear_sum_assignment(-matrix)
                expected.append(matrix[row, col].mean())
            np.testing.assert_array_equal(actual, expected)


class AdapterTests(unittest.TestCase):
    def test_context_dedup_keeps_all_qrels_splits_and_invalid_offsets(self):
        row = {"id": "q", "context": "Rome is in Italy.", "question": "Where is Rome?",
               "answers": {"text": ["Italy"], "answer_start": [11]}}
        bad = {**row, "id": "bad", "answers": {"text": ["Italy"], "answer_start": [0]}}
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            result = construct(directory, "squad", {}, {"train": [row, bad], "validation": [row]})
            corpus = list(json_lines(directory / "corpus.jsonl"))
            queries = list(json_lines(directory / "queries.jsonl"))
            self.assertEqual(len(corpus), 1)
            self.assertEqual(queries[0]["positive_ids"], queries[2]["positive_ids"])
            self.assertEqual(queries[1]["positive_ids"], [])
            self.assertEqual(result["counts"]["cross_split_shared_documents"], 1)
            self.assertEqual(result["counts"]["positive_mappings"], 2)
            self.assertEqual(len(list(json_lines(directory / "origins.jsonl"))), 3)

    def test_retired_benchmark_is_rejected_without_creating_data(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "retired"
            with self.assertRaisesRegex(ValueError, "Unsupported benchmark"):
                construct(directory, "unsupported", {}, {})
            self.assertFalse(directory.exists())
        config = json.loads(Path("configs/benchmarks.json").read_text())
        self.assertEqual(list(config["datasets"]), ["nq", "squad", "propsearch"])

    def test_propsearch_keeps_published_duplicate_positions(self):
        rows = {"candidates": [{"id": "s", "text": "Same"}, {"id": "d", "text": "Same"}],
                "queries": [{"id": "q", "text": "Same", "sentence_id": "s"}]}
        with tempfile.TemporaryDirectory() as temp:
            result = construct(Path(temp), "propsearch", {}, {"release": rows})
            self.assertEqual(result["counts"]["corpus_documents"], 2)
            self.assertNotIn("answers", next(json_lines(Path(temp) / "queries.jsonl")))


class SegmentationTests(unittest.TestCase):
    def test_original_offsets_and_no_overlong_segment(self):
        reference = json.loads(Path("configs/reference.json").read_text())
        tokenizer = tokenizer_from_reference(reference)
        short = "Rome is in Italy."
        self.assertEqual(segments(short, tokenizer, 128), [(0, len(short))])
        text = "London is a city. " * 60 + "astronomy " * 400
        spans = segments(text, tokenizer, 128)
        self.assertGreater(len(spans), 2)
        covered = np.zeros(len(text), dtype=bool)
        for start, stop in spans:
            self.assertLessEqual(len(tokenizer(text[start:stop])["input_ids"]), 128)
            covered[start:stop] = True
        self.assertTrue(all(covered[i] for i, char in enumerate(text) if not char.isspace()))


class FixtureEncoder:
    def tokenizer(self, texts, **kwargs):
        return {"length": [len(t) + 2 for t in texts]}

    def encode(self, texts, **kwargs):
        vectors, scores = [], []
        for text in texts:
            count = 1 + len(text) % 2
            array = np.zeros((count, 384), dtype=np.float32)
            array[:, len(text) % 384] = 1.
            vectors.append(array)
            scores.append(np.full(count, .9, dtype=np.float32))
        return vectors, scores


class EncodingRecoveryTests(unittest.TestCase):
    def test_fresh_arm_to_comparison_without_historical_receipts(self):
        from types import SimpleNamespace
        from ape_retrieval.benchmarks import ape_evaluation as evaluator
        from ape_retrieval.benchmarks.fresh_report import generate
        from ape_retrieval.benchmarks import dense

        reference = json.loads(Path("configs/reference.json").read_text())
        model = FixtureEncoder()
        model.tokenizer = tokenizer_from_reference(reference)
        fixture_encode = model.encode
        model.encode = lambda texts, **kwargs: fixture_encode(texts, **kwargs)[0]
        corpus = [(str(i), f"Document number {i}.") for i in range(8)]
        queries = [{"query_id": "q1", "query": "Where?", "split": "test", "positive_ids": ["0"]}]
        identity = {"reference": reference, "overlap_query_ids": {}}
        inputs = ("fixture manifest", corpus, queries, None, None, identity)
        scratch = Path("runs/fresh-evaluation")
        if not scratch.exists():
            if not scratch.parent.exists():
                self.addCleanup(scratch.parent.rmdir)
            scratch.mkdir(parents=True)
            self.addCleanup(scratch.rmdir)
        with tempfile.TemporaryDirectory(prefix="fixture-", dir=scratch) as temp:
            suite = Path(temp)
            out = suite / "comparison"
            checkpoint = suite / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "model.safetensors").write_bytes(b"fixture weights")
            (checkpoint / "config.json").write_text("{}")
            digest = evaluator.sha256(checkpoint / "model.safetensors")
            vector = evaluator.torch.zeros((1, 384))
            vector[0, 6] = 1
            with (patch.object(evaluator, "fresh_inputs", return_value=inputs),
                  patch.object(evaluator, "models", return_value=model),
                  patch.object(evaluator, "read_query", return_value=vector)):
                for name in ("pretrained", "hinge"):
                    for mode in ("native", "fixed"):
                        args = SimpleNamespace(benchmark="nq", model="pretrained" if name == "pretrained" else "local",
                            checkpoint=None if name == "pretrained" else checkpoint,
                            checkpoint_sha256=None if name == "pretrained" else digest,
                            corpus_cache=suite / name / "nq/shared/corpus", interface=mode, device="cpu",
                            output=suite / name / "nq" / mode)
                        for args.command in ("encode", "rank"):
                            evaluator.execute(args)
                spec = dense.read(dense.CONFIG)["baselines"]["bge"]
                model_files = {spec["weights_file"]: spec["weights_sha256"]}
                fake_model = SimpleNamespace(config=SimpleNamespace(hidden_size=384, max_position_embeddings=512))

                def fake_encode(_model, _tokenizer, texts, _spec, _batch_size, _device):
                    vectors = np.zeros((len(texts), 384), dtype=np.float32)
                    vectors[:, 0] = 1
                    return vectors, [[(0, len(text))] for text in texts]

                arm = suite / "dense/bge/nq"
                with (patch.object(dense, "model_snapshot", return_value=(checkpoint, model_files)),
                      patch.object(dense, "load_encoder", return_value=(fake_model, None)),
                      patch.object(dense, "encode_texts", side_effect=fake_encode)):
                    for phase in ("encode", "rank", "verify", "reclaim", "verify"):
                        dense.evaluate(phase, "nq", "bge", arm, "cpu")
                    self.assertFalse((arm / "encoding/vectors.f32").exists())
                generate(suite, out, verify=False)
                for name in ("pretrained", "hinge"):
                    evaluator.reclaim_fresh_vectors(suite / name / "nq")
                generate(suite, out, verify=True)
            data = json.loads((out / "results.json").read_text())
            self.assertEqual(len(data["arm_receipts_sha256"]), 4)
            self.assertEqual(data["fresh_dense_documents"][0]["metrics"]["MRR"], 1.0)
            self.assertIn("Fresh external baselines", (out / "report.md").read_text())
            self.assertEqual(set(data["matched"]["nq"]["fixed/H2P"]), {"pretrained", "hinge"})
            self.assertIn("Hinge vs Pretrained APE", (out / "summary.md").read_text())

    def test_flat_vectors_recovery_identity_and_corruption(self):
        reference = json.loads(Path("configs/reference.json").read_text())
        fixture = FixtureEncoder()
        fixture.tokenizer = tokenizer_from_reference(reference)
        fixture.requires_grad_ = lambda enabled: fixture
        from ape_retrieval.benchmarks import ape_evaluation as evaluate

        encode = fixture.encode
        fixture.encode = lambda texts, **kwargs: encode(texts, **kwargs)[0]
        rows = [(str(i), text) for i, text in enumerate(("Rome is in Italy.", "Rome is a city.", "Rome has a river."))]
        identity = {"model": "fixture"}
        device = torch.device("cpu")
        batches = evaluate.batches
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with (patch.object(evaluate, "phase"), patch.object(evaluate, "guard", return_value={}),
                  patch.object(evaluate, "batches", side_effect=lambda values, n: batches(values, min(n, 2)))):
                expected = evaluate.encode_rows(rows, root / "full", fixture, device, "document", identity, "nq")
                with patch.object(evaluate, "guard", side_effect=[{}, {}, InterruptedError]):
                    with self.assertRaises(InterruptedError):
                        evaluate.encode_rows(rows, root / "resume", fixture, device, "document", identity, "nq")
                with (root / "resume/data.f32").open("ab") as stream:
                    stream.write(b"orphan")
                actual = evaluate.encode_rows(rows, root / "resume", fixture, device, "document", identity, "nq")
                self.assertEqual(actual[0], expected[0])
                np.testing.assert_array_equal(actual[1], expected[1])
                np.testing.assert_array_equal(actual[2], expected[2])
                with self.assertRaisesRegex(ValueError, "Encoding identity changed"):
                    evaluate.encode_rows(rows, root / "resume", fixture, device, "document", {}, "nq")
                with (root / "resume/data.f32").open("r+b") as stream:
                    stream.write(b"bad!")
                with self.assertRaisesRegex(ValueError, "Invalid packed"):
                    verify_shards(root / "resume", evaluate.read(root / "resume/progress.json"))


class UpstreamScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device(os.environ.get("APE_TEST_DEVICE", "cpu"))
        configure_reference({"dtype": "float32", "tf32": False,
                             "seed": 42, "cpu_threads": 4}, str(cls.device))
        torch.set_default_device(cls.device)

    @classmethod
    def tearDownClass(cls):
        torch.set_default_device("cpu")

    def test_h2p_direction_normalization_and_permutation(self):
        query = torch.tensor([[2., 0.]])
        candidate = torch.tensor([[3., 0.], [0., 4.]])
        self.assertEqual(APEScore(query, candidate).h_min_to_p(), 1.)
        self.assertEqual(APEScore(candidate, query).h_min_to_p(), 0.)
        self.assertEqual(APEScore(query, candidate.flip(0)).h_min_to_p(), 1.)
        self.assertEqual(APEScore(torch.empty(0, 2), candidate).h_min_to_p(), 0.)

    def test_exact_ties_and_adjacent_float(self):
        one = torch.tensor(1., dtype=torch.float32)
        above = torch.nextafter(one, torch.tensor(float("inf")))
        scores = torch.stack([one, one, above, torch.tensor(0.)])[None]
        self.assertEqual(_rank(scores, torch.tensor([0])).item(), 2)

    def test_ha_maxsim_and_h2p_have_distinct_reductions(self):
        query, document = torch.eye(2), torch.tensor([[3., 0.]])
        scorer = APEScore(query, document)
        self.assertEqual(scorer.hungarian(), 1.)
        self.assertEqual(scorer.maxsim(), .75)
        self.assertEqual(scorer.h_min_to_p(), 0.)
        reverse = APEScore(document, query)
        self.assertEqual(reverse.hungarian(), scorer.hungarian())
        self.assertEqual(reverse.maxsim(), scorer.maxsim())
        self.assertEqual(reverse.h_min_to_p(), 1.)

    def test_hungarian_global_assignment_and_symmetric_permutation(self):
        query = torch.eye(2)
        document = torch.tensor([[.8, .6], [.6, -.8]])
        # Optimal assignment pairs q0 with d1 and q1 with d0, not greedy q0-d0.
        scorer = APEScore(query, document)
        self.assertAlmostEqual(scorer.hungarian(), .6, places=6)
        for rule in ("hungarian", "maxsim"):
            expected = scorer.score(rule)
            self.assertAlmostEqual(APEScore(document, query).score(rule), expected)
            self.assertAlmostEqual(APEScore(query.flip(0), document.flip(0)).score(rule), expected)
            self.assertEqual(APEScore(torch.empty(0, 2), document).score(rule), 0.)

    def test_variable_slots_duplicate_positions_and_known_ranks(self):
        queries = {"q": torch.tensor([[1., 0.], [0., 1.]])}
        corpus = {"partial": torch.tensor([[1., 0.]]),
                  "complete": torch.eye(2),
                  "opposite": -torch.eye(2)}
        positions = ["partial", "complete", "complete", "opposite"]
        scores = torch.tensor([[APEScore(queries["q"], corpus[c]).h_min_to_p()
                                for c in positions]])
        self.assertEqual(scores.tolist(), [[0., 1., 1., 0.]])
        for gold, expected in [(0, 3), (1, 1), (2, 1), (3, 3)]:
            ranks = _multi_vector_ranks(
                queries, ["q"], corpus, positions, torch.tensor([gold]),
                self.device, chunk_size=1, all_rules=False,
            )["h_min_to_p"]
            np.testing.assert_array_equal(ranks, [expected])
        metrics = _retrieval_metrics(np.array([1, 3]))
        self.assertAlmostEqual(metrics["MRR"], 2 / 3)
        self.assertEqual(metrics["R@1"], 50.)
        self.assertEqual(metrics["R@5"], 100.)


class ComparisonReplayTests(unittest.TestCase):
    def test_fixed_slot_scores_match_native_single_vector_reductions(self):
        from ape_retrieval.benchmarks.ape_evaluation import fixed_scores

        documents = np.asarray([[1., 0.], [0., 1.], [-1., 0.]], dtype=np.float32)
        query = np.asarray([[1., 0.]], dtype=np.float32)
        scorer = ExactScorer(np.asarray([0, 2, 3]), documents, torch.device("cpu"), 16, 2**20)
        fixed = fixed_scores(scorer, [query[0]])
        native = scorer.score_batch([query], lambda: False)
        for rule in ("HA", "MaxSim", "H2P"):
            np.testing.assert_array_equal(fixed[rule], native[rule])
        np.testing.assert_array_equal(fixed["HA"], fixed["H2P"])

    def test_saved_rank_block_requires_hash_and_exact_coverage(self):
        from ape_retrieval.benchmarks.ape_reference import saved_rows
        from ape_retrieval.benchmarks.receipts import write_rank_block
        from ape_retrieval.propsearch import sha256

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            block = folder / "rank.jsonl.gz"
            rows = [{"query_id": "first"}, {"query_id": "second"}]
            write_rank_block(block, rows)
            receipt = {"start": 0, "stop": len(rows), "path": block.name, "sha256": sha256(block)}
            progress = folder / "progress.json"
            progress.write_text(json.dumps([receipt]))
            self.assertEqual(saved_rows(folder), rows)
            progress.write_text(json.dumps([{**receipt, "stop": 3}]))
            with self.assertRaisesRegex(ValueError, "Wrong row count"):
                saved_rows(folder)
            progress.write_text(json.dumps([receipt]))
            write_rank_block(block, rows[::-1])
            with self.assertRaisesRegex(ValueError, "Invalid saved rank block"):
                saved_rows(folder)
