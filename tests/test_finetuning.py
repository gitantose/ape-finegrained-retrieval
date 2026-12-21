"""Offline checks for the first fine-tuning pipeline and frozen data contract."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from ape.model import APE, APEConfig
from ape.training.loss import APELoss
from ape_retrieval.training_data.finetuning import (
    candidate_ranks, checked_cache, epoch_batches, Progress, read_query, resolved_config, step_losses, train, validate,
)
from ape_retrieval.training_data.finetuning_data import Context, Query, Split, overlength, read_split


class FixtureTokenizer:
    """Assign one token per word and count CLS and SEP in both paths."""

    def __call__(self, texts, **kwargs):
        self.last = kwargs
        lengths = [2 + len(text.split()) for text in texts]
        if kwargs.get("return_length"):
            return {"length": lengths}
        ids = torch.zeros((len(texts), max(lengths)), dtype=torch.long)
        for i, length in enumerate(lengths):
            ids[i, :length] = torch.arange(1, length + 1)
        return {"input_ids": ids, "attention_mask": ids.ne(0).long()}


class FixtureEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(128, 8)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def fixture_ape(tokenizer):
    with (patch("ape.model.AutoConfig.from_pretrained", return_value=SimpleNamespace(hidden_size=8)),
          patch("ape.model.AutoTokenizer.from_pretrained", return_value=tokenizer),
          patch("ape.model.AutoModel.from_config", return_value=FixtureEncoder())):
        return APE(APEConfig(decoder_ff=16, decoder_heads=2, decoder_layers=1, decoder_dropout=0))


class FineTuningTests(unittest.TestCase):
    def setUp(self):
        self.tok = FixtureTokenizer()
        self.cfg = {"ape_token_limit": 8, "teacher_token_limit": 12, "query_prefix": "query: ",
                    "query_slot_index": 0, "document_batch_size": 2, "query_batch_size": 2,
                    "seed": 42, "reference_resolved": {"activity_threshold": .6}}

    def test_final_recipe_objectives_and_sequential_weight_handoff(self):
        from ape_retrieval.training_data.finetuning import RECIPES, recipe_config

        config = Path("configs/ape-finetuning.json")
        ranking = {"preservation": "preservation", "hinge": "hinge", "listwise": "listwise",
                   "slot-bce": "slot_bce", "hinge-listwise": "hinge_listwise",
                   "cls-hinge": "hinge", "cls-plus-hinge": "hinge"}
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            index = {}
            for parent in ("cls", "hinge"):
                start = directory / parent
                start.mkdir()
                receipt = start / "selection.json"
                receipt.write_text("{}")
                (start / "config.json").write_text(parent)
                (start / "model.safetensors").write_text(parent)
                digest = hashlib.sha256(parent.encode()).hexdigest()
                index[parent] = {"recipe": parent, "path": str(directory / f"historical-{parent}"),
                                 "local_path": str(start), "selection_receipt": str(receipt),
                                 "model_sha256": digest, "model_config_sha256": digest}
            with patch("ape_retrieval.checkpoints.selected_checkpoints", return_value=index):
                for recipe in RECIPES:
                    with (self.subTest(recipe=recipe),
                          patch("ape_retrieval.training_data.finetuning.load_ape_weights") as load):
                        settings, loader = recipe_config(config, recipe)
                        self.assertEqual(settings.get("slot_comparison", {}).get("arm"), ranking.get(recipe))
                        self.assertEqual("joint_query_cls_cache" in settings, recipe == "cls-plus-hinge")
                        if recipe == "hinge-listwise":
                            self.assertEqual(settings["slot_comparison"]["hinge_weight"], .5)
                            self.assertEqual(settings["slot_comparison"]["listwise_weight"], .5)
                        if recipe in ("cls-hinge", "hinge-cls"):
                            parent = "cls" if recipe == "cls-hinge" else "hinge"
                            init = settings["student_initialization"]
                            self.assertEqual(init["model_sha256"], index[parent]["model_sha256"])
                            loader({"backbone_id": "test/model", "backbone_revision": "revision"}, "cpu")
                            load.assert_called_once_with(directory / parent,
                                Path(".cache/huggingface/models--test--model/snapshots/revision"), "cpu")
                        else:
                            self.assertIsNone(loader)

    def test_exact_frozen_join_eligibility_and_overflow(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            contexts, queries = [], []
            inputs = [("one sentence", ["small target"], True, ("question", "another question")),
                      ("several words make this context exceed our test token limit", ["target"], True, ("query",)),
                      ("another context", ["too " * 11], True, ("valid native query",)),
                      ("broken", [], False, ("native query",)),
                      ("many targets", [f"target {i}" for i in range(9)], True,
                       ("a query that becomes too long once prefixed",))]
            for i, (text, props, intact, questions) in enumerate(inputs):
                sha = hashlib.sha256(text.encode()).hexdigest()
                ids = [f"q-{i}-{j}" for j in range(len(questions))]
                shared = {"split": "train", "context_sha256": sha, "group_id": f"g-{i}", "document_id": f"d:{sha}"}
                contexts.append({**shared, "context": text, "retained_query_ids": ids,
                                 "propositions": [{"id": f"p{j}", "text": p} for j, p in enumerate(props)],
                                 "generation_flags": {"format_valid": intact, "eos_reached": intact,
                                                      "token_cap_hit": False, "potentially_incomplete": not intact},
                                 "quality": {"completeness": "complete", "fidelity": "faithful"}})
                for qid, question in zip(ids, questions, strict=True):
                    alternatives = [{"proposition_ids": ["p0"]}] if props else []
                    queries.append({**shared, "query_id": qid, "question": question,
                                    "source": {"row_id": qid, "dataset": "nq"},
                                    "silver": {"row_id": qid, "derived_support": "single_support" if props else None,
                                               "alternatives": alternatives}})
            def write(rows, filename):
                pq.write_table(pa.Table.from_pylist(rows), directory / filename)
            write(contexts, "contexts-train.parquet")
            write(queries, "queries-train.parquet")
            split, _ = read_split(directory, "train", self.tok, self.tok, self.cfg)
            self.assertEqual(len(split.documents), 1)
            self.assertEqual(len(split.native_queries), 5)
            self.assertEqual(split.counts()["contexts_9_plus"], 1)
            self.assertEqual(split.counts()["context_dispositions"],
                             {"usable": 2, "context_token_overflow": 1,
                              "teacher_proposition_overflow": 1, "generation_flags": 1})
            self.assertEqual(overlength(["a b c d e f", "a b c d e f g"], self.tok, 8), {"a b c d e f g"})
            self.assertFalse(self.tok.last["truncation"])
            queries[0] = {**queries[0], "group_id": "wrong"}
            write(queries, "queries-train.parquet")
            with self.assertRaisesRegex(ValueError, "Invalid native query join"):
                read_split(directory, "train", self.tok, self.tok, self.cfg)

    def test_seed_cache_reuses_vectors_and_encodes_only_missing_text(self):
        from ape_retrieval.training_data.finetuning import teacher_targets

        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.npz"
            result = source.with_name("result.npz")
            identity = {"token_limit": 512, "pooling": "cls"}
            a = np.arange(384, dtype=np.float32)[None, :]
            b = torch.ones(1, 384)
            checked_cache(source, identity, ["existing"], lambda _: [a])
            pins = {str(source): hashlib.sha256(source.read_bytes()).hexdigest()}
            with patch("ape_retrieval.training_data.finetuning.tokenize", return_value=(None, None)) as tok, \
                 patch("ape_retrieval.training_data.finetuning.encode_gt_atoms", return_value=b):
                targets = teacher_targets(result, identity, ["new", "existing"], None, None, 2, "cpu",
                                          lambda *_: None, lambda **_: None, sources=pins)
            tok.assert_called_once_with(["new"], None, 512, "cpu")
            np.testing.assert_array_equal(targets["existing"], a[0])
            np.testing.assert_array_equal(targets["new"], b.numpy()[0])

    def test_cache_identity_exact_text_and_checksum(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "teacher.npz"
            identity = {"model": "bge", "revision": "rev", "tokenizer_files": {"tokenizer.json": "sha"},
                        "pooling": "cls", "precision": "float32"}
            calls = []
            def encode(items):
                calls.append(items)
                yield np.ones((len(items), 384), dtype=np.float32)
            first = checked_cache(path, identity, ["query: test", "target", "target"], encode)
            self.assertEqual(len(first), 2)
            checked_cache(path, identity, ["query: test", "target"], encode)
            self.assertEqual(len(calls), 1)
            for key, value in (("revision", "other"), ("tokenizer_files", {}), ("pooling", "mean"),
                               ("precision", "float16")):
                with self.assertRaisesRegex(ValueError, "identity"):
                    checked_cache(path, {**identity, key: value}, ["query: test", "target"], encode)
            with self.assertRaisesRegex(ValueError, "identity"):
                checked_cache(path, identity, ["query:test", "target"], encode)
            with np.load(path, allow_pickle=False) as archive:
                payload = dict(archive)
            payload["vectors"][0, 0] = 3
            np.savez(path, **payload)
            with self.assertRaisesRegex(ValueError, "payload"):
                checked_cache(path, identity, ["query: test", "target"], encode)

    def test_document_loss_and_query_readout_gradient(self):
        torch.manual_seed(3)
        student = fixture_ape(self.tok)
        criterion = APELoss(1, 1, .1, .5)
        context = Context("context", (("p1", "target"), ("p2", "other")), "usable", True)
        query = Query("c", "query: example", "nq", "single_support", (("p1",),), "usable")
        targets = {text: np.eye(8, dtype=np.float32)[i] for i, text in
                   enumerate(("target", "other", query.text))}
        document, query_loss = step_losses(student, [context], [query], criterion, targets,
                                           self.tok, self.cfg, torch.device("cpu"))
        ids, mask = self.tok([context.text], return_tensors="pt").values()
        embeddings, activity = student(ids, mask)
        expected = criterion(embeddings, activity, torch.eye(8)[:2], torch.tensor([0, 2]))[0]
        self.assertTrue(torch.equal(document, expected))
        qids, qmask = self.tok([query.text], return_tensors="pt").values()
        for training in (True, False):
            student.train(training)
            selected = read_query(student, qids, qmask, 0)
            self.assertEqual(selected.shape, (1, 8))
            self.assertTrue(torch.equal(selected, student(qids, qmask)[0][:, 0]))
        query_loss.backward()
        self.assertIsNone(student.act_head.weight.grad)
        self.assertGreater(student.encoder.embedding.weight.grad.abs().sum().item(), 0)
        self.assertGreater(student.embed_head.weight.grad.abs().sum().item(), 0)
        student.zero_grad(set_to_none=True)
        document.backward()
        self.assertGreater(student.act_head.weight.grad.abs().sum().item(), 0)

    def test_epoch_does_not_duplicate_contexts(self):
        docs, queries = list(range(5)), list(range(14))
        planned = list(epoch_batches(docs, queries, self.cfg, 0))
        self.assertEqual(planned, list(epoch_batches(docs, queries, self.cfg, 0)))
        self.assertEqual(sorted(d for group, _ in planned for d in group), docs)
        self.assertEqual(sorted(q for _, group in planned for q in group), queries)
        self.assertEqual(len(planned), 7)

    def test_validation_unmatched_evidence_ties_and_composite(self):
        class FixedModel(torch.nn.Module):
            def forward(self, ids, mask):
                slots = torch.tensor([[[1., 0.], [0., 1.]] + [[0., 0.]] * 6]).expand(len(ids), -1, -1)
                # Retain exactly one slot. The second proposition stays in the denominator.
                return slots, torch.tensor([[2.] + [-2.] * 7]).expand(len(ids), -1)
        ctx = Context("sentence. Another sentence", (("p1", "one"), ("p2", "two")), "usable", True)
        single = Query("c", "query: x", "nq", "single_support", (("p1",),), "usable")
        multi = replace(single, text="query: y", support_class="multi_support", alternatives=(("p1", "p2"),))
        unavailable = replace(single, status="query_token_overflow")
        split = Split({"c": ctx}, {"q1": single, "q2": multi, "q3": unavailable})
        teachers = {text: np.array(vector, dtype=np.float32) for text, vector in
                    (("one", [1, 0]), ("two", [0, 1]), (single.text, [1, 0]), (multi.text, [1, 0]))}
        summary = validate(FixedModel(), split, teachers, teachers, self.tok, self.cfg,
                           torch.device("cpu"), lambda: None)
        scores = summary["groups"]["support/multi_support"]["models"]
        self.assertEqual(scores["ape"]["Recall@8"], .5)
        self.assertEqual(scores["ape"]["all_required_Success@8"], 0)
        self.assertEqual(scores["bge"]["all_required_Success@2"], 1)
        self.assertEqual(summary["primary"], .5)
        self.assertEqual(summary["groups"]["all"]["eligibility"], {"eligible": 2, "query_token_overflow": 1})
        self.assertEqual(candidate_ranks(np.ones(2), [4, 1]), [1, 4])


    def test_bounded_control_flow_on_synthetic_tensors(self):
        module = "ape_retrieval.training_data.finetuning"
        train_context = Context("a context", (("p1", "one"), ("p2", "two")), "usable", True)
        query = Query("c", "query: test", "nq", "single_support", (("p1",),), "usable")
        multi = replace(query, text="query: other", support_class="multi_support", alternatives=(("p1", "p2"),))
        inputs = Split({"c": train_context}, {"q1": query, "q2": multi})
        cfg = resolved_config(Path("configs/ape-finetuning.json"))
        cfg["free_disk_reserve_bytes"] = 1
        student = fixture_ape(self.tok)
        targets = {text: np.eye(8, dtype=np.float32)[i] for i, text in
                   enumerate(("one", "two", "query: test", "query: other"))}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "fixture"
            with (patch(f"{module}.load_frozen_teacher", return_value=(object(), self.tok)),
                  patch(f"{module}.teacher_targets", return_value=targets),
                  patch(f"{module}.load_model", return_value=student)):
                train(cfg, inputs, inputs, self.tok, Path(temp), {"cls": {}, "mean": {}}, path,
                      path / "cache", "cpu", pilot_steps=1)
            status = json.loads((path / "status.json").read_text())
            self.assertEqual(status["state"], "pilot_complete")
            self.assertEqual(status["steps"], 1)
            self.assertEqual(set(status["epochs"][0]["mean_losses"]), {"document", "query"})
            self.assertFalse((path / "best").exists())


    def test_interruption_restores_training_and_selected_readout(self):
        module = "ape_retrieval.training_data.finetuning"
        context = Context("a context", (("p1", "one"), ("p2", "two")), "usable", True)
        query = Query("c", "query: test", "nq", "single_support", (("p1",),), "usable")
        multi = replace(query, text="query: other", support_class="multi_support", alternatives=(("p1", "p2"),))
        inputs = Split({"c": context}, {"q1": query, "q2": multi})
        cfg = resolved_config(Path("configs/ape-finetuning.json"))
        cfg.update(free_disk_reserve_bytes=1, document_batch_size=1, query_batch_size=1,
                   epochs=1, warmup_steps=0)
        targets = {text: np.eye(8, dtype=np.float32)[i] for i, text in
                   enumerate(("one", "two", "query: test", "query: other"))}

        def mock_targets(path, *args):
            path.write_bytes(b"fixture teacher identity")
            return targets

        with TemporaryDirectory() as temp:
            path = Path(temp)
            baseline, interrupted = path / "baseline", path / "interrupted"
            interrupted.mkdir()
            monitor = Progress(interrupted)
            check = monitor.check_stop

            def interrupt():
                if monitor.data.get("steps") == 1:
                    (interrupted / "stop.request").touch()
                check()

            monitor.check_stop = interrupt
            with (patch(f"{module}.load_frozen_teacher", return_value=(object(), self.tok)),
                  patch(f"{module}.teacher_targets", side_effect=mock_targets),
                  patch(f"{module}.load_model", side_effect=lambda *args: fixture_ape(self.tok))):
                for output, progress, resume in ((baseline, None, False), (interrupted, monitor, False)):
                    train(cfg.copy(), inputs, inputs, self.tok, path, {"cls": {}, "mean": {}},
                          output, output / "cache", "cpu", None, progress=progress, resume=resume)
                stopped = json.loads((interrupted / "status.json").read_text())
                self.assertEqual((stopped["state"], stopped["steps"]), ("stopped", 1))
                (interrupted / "stop.request").unlink()
                train(cfg.copy(), inputs, inputs, self.tok, path, {"cls": {}, "mean": {}},
                      interrupted, interrupted / "cache", "cpu", None, resume=True)
            a, b = [torch.load(out / "resume.pt", weights_only=True) for out in (baseline, interrupted)]
            self.assertEqual(a["state"]["steps"], b["state"]["steps"])
            self.assertEqual(a["state"]["best"], b["state"]["best"])
            self.assertEqual(a["scheduler"], b["scheduler"])
            for key, tensor in a["student"].items():
                self.assertTrue(torch.equal(tensor, b["student"][key]), key)
            with (patch("ape.model.AutoConfig.from_pretrained", return_value=SimpleNamespace(hidden_size=8)),
                  patch("ape.model.AutoTokenizer.from_pretrained", return_value=self.tok),
                  patch("ape.model.AutoModel.from_config", return_value=FixtureEncoder())):
                selected = APE.from_pretrained(
                    b["state"]["best_checkpoint"], local_files_only=True, strict=True).eval()
            ids, mask = self.tok([query.text], return_tensors="pt").values()
            self.assertEqual(read_query(selected, ids, mask, cfg["query_slot_index"]).shape, (1, 8))
            self.assertTrue(all(torch.equal(tensor, b["student"][key])
                                for key, tensor in selected.state_dict().items()))




class DevelopmentSlotCapacityTests(unittest.TestCase):
    def test_activity_ties_and_rematching_preserve_reference_ids(self):
        from ape_retrieval.training_data.slot_capacity import match_context, slot_sets

        activity = np.array([.8, .7, .7, .6, .5, .5, .4, .3])
        selected = slot_sets(activity, .6)
        self.assertEqual(selected, {"natural": [0, 1, 2], "top_five": [0, 1, 2, 3, 4]})
        identity = np.eye(8)
        props = (("p1", "first"), ("p2", "second"))
        natural = match_context(props, identity, identity[[0, 4]], selected["natural"])
        shared = match_context(props, identity, identity[[0, 4]], selected["top_five"])
        self.assertEqual(natural["mapping"]["p1"], 0)
        self.assertEqual(shared["mapping"], {"p1": 0, "p2": 4})
        self.assertEqual(slot_sets(np.zeros(8), .6)["natural"], [0])

    def test_partial_alternative_member_never_becomes_a_negative(self):
        from types import SimpleNamespace
        from ape_retrieval.training_data.slot_capacity import supervision

        props = tuple((f"p{i}", str(i)) for i in range(1, 5))
        query = SimpleNamespace(alternatives=(("p1",), ("p2", "p3")))
        match = {"mapping": {"p1": 0, "p2": 1, "p4": 3},
                 "matches": {"p4": {"mutual_margin": .7}}}
        scored = supervision(query, props, np.eye(4), match, [0, 1, 3])
        self.assertTrue(scored["fully_mappable"])
        self.assertEqual(scored["candidate_flags"], {"p4": []})
        self.assertTrue(scored["screened_negative_upper_bound"])
        self.assertFalse(scored["verified_defensible_negative"])


class SlotRankingInspectionTests(unittest.TestCase):
    def test_partial_and_overlapping_alternatives_and_explicit_negative_mask(self):
        from ape_retrieval.training_data.slot_ranking import supervision_slots

        alternatives = (("p1", "p2"), ("p2", "p3"), ("p4", "missing"))
        mapping = {"p1": 0, "p2": 1, "p3": 2, "p4": 3, "verified": 4, "uncertain": 5, "unlabelled": 6}
        positives, protected, negatives = supervision_slots(
            alternatives, mapping, {"p4", "verified", "uncertain"}, excluded_slots={5})
        self.assertEqual(positives, [(0, 1), (1, 2)])
        self.assertEqual(protected, {0, 1, 2, 3})
        self.assertEqual(negatives, {4})
        self.assertEqual(supervision_slots(alternatives, mapping, ())[2], set())
        positives, protected, _ = supervision_slots((("p4", "missing"),), mapping, ())
        self.assertEqual(positives, [])
        self.assertEqual(protected, {3})

    def test_proposed_hinge_equation_on_synthetic_scores(self):
        from ape_retrieval.training_data.slot_ranking import supervision_slots

        # Test-only evaluation of the proposed equation with explicitly reviewed synthetic slots.
        positives, _, negatives = supervision_slots(
            (("p1", "p2"), ("p2", "p3")), {"p1": 0, "p2": 1, "p3": 2, "negative": 3}, ("negative",))
        self.assertEqual(negatives, {3})
        for weakest, expected in ((.2, .30), (.7, .05)):
            scores = torch.tensor([.9, weakest, .4, .6], dtype=torch.float64, requires_grad=True)
            penalties = torch.stack([(.2 + scores[3] - scores[list(alt)]).relu().mean() for alt in positives])
            loss = penalties.min(dim=0).values
            self.assertAlmostEqual(loss.item(), expected)
            loss.backward()
            self.assertTrue(torch.isfinite(scores.grad).all())
            self.assertLess(scores.grad[1], 0)
            self.assertEqual(scores.grad[2], 0)


class FourArmTests(unittest.TestCase):
    def test_schedule_matches_document_arm_and_covers_each_query_once(self):
        from ape_retrieval.training_data.slot_ranking import comparison_batches

        docs, queries = list(range(9)), list(range(22))
        settings = {"document_batch_size": 4, "seed": 42}
        schedule = list(comparison_batches(docs, queries, settings, 0))
        control = list(comparison_batches(docs, [], settings, 0))
        self.assertEqual([d for d, _ in schedule], [d for d, _ in control])
        self.assertEqual(sorted(q for _, chunk in schedule for q in chunk), queries)

    def test_weak_negative_sampling_and_three_gradients(self):
        from ape_retrieval.training_data.slot_ranking import alternative_loss, weak_masks

        mapping = {"a": 0, "b": 1, "overlap": 2, "partial": 3, "n1": 4, "n2": 5, "n3": 6, "n4": 7}
        alternatives = (("a", "b"), ("a", "overlap"), ("partial", "missing"))
        pos, neg = weak_masks(alternatives, mapping, 42, 0, "q", 3)
        self.assertEqual((pos, neg), weak_masks(alternatives, dict(reversed(list(mapping.items()))), 42, 0, "q", 3))
        self.assertEqual(pos, [(0, 1), (0, 2)])
        self.assertEqual(len(set(neg)), 3)
        self.assertTrue(set(neg) <= {4, 5, 6, 7})
        settings = {"hinge_margin": .2, "listwise_temperature": .2, "bce_logit_scale": 5.}
        for arm in ("hinge", "listwise", "slot_bce"):
            score = torch.tensor([.8, .2, .1, .9, .5, .5, .5, .5], requires_grad=True)
            loss = alternative_loss(score, pos, neg, arm, settings)
            improved = score.detach().clone()
            improved[1] = .7
            self.assertLess(float(alternative_loss(improved, pos, neg, arm, settings)), float(loss.detach()))
            loss.backward()
            self.assertTrue(torch.isfinite(score.grad).all())
            self.assertEqual(score.grad[2:4].tolist(), [0., 0.])
            self.assertIsNone(alternative_loss(score, [], neg, arm, settings))
            self.assertIsNone(alternative_loss(score, pos, [], arm, settings))

    def test_known_answer_loss_reductions(self):
        from ape_retrieval.training_data.slot_ranking import alternative_loss

        score = torch.tensor([.8, .2, .5], dtype=torch.float64)
        settings = {"hinge_margin": .2, "listwise_temperature": .2, "bce_logit_scale": 5.}
        pos, neg = [(0, 1)], [2]
        self.assertAlmostEqual(alternative_loss(score, pos, neg, "hinge", settings).item(), .25)
        self.assertAlmostEqual(alternative_loss(score, pos, neg, "listwise", settings).item(),
                               torch.logaddexp(torch.tensor(0.), torch.tensor(1.5)).item(), places=6)
        expected = (torch.nn.functional.softplus(-5 * score[:2]).mean()
                    + torch.nn.functional.softplus(5 * score[2])) / 2
        self.assertAlmostEqual(alternative_loss(score, pos, neg, "slot_bce", settings).item(), expected.item())


    def test_mixture_minimizes_the_combined_penalty(self):
        from collections import Counter

        from ape_retrieval.training_data.slot_ranking import alternative_loss

        scores = torch.tensor([.15, .95, .25, .25, .5, 1.], dtype=torch.float64, requires_grad=True)
        settings = {"hinge_margin": .2, "listwise_temperature": .2}
        positives, negatives = [(0, 1), (2, 3)], [4]
        hinge, listwise = [
            torch.stack([alternative_loss(scores, [group], negatives, arm, settings) for group in positives])
            for arm in ("hinge", "listwise")
        ]
        self.assertNotEqual(int(hinge.argmin()), int(listwise.argmin()))
        terms = Counter()
        actual = alternative_loss(scores, positives, negatives, "hinge_listwise", settings, components=terms)
        self.assertAlmostEqual(actual.item(), ((hinge + listwise) / 2).min().item())
        self.assertGreater(actual.item(), ((hinge.min() + listwise.min()) / 2).item())
        self.assertAlmostEqual(actual.item(), (terms["hinge"] + terms["listwise"]) / 2)
        actual.backward()
        self.assertTrue(bool(scores.grad.isfinite().all()))
        self.assertGreater(float(scores.grad.abs().sum()), 0)
        self.assertEqual(float(scores.grad[-1]), 0)


    def test_joint_cls_uses_all_scheduled_queries_when_hinge_is_skipped(self):
        from ape_retrieval.training_data.slot_ranking import ranking_step

        batch = [("a", SimpleNamespace(text="query: A")), ("b", SimpleNamespace(text="query: B"))]
        targets = {q.text: np.array([0., 1.], dtype=np.float32) for _, q in batch}
        config = {"query_batch_size": 1, "query_weight": 1.,
                  "slot_comparison": {"arm": "hinge", "hinge_margin": .2, "ranking_weight": 1.}}
        initial = torch.tensor([[.2, .5], [.5, .2]])

        def step(joint, masks):
            vectors = initial.clone().requires_grad_()
            pieces = [(row, [mask], row) for row, mask in zip(vectors.split(1), masks, strict=True)]
            losses, probe = {}, {}
            with patch("ape_retrieval.training_data.slot_ranking.ranking_batch", side_effect=pieces) as forward:
                rank, counts = ranking_step(SimpleNamespace(slot_queries=vectors), batch, {}, {}, None, config, "cpu", 0,
                                            cls_targets=targets if joint else None,
                                            joint_losses=losses if joint else None, probe=probe)
                self.assertEqual(forward.call_count, 2)
            return rank, counts, losses, probe, vectors.grad

        masks = [([(0,)], [1]), ([], [])]
        rank, counts, losses, probe, grads = step(True, masks)
        old_rank, old_counts, _, _, old_grads = step(False, masks)
        self.assertAlmostEqual(rank, .25)
        self.assertEqual(rank, old_rank)
        self.assertEqual({k: v for k, v in counts.items() if k != "cls_scheduled"}, old_counts)
        self.assertEqual(counts["cls_scheduled"], 2)
        self.assertGreater(probe["cls"], 0)
        self.assertGreater(probe["hinge"], 0)
        self.assertEqual(old_grads[1].norm().item(), 0)
        self.assertGreater(grads[1].norm().item(), 0)
        only_cls = step(True, [([], []), ([(0,)], [])])
        self.assertIsNone(only_cls[0])
        self.assertEqual(only_cls[2], losses)
        self.assertEqual(set(only_cls[3]), {"cls"})
        torch.testing.assert_close(grads, old_grads + only_cls[4])


if __name__ == "__main__":
    unittest.main()
