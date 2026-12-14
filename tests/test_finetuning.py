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


if __name__ == "__main__":
    unittest.main()
