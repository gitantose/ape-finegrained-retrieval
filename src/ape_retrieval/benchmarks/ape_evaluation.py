"""Encode and rank an APE evaluation arm in an independent scratch directory."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal

import numpy as np
import torch
from torch.nn import functional as F
from ape import APE, APEConfig
from ape.training.teacher import load_frozen_teacher

from ape_retrieval.benchmarks.ape_reference import (
    CHECKPOINT, PROVENANCE, SPLITS, document_inputs, read, reference_path, require, saved_rows,
    summarize_documents, verify_checkpoint, verify_document_rows, verify_reference,
)
from ape_retrieval.benchmarks.data import json_lines
from ape_retrieval.benchmarks.dense import write_rank_block
from ape_retrieval.benchmarks.encoding import segments, verify_shards
from ape_retrieval.benchmarks.metrics import SUCCESS_KS
from ape_retrieval.benchmarks.retrieval import load_vectors, relevant_ranks, top_positions
from ape_retrieval.benchmarks.runtime import exclusive_disk_bytes
from ape_retrieval.benchmarks.scoring import ExactScorer
from ape_retrieval.encode import atomic_json
from ape_retrieval.model import configure_reference, load_model
from ape_retrieval.propsearch import sha256
from ape_retrieval.supportqa.diagnostics import assignment, support_metrics
from ape_retrieval.supportqa.supportqa_annotations import read_decomposition
from ape_retrieval.training_data.finetuning import (
    batches, candidate_ranks, local_snapshot, read_query, teacher_identity, teacher_targets, tokenize,
)

GIB = 2**30
LIMITS = {"host_rss": 6 * GIB, "cuda_reserved": 2 * GIB, "new_disk": 9 * GIB, "free_disk": 2 * GIB}
STOP = False


def phase(benchmark, state, **values):
    atomic_json(OUTPUT / "status.json", {"pid": os.getpid(), "benchmark": benchmark, "state": state,
                                      "updated_utc": datetime.now(timezone.utc).isoformat(), **values})
    print(json.dumps({"benchmark": benchmark, "state": state, **values}), flush=True)


def guard(extra=0):
    global STOP
    if STOP:
        raise InterruptedError("Stop requested")
    report = {"host_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "cuda_reserved": torch.cuda.max_memory_reserved(),
              "new_disk": exclusive_disk_bytes(OUTPUT), "free_disk": shutil.disk_usage(OUTPUT).free}
    if (report["host_rss"] > LIMITS["host_rss"] or report["cuda_reserved"] > LIMITS["cuda_reserved"]
            or report["new_disk"] + extra > LIMITS["new_disk"] or report["free_disk"] - extra < LIMITS["free_disk"]):
        raise RuntimeError(f"Evaluation resource guard reached: {report}")
    return report


def models(label, reference, device):
    if label == "pretrained":
        return load_model(reference, device).requires_grad_(False)
    arch = read(CHECKPOINT / "config.json")
    arch["encoder_name"] = str(local_snapshot(reference["backbone_id"], reference["backbone_revision"]).resolve())
    return APE.from_pretrained(str(CHECKPOINT), config=APEConfig(**arch), local_files_only=True,
                               strict=True).to(device=device, dtype=torch.float32).eval().requires_grad_(False)


@torch.inference_mode()
def encode_rows(rows, folder, model, device, interface, identity, benchmark):
    folder.mkdir(parents=True, exist_ok=True)
    identity_path = folder / "identity.json"
    if identity_path.exists():
        require(read(identity_path) == identity, f"Encoding identity changed: {folder}")
    else:
        atomic_json(identity_path, identity)
    progress_path = folder / "progress.json"
    progress = read(progress_path) if progress_path.exists() else {"processed": {"data": 0}, "shards": {"data": []}}
    verify_shards(folder, progress)
    cursor = progress["processed"]["data"]
    vector_start = sum(block["vectors"] for block in progress["shards"]["data"])
    width = 32
    for block in batches(rows[cursor:], 512):
        resources = guard()
        texts, lengths, truncated = [], [], []
        for identifier, text in block:
            if interface == "document":
                spans = segments(text, model.tokenizer, 128)
                texts.extend(text[a:b] for a, b in spans)
                lengths.append(len(spans))
            else:
                value = "query: " + text if interface == "fixed" else text
                texts.append(value)
                lengths.append(1)
                if interface == "original" and len(model.tokenizer(value, truncation=False)["input_ids"]) > 128:
                    truncated.append(identifier)
        encoded = []
        for batch in batches(texts, width):
            if interface == "fixed":
                if benchmark == "propsearch":
                    tensors = model.tokenizer(batch, padding=True, add_special_tokens=True, truncation=True,
                                              max_length=128, return_tensors="pt").to(device)
                    ids, mask = tensors["input_ids"], tensors["attention_mask"]
                else:
                    ids, mask = tokenize(batch, model.tokenizer, 128, device)
                vec = F.normalize(read_query(model, ids, mask, 0), dim=-1).cpu().numpy()
                encoded.extend(row[None, :] for row in vec)
            else:
                encoded.extend(model.encode(batch, batch_size=width, max_seq_len=128,
                                            activity_threshold=.6, normalize_embeddings=True,
                                            convert_to_numpy=True, show_progress_bar=False))
        boundaries = np.r_[0, np.cumsum(lengths)]
        offsets = np.r_[0, np.cumsum([len(encoded[j]) for j in range(len(texts))])][boundaries]
        vectors = np.concatenate(encoded).astype(np.float32, copy=False)
        guard(vectors.nbytes)
        vector_path = folder / "data.f32"
        with vector_path.open("r+b" if vector_path.exists() else "w+b") as stream:
            stream.truncate(vector_start * 384 * 4)
            stream.seek(0, 2)
            stream.write(vectors.tobytes())
            stream.flush()
            os.fsync(stream.fileno())
        path = folder / f"data-{cursor:07d}.npz"
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, ids=np.asarray([key for key, _ in block]), offsets=offsets)
            stream.flush()
            os.fsync(stream.fileno())
        path.with_suffix(".tmp").replace(path)
        stop = cursor + len(block)
        progress["shards"]["data"].append({"start": cursor, "stop": stop, "file": path.name,
                                            "sha256": sha256(path), "vector_start": vector_start,
                                            "vectors": len(vectors), "vectors_sha256": hashlib.sha256(vectors.tobytes()).hexdigest()})
        progress["processed"]["data"] = stop
        progress.setdefault("truncated_query_ids", []).extend(truncated)
        atomic_json(progress_path, progress)
        cursor, vector_start = stop, vector_start + len(vectors)
        phase(benchmark, "encoding", stage=str(folder.relative_to(OUTPUT)), processed=cursor, total=len(rows), resources=resources)
    return load_vectors(folder, progress, "data")


@torch.inference_mode()
def fixed_scores(scorer, queries):
    # For one query vector, HA and H2P are max cosine. Symmetric MaxSim also uses the mean document-side cosine.
    count = len(scorer.offsets) - 1
    h2p = np.empty((len(queries), count), dtype=np.float32)
    maxsim = np.empty_like(h2p)
    q = F.normalize(torch.as_tensor(np.asarray(queries), device=scorer.device), dim=-1)
    for start, stop, a, b in scorer.blocks:
        docs = scorer.resident[a:b] if scorer.resident is not None else scorer.normalized_block(a, b)
        values = (q @ docs.T).cpu().numpy()
        offsets = scorer.offsets[start:stop] - a
        maximum = np.maximum.reduceat(values, offsets, axis=1)
        means = np.add.reduceat(values, offsets, axis=1) / np.diff(scorer.offsets[start:stop + 1]).astype(np.float32)
        h2p[:, start:stop] = maximum
        maxsim[:, start:stop] = .5 * (maximum + means)
        if scorer.resident is None:
            scorer.release_pages()
    return {"HA": h2p, "H2P": h2p, "MaxSim": maxsim}


def rank_documents(folder, encoded_corpus, encoded_queries, source, name, interface, device):
    folder.mkdir(parents=True, exist_ok=True)
    doc_ids, offsets, corpus = encoded_corpus
    query_ids, q_offsets, vectors = encoded_queries
    positions = {key: i for i, key in enumerate(doc_ids)}
    tie = np.empty(len(doc_ids), dtype=np.int64)
    tie[np.argsort(doc_ids)] = np.arange(len(doc_ids))
    require(query_ids == [r["query_id"] for r in source], "Query order differs from frozen input")
    identity = {k: sha256(folder.parent / k / "progress.json") for k in ("corpus", "queries")}
    identity_path = folder / "identity.json"
    if identity_path.exists():
        require(read(identity_path) == identity, "Rank input changed")
    else:
        atomic_json(identity_path, identity)
    progress_path = folder / "progress.json"
    blocks = read(progress_path) if progress_path.exists() else []
    cursor = 0
    for block in blocks:
        require(block["start"] == cursor and sha256(folder / block["path"]) == block["sha256"],
                "Committed rank shard changed")
        cursor = block["stop"]
    if cursor == len(source):
        return [r for b in blocks for r in json_lines(folder / b["path"])]
    scorer = ExactScorer(offsets, corpus, device, 16384, LIMITS["cuda_reserved"] - 128 * 2**20)
    width = 32 if interface == "native" else 128
    for chunk in batches(source[cursor:], width):
        guard()
        q = [vectors[q_offsets[i]:q_offsets[i + 1]] for i in range(cursor, cursor + len(chunk))]
        scores = scorer.score_batch(q, lambda: STOP) if interface == "native" else fixed_scores(scorer, [v[0] for v in q])
        if scores is None:
            raise InterruptedError("Stop requested")
        rows = []
        for i, query in enumerate(chunk):
            positives = [positions[p] for p in query["positive_ids"]]
            rankings = {}
            for rule, matrix in scores.items():
                values = matrix[i]
                require(np.isfinite(values).all(), "Nonfinite corpus ranking score")
                top = top_positions(values, tie, 8)
                rankings[rule] = {"positive_ranks": relevant_ranks(values, positives, tie),
                                  "top_ids": [doc_ids[ind] for ind in top]}
            rows.append({"query_id": query["query_id"], "split": query["split"], "aggregations": rankings})
        file = f"queries-{cursor:07d}.jsonl.gz"
        write_rank_block(folder / file, rows)
        blocks.append({"start": cursor, "stop": cursor + len(rows), "path": file, "sha256": sha256(folder / file)})
        atomic_json(progress_path, blocks)
        cursor += len(rows)
        phase(name, "ranking", stage=str(folder.relative_to(OUTPUT)), processed=cursor, total=len(source), resources=guard())
    return [r for b in blocks for r in json_lines(folder / b["path"])]



def load_cache(folder, expected):
    require(read(folder / "identity.json") == expected, f"Unexpected vector identity: {folder}")
    progress = read(folder / "progress.json")
    verify_shards(folder, progress)
    require(progress["processed"]["data"] == expected["rows"], f"Incomplete vector cache: {folder}")
    return load_vectors(folder, progress, "data")


def support_inputs(preflight):
    data = Path("data/benchmarks/supportqa/prepared")
    for filename, digest in preflight["supportqa_inputs"].items():
        require(sha256(data / filename) == digest, f"SupportQA input differs: {filename}")
    frozen = reference_path("supportqa") / "results.json"
    documents = {row["document_id"]: row for row in json_lines(data / "documents.jsonl")}
    labels = {row["query_id"]: row for row in json_lines(data / "annotations.jsonl")}
    expected = read(frozen)["query_ids"]
    eligible = set(expected)
    queries = [q for q in json_lines(data / "queries.jsonl") if q["query_id"] in eligible]
    require([q["query_id"] for q in queries] == expected, "SupportQA input order differs")
    context_ids = dict.fromkeys(labels[qid]["document_id"] for qid in labels if qid in eligible)
    propositions = {}
    for key in context_ids:
        doc = documents[key]
        generation = read_decomposition(data, doc)
        require(generation is not None and not generation["potentially_incomplete"],
                f"Unexpected decomposition: {key}")
        propositions[key] = [(p["id"], p["text"]) for p in generation["reference_propositions"]]
    return [(key, documents[key]["document"]) for key in context_ids], queries, labels, propositions


def support_ranks(folder, corpus, queries, source, propositions, means, interface):
    folder.mkdir(exist_ok=True)
    doc_ids, offsets, documents = corpus
    ids, q_offsets, vectors = queries
    require(ids == [q["query_id"] for q in source], "SupportQA query order differs")
    positions = {key: i for i, key in enumerate(doc_ids)}
    identity = {name: sha256(folder.parent / name / "progress.json") for name in ("corpus", "queries")}
    identity["teacher"] = sha256(folder.parent / "teacher-mean.npz")
    identity_file = folder / "identity.json"
    if identity_file.exists():
        require(read(identity_file) == identity, "SupportQA ranking inputs changed")
    else:
        atomic_json(identity_file, identity)
    progress = folder / "progress.json"
    blocks = read(progress) if progress.exists() else []
    cursor = len(saved_rows(folder)) if blocks else 0
    maps = {}
    for key, i in positions.items():
        doc = documents[offsets[i]:offsets[i+1]]
        refs = propositions[key]
        similarities = F.normalize(torch.from_numpy(np.stack([means[t] for _, t in refs])), dim=-1).numpy() @ doc.T
        maps[key] = (doc, {refs[r][0]: s for r, s in assignment(similarities)})
    for chunk in batches(source[cursor:], 512):
        rows = []
        for i, query in enumerate(chunk, cursor):
            doc, mapping = maps[query["document_id"]]
            qid = query["query_id"]
            q = vectors[q_offsets[i]:q_offsets[i+1]]
            scores = doc @ q[0] if interface == "fixed" else (doc @ q.T).max(axis=1)
            rows.append({"query_id": qid, "document_id": query["document_id"],
                         "active_slots": len(doc), "mapping": mapping,
                         "ranked_slots": candidate_ranks(scores, range(len(doc)))})
        path = folder / f"queries-{cursor:07d}.jsonl.gz"
        write_rank_block(path, rows)
        blocks.append({"start": cursor, "stop": cursor + len(rows), "path": path.name, "sha256": sha256(path)})
        atomic_json(progress, blocks)
        cursor += len(rows)
        phase("supportqa", "ranking", processed=cursor, total=len(ids), resources=guard())
    return saved_rows(folder)


def execute(args):
    global OUTPUT
    OUTPUT = args.output.resolve()
    runs = Path("runs").resolve()
    for path in (runs / "retrieval-benchmarks", runs / "fine-tuning", Path("data").resolve(),
                 Path("models").resolve(), Path(".git").resolve()):
        require(not OUTPUT.is_relative_to(path) and not path.is_relative_to(OUTPUT),
                f"Evaluation output must be separate from {path}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    identity = read(PROVENANCE / "matched-preflight.json")
    reference = identity["reference"]
    verify_checkpoint()

    def stop(*_):
        global STOP
        STOP = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    device = configure_reference(reference, args.device)
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        require(free >= LIMITS["cuda_reserved"], "Insufficient free CUDA memory")
        torch.cuda.set_per_process_memory_fraction(LIMITS["cuda_reserved"] / total, device)
    name = args.benchmark
    support = name == "supportqa"
    if support:
        corpus, sources, labels, propositions = support_inputs(identity)
        input_digest = sha256(reference_path(name) / "results.json")
    else:
        input_digest = identity["processed_manifests"][name]
        corpus, sources = document_inputs(name, input_digest)
    query_rows = [(q["query_id"], q["query"]) for q in sources]
    base = {"benchmark": name, "input_sha256": input_digest, "model": args.model,
            "model_sha256": identity["model_sha256"] if args.model == "finetuned" else reference["model_sha256"],
            "interface": args.interface, "device": str(device), "dtype": "float32", "tf32": False}
    document_spec = {**base, "rows": len(corpus), "kind": "corpus"}
    query_spec = {**base, "rows": len(query_rows), "kind": "queries"}
    with (OUTPUT / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for folder in ("corpus", "queries", "ranks"):
            require(not (OUTPUT / folder).is_symlink(), f"Output directory is a link: {folder}")
        if args.command == "encode":
            model = models(args.model, reference, device)
            encode_rows(corpus, OUTPUT / "corpus", model, device, "whole" if support else "document", document_spec, name)
            encode_rows(query_rows, OUTPUT / "queries", model, device,
                        "fixed" if args.interface == "fixed" else "original", query_spec, name)
            phase(name, "encoded")
            return
        documents = load_cache(OUTPUT / "corpus", document_spec)
        queries = load_cache(OUTPUT / "queries", query_spec)
        require(documents[0] == [qid for qid, _ in corpus], "Document vector order differs")
        if support:
            snapshot = local_snapshot(reference["backbone_id"], reference["backbone_revision"])
            teacher, tokenizer = load_frozen_teacher(str(snapshot), device)
            pin = teacher_identity(reference, snapshot, {"teacher_token_limit": identity["supportqa_teacher_token_limit"],
                                    "teacher_model_sha256": read(Path("configs/ape-finetuning.json"))["teacher_model_sha256"]}, "mean")
            means = teacher_targets(OUTPUT / "teacher-mean.npz", pin,
                                    [text for items in propositions.values() for _, text in items],
                                    teacher, tokenizer, 32, device, guard, lambda **counts: phase(name, "mapping", **counts))
            del teacher
            torch.cuda.empty_cache()
            for query in sources:
                require(labels[query["query_id"]]["document_id"] == query["document_id"], "SupportQA label context differs")
            rows = support_ranks(OUTPUT / "ranks", documents, queries, sources, propositions, means, args.interface)
            metrics = {row["query_id"]: support_metrics(labels[row["query_id"]]["support_sets"], row["mapping"],
                                                        row["ranked_slots"], SUCCESS_KS)["best_sufficient_set_per_metric"]
                       for row in rows}
        else:
            rows = rank_documents(OUTPUT / "ranks", documents, queries, sources, name, args.interface, device)
            verify_document_rows(rows, sources, {key for key, _ in corpus}, name)
            metrics = summarize_documents(name, rows, set(identity["overlap_query_ids"].get(name, [])))
        atomic_json(OUTPUT / "metrics.json", metrics)
        phase(name, "complete", queries=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("verify", help="Replay the 16 frozen arms offline")
    subcommands.add_parser("checkpoint", help="Verify and load the selected checkpoint on CPU")
    for command in ("encode", "rank"):
        step = subcommands.add_parser(command)
        step.add_argument("benchmark", choices=(*SPLITS, "supportqa"))
        step.add_argument("--model", choices=("pretrained", "finetuned"), required=True)
        step.add_argument("--interface", choices=("native", "fixed"), required=True)
        step.add_argument("--output", type=Path, required=True)
        step.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.command == "verify":
        verify_reference()
    elif args.command == "checkpoint":
        verify_checkpoint()
        reference = read(PROVENANCE / "matched-preflight.json")["reference"]
        model = models("finetuned", reference, configure_reference(reference, "cpu"))
        print(f"Loaded epoch-4 checkpoint on CPU ({model.config.num_slots} slots).")
    else:
        try:
            execute(args)
        except InterruptedError:
            phase(args.benchmark, "interrupted")


if __name__ == "__main__":
    main()
