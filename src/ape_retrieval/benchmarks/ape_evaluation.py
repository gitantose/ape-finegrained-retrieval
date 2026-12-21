"""Encode and rank an APE evaluation arm in an independent scratch directory."""

import argparse
from contextlib import nullcontext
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
from ape.training.teacher import load_frozen_teacher

from ape_retrieval.benchmarks.ape_reference import (
    CHECKPOINT, PROVENANCE, SPLITS, document_inputs, prepared_benchmark, read, require, saved_rows,
    replay_document_metrics, verify_checkpoint, verify_reference,
)
from ape_retrieval.benchmarks.data import json_lines
from ape_retrieval.benchmarks.receipts import commit_rank_block
from ape_retrieval.benchmarks.encoding import segments, verify_shards
from ape_retrieval.benchmarks.metrics import SUCCESS_KS
from ape_retrieval.benchmarks.retrieval import load_vectors, document_ranking
from ape_retrieval.benchmarks.runtime import exclusive_disk_bytes
from ape_retrieval.benchmarks.scoring import ExactScorer
from ape_retrieval.checkpoints import checkpoint_identity, checkpoint_path
from ape_retrieval.encode import atomic_json
from ape_retrieval.model import configure_reference, load_ape_weights, load_model, local_snapshot
from ape_retrieval.propsearch import sha256
from ape_retrieval.supportqa.diagnostics import assignment, support_metrics
from ape_retrieval.training_data.finetuning import (
    batches, candidate_ranks, read_query, teacher_identity, teacher_targets, tokenize,
)

GIB = 2**30
LIMITS = {"host_rss": 6 * GIB, "cuda_reserved": 2 * GIB, "new_disk": 9 * GIB, "free_disk": 2 * GIB}
STOP = False
EXTERNAL_CACHE = ()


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
              "new_disk": exclusive_disk_bytes(OUTPUT, *EXTERNAL_CACHE), "free_disk": shutil.disk_usage(OUTPUT).free}
    if (report["host_rss"] > LIMITS["host_rss"] or report["cuda_reserved"] > LIMITS["cuda_reserved"]
            or report["new_disk"] + extra > LIMITS["new_disk"] or report["free_disk"] - extra < LIMITS["free_disk"]):
        raise RuntimeError(f"Evaluation resource guard reached: {report}")
    return report


def configure_device(reference, requested):
    device = configure_reference(reference, requested)
    if device.type == "cuda":
        index = torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(index)
        require(free >= LIMITS["cuda_reserved"], "Insufficient free CUDA memory")
        torch.cuda.set_per_process_memory_fraction(LIMITS["cuda_reserved"] / total, index)
    return device


def models(label, reference, device, checkpoint=CHECKPOINT):
    if label == "pretrained":
        return load_model(reference, device).requires_grad_(False)
    backbone = local_snapshot(reference["backbone_id"], reference["backbone_revision"])
    return load_ape_weights(checkpoint_path(checkpoint), backbone, device).requires_grad_(False)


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
        phase(benchmark, "encoding", stage=folder.name, processed=cursor, total=len(rows), resources=resources)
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


def rank_documents(folder, encoded_corpus, encoded_queries, source, name, interface, device, corpus_path=None):
    folder.mkdir(parents=True, exist_ok=True)
    doc_ids, offsets, corpus = encoded_corpus
    query_ids, q_offsets, vectors = encoded_queries
    positions = {key: i for i, key in enumerate(doc_ids)}
    tie = np.empty(len(doc_ids), dtype=np.int64)
    tie[np.argsort(doc_ids)] = np.arange(len(doc_ids))
    require(query_ids == [r["query_id"] for r in source], "Query order differs from frozen input")
    identity = vector_receipt(folder, corpus_path)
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
            rankings = {rule: document_ranking(matrix[i], positives, doc_ids, tie)
                        for rule, matrix in scores.items()}
            rows.append({"query_id": query["query_id"], "split": query["split"], "aggregations": rankings})
        commit_rank_block(folder, blocks, rows)
        cursor += len(rows)
        phase(name, "ranking", stage=str(folder.relative_to(OUTPUT)), processed=cursor, total=len(source), resources=guard())
    return [r for b in blocks for r in json_lines(folder / b["path"])]



def load_cache(folder, expected):
    require(read(folder / "identity.json") == expected, f"Unexpected vector identity: {folder}")
    progress = read(folder / "progress.json")
    verify_shards(folder, progress)
    require(progress["processed"]["data"] == expected["rows"], f"Incomplete vector cache: {folder}")
    return load_vectors(folder, progress, "data")


def vector_receipt(folder, corpus_path):
    return {"corpus": sha256((corpus_path or folder.parent / "corpus") / "progress.json"),
            "queries": sha256(folder.parent / "queries/progress.json")}


def cache_specs(base, corpus_count, query_count, *, shared=False):
    corpus = {**base, "rows": corpus_count, "kind": "corpus"}
    if shared:
        # A document encoding has no query-interface dependency.
        corpus.pop("interface")
    return corpus, {**base, "rows": query_count, "kind": "queries"}


def support_ranks(folder, corpus, queries, source, propositions, means, interface, corpus_path=None, teacher_path=None,
                  *, known_mappings=None):
    folder.mkdir(exist_ok=True)
    doc_ids, offsets, documents = corpus
    ids, q_offsets, vectors = queries
    require(ids == [q["query_id"] for q in source], "SupportQA query order differs")
    positions = {key: i for i, key in enumerate(doc_ids)}
    identity = vector_receipt(folder, corpus_path)
    identity["teacher"] = sha256(teacher_path or folder.parent / "teacher-mean.npz")
    if known_mappings is not None:
        identity["known_mappings"] = known_mappings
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
        if known_mappings is not None and key in known_mappings:
            saved = known_mappings[key]
            require(len(doc) == saved["active_slots"], f"Saved context slot count differs: {key}")
            mapping = saved["mapping"]
        else:
            refs = propositions[key]
            similarities = F.normalize(torch.from_numpy(np.stack([means[t] for _, t in refs])), dim=-1).numpy() @ doc.T
            mapping = {refs[r][0]: s for r, s in assignment(similarities)}
        maps[key] = (doc, mapping)
    for chunk in batches(source[cursor:], 512):
        guard()
        rows = []
        for i, query in enumerate(chunk, cursor):
            doc, mapping = maps[query["document_id"]]
            qid = query["query_id"]
            q = vectors[q_offsets[i]:q_offsets[i+1]]
            scores = doc @ q[0] if interface == "fixed" else (doc @ q.T).max(axis=1)
            rows.append({"query_id": qid, "document_id": query["document_id"],
                         "active_slots": len(doc), "mapping": mapping,
                         "ranked_slots": candidate_ranks(scores, range(len(doc)))})
        commit_rank_block(folder, blocks, rows)
        cursor += len(rows)
        phase("supportqa", "ranking", processed=cursor, total=len(ids), resources=guard())
    return saved_rows(folder)


def fresh_inputs(name, *, scoring_view=None):
    """Load scoring inputs without depending on an earlier run receipt."""
    from ape_retrieval.benchmarks.data import processed_location
    from ape_retrieval.supportqa import release

    settings = read(release.CONFIG)
    reference = read(Path("configs/reference.json"))
    if name == "supportqa":
        view = release.frozen_scoring() if scoring_view is None else scoring_view
        corpus, sources, labels, propositions = release.arm_inputs(view)
        return (sha256(release.SCORING), corpus, sources, labels, propositions,
                {"reference": reference, "supportqa_teacher_token_limit": settings[name]["teacher_token_limit"]})
    spec = settings["native"][name]
    root = Path("data/benchmarks") / name / "prepared"
    if any(sha256(path) == spec["historical_manifest"] for path in root.glob("*/manifest.json")):
        digest = spec["historical_manifest"]
    else:
        folder, _ = processed_location(read(Path("configs/benchmarks.json")), name)
        require((folder / "manifest.json").is_file(), f"Run datasets prepare {name} first")
        digest = sha256(folder / "manifest.json")
    folder = prepared_benchmark(name, digest)
    require(read(folder / "manifest.json")["files"] == spec["files"], f"Frozen dataset contents differ: {name}")
    corpus, queries = document_inputs(name, digest)
    return digest, corpus, queries, None, None, {"reference": reference, "overlap_query_ids": {}}


def fresh_arm_receipt(base, corpus_path, rows):
    ranks = OUTPUT / "ranks"
    return {**base, "queries": len(rows),
            "corpus_progress_sha256": sha256(corpus_path / "progress.json"),
            "query_progress_sha256": sha256(OUTPUT / "queries/progress.json"),
            "rank_index_sha256": sha256(ranks / "progress.json"),
            "metrics_sha256": sha256(OUTPUT / "metrics.json")}

def execute(args):
    global OUTPUT, EXTERNAL_CACHE, STOP
    STOP = False
    OUTPUT = args.output.resolve()
    runs = Path("runs").resolve()
    for path in (runs / "retrieval-benchmarks", runs / "fine-tuning", Path("data").resolve(),
                 Path("models").resolve(), Path(".git").resolve()):
        require(not OUTPUT.is_relative_to(path) and not path.is_relative_to(OUTPUT),
                f"Evaluation output must be separate from {path}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    name = args.benchmark
    support = name == "supportqa"
    input_digest, corpus, sources, labels, propositions, identity = fresh_inputs(name)
    reference = identity["reference"]
    require((args.model == "local") == (args.checkpoint is not None and args.checkpoint_sha256 is not None),
            "Use --model local with --checkpoint and --checkpoint-sha256")
    require(args.model == "local" or (args.checkpoint is None and args.checkpoint_sha256 is None),
            "Checkpoint options require --model local")
    checkpoint = args.checkpoint or CHECKPOINT
    if args.model == "local":
        checkpoint_spec = checkpoint_identity(checkpoint, args.checkpoint_sha256)
    elif args.model == "finetuned":
        verify_checkpoint()
        checkpoint_spec = checkpoint_identity(checkpoint, read(checkpoint / "reference-manifest.json")["weight_sha256"])
    else:
        checkpoint_spec = {"model_sha256": reference["model_sha256"]}
    corpus_path = args.corpus_cache.resolve() if args.corpus_cache else OUTPUT / "corpus"
    teacher_path = corpus_path.parent / "teacher-mean.npz"
    EXTERNAL_CACHE = (corpus_path.parent,) if args.corpus_cache else ()
    if args.corpus_cache:
        shared = corpus_path.parent
        for path in (runs / "retrieval-benchmarks", runs / "fine-tuning", Path("data").resolve(),
                     Path("models").resolve(), Path(".git").resolve(), OUTPUT):
            require(not shared.is_relative_to(path) and not path.is_relative_to(shared),
                    f"Shared corpus scratch must be separate from {path}")
        require(shared.is_relative_to(runs) and corpus_path.name == "corpus", "Invalid shared corpus cache path")
        shared.mkdir(parents=True, exist_ok=True)

    def stop(*_):
        global STOP
        STOP = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    device = configure_device(reference, args.device)
    query_rows = [(q["query_id"], q["query"]) for q in sources]
    base = {"benchmark": name, "input_sha256": input_digest, "model": args.model,
            **checkpoint_spec,
            "interface": args.interface, "device": str(device), "dtype": "float32", "tf32": False}
    if args.model == "local":
        base.update(reference=reference, encoding_version=1)
    base.update(protocol="heldout-scoring-v1", reference=reference)
    document_spec, query_spec = cache_specs(base, len(corpus), len(query_rows), shared=bool(args.corpus_cache))
    with (OUTPUT / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for folder in ("corpus", "queries", "ranks"):
            require(not (OUTPUT / folder).is_symlink(), f"Output directory is a link: {folder}")
        with ((corpus_path.parent / "worker.lock").open("a") if args.corpus_cache else nullcontext()) as shared_lock:
            if args.corpus_cache:
                fcntl.flock(shared_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            rows = evaluate_arm(args, name, support, identity, reference, device, checkpoint, corpus_path, teacher_path,
                                corpus, sources, query_rows, document_spec, query_spec,
                                labels if support else None, propositions if support else None)
            if args.command == "rank":
                atomic_json(OUTPUT / "arm.json", fresh_arm_receipt(base, corpus_path, rows))
                phase(name, "complete", queries=len(rows), resources=guard())


def evaluate_arm(args, name, support, identity, reference, device, checkpoint, corpus_path, teacher_path,
                 corpus, sources, query_rows, document_spec, query_spec, labels, propositions):
    if args.command == "encode":
        model = models(args.model, reference, device, checkpoint)
        encode_rows(corpus, corpus_path, model, device, "whole" if support else "document", document_spec, name)
        encode_rows(query_rows, OUTPUT / "queries", model, device,
                    "fixed" if args.interface == "fixed" else "original", query_spec, name)
        phase(name, "encoded")
        return
    documents = load_cache(corpus_path, document_spec)
    queries = load_cache(OUTPUT / "queries", query_spec)
    require(documents[0] == [qid for qid, _ in corpus], "Document vector order differs")
    if support:
        snapshot = local_snapshot(reference["backbone_id"], reference["backbone_revision"])
        teacher, tokenizer = load_frozen_teacher(str(snapshot), device)
        pin = teacher_identity(reference, snapshot, {"teacher_token_limit": identity["supportqa_teacher_token_limit"],
                                "teacher_model_sha256": read(Path("configs/ape-finetuning.json"))["teacher_model_sha256"]}, "mean")
        means = teacher_targets(teacher_path, pin,
                                [text for items in propositions.values() for _, text in items],
                                teacher, tokenizer, 32, device, guard, lambda **counts: phase(name, "mapping", processed=counts.get("cache_processed"),
                                                                              total=counts.get("cache_total")))
        del teacher
        torch.cuda.empty_cache()
        for query in sources:
            require(labels[query["query_id"]]["document_id"] == query["document_id"], "SupportQA label context differs")
        rows = support_ranks(OUTPUT / "ranks", documents, queries, sources, propositions, means, args.interface, corpus_path, teacher_path)
        metrics = {row["query_id"]: support_metrics(labels[row["query_id"]]["support_sets"], row["mapping"],
                                                    row["ranked_slots"], SUCCESS_KS)["best_sufficient_set_per_metric"]
                   for row in rows if labels[row["query_id"]]["support_sets"]}
    else:
        rows = rank_documents(OUTPUT / "ranks", documents, queries, sources, name, args.interface, device, corpus_path)
        flagged = set(identity["overlap_query_ids"].get(name, []))
        metrics = replay_document_metrics(name, rows, (corpus, sources), args.interface, flagged)
    atomic_json(OUTPUT / "metrics.json", metrics)
    return rows


def reclaim_fresh_vectors(pair):
    """Release scratch buffers after both interfaces have committed verified ranks."""
    from contextlib import ExitStack
    from ape_retrieval.benchmarks.fresh_report import checked_rows

    pair = pair.resolve()
    root = Path("runs/fresh-evaluation").resolve()
    require(pair.is_relative_to(root) and len(pair.relative_to(root).parts) == 3,
            "Expected runs/fresh-evaluation/<suite>/<checkpoint>/<benchmark>")
    shared = pair / "shared"
    folders = [pair / mode for mode in ("native", "fixed")]
    require(all(p.is_dir() and not p.is_symlink() for p in (shared, *folders)), "Missing fresh arm folder")
    digest, _, inputs, _, _, identity = fresh_inputs(pair.name)
    with ExitStack() as stack:
        for folder in (*folders, shared):
            lock = stack.enter_context((folder / "worker.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proofs = []
        for mode, folder in zip(("native", "fixed"), folders, strict=True):
            receipt, rows = checked_rows(folder, pair.name, mode, digest, identity["reference"])
            require([row["query_id"] for row in rows] == [q["query_id"] for q in inputs],
                    f"Rank membership differs: {folder}")
            proofs.append(receipt)
        paths = {shared / "corpus": proofs[0]["corpus_progress_sha256"],
                 **{folder / "queries": proof["query_progress_sha256"]
                    for folder, proof in zip(folders, proofs, strict=True)}}
        require(proofs[0]["corpus_progress_sha256"] == proofs[1]["corpus_progress_sha256"],
                "Fresh arms used different corpus caches")
        teacher = shared / "teacher-mean.npz"
        require(not teacher.is_symlink(), "Unexpected linked teacher cache")
        if teacher.exists():
            digest = sha256(teacher)
            require(pair.name == "supportqa" and all(read(folder / "ranks/identity.json")["teacher"] == digest
                                                     for folder in folders), "Teacher scratch identity differs")
        for path, digest in paths.items():
            if path.exists():
                require(not path.is_symlink() and sha256(path / "progress.json") == digest,
                        f"Scratch identity differs: {path}")
        for path in paths:
            if path.exists():
                shutil.rmtree(path)
        teacher.unlink(missing_ok=True)
    print(f"Released verified temporary vectors: {pair}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("verify", help="Replay the 16 frozen arms offline")
    subcommands.add_parser("checkpoint", help="Verify and load the selected checkpoint on CPU")
    reclaim = subcommands.add_parser("reclaim", help="Remove verified scratch vectors after both interfaces")
    reclaim.add_argument("pair", type=Path)
    for command in ("encode", "rank"):
        step = subcommands.add_parser(command)
        step.add_argument("benchmark", choices=(*SPLITS, "supportqa"))
        step.add_argument("--model", choices=("pretrained", "finetuned", "local"), required=True)
        step.add_argument("--checkpoint", type=Path)
        step.add_argument("--checkpoint-sha256")
        step.add_argument("--corpus-cache", type=Path)
        step.add_argument("--interface", choices=("native", "fixed"), required=True)
        step.add_argument("--output", type=Path, required=True)
        step.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.command == "reclaim":
        reclaim_fresh_vectors(args.pair)
    elif args.command == "verify":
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
            raise SystemExit(130)


if __name__ == "__main__":
    main()
