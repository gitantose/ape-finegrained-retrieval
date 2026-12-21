"""Encode and rank pinned dense baselines on the frozen benchmark inputs."""

import argparse
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import shutil
import time

from ape.training.teacher import pool
from huggingface_hub import snapshot_download
import numpy as np
import torch
from transformers import AutoTokenizer, BertModel

from ape_retrieval.benchmarks.encoding import segments
from ape_retrieval.benchmarks.metrics import SUCCESS_KS, aggregate_metrics
from ape_retrieval.benchmarks.retrieval import document_ranking
from ape_retrieval.benchmarks.receipts import commit_rank_block, saved_rows
from ape_retrieval.benchmarks.ape_reference import SPLITS, read, require, verify_document_rows
from ape_retrieval.encode import atomic_json
from ape_retrieval.model import configure_reference, local_snapshot
from ape_retrieval.propsearch import sha256


DIMENSION = 768
CONFIG = Path("configs/dense-baselines.json")
MODEL_NAMES = {"bge": "BGE-small", "simcse": "SimCSE", "contriever": "Contriever"}


def model_snapshot(spec, *, download=False):
    directory = local_snapshot(spec["model_id"], spec["revision"])
    if download:
        snapshot_download(spec["model_id"], revision=spec["revision"], cache_dir=".cache/huggingface",
                          allow_patterns=[spec["weights_file"], "*.json", "vocab.txt", "README.md"], max_workers=1)
    weights = spec["weights_file"]
    if not (directory / weights).is_file():
        raise ValueError(f'Missing weights for {spec["model_id"]} at {directory}')
    require(sha256(directory / weights) == spec["weights_sha256"],
            f'Weight SHA-256 differs for {spec["model_id"]} at {directory}')
    files = {path.name: sha256(path) for path in directory.iterdir() if path.is_file()}
    return directory, files


def load_encoder(directory, device):
    model, info = BertModel.from_pretrained(directory, add_pooling_layer=False, dtype=torch.float32,
                                          local_files_only=True, output_loading_info=True)
    if (info.get('missing_keys') or info.get('mismatched_keys')
            or any(not k.startswith('pooler.') for k in info.get('unexpected_keys', ()))):
        raise ValueError(f'Incomplete or incompatible backbone weights: {info}')
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    return model.to(device).eval().requires_grad_(False), tokenizer


@torch.inference_mode()
def encode_texts(model, tokenizer, texts, spec, batch_size, device):
    """Pool with upstream APE's generic BERT pooling, then aggregate segments."""
    offsets = [segments(text, tokenizer, spec['max_tokens']) for text in texts]
    encoded_texts = [text[start:stop] for text, spans in zip(texts, offsets) for start, stop in spans]
    pieces = []
    cosine = spec['score'] == 'cosine'
    pooling = 'cls' if spec['pooling'] == 'cls_before_pooler' else 'mean'
    # Sorting within a shard reduces padding and preserves the original mapping.
    indices = sorted(range(len(encoded_texts)), key=lambda i: len(encoded_texts[i]))
    for cursor in range(0, len(indices), batch_size):
        batch = indices[cursor:cursor + batch_size]
        inputs = tokenizer([encoded_texts[i] for i in batch], padding=True,
                           truncation=False, return_tensors='pt').to(device)
        if inputs.input_ids.shape[1] > spec['max_tokens']:
            raise ValueError('A baseline segment exceeds the frozen token limit')
        encoded = pool(model(**inputs).last_hidden_state, inputs.attention_mask, mode=pooling)
        pieces.append(torch.nn.functional.normalize(encoded, dim=-1) if cosine else encoded)
    ordered = torch.cat(pieces)[np.argsort(indices)]
    if len(encoded_texts) != len(texts):
        combined = []
        start = 0
        for spans in offsets:
            stop = start + len(spans)
            value = ordered[start:stop]
            combined.append(value[0] if len(spans) == 1 else value.mean(dim=0))
            start = stop
        ordered = torch.stack(combined)
        if cosine:
            multi = torch.tensor([len(parts) > 1 for parts in offsets], device=device)
            ordered[multi] = torch.nn.functional.normalize(ordered[multi], dim=-1)
    return ordered.cpu().numpy(), offsets


def text_index_hash(texts):
    digest = hashlib.sha256()
    for text in texts:
        digest.update(hashlib.sha256(text.encode('utf-8')).digest())
    return digest.hexdigest()


def commit_manifest(path, identity):
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError(f'Resume identity changed: {path}')
    else:
        atomic_json(path, identity)


def validate_vector_blocks(directory, state, total, dimension=DIMENSION):
    cursor = 0
    row_bytes = dimension * np.dtype(np.float32).itemsize
    path = directory / 'vectors.f32'
    if state['blocks']:
        with path.open('rb') as stream:
            for block in state['blocks']:
                rows = block['stop'] - cursor
                if block['start'] != cursor or rows <= 0 or block['stop'] > total:
                    raise ValueError('Invalid vector checkpoint interval')
                data = stream.read(rows * row_bytes)
                if len(data) != rows * row_bytes or hashlib.sha256(data).hexdigest() != block['sha256']:
                    raise ValueError('Corrupt committed FP32 vectors')
                if block.get('segment_file') and sha256(directory / block['segment_file']) != block['segment_sha256']:
                    raise ValueError('Corrupt committed segment offsets')
                cursor = block['stop']
    if cursor != state['completed'] or (state['status'] == 'COMPLETED' and cursor != total):
        raise ValueError('Vector checkpoint row count changed')
    if state['status'] == 'COMPLETED' and path.stat().st_size != total * row_bytes:
        raise ValueError('Completed vector storage size changed')
    return cursor


def encode_index(config, directory, texts, identity, name, model_dir, should_stop, *, checkpoint_files=None):
    spec = config['baselines'][name]
    settings = config['retrieval']
    dimension = spec.get('dimension', DIMENSION)
    row_bytes = dimension * np.dtype(np.float32).itemsize
    receipt = model_dir / 'files.json' if checkpoint_files is None else checkpoint_files
    device_name = settings.get('device', 'cuda')
    directory.mkdir(parents=True, exist_ok=True)
    commit_manifest(directory / 'manifest.json', {'model': spec, 'rows': len(texts), 'identity': identity,
        'text_index_sha256': text_index_hash(texts), 'encoding_batch_size': settings['encoding_batch_size'],
        'encoding_shard_rows': settings['encoding_shard_rows'], 'source_sha256': sha256(Path(__file__)),
        'source_offset_segmenter_sha256': sha256(Path(__file__).with_name('encoding.py')),
        'checkpoint_files_sha256': sha256(receipt), 'uv_lock_sha256': sha256(Path('uv.lock')),
        **({'device': device_name} if 'device' in settings else {}),
        'precision': 'FP32; TF32 off', 'segmentation': 'source-offset windows; equal segment weights'})
    state_path = directory / 'progress.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'status': 'RUNNING', 'completed': 0, 'blocks': []}
    resumed = validate_vector_blocks(directory, state, len(texts), dimension)
    if state['status'] == 'COMPLETED':
        return
    device = configure_reference(json.loads(Path(config['reference']).read_text()), device_name)
    if not texts:
        (directory / 'vectors.f32').touch()
        state['status'] = 'COMPLETED'
        atomic_json(state_path, state)
        return
    model, tokenizer = load_encoder(model_dir, device)
    if model.config.hidden_size != dimension or model.config.max_position_embeddings < spec['max_tokens']:
        raise ValueError(f'Configured dimensions or token limit differ from the checkpoint for {name}')
    started = time.monotonic()
    for start in range(resumed, len(texts), settings['encoding_shard_rows']):
        if should_stop():
            raise InterruptedError('Stopped before the next baseline encoding shard')
        batch = texts[start:start + settings['encoding_shard_rows']]
        values, offsets = encode_texts(model, tokenizer, batch, spec, settings['encoding_batch_size'], device)
        if values.shape != (len(batch), dimension) or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError('Invalid baseline vector shard')
        if spec['score'] == 'cosine' and not np.allclose(np.linalg.norm(values, axis=1), 1, atol=2e-5):
            raise ValueError('Cosine baseline emitted non-unit vectors')
        data, stop = values.tobytes(), start + len(values)
        path = directory / 'vectors.f32'
        with path.open('r+b' if path.exists() else 'w+b') as stream:
            # Only an uncommitted tail can be present after interruption.
            stream.truncate(start * row_bytes)
            stream.seek(0, os.SEEK_END)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        block = {'start': start, 'stop': stop, 'sha256': hashlib.sha256(data).hexdigest()}
        segmented = {str(i): spans for i, spans in enumerate(offsets, start) if len(spans) > 1}
        if segmented:
            path = directory / f'segments-{start:09d}.json'
            atomic_json(path, segmented)
            block.update(segment_file=path.name, segment_sha256=sha256(path))
        state['blocks'].append(block)
        state.update(completed=stop, status='COMPLETED' if stop == len(texts) else 'RUNNING')
        atomic_json(state_path, state)
        report_progress(name, 'dense_encoding', stop, len(texts), resumed, started)
        should_stop(True)


def report_progress(name, stage, completed, total, resumed, started):
    rate = (completed - resumed) / max(time.monotonic() - started, 1e-3)
    print(json.dumps({'model': name, 'stage': stage, 'completed': completed, 'total': total,
                      'per_second': round(rate, 2), 'eta_seconds': round((total - completed) / rate) if rate else None}), flush=True)


def open_vectors(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    progress = json.loads((directory / 'progress.json').read_text())
    total, dimension = manifest['rows'], manifest['model'].get('dimension', DIMENSION)
    if progress['status'] != 'COMPLETED':
        raise ValueError('Baseline embeddings are incomplete')
    validate_vector_blocks(directory, progress, total, dimension)
    shape = (total, dimension)
    return np.memmap(directory / 'vectors.f32', mode='r', dtype=np.float32, shape=shape) if total else np.empty(shape, dtype=np.float32)


def text_positions(corpus, queries, propositions):
    """Deduplicate encoded text while keeping every candidate's identity."""
    texts = dict.fromkeys(text for _, text in corpus) if propositions is None else dict.fromkeys(
        text for values in propositions.values() for _, text in values)
    texts.update(dict.fromkeys(row["query"] for row in queries))
    return {text: i for i, text in enumerate(texts)}


def rank_rows(vectors, positions, corpus, queries, propositions, rule, settings, device, should_stop):
    if propositions is not None:
        for query in queries:
            document = query["document_id"]
            ids, texts = zip(*propositions[document], strict=True)
            scores = vectors[[positions[text] for text in texts]] @ vectors[positions[query["query"]]]
            require(np.isfinite(scores).all(), "Nonfinite proposition ranking score")
            yield {"query_id": query["query_id"], "document_id": document,
                   "ranked_ids": [ids[i] for i in np.lexsort((ids, -scores))]}
        return

    ids, texts = zip(*corpus, strict=True)
    by_id = {key: i for i, key in enumerate(ids)}
    ties = np.empty(len(ids), dtype=np.int64)
    ties[np.argsort(ids)] = np.arange(len(ids))
    documents = torch.from_numpy(vectors[[positions[text] for text in texts]]).to(device)
    width = settings["scoring_query_batch_size"]
    for start in range(0, len(queries), width):
        if should_stop():
            raise InterruptedError("Stopped before the next scoring batch")
        chunk = queries[start:start + width]
        inputs = torch.from_numpy(vectors[[positions[q["query"]] for q in chunk]]).to(device)
        for query, values in zip(chunk, (inputs @ documents.T).cpu().numpy(), strict=True):
            positives = [by_id[key] for key in query["positive_ids"]]
            ranking = document_ranking(values, positives, ids, ties)
            yield {"query_id": query["query_id"], "split": query["split"], "aggregations": {rule: ranking}}


def replay_metrics(rows, benchmark, corpus, queries, propositions, rule, groups, labels):
    if propositions is None:
        verify_document_rows(rows, queries, {key for key, _ in corpus}, benchmark, rules=(rule,))
        return aggregate_metrics([row["aggregations"][rule] for row in rows], SUCCESS_KS, success_ks=SUCCESS_KS)

    from ape_retrieval.benchmarks.evaluation_replay import normalize_support
    from ape_retrieval.supportqa.diagnostics import support_metrics

    values = {}
    require(len(rows) == len(queries), "Incomplete SupportQA dense rank population")
    for row, query in zip(rows, queries, strict=True):
        qid, context = query["query_id"], query["document_id"]
        ids = {key for key, _ in propositions[context]}
        ranked = row["ranked_ids"]
        require((row["query_id"], row["document_id"]) == (qid, context)
                and len(ranked) == len(ids) and set(ranked) == ids, f"Invalid dense evidence ranks: {qid}")
        if labels[qid]["support_sets"]:
            result = support_metrics(labels[qid]["support_sets"], {p: p for p in ids}, ranked, SUCCESS_KS)
            values[qid] = result["best_sufficient_set_per_metric"]
    return {key: normalize_support({"queries": len(qids), "metrics": {
        metric: math.fsum(values[qid][metric] for qid in qids) / len(qids)
        for metric in values[qids[0]] if metric != "completion_rank"}}) for key, qids in groups.items()}


def checked_arm(folder, benchmark, name, inputs, groups):
    spec = read(CONFIG)["baselines"][name]
    digest, corpus, queries, labels, propositions, _ = inputs
    identity = read(folder / "identity.json")
    receipt = read(folder / "arm.json")
    require(identity["model"] == spec and identity["input_sha256"] == digest
            and identity["benchmark"] == benchmark and identity["precision"] == "FP32; TF32 off"
            and identity["model_files"][spec["weights_file"]] == spec["weights_sha256"]
            and identity["rank_policy"] == "native query; descending score then ascending candidate ID",
            f"Dense arm identity differs: {folder}")
    for path, expected in receipt.items():
        require(path in ("identity.json", "metrics.json", "ranks/progress.json")
                and sha256(folder / path) == expected, f"Dense arm artifact differs: {folder / path}")
    require(set(receipt) == {"identity.json", "metrics.json", "ranks/progress.json"}, "Incomplete dense arm receipt")
    metrics = replay_metrics(saved_rows(folder / "ranks"), benchmark, corpus, queries, propositions,
                             spec["score"], groups, labels)
    require(metrics == read(folder / "metrics.json"), f"Dense metric replay differs: {folder}")
    return metrics, identity["device"]


def evaluate(command, benchmark, name, folder, requested):
    from ape_retrieval.benchmarks.ape_evaluation import configure_device, fresh_inputs
    from ape_retrieval.benchmarks.runtime import run_context
    from ape_retrieval.supportqa.release import frozen_scoring

    view = frozen_scoring() if benchmark == "supportqa" else None
    groups = view["cohort"]["groups"] if view else None
    inputs = fresh_inputs(benchmark, scoring_view=view)
    if command == "verify":
        checked_arm(folder, benchmark, name, inputs, groups)
        print(f"Verified {name}/{benchmark}")
        return
    root = Path("runs/fresh-evaluation").resolve()
    require(folder.resolve().is_relative_to(root) and folder.resolve() != root,
            "Put dense output under runs/fresh-evaluation")
    require(not any((folder / name).is_symlink() for name in ("encoding", "ranks", "encoding/vectors.f32")),
            "Dense scratch and rank paths must be local to the arm")
    config = read(CONFIG)
    spec = config["baselines"][name]
    settings = config["retrieval"]
    settings["device"] = requested
    limits = read("configs/benchmarks.json")["limits"]
    limits["storage_bytes"] = 6 * 2**30
    budget = {"runs_dir": str(folder), "storage_roots": [str(folder)],
              "exclusive_allocated_storage": True, "limits": limits}
    digest, corpus, queries, labels, propositions, reference = inputs
    with run_context(folder, budget, None, until_complete=True) as should_stop:
        if (folder / "arm.json").is_file():
            _, device = checked_arm(folder, benchmark, name, inputs, groups)
            require(device == requested, "Dense arm device differs")
            if command == "reclaim":
                vectors_file = folder / "encoding/vectors.f32"
                if vectors_file.is_file():
                    vectors_file.unlink()
                    print(f"Released verified dense scratch vectors: {folder}")
            return
        require(command != "reclaim", "Verify and commit the dense arm before reclaiming vectors")
        model, files = model_snapshot(spec)
        positions = text_positions(corpus, queries, propositions)
        identity = {"model": spec, "model_files": files, "input_sha256": digest, "benchmark": benchmark,
                    "device": requested, "precision": "FP32; TF32 off", "ranking_settings": settings,
                    "rank_policy": "native query; descending score then ascending candidate ID",
                    "source_sha256": sha256(Path(__file__))}
        commit_manifest(folder / "identity.json", identity)
        commit_manifest(folder / "model-files.json", files)
        encoding = folder / "encoding"
        device = configure_device(reference["reference"], requested)
        if command == "encode":
            vector_file = encoding / "vectors.f32"
            remaining = max(0, len(positions) * spec["dimension"] * 4 -
                            (vector_file.stat().st_size if vector_file.is_file() else 0))
            require(shutil.disk_usage(folder).free - remaining >= limits["minimum_free_disk_bytes"],
                    "Dense encoding would cross the free-disk reserve")
            encode_index(config, encoding, list(positions), identity, name, model, should_stop,
                         checkpoint_files=folder / "model-files.json")
            return
        manifest = read(encoding / "manifest.json")
        require(manifest["identity"] == identity and manifest["text_index_sha256"] == text_index_hash(positions)
                and manifest["checkpoint_files_sha256"] == sha256(folder / "model-files.json"),
                "Dense encoding identity changed")
        vectors = open_vectors(encoding)
        ranks = folder / "ranks"
        ranks.mkdir(exist_ok=True)
        progress = ranks / "progress.json"
        blocks = read(progress) if progress.is_file() else []
        cursor = len(saved_rows(ranks)) if progress.is_file() else 0
        started = time.monotonic()
        width = settings["ranking_checkpoint_queries"]
        if cursor < len(queries):
            stream = rank_rows(vectors, positions, corpus, queries[cursor:], propositions, spec["score"],
                               settings, device, should_stop)
            while not should_stop() and (rows := list(islice(stream, width))):
                commit_rank_block(ranks, blocks, rows)
                report_progress(name, f"{benchmark}_ranking", blocks[-1]["stop"], len(queries), cursor, started)
                should_stop(True)
        if should_stop():
            raise InterruptedError("Stopped before dense rank verification")
        metrics = replay_metrics(saved_rows(ranks), benchmark, corpus, queries, propositions,
                                 spec["score"], groups, labels)
        atomic_json(folder / "metrics.json", metrics)
        atomic_json(folder / "arm.json", {file: sha256(folder / file)
                    for file in ("identity.json", "metrics.json", "ranks/progress.json")})
        checked_arm(folder, benchmark, name, inputs, groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="command", required=True)
    acquire = steps.add_parser("acquire")
    acquire.add_argument("model", choices=MODEL_NAMES)
    for command in ("encode", "rank", "verify", "reclaim"):
        step = steps.add_parser(command)
        step.add_argument("benchmark", choices=(*SPLITS, "supportqa"))
        step.add_argument("--model", choices=MODEL_NAMES, required=True)
        step.add_argument("--output", type=Path, required=True)
        step.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.command == "acquire":
        directory, _ = model_snapshot(read(CONFIG)["baselines"][args.model], download=True)
        print(f"Verified {args.model} at {directory}")
    else:
        evaluate(args.command, args.benchmark, args.model, args.output, args.device)


if __name__ == "__main__":
    main()
