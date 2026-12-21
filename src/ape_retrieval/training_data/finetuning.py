"""First APE fine-tuning pipeline for frozen NQ/SQuAD development data."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import fcntl
import os
from importlib.metadata import distribution
import json
import math
from pathlib import Path
import random
import resource
import shutil
import statistics
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from ape.training.loop import build_optimizer
from ape.training.loss import APELoss
from ape.training.teacher import encode_gt_atoms, load_frozen_teacher
from ape_retrieval.benchmarks.metrics import SUCCESS_KS
from ape_retrieval.encode import atomic_json
from ape_retrieval.model import configure_reference, load_ape_weights, load_model, local_snapshot
from ape_retrieval.supportqa.diagnostics import assignment, support_metrics
from ape_retrieval.training_data.finetuning_data import digest, read_development


def verify_student(reference):
    direct = distribution("ape").read_text("direct_url.json")
    if not direct or reference["ape_source_revision"] not in json.loads(direct)["url"]:
        raise ValueError("The installed upstream APE source is not the pinned revision")
    folder = local_snapshot(reference["model_id"], reference["model_revision"])
    for filename, key in (("config.json", "config_sha256"), ("model.safetensors", "model_sha256")):
        if digest(folder / filename) != reference[key]:
            raise ValueError(f"Original APE checkpoint identity differs: {filename}")


def teacher_identity(reference, directory, config, pooling):
    files = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "config.json")
    weights = digest(directory / "model.safetensors")
    if weights != config["teacher_model_sha256"]:
        raise ValueError("Frozen BGE-small checkpoint hash differs")
    return {"model": reference["backbone_id"], "revision": reference["backbone_revision"],
            "model_sha256": weights, "tokenizer_files": {name: digest(directory / name) for name in files},
            "pooling": pooling, "precision": "float32", "special_tokens": True,
            "token_limit": config["teacher_token_limit"]}


def target_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def batches(rows, width):
    for start in range(0, len(rows), width):
        yield rows[start:start + width]


def tokenize(texts, tokenizer, limit, device):
    tensors = tokenizer(texts, padding=True, add_special_tokens=True, truncation=False,
                        return_tensors="pt")
    if tensors["input_ids"].shape[1] > limit:
        raise ValueError(f"Unfiltered batch exceeds the {limit}-token limit")
    return tensors["input_ids"].to(device), tensors["attention_mask"].to(device)


def read_teacher_archive(path, identity):
    with np.load(path, allow_pickle=False) as archive:
        saved_identity = json.loads(archive["identity"].item())
        keys, vectors = archive["keys"].tolist(), archive["vectors"]
        saved_digest = archive["vector_sha256"].item()
    if (saved_identity != identity or len(keys) != len(set(keys)) or vectors.dtype != np.float32
            or vectors.shape != (len(keys), 384) or not np.isfinite(vectors).all()
            or hashlib.sha256(vectors.tobytes()).hexdigest() != saved_digest):
        raise ValueError(f"Teacher cache identity or payload differs: {path}")
    return keys, vectors


def checked_cache(path, identity, texts, encode, guard=lambda: None, progress=lambda **kw: None):
    """Create or verify an atomic exact-input cache of frozen embeddings."""
    by_key = {target_key(text): text for text in dict.fromkeys(texts)}
    if not by_key:
        raise ValueError("Teacher cache has no target text")
    progress(force=True, cache=path.stem, cache_processed=0, cache_total=len(by_key), cache_reused=False)
    if path.exists():
        keys, vectors = read_teacher_archive(path, identity)
        if keys != list(by_key):
            raise ValueError(f"Teacher cache text identity differs: {path}")
        progress(force=True, cache_processed=len(keys), cache_reused=True)
    else:
        keys = list(by_key)
        vectors = np.empty((len(keys), 384), dtype=np.float32)
        start = 0
        for array in encode(list(by_key.values())):
            guard()
            if (array.dtype != np.float32 or array.ndim != 2 or array.shape[1] != 384
                    or start + len(array) > len(keys) or not np.isfinite(array).all()):
                raise ValueError("Invalid frozen BGE batch")
            vectors[start:start + len(array)] = array
            start += len(array)
            progress(cache_processed=start)
        if start != len(keys):
            raise ValueError("Teacher cache did not cover all inputs")
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                np.savez(stream, identity=json.dumps(identity, sort_keys=True), keys=keys, vectors=vectors,
                         vector_sha256=hashlib.sha256(vectors.tobytes()).hexdigest())
                stream.flush()
                guard()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    by_text = {text: vectors[index] for index, text in enumerate(by_key.values())}
    return by_text


def teacher_targets(path, identity, texts, teacher, tokenizer, width, device, guard, progress, *, sources=None):
    def generate(missing):
        reused = {}
        wanted = {target_key(text) for text in missing}
        for filename, checksum in (sources or {}).items():
            source = Path(filename)
            if digest(source) != checksum:
                raise ValueError(f"Source teacher cache hash differs: {source}")
            keys, vectors = read_teacher_archive(source, identity)
            for key, vector in zip(keys, vectors, strict=True):
                if key in wanted:
                    if key in reused and not np.array_equal(reused[key], vector):
                        raise ValueError(f"Conflicting teacher vectors for shared text: {key}")
                    reused[key] = vector
        progress(force=True, reused_targets=len(reused), new_targets=len(wanted) - len(reused))
        for chunk in batches(missing, width):
            keys = [target_key(text) for text in chunk]
            fresh = [text for key, text in zip(keys, chunk, strict=True) if key not in reused]
            if fresh:
                ids, mask = tokenize(fresh, tokenizer, identity["token_limit"], device)
                encoded = iter(encode_gt_atoms(teacher, ids, mask, pool_mode=identity["pooling"]).cpu().numpy())
                yield np.stack([reused[key] if key in reused else next(encoded) for key in keys])
            else:
                yield np.stack([reused[key] for key in keys])

    if not path.exists():
        guard(len(set(texts)) * (384 * 4 + 264) + 2**20)
    return checked_cache(path, identity, texts, generate, guard, progress)


def read_query(model, ids, mask, slot):
    embeddings, _ = model(ids, mask)
    if embeddings.ndim != 3 or embeddings.shape[1] != 8 or not 0 <= slot < 8:
        raise ValueError("Fixed query readout requires the full eight-slot decoder")
    return embeddings[:, slot, :]


def query_cls_loss(queries, texts, targets):
    teacher = torch.from_numpy(np.stack([targets[text] for text in texts])).to(queries.device)
    return (1 - F.cosine_similarity(queries, teacher, dim=-1)).mean()


def step_losses(model, document_batch, query_batch, criterion, targets, tokenizer, config, device):
    document = query = None
    if document_batch:
        ids, mask = tokenize([row.text for row in document_batch], tokenizer, config["ape_token_limit"], device)
        slots, activity = model(ids, mask)
        groups = [row.propositions for row in document_batch]
        offsets = [0]
        for group in groups:
            offsets.append(offsets[-1] + len(group))
        teachers = torch.from_numpy(np.stack([targets[text] for group in groups for _, text in group])).to(device)
        document = criterion(slots, activity, teachers, torch.tensor(offsets, dtype=torch.long))[0]
    if query_batch:
        texts = [row.text for row in query_batch]
        ids, mask = tokenize(texts, tokenizer, config["ape_token_limit"], device)
        queries = read_query(model, ids, mask, config["query_slot_index"])
        query = query_cls_loss(queries, texts, targets)
    return document, query


def epoch_batches(documents, queries, config, epoch):
    """One shuffled pass per pool. Spread the shorter stream across updates."""
    docs, questions = documents.copy(), queries.copy()
    random.Random(config["seed"] + 2 * epoch).shuffle(docs)
    random.Random(config["seed"] + 2 * epoch + 1).shuffle(questions)
    streams = [list(batches(docs, config["document_batch_size"])),
               list(batches(questions, config["query_batch_size"]))]
    steps = max(map(len, streams))
    for index in range(steps):
        yield tuple(stream[(index * len(stream)) // steps] if
                    (index * len(stream)) // steps < ((index + 1) * len(stream)) // steps else []
                    for stream in streams)


def candidate_ranks(scores, ids):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite validation scores")
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))]


def validation_reason(query, context):
    if not query.alternatives:
        return "no_explicit_support"
    if query.status != "usable":
        return query.status
    if context.status != "usable":
        return context.status
    if not context.propositions:
        return "no_propositions"
    return "eligible"


def validation_totals(records):
    groups = defaultdict(list)
    for query, context, reason, results, diagnostics in records:
        labels = ("all", f"source/{query.source}", f"support/{query.support_class}",
                  f"sentences/{context.sentences}", f"targets/{context.target_stratum}")
        for label in labels:
            groups[label].append((reason, results, diagnostics))
    summary = {}
    for group, rows in groups.items():
        models = defaultdict(list)
        counts = Counter(reason for reason, _, _ in rows)
        slots = Counter()
        for _, results, diagnostics in rows:
            for model, metrics in results.items():
                models[model].append(metrics)
            if diagnostics:
                slots[diagnostics["active_slots"]] += 1
        summary[group] = {
            "queries": len(rows), "eligibility": dict(counts), "query_weighted_active_slots": dict(slots),
            "models": {name: {"scored": len(values),
                              **{key: statistics.fmean(v[key] for v in values) for key in values[0]}}
                       for name, values in models.items()},
        }
    single = summary.get("support/single_support", {}).get("models", {}).get("ape")
    multi = summary.get("support/multi_support", {}).get("models", {}).get("ape")
    primary = (single["all_required_Success@1"] + multi["all_required_Success@5"]) / 2 if single and multi else None
    return {"primary": primary, "groups": summary}


@torch.no_grad()
def validate(model, split, cls, mean, tokenizer, config, device, guard, progress=lambda **kw: None):
    model.eval()
    eligible = [(q, split.contexts[q.context_id]) for q in split.queries.values()
                if validation_reason(q, split.contexts[q.context_id]) == "eligible"]
    contexts = {q.context_id: row for q, row in eligible}
    mapped = {}
    progress(validation_stage="contexts", validation_processed=0, validation_total=len(contexts),
             validation_phase_total=len(contexts) + len(eligible), validation_query_offset=len(contexts))
    for chunk in batches(list(contexts), config["document_batch_size"]):
        guard()
        ids, mask = tokenize([contexts[key].text for key in chunk], tokenizer, config["ape_token_limit"], device)
        embeddings, activity = model(ids, mask)
        for key, slots, logits in zip(chunk, embeddings, activity, strict=True):
            probs = logits.sigmoid()
            indices = torch.where(probs > config["reference_resolved"]["activity_threshold"])[0].tolist()
            if not indices:
                indices = [probs.argmax().item()]
            vectors = F.normalize(slots[indices], dim=-1).cpu().numpy()
            props = contexts[key].propositions
            teacher = F.normalize(torch.from_numpy(np.stack([mean[text] for _, text in props])), dim=-1).numpy()
            matches = assignment(teacher @ vectors.T)
            mapping = {props[ref][0]: indices[slot] for ref, slot in matches}
            mapped[key] = (indices, vectors, mapping)
        progress(validation_processed=len(mapped))
    metrics = {}
    progress(validation_stage="queries", validation_processed=0, validation_total=len(eligible))
    scored = 0
    for chunk in batches(eligible, config["query_batch_size"]):
        guard()
        ids, mask = tokenize([q.text for q, _ in chunk], tokenizer, config["ape_token_limit"], device)
        queries = F.normalize(read_query(model, ids, mask, config["query_slot_index"]), dim=-1).cpu().numpy()
        for (q, context), vector in zip(chunk, queries, strict=True):
            active, slots, mapping = mapped[q.context_id]
            ape_ranks = candidate_ranks(slots @ vector, active)
            prop_ids = [pid for pid, _ in context.propositions]
            vectors = F.normalize(torch.from_numpy(np.stack([cls[text] for _, text in context.propositions])), dim=-1)
            q_vector = F.normalize(torch.from_numpy(cls[q.text]), dim=0)
            bge_ranks = candidate_ranks((vectors @ q_vector).numpy(), prop_ids)
            scores = {}
            for name, ranking, identity in (("ape", ape_ranks, mapping), ("bge", bge_ranks, dict(zip(prop_ids, prop_ids)))):
                result = support_metrics([list(s) for s in q.alternatives], identity, ranking,
                                         SUCCESS_KS, success_ks=SUCCESS_KS)
                scores[name] = {k: v for k, v in result["best_sufficient_set_per_metric"].items()
                                if k != "completion_rank"}
            metrics[q] = scores, {"active_slots": len(active)}
        scored += len(chunk)
        progress(validation_processed=scored)
    records = [(q, split.contexts[q.context_id], validation_reason(q, split.contexts[q.context_id]),
                *metrics.get(q, ({}, {}))) for q in split.queries.values()]
    return validation_totals(records)


def resolved_config(path):
    config = json.loads(path.read_text())
    reference = json.loads(Path(config["reference"]).read_text())
    if (config["query_prefix"] != "query: " or config["ape_token_limit"] != 128
            or config["context_slots"] != 8 or not 0 <= config["query_slot_index"] < 8
            or config["teacher_token_limit"] != 512 or reference["dtype"] != "float32"
            or reference["tf32"] is not False):
        raise ValueError("The configuration violates the first-experiment architecture or input contract")
    numeric = ("document_batch_size", "query_batch_size", "teacher_batch_size", "epochs", "patience",
               "cuda_reserved_bytes", "host_memory_bytes", "new_output_bytes", "free_disk_reserve_bytes")
    if any(type(config[key]) is not int or config[key] < 1 for key in numeric):
        raise ValueError("Batch sizes, epoch limits and resource margins must be positive integers")
    config["reference_resolved"] = reference
    config["training_policy"] = {
        "trainable": "All original APE parameters, with no change to the architecture",
        "document_pool": "One intact, complete and faithful whole context with 1–8 parsed targets",
        "query_pool": "Independent usable native queries with no answerability or support filter",
        "overflow": "Exclude the affected query or context target batch before selection; no truncation",
        "sampling": "Independently shuffle each pool once per epoch. Distribute shorter stream across "
                    "updates without cycling. Keep final partial batches. Single-branch steps are allowed.",
        "reduction": "Upstream document reductions, mean query cosine distance, weighted sum of available branches",
        "optimizer": "AdamW with pinned upstream parameter groups, full student updates, warmup and cosine decay",
        "validation": "Development validation only with explicit supports and technically usable inputs. "
                      "Do not require document-side training eligibility. Map each context's active slots "
                      "to frozen mean-pooled BGE proposition vectors. Unmapped evidence stays in denominators.",
        "checkpoint_rule": "Evaluate at each epoch end. Equal mean of single Success@1 and multi complete-set "
                           "Success@5, maximizing strictly. Ties keep the earlier checkpoint and count against "
                           "patience. An undefined composite stops training without publishing that checkpoint.",
        "sentence_stratum": "Heuristic punctuation boundary followed by an uppercase letter or digit; reporting only",
        "provisional": ["fixed slot index", "pool eligibility", "optimization", "loss weights", "checkpoint protocol"],
    }
    return config


def resource_guard(output, cache_dir, device, config):
    def measure():
        host = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        gpu = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
        allocated = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        return {"host_peak_rss_bytes": host, "cuda_peak_reserved_bytes": gpu,
                "cuda_peak_allocated_bytes": allocated}

    roots = (output,) if cache_dir.is_relative_to(output) else (output, cache_dir)

    def guard(upcoming_bytes=0):
        observed = measure()
        size = sum(p.stat().st_size for root in roots for p in root.rglob("*") if p.is_file())
        if (observed["host_peak_rss_bytes"] >= config["host_memory_bytes"]
                or observed["cuda_peak_reserved_bytes"] > config["cuda_reserved_bytes"]
                or size + upcoming_bytes > config["new_output_bytes"]
                or any(shutil.disk_usage(root).free - upcoming_bytes < config["free_disk_reserve_bytes"]
                       for root in roots)):
            raise RuntimeError(f"Fine-tuning resource limit approached: {observed}")

    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        if free < config["cuda_reserved_bytes"]:
            raise RuntimeError("Insufficient free CUDA memory for the configured allocation ceiling")
        torch.cuda.set_per_process_memory_fraction(config["cuda_reserved_bytes"] / total, device)
        torch.cuda.reset_peak_memory_stats(device)
    return guard, measure


def write_checkpoint(model, path, guard):
    guard(sum(p.numel() * p.element_size() for p in model.parameters()))
    stage = path.with_name(".best-checkpoint-tmp")
    if stage.exists():
        raise FileExistsError(stage)
    try:
        model.save_pretrained(stage)
        for file in stage.iterdir():
            if file.is_file():
                with file.open("rb") as stream:
                    os.fsync(stream.fileno())
        directory = os.open(stage, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        guard()
        return stage
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


class StopRequested(Exception):
    pass


class Progress:
    def __init__(self, output):
        self.output = output
        self.clock = time.monotonic()
        self.last = -math.inf
        self.data = {"pid": os.getpid(), "state": "running", "steps": 0}
        self.memory = lambda: {"host_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                               "cuda_peak_reserved_bytes": 0}

    def update(self, *, force=False, **values):
        changed_phase = "phase" in values and values["phase"] != self.data.get("phase")
        self.data.update(values)
        now = time.monotonic()
        if force or changed_phase or now - self.last >= 5:
            self.data.update(updated_utc=datetime.now(timezone.utc).isoformat(),
                             elapsed_seconds=round(now - self.clock, 1), **self.memory())
            atomic_json(self.output / "status.json", self.data)
            visible = {key: value for key, value in self.data.items()
                       if key not in {"epochs", "pretrained_development", "pools"}}
            with (self.output / "progress.log").open("a") as log:
                log.write(json.dumps(visible) + "\n")
            self.last = now

    def check_stop(self):
        if (self.output / "stop.request").exists():
            raise StopRequested("Orderly stop requested")

    def validation(self, **values):
        self.update(**values)
        self.check_stop()


def rng_state(device):
    np_state = np.random.get_state()
    return {"python": random.getstate(), "numpy": (np_state[0], np_state[1].tolist(), *np_state[2:]),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    name, keys, *rest = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def save_resume(path, identity, state, model, optimizer, scheduler, device, guard):
    guard(sum(p.numel() * p.element_size() for p in model.parameters()) * 3 + 2**20)
    payload = {"identity": identity, "state": state, "student": model.state_dict(),
               "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
               "rng": rng_state(device)}
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)
    guard()


def load_resume(path, identity, model, optimizer, scheduler, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["identity"] != identity:
        raise ValueError("Resume configuration, frozen data or teacher cache identity differs")
    model.load_state_dict(payload["student"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    restore_rng(payload["rng"], device)
    return payload["state"]


def train(config, train_split, val_split, tokenizer, teacher_dir, identities, output, cache_dir,
          device_name, pilot_steps, *, resume=False, progress=None,
          student_loader=None, expected_initial_validation=None):
    if progress is None:
        output.mkdir(parents=True, exist_ok=resume)
        progress = Progress(output)
    reference = config["reference_resolved"]
    device = configure_reference({**reference, "seed": config["seed"]}, device_name)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    cache_dir.mkdir(parents=True, exist_ok=True)
    guard, progress.memory = resource_guard(output, cache_dir, device, config)
    config["device"] = str(device)
    config["teacher_cache"] = {"path": str(cache_dir), "identities": identities}
    config_path = output / "configuration.json"
    if resume and json.loads(config_path.read_text()) != config:
        raise ValueError("Resolved configuration differs from the original run")
    if not resume:
        atomic_json(config_path, config)
    ranking = config.get("slot_comparison")
    joint_cache = config.get("joint_query_cls_cache")
    if ranking:
        from ape_retrieval.training_data.slot_ranking import comparison_batches, ranking_queries, ranking_step

    documents = train_split.documents
    queries = ranking_queries(train_split, validation_reason) if ranking else train_split.native_queries
    val_examples = [(q, val_split.contexts[q.context_id]) for q in val_split.queries.values()
                    if validation_reason(q, val_split.contexts[q.context_id]) == "eligible"]
    if not documents or not queries or {q.support_class for q, _ in val_examples} != {"single_support", "multi_support"}:
        raise ValueError("Both training branches and both validation support classes require eligible rows")
    steps_per_epoch = math.ceil(len(documents) / config["document_batch_size"])
    if not ranking:
        steps_per_epoch = max(steps_per_epoch, math.ceil(len(queries) / config["query_batch_size"]))
    if pilot_steps and pilot_steps > steps_per_epoch:
        raise ValueError("The bounded pilot must fit in one epoch")
    maximum = pilot_steps or steps_per_epoch * config["epochs"]
    progress.update(phase="teacher_cache", maximum_updates=maximum, steps_per_epoch=steps_per_epoch,
                    epoch=1, epoch_update=0, patience=0)
    val_texts = [text for _, context in val_examples for _, text in context.propositions]
    cls_texts = ([text for row in documents for _, text in row.propositions]
                 + ([] if ranking else [q.text for q in queries]) + [q.text for q, _ in val_examples] + val_texts)
    mean_texts = val_texts
    if ranking:
        # Keep identical teacher-cache identities and text order across all four arms.
        context_ids = dict.fromkeys(q.context_id for _, q in queries)
        mean_texts = val_texts + [text for key in context_ids for _, text in train_split.contexts[key].propositions]
    setup = time.perf_counter()
    teacher, _ = load_frozen_teacher(str(teacher_dir), device)
    seed_sources = config.get("teacher_seed_sources")
    cls = teacher_targets(cache_dir / "cls.npz", identities["cls"], cls_texts, teacher, tokenizer,
                          config["teacher_batch_size"], device, guard, progress.validation,
                          **({"sources": seed_sources["cls"]} if seed_sources else {}))
    mean = teacher_targets(cache_dir / "mean.npz", identities["mean"], mean_texts, teacher, tokenizer,
                           config["teacher_batch_size"], device, guard, progress.validation,
                           **({"sources": seed_sources["mean"]} if seed_sources else {}))
    if joint_cache:
        missing = [text for text in dict.fromkeys(q.text for _, q in queries) if text not in cls]
        if missing:
            cls.update(teacher_targets(Path(joint_cache), identities["cls"], missing, teacher, tokenizer,
                                       config["teacher_batch_size"], device, guard, progress.validation))
        progress.update(cls_additional_unique_targets=len(missing))
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    progress.update(phase="loading_student")
    model = (student_loader or load_model)(reference, device)
    model.unfreeze_backbone()
    if model.config.num_slots != config["context_slots"]:
        raise ValueError("Unexpected student architecture")
    optimizer = build_optimizer(model, config["encoder_lr"], config["decoder_lr"], config["weight_decay"])
    criterion = APELoss(*config["document_internal_weights"], config["repulsion_activity_threshold"])
    scheduler = get_cosine_schedule_with_warmup(optimizer, config["warmup_steps"],
                                                steps_per_epoch * config["epochs"])
    checkpoint = output / "resume.pt"
    identity = {"configuration": digest(config_path), "caches": {
        name: digest(cache_dir / f"{name}.npz") for name in identities
        if not pilot_steps or (cache_dir / f"{name}.npz").exists()}}
    if joint_cache and Path(joint_cache).exists():
        identity["additional_query_cls_cache"] = digest(Path(joint_cache))
    state = {"epoch": 0, "offset": 0, "steps": 0, "patience": 0, "best": None, "epochs": [],
             "best_checkpoint": None, "pretrained_development": None, "loss_sums": {}, "loss_counts": {}}
    if resume and checkpoint.exists():
        state = load_resume(checkpoint, identity, model, optimizer, scheduler, device)
        if state["best_checkpoint"] and not Path(state["best_checkpoint"]).is_dir():
            raise ValueError("Selected checkpoint referenced by resume state is missing")
    # Discard only an incomplete publication or a superseded checkpoint from this run.
    if not pilot_steps:
        for path in [output / ".best-checkpoint-tmp", *output.glob("best-epoch-*")]:
            if path.is_dir() and str(path) != state["best_checkpoint"]:
                shutil.rmtree(path)

    def commit():
        if not pilot_steps:
            save_resume(checkpoint, identity, state, model, optimizer, scheduler, device, guard)
            progress.update(resume_step=state["steps"])

    def report_state(**values):
        progress.update(epoch=min(state["epoch"] + 1, config["epochs"]), epoch_update=state["offset"],
                        steps=state["steps"], patience=state["patience"], best_score=state["best"],
                        checkpoint_path=state["best_checkpoint"], epochs=state["epochs"],
                        **({"ranking_attrition": state.get("ranking_attrition", {})} if ranking else {}), **values)

    report_state(force=True, setup_seconds=time.perf_counter() - setup, resume_step=state["steps"])
    try:
        if state["pretrained_development"] is None:
            phase = "initial_validation" if expected_initial_validation is not None else "pretrained_validation"
            progress.update(phase=phase)
            state["pretrained_development"] = validate(model, val_split, cls, mean, tokenizer, config,
                                                       device, guard, progress.validation)
            if expected_initial_validation is not None:
                # Match the saved JSON representation, including string keys for active-slot counts.
                measured = json.loads(json.dumps(state["pretrained_development"]))
                atomic_json(output / "initial-validation.json", measured)
                if measured != expected_initial_validation:
                    differing = [name for name, row in measured["groups"].items()
                                 if expected_initial_validation["groups"].get(name) != row]
                    raise ValueError(f"Initial development parity failed: {measured['primary']} "
                                     f"vs {expected_initial_validation['primary']}; differing groups: {differing}")
            commit()
        elif expected_initial_validation is not None:
            if json.loads(json.dumps(state["pretrained_development"])) != expected_initial_validation:
                raise ValueError("Saved starting validation differs from the reference checkpoint")
        report_state(pretrained_development=state["pretrained_development"],
                     pretrained_score=state["pretrained_development"]["primary"],
                     latest_development_score=state["epochs"][-1]["validation"]["primary"] if state["epochs"]
                     else state["pretrained_development"]["primary"] if expected_initial_validation is not None else None)
        run_steps, run_time = 0, 0.0
        while state["epoch"] < config["epochs"] and state["patience"] < config["patience"]:
            model.train()
            report_state(phase="training")
            losses = {}
            schedule = comparison_batches if ranking else epoch_batches
            for offset, (doc_batch, query_batch) in enumerate(
                    schedule(documents, queries, config, state["epoch"]), 1):
                if offset <= state["offset"]:
                    continue
                progress.check_stop()
                started = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                document, query = step_losses(model, doc_batch, [] if ranking else query_batch,
                                              criterion, cls, tokenizer, config, device)
                terms = [term * config[f"{name}_weight"] for name, term in (("document", document), ("query", query))
                         if term is not None]
                loss = sum(terms)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite fine-tuning loss")
                loss.backward()
                ranking_value = None
                joint_losses = {} if joint_cache else None
                probe = {} if joint_cache and pilot_steps else None
                if ranking and ranking["arm"] != "preservation":
                    ranking_value, attrition = ranking_step(model, query_batch, train_split.contexts, mean,
                                                           tokenizer, config, device, state["epoch"],
                                                           cls_targets=cls if joint_cache else None,
                                                           joint_losses=joint_losses, probe=probe)
                    counts = state.setdefault("ranking_attrition", {})
                    for key, value in attrition.items():
                        counts[key] = counts.get(key, 0) + value
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"],
                                                               error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                guard()
                state["offset"], state["steps"] = offset, state["steps"] + 1
                losses = {name: term.detach().item() for name, term in (("document", document), ("query", query))
                          if term is not None}
                if ranking_value is not None:
                    losses["ranking"] = ranking_value
                if joint_losses is not None:
                    losses.update(joint_losses)
                for name, value in losses.items():
                    state["loss_sums"][name] = state["loss_sums"].get(name, 0.0) + value
                    state["loss_counts"][name] = state["loss_counts"].get(name, 0) + 1
                run_steps += 1
                run_time += time.perf_counter() - started
                if state["steps"] in (1, 4) or state["steps"] % 250 == 0:
                    commit()
                report_state(force=state["steps"] <= 5, recent_losses=losses,
                             **({"preclip_gradient_norm": gradient_norm.item()} if pilot_steps else {}),
                             **({"query_branch_probe": probe} if probe is not None else {}),
                             last_document_loss=losses.get("document", progress.data.get("last_document_loss")),
                             last_query_loss=losses.get("query", progress.data.get("last_query_loss")),
                             updates_per_second=round(run_steps / run_time, 3),
                             update_eta_seconds=round((maximum - state["steps"]) * run_time / run_steps)
                             if run_steps >= 20 else None)
                if pilot_steps and state["steps"] >= pilot_steps:
                    break
            commit()
            report_state(phase="development_validation")
            started = time.perf_counter()
            validation = validate(model, val_split, cls, mean, tokenizer, config, device, guard, progress.validation)
            value = validation["primary"]
            if value is None or not math.isfinite(value):
                raise RuntimeError("Both support classes must have a finite development score")
            state["epochs"].append({"epoch": state["epoch"] + 1, "validation": validation,
                                    "validation_seconds": time.perf_counter() - started,
                                    "mean_losses": {name: total / state["loss_counts"][name]
                                                    for name, total in state["loss_sums"].items()}, **progress.memory()})
            if expected_initial_validation is not None or joint_cache:
                state["epochs"][-1]["cumulative_ranking_attrition"] = dict(state.get("ranking_attrition", {}))
            previous = state["best_checkpoint"]
            if state["best"] is None or value > state["best"]:
                selected = output / f"best-epoch-{state['epoch'] + 1:02d}"
                if not pilot_steps:
                    write_checkpoint(model, selected, guard).replace(selected)
                    state["best_checkpoint"] = str(selected)
                state["best"], state["patience"] = value, 0
            else:
                state["patience"] += 1
            state["epoch"] += 1
            state["offset"] = 0
            state["loss_sums"], state["loss_counts"] = {}, {}
            commit()
            if previous and previous != state["best_checkpoint"]:
                shutil.rmtree(previous)
            report_state(force=True, latest_development_score=value)
            if pilot_steps:
                break
        report_state(force=True, phase="finished", state="pilot_complete" if pilot_steps else "complete")
    except StopRequested as error:
        commit()
        report_state(force=True, phase="stopped", state="stopped", error=str(error))


def read_inputs(config):
    reference = config["reference_resolved"]
    verify_student(reference)
    directory = local_snapshot(reference["backbone_id"], reference["backbone_revision"])
    identity = teacher_identity(reference, directory, config, "cls")
    identities = {"cls": identity, "mean": {**identity, "pooling": "mean"}}
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    train_split, val_split = read_development(config, tokenizer, tokenizer)
    return train_split, val_split, tokenizer, directory, identities


def terminal_status(status):
    def value(key):
        stored = status.get(key)
        if isinstance(stored, float):
            return f"{stored:.4g}"
        return "—" if stored is None else str(stored)

    def memory(key):
        return f"{status[key] / 2**30:.2f} GiB" if key in status else "—"

    lines = [
        f"{value('state').upper()}  ·  {value('phase')}  ·  PID {value('pid')}",
        f"Updated {value('updated_utc')}  ·  elapsed {value('elapsed_seconds')} s",
        f"Epoch {value('epoch')}  ·  update {value('epoch_update')}/{value('steps_per_epoch')}"
        f"  ·  total {value('steps')}/{value('maximum_updates')}",
        f"Document loss {value('last_document_loss')}  ·  query loss {value('last_query_loss')}",
        f"Updates/s {value('updates_per_second')}  ·  update-only ETA {value('update_eta_seconds')} s",
        f"Peak CUDA reserved {memory('cuda_peak_reserved_bytes')}"
        f"  ·  peak host RSS {memory('host_peak_rss_bytes')}",
        f"Teacher cache {value('cache')}  ·  {value('cache_processed')}/{value('cache_total')}"
        + ("  ·  verified reuse" if status.get("cache_reused") else ""),
        f"Validation {value('validation_stage')}  ·  {value('validation_processed')}/{value('validation_total')}",
        f"Pretrained {value('pretrained_score')}  ·  latest {value('latest_development_score')}"
        f"  ·  best {value('best_score')}  ·  patience {value('patience')}",
        f"Resume update {value('resume_step')}  ·  selected checkpoint {value('checkpoint_path')}",
    ]
    if status.get("error"):
        lines.append(status["error"])
    return "\n".join(lines)


RECIPES = ("cls", "preservation", "hinge", "listwise", "slot-bce", "hinge-listwise",
           "cls-hinge", "cls-plus-hinge", "hinge-cls")
INITIALIZATIONS = {"cls-hinge": "cls", "hinge-cls": "hinge"}


def recipe_config(config_path, recipe, output=None, initialization=None):
    """Use one optimizer and training loop for all final recipes."""
    from ape_retrieval.benchmarks.ape_reference import require
    from ape_retrieval.checkpoints import checkpoint_identity, selected_checkpoints
    from ape_retrieval.training_data.selection import SETTINGS, selected_arm

    config = resolved_config(config_path)
    loader = None
    if recipe is None:
        return config, loader
    config["final_recipe"] = recipe
    if recipe not in ("cls", "hinge-cls"):
        settings = json.loads(SETTINGS.read_text())
        arm = "hinge" if recipe in ("cls-hinge", "cls-plus-hinge") else recipe.replace("-", "_")
        if arm == "hinge_listwise":
            settings = {key: settings[key] for key in ("negative_limit", "hinge_margin", "listwise_temperature", "ranking_weight")}
            settings.update(hinge_weight=.5, listwise_weight=.5)
        config["slot_comparison"] = {**settings, "arm": arm}
    if recipe == "cls-plus-hinge":
        config["joint_query_cls_cache"] = str((output or Path("OUTPUT")) / "query-cls.npz")
    if recipe in INITIALIZATIONS:
        parent = INITIALIZATIONS[recipe]
        if initialization is None:
            entry = next(row for row in selected_checkpoints().values() if row["recipe"] == parent)
            start, weight = Path(entry["local_path"]), entry["model_sha256"]
            receipt = Path(entry["selection_receipt"])
            checkpoint = checkpoint_identity(start, weight)
            require(checkpoint["model_config_sha256"] == entry["model_config_sha256"],
                    f"Frozen initialization config differs: {start}")
        else:
            start = initialization.resolve()
            receipt = start.parent / "selection.json"
            require(receipt.is_file()
                    and json.loads((start.parent / "configuration.json").read_text())["final_recipe"] == parent,
                    f"Initialization must be selected by a completed {parent} run")
            selection = selected_arm(start.parent)
            require(Path(selection["checkpoint"]).resolve() == start, "Initialization is not the selected checkpoint")
            weight = selection["sha256"]
            checkpoint = checkpoint_identity(start, weight)
        config["student_initialization"] = {"path": str(start), **checkpoint,
                                             "selection_sha256": digest(receipt), "recipe": parent}

        def loader(reference, device):
            require(checkpoint_identity(start, weight) == checkpoint, "Initial checkpoint identity changed")
            backbone = local_snapshot(reference["backbone_id"], reference["backbone_revision"])
            return load_ape_weights(start, backbone, device).requires_grad_(False)
    elif initialization is not None:
        raise ValueError("An explicit initialization is only supported for the sequential recipes")
    return config, loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "run", "resume", "status", "stop"))
    parser.add_argument("--config", type=Path, default=Path("configs/ape-finetuning.json"))
    parser.add_argument("--recipe", choices=RECIPES)
    parser.add_argument("--initialize", type=Path, help="Selected output of a freshly trained parent recipe")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-directory", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--pilot-steps", type=int)
    parser.add_argument("--compact", action="store_true", help="Display a compact status for watch")
    args = parser.parse_args()
    output = args.output.resolve() if args.output else None
    if args.command != "inspect" and output is None:
        parser.error("Specify --output for this command")
    if args.command in ("status", "stop"):
        path = output / "status.json"
        status = json.loads(path.read_text()) if path.exists() else {"state": "no_status"}
        active = False
        worker_path = output / ".worker.lock"
        if worker_path.exists():
            with worker_path.open() as worker:
                try:
                    fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    active = True
        status["worker_active"] = active
        if status["state"] == "running" and not active:
            status["state"] = "interrupted"
        if args.command == "stop":
            if status["state"] != "running":
                parser.error("The run has no active worker to stop")
            (output / "stop.request").touch()
            print("Stop requested. The worker will exit at a safe boundary.")
        else:
            fields = {"epochs", "pretrained_development", "pools"}
            print(terminal_status(status) if args.compact else json.dumps(
                {key: value for key, value in status.items() if key not in fields}, indent=2))
        return
    if args.pilot_steps is not None and (args.command != "run" or args.pilot_steps < 1):
        parser.error("--pilot-steps requires run and a positive step count")
    if args.initialize is not None and args.recipe not in INITIALIZATIONS:
        parser.error("--initialize requires a sequential recipe")
    config, loader = recipe_config(args.config, args.recipe, output, args.initialize)
    if args.command == "inspect":
        train_split, val_split, _, _, identities = read_inputs(config)
        validation = Counter(validation_reason(q, val_split.contexts[q.context_id])
                             for q in val_split.queries.values())
        support = Counter(q.support_class for q in val_split.queries.values()
                          if validation_reason(q, val_split.contexts[q.context_id]) == "eligible")
        print(json.dumps({"train": train_split.counts(), "validation": val_split.counts(),
                          "validation_dispositions": dict(validation), "validation_support": dict(support),
                          "teacher": identities, "configuration": config}, indent=2))
        return

    resume = args.command == "resume"
    cache_dir = args.cache_directory.resolve() if args.cache_directory else output / "teacher-cache"
    protected = (Path(config["data_directory"]).resolve(), Path("data").resolve(),
                 Path("models").resolve(), Path(".cache").resolve(),
                 Path("runs/fine-tuning").resolve(),
                 Path("runs/retrieval-benchmarks").resolve())
    if any(path.is_relative_to(root) for root in protected for path in (output, cache_dir)):
        parser.error("Fine-tuning outputs and caches must be outside frozen input and benchmark directories")
    lock_path = Path("runs/.ape-finetuning.lock")
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("A fine-tuning worker already holds the run lock")
        if resume:
            status = json.loads((output / "status.json").read_text())
            if status.get("state") in {"complete", "pilot_complete"} or status.get("mode") == "pilot":
                parser.error("This run cannot be resumed")
        else:
            output.mkdir(parents=True)
        continue_state = resume and (output / "configuration.json").is_file()
        if resume and not continue_state and (output / "resume.pt").exists():
            parser.error("Resume state is missing its resolved configuration")
        (output / "stop.request").unlink(missing_ok=True)
        with (output / ".worker.lock").open("a") as worker:
            fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
            progress = Progress(output)
            progress.update(phase="startup", mode="pilot" if args.pilot_steps else "full")
            try:
                inputs = read_inputs(config)
                progress.check_stop()
                train(config, *inputs, output, cache_dir, args.device, args.pilot_steps,
                      resume=continue_state, progress=progress, student_loader=loader)
                if args.recipe and progress.data["state"] == "complete":
                    from ape_retrieval.training_data.selection import selected_arm

                    selected_arm(output)
            except StopRequested as error:
                progress.update(force=True, state="stopped", phase="stopped", error=str(error))
            except BaseException as error:
                progress.update(force=True, state="failed", phase="stopped",
                                error=f"{type(error).__name__}: {error}")
                raise


if __name__ == "__main__":
    main()
