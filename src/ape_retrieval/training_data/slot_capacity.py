"""Measure natural and activity-selected five-slot retrieval on frozen validation data."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import AutoTokenizer
from ape.training.teacher import load_frozen_teacher

from ape_retrieval.benchmarks.ape_evaluation import models
from ape_retrieval.benchmarks.ape_reference import CHECKPOINT, TRAIN, read, require
from ape_retrieval.benchmarks.metrics import SUCCESS_KS
from ape_retrieval.encode import atomic_json
from ape_retrieval.model import configure_reference, local_snapshot
from ape_retrieval.propsearch import sha256
from ape_retrieval.supportqa.diagnostics import assignment, support_metrics
from ape_retrieval.training_data.finetuning import (
    batches, candidate_ranks, read_query, resolved_config, resource_guard,
    teacher_identity, teacher_targets, tokenize, validation_reason, verify_student,
)
from ape_retrieval.training_data.finetuning_data import read_split

OUT = Path("runs/fine-tuning/slot-capacity-dev-v1")
COMMAND = ".venv/bin/python -B -m ape_retrieval.training_data.slot_capacity --device cuda"
ARMS = ("pretrained", "finetuned")
BUDGETS = ("natural", "top_five")


def source_hashes(paths):
    return {str(path): sha256(path) for path in sorted(paths)}


def protected_hashes():
    """Integrity check only. Held-out evidence and human judgments never enter scoring."""
    root = Path("runs/retrieval-benchmarks")
    paths = [root / "SupportQA/annotation/human/review-v1.json"]
    paths += [p for p in (root / "SupportQA/models/APE/reference").rglob("*") if p.is_file()]
    paths += [p for p in (root / "comparison").iterdir()
              if p.suffix in {".md", ".csv", ".json"} and p.is_file()]
    paths += [p for p in Path("docs/results").glob("*.md")]
    return source_hashes(paths)


def progress(stage, processed=None, total=None, state="RUNNING", **extra):
    atomic_json(OUT / "progress.json", {"stage": stage, "processed": processed, "total": total,
                                       "updated_utc": datetime.now(timezone.utc).isoformat(),
                                       "state": state, **extra})


def locked_json(path, expected):
    if path.exists():
        require(read(path) == expected, f"Saved identity differs: {path}")
    else:
        atomic_json(path, expected)


def counter_rows(values):
    return dict(sorted(Counter(values).items()))


def select_cohort(split):
    dispositions = {qid: validation_reason(q, split.contexts[q.context_id])
                    for qid, q in split.queries.items()}
    ids = sorted(qid for qid, reason in dispositions.items() if reason == "eligible")
    docs = sorted({split.queries[qid].context_id for qid in ids})
    groups = defaultdict(list)
    for qid, q in split.queries.items():
        key = f"{q.source}/{q.support_class}/{split.contexts[q.context_id].target_stratum}"
        groups[key].append(qid)
    strata = {name: {"all_queries": len(keys),
                     "explicit_support_queries": sum(bool(split.queries[k].alternatives) for k in keys),
                     "eligible_queries": sum(dispositions[k] == "eligible" for k in keys),
                     "eligible_contexts": len({split.queries[k].context_id for k in keys if dispositions[k] == "eligible"})}
              for name, keys in sorted(groups.items())}
    return ids, docs, dispositions, strata


def load_config(device_name):
    config_path = Path("configs/ape-finetuning.json")
    config = resolved_config(config_path)
    reference = config["reference_resolved"]
    verify_student(reference)
    receipt_path = CHECKPOINT / "reference-manifest.json"
    receipt = read(receipt_path)
    for field, path, digest in (
        ("weights", CHECKPOINT / "model.safetensors", receipt["weight_sha256"]),
        ("model config", CHECKPOINT / "config.json", receipt["model_config_sha256"]),
        ("training config", TRAIN / "configuration.json", receipt["training_configuration"]["sha256"]),
        ("selection receipt", TRAIN / "status.json", receipt["selection_receipt"]["sha256"]),
    ):
        require(sha256(path) == digest, f"Epoch-4 {field} differs")
    require(receipt["base"] == reference and receipt["selection_receipt"]["epoch"] == 4,
            "Checkpoint reference changed")
    device = configure_reference(reference, device_name)
    if device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
    teacher_dir = local_snapshot(reference["backbone_id"], reference["backbone_revision"])
    teacher = teacher_identity(reference, teacher_dir, config, "mean")
    tokenizer = AutoTokenizer.from_pretrained(teacher_dir, local_files_only=True)
    data = Path(config["data_directory"])
    val_paths = [data / name for name in sorted(config["data_sha256"]) if name.endswith("-validation.parquet")]
    input_hashes = source_hashes([config_path, Path(config["reference"]), receipt_path, *val_paths,
                                  TRAIN / "configuration.json", TRAIN / "status.json"])
    require(all(input_hashes[str(path)] == config["data_sha256"][path.name] for path in val_paths),
            "Frozen validation input hashes differ")
    return config, device, teacher_dir, teacher, tokenizer, data, input_hashes, receipt


def extract(name, docs, ids, split, config, tokenizer, device, guard):
    """Reuse a completed, checksummed arm or write its arrays atomically."""
    path = OUT / f"{name}-vectors.npz"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        require(read(receipt) == {"sha256": sha256(path)}, f"Cached {name} vector hash changed")
        with np.load(path, allow_pickle=False) as arrays:
            result = tuple(arrays[k] for k in ("slots", "activity", "queries"))
        require([a.shape for a in result] == [(len(docs), 8, 384), (len(docs), 8), (len(ids), 384)]
                and all(a.dtype == np.float32 and np.isfinite(a).all() for a in result), "Bad cached tensor shape or dtype")
        progress(f"{name}_cache_verified", len(docs) + len(ids), len(docs) + len(ids))
        return result

    model = models(name, config["reference_resolved"], device)
    slots = np.empty((len(docs), 8, 384), dtype=np.float32)
    activity = np.empty((len(docs), 8), dtype=np.float32)
    vectors = np.empty((len(ids), 384), dtype=np.float32)
    with torch.inference_mode():
        progress(f"{name}_contexts", 0, len(docs))
        cursor = 0
        for chunk in batches(docs, config["document_batch_size"]):
            guard()
            tokens, mask = tokenize([split.contexts[k].text for k in chunk], tokenizer, config["ape_token_limit"], device)
            encoded, logits = model(tokens, mask)
            stop = cursor + len(chunk)
            slots[cursor:stop] = encoded.cpu().numpy()
            activity[cursor:stop] = logits.sigmoid().cpu().numpy()
            cursor = stop
            if cursor % 64 == 0 or cursor == len(docs):
                progress(f"{name}_contexts", cursor, len(docs))
        progress(f"{name}_queries", 0, len(ids))
        cursor = 0
        for chunk in batches(ids, config["query_batch_size"]):
            guard()
            tokens, mask = tokenize([split.queries[k].text for k in chunk], tokenizer, config["ape_token_limit"], device)
            stop = cursor + len(chunk)
            vectors[cursor:stop] = normalize(read_query(model, tokens, mask, config["query_slot_index"]), dim=-1).cpu().numpy()
            cursor = stop
            if cursor % 64 == 0 or cursor == len(ids):
                progress(f"{name}_queries", cursor, len(ids))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    require(all(np.isfinite(a).all() for a in (slots, activity, vectors)), "Invalid extracted tensors")
    guard(slots.nbytes + activity.nbytes + vectors.nbytes + 2**20)
    with NamedTemporaryFile(dir=OUT, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, slots=slots, activity=activity, queries=vectors)
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    atomic_json(receipt, {"sha256": sha256(path)})
    return slots, activity, vectors


def slot_sets(activity, threshold):
    best = sorted(range(len(activity)), key=lambda index: (-activity[index], index))
    natural = [i for i, value in enumerate(activity) if value > threshold] or best[:1]
    return {"natural": natural, "top_five": sorted(best[:5])}


def match_context(propositions, slots, teacher, selected):
    vectors = slots[selected]
    similarity = teacher @ vectors.T
    mapping = {}
    diagnostics = {}
    for ref, slot in assignment(similarity):
        pid = propositions[ref][0]
        value = float(similarity[ref, slot])
        competitors = np.concatenate((np.delete(similarity[ref], slot), np.delete(similarity[:, slot], ref)))
        margin = value - float(competitors.max()) if competitors.size else None
        mapping[pid] = selected[slot]
        diagnostics[pid] = {"cosine": value, "mutual_margin": margin}
    cosines = (vectors @ vectors.T)[np.triu_indices(len(selected), 1)]
    return {"slots": selected, "mapping": mapping, "matches": diagnostics,
            "mean_off_diagonal_cosine": float(cosines.mean()) if cosines.size else None,
            "max_off_diagonal_cosine": float(cosines.max()) if cosines.size else None}


def normalized_text(text):
    return re.sub(r"\W+", " ", text.casefold()).strip()


def supervision(query, props, teacher, matches, ranked):
    mapping = matches["mapping"]
    protected = set().union(*map(set, query.alternatives))
    complete = any(set(alt) <= mapping.keys() for alt in query.alternatives)
    candidates = mapping.keys() - protected
    positions = {pid: i for i, (pid, _) in enumerate(props)}
    normalized = {pid: normalized_text(text) for pid, text in props}
    order = {slot: i for i, slot in enumerate(ranked)}
    support_ranks = [order[mapping[pid]] for pid in protected & mapping.keys()]
    flags = {}
    for pid in sorted(candidates):
        reasons = []
        if any(normalized[pid] == normalized[p] or teacher[positions[pid]] @ teacher[positions[p]] >= .90 for p in protected):
            reasons.append("duplicate_or_teacher_cosine_at_least_0.90")
        margin = matches["matches"][pid]["mutual_margin"]
        if margin is None or margin <= 0:
            reasons.append("uncertain_match")
        if support_ranks and order[mapping[pid]] <= max(support_ranks):
            reasons.append("plausible_omitted_support_by_rank")
        flags[pid] = reasons
    return {"fully_mappable": complete, "raw_negative_upper_bound": complete and bool(candidates),
            "screened_negative_upper_bound": complete and any(not reasons for reasons in flags.values()),
            "verified_defensible_negative": False, "candidate_flags": flags}


def score_arm(name, docs, ids, split, arrays, means, threshold, guard):
    embeddings, activities, queries = arrays
    normalized = normalize(torch.from_numpy(embeddings), dim=-1).numpy()
    contexts, teachers = {}, {}
    progress(f"{name}_matching", 0, len(docs))
    for index, key in enumerate(docs):
        props = split.contexts[key].propositions
        teacher = normalize(torch.from_numpy(np.stack([means[text] for _, text in props])), dim=-1).numpy()
        teachers[key] = teacher
        selected = slot_sets(activities[index], threshold)
        matches = {budget: match_context(props, normalized[index], teacher, slots) for budget, slots in selected.items()}
        a, b = (matches[k]["mapping"] for k in BUDGETS)
        shared = a.keys() & b.keys()
        contexts[key] = {"target_count": len(props), "budget": matches,
                         "top_five_inactive": len(set(selected["top_five"]) - set(selected["natural"])),
                         "top_five_at_or_below_threshold": sum(float(activities[index, i]) <= threshold
                                                              for i in selected["top_five"]),
                         "natural_fallback": not bool((activities[index] > threshold).any()),
                         "shared_mapped_propositions": len(shared),
                         "same_slot_among_shared": sum(a[p] == b[p] for p in shared)}
        if (index + 1) % 128 == 0 or index + 1 == len(docs):
            guard()
            progress(f"{name}_matching", index + 1, len(docs))
    indices = {key: i for i, key in enumerate(docs)}
    by_query = {}
    progress(f"{name}_ranking", 0, len(ids))
    for index, key in enumerate(ids):
        q = split.queries[key]
        props = split.contexts[q.context_id].propositions
        slots = normalized[indices[q.context_id]]
        scores = {}
        for budget, match in contexts[q.context_id]["budget"].items():
            active = match["slots"]
            ranked = candidate_ranks(slots[active] @ queries[index], active)
            scores[budget] = {
                "ranked_slot_ids": ranked,
                "metrics": support_metrics(q.alternatives, match["mapping"], ranked,
                                           SUCCESS_KS)["best_sufficient_set_per_metric"],
                "supervision": supervision(q, props, teachers[q.context_id], match, ranked),
            }
        by_query[key] = scores
        if (index + 1) % 128 == 0 or index + 1 == len(ids):
            guard()
            progress(f"{name}_ranking", index + 1, len(ids))
    return contexts, by_query


def mean(values):
    values = [value for value in values if value is not None]
    return {"count": len(values), "mean": sum(values) / len(values) if values else None}


def aggregate_queries(split, outputs):
    groups = defaultdict(list)
    for qid, q in split.queries.items():
        stratum = split.contexts[q.context_id].target_stratum
        for group in ("all", q.support_class, q.source, f"{q.source}/{q.support_class}", f"targets/{stratum}"):
            groups[group].append(qid)
    summary = {}
    for group, keys in sorted(groups.items()):
        selected = [k for k in keys if k in outputs["pretrained"]]
        summary[group] = {"all_queries": len(keys),
                          "explicit_support_queries": sum(bool(split.queries[k].alternatives) for k in keys),
                          "scored_queries": len(selected),
                          "scored_contexts": len({split.queries[k].context_id for k in selected}), "arms": {}}
        if not selected:
            continue
        arms = summary[group]["arms"]
        for name in ARMS:
            for budget in BUDGETS:
                rows = [outputs[name][k][budget] for k in selected]
                metrics = [p["metrics"] for p in rows]
                arms[f"{name}/{budget}"] = {
                    "means": {key: mean([m[key] for m in metrics])["mean"]
                              for key in metrics[0] if key != "completion_rank"},
                    "coverage_counts": {
                        "complete": sum(m["mapped_support_coverage"] == 1 for m in metrics),
                        "partial": sum(0 < m["mapped_support_coverage"] < 1 for m in metrics),
                        "none": sum(m["mapped_support_coverage"] == 0 for m in metrics),
                    },
                    "supervision": {key: sum(p["supervision"][key] for p in rows) for key in (
                        "fully_mappable", "raw_negative_upper_bound", "screened_negative_upper_bound",
                        "verified_defensible_negative",
                    )},
                    "candidate_flag_counts": counter_rows(
                        reason for row in rows for reasons in row["supervision"]["candidate_flags"].values()
                        for reason in reasons),
                }
        summary[group]["finetuned_minus_pretrained_pp"] = {
            budget: {key: 100 * (value - arms[f"pretrained/{budget}"]["means"][key])
                     for key, value in arms[f"finetuned/{budget}"]["means"].items()}
            for budget in BUDGETS}
    return summary


def aggregate_contexts(contexts):
    result = {}
    for name in ARMS:
        rows = list(contexts[name].values())
        result[name] = {
            "contexts": len(rows),
            "natural_counts": {str(k): v for k, v in Counter(len(r["budget"]["natural"]["slots"]) for r in rows).items()},
            "top_five_admits_inactive_contexts": sum(r["top_five_inactive"] > 0 for r in rows),
            "top_five_admits_inactive_slots": sum(r["top_five_inactive"] for r in rows),
            "top_five_slots_at_or_below_activity_threshold": sum(r["top_five_at_or_below_threshold"] for r in rows),
            "natural_fallback_contexts": sum(r["natural_fallback"] for r in rows),
            "same_slot_among_shared": sum(r["same_slot_among_shared"] for r in rows),
            "shared_mapped_propositions": sum(r["shared_mapped_propositions"] for r in rows),
            "budgets": {},
        }
        for budget in BUDGETS:
            values = [r["budget"][budget] for r in rows]
            pairs = [p for r in values for p in r["matches"].values()]
            result[name]["budgets"][budget] = {
                "matched_cosine": mean([p["cosine"] for p in pairs]),
                "mutual_margin": mean([p["mutual_margin"] for p in pairs]),
                "context_mean_off_diagonal_cosine": mean([r["mean_off_diagonal_cosine"] for r in values]),
                "context_max_off_diagonal_cosine": mean([r["max_off_diagonal_cosine"] for r in values]),
            }
    return result


def report(result):
    cohort = result["query_summary"]
    total = cohort["all"]
    manifest = result["cohort"]
    lines = [
        "# Development slot capacity at natural and shared budgets", "",
        f"Compared pretrained APE and epoch 4 on {total['scored_queries']:,} eligible validation queries "
        f"in {total['scored_contexts']:,} contexts. The frozen split contains {total['all_queries']:,} "
        f"queries, of which {total['explicit_support_queries']:,} have explicit Terra support. The cohort "
        "included every query eligible under the existing validation rule and was fixed before inference. "
        "Both arms use the literal query prefix and decoder slot 0.", "",
        "Five slots were selected by descending document activity probability with decoder-index ties. "
        "Each selection was rematched to the same frozen references. Natural selection retained the original "
        "threshold and fallback. The equal-budget comparison fixes slot count while allowing slot identity, "
        "alignment and query scores to differ.", "",
        "| Budget | Queries | Pretrained complete / partial / none | Epoch 4 complete / partial / none | Δ mapped coverage pp | Δ first-support MRR pp | Δ Success@1 / @3 / @5 pp |",
        "| --- | ---: | --- | --- | ---: | ---: | --- |",
    ]
    for budget in BUDGETS:
        arms = [total["arms"][f"{name}/{budget}"]["coverage_counts"] for name in ARMS]
        counts = [" / ".join(f"{r[k]:,}" for k in ("complete", "partial", "none")) for r in arms]
        delta = total["finetuned_minus_pretrained_pp"][budget]
        success = " / ".join(f"{delta[f'all_required_Success@{k}']:+.2f}" for k in (1, 3, 5))
        lines.append(f"| {budget} | {total['scored_queries']:,} | {' | '.join(counts)} | "
                     f"{delta['mapped_support_coverage']:+.2f} | {delta['first_support_reciprocal_rank']:+.2f} | {success} |")
    lines += ["", "## Alignment and slot similarity", "",
              "Mutual margin is the matched cosine minus the strongest competing reference for that slot or "
              "competing slot for that reference. Stability counts identical slot IDs among propositions mapped "
              "under both budgets within each checkpoint.", "",
              "| Checkpoint | Contexts admitting inactive slots | Admission slots | Stable / shared assignments | Matched cosine at five | Mutual margin at five | Mean within-context off-diagonal cosine at five |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, row in result["context_summary"].items():
        stats = row["budgets"]["top_five"]
        lines.append(f"| {name} | {row['top_five_admits_inactive_contexts']:,}/{row['contexts']:,} | "
                     f"{row['top_five_admits_inactive_slots']:,} | "
                     f"{row['same_slot_among_shared']:,}/{row['shared_mapped_propositions']:,} | "
                     f"{stats['matched_cosine']['mean']:.4f} | {stats['mutual_margin']['mean']:.4f} | "
                     f"{stats['context_mean_off_diagonal_cosine']['mean']:.4f} |")
    lines += ["", "## Supervision attrition at five slots", "",
              "Every mapped member of any recorded alternative was protected, including partial matches. "
              "Flags screen out nonpositive or undefined mutual margins, normalized-text duplicates or teacher "
              "cosine ≥0.90 to any recorded support, and candidates that rank as high as a recorded support. "
              "These are exploratory exclusion flags. Unflagged slots remain unverified. The available annotations "
              "do not establish proposition-level irrelevance, so no defensible negatives were verified.", "",
              "| Source and support | Explicit support | Eligible | Checkpoint | Complete alternative | Raw upper bound with a negative | Screened upper bound with a negative | Verified negatives |",
              "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for group in ("all", "nq/single_support", "nq/multi_support", "squad/single_support", "squad/multi_support"):
        row = cohort[group]
        for name in ARMS:
            stage = row["arms"][f"{name}/top_five"]["supervision"]
            lines.append(f"| {group} | {row['explicit_support_queries']:,} | {row['scored_queries']:,} | {name} | "
                         f"{stage['fully_mappable']:,} | {stage['raw_negative_upper_bound']:,} | "
                         f"{stage['screened_negative_upper_bound']:,} | {stage['verified_defensible_negative']} |")
    delta = total["finetuned_minus_pretrained_pp"]["top_five"]
    natural = total["finetuned_minus_pretrained_pp"]["natural"]
    lines += ["", "## Interpretation", "",
              f"Mapped coverage changed by {natural['mapped_support_coverage']:+.2f} pp at natural cardinality and "
              f"{delta['mapped_support_coverage']:+.2f} pp at five. The five-slot result measures a checkpoint "
              "difference under a common cardinality and activity-selection rule. It cannot isolate a causal "
              "effect of capacity or certify semantic faithfulness. Matched cosine and within-context similarity "
              "describe teacher-space alignment and redundancy. Generated proposition counts are silver metadata.", "",
              "Workstream B can use the verified mappability rates to estimate attrition and compare assignment "
              "policies. Negative eligibility still requires evidence of irrelevance and review for omitted "
              "alternative supports. The diagnostic flags do not select a training loss or threshold.", "",
              f"Run on {manifest['device']} using FP32 with TF32 disabled. See [cohort.json](cohort.json), "
              "[results.json](results.json) and [verification.json](verification.json) for membership, metrics, "
              "resources and hashes. Held-out evidence and the audit store were hashed solely for integrity.", "",
              "From the scientific repository root:", "", "```bash", manifest["command"], "```", ""]
    return "\n".join(lines)


def run(device_name, stopped):
    progress("preflight")
    config, device, folder, teacher, tokenizer, data, hashes, receipt = load_config(device_name)
    before = protected_hashes()
    guard_resources, measure = resource_guard(OUT, OUT, device, config)

    def guard(upcoming_bytes=0):
        if stopped():
            raise InterruptedError("Stop requested")
        guard_resources(upcoming_bytes)

    split, _ = read_split(data, "validation", tokenizer, tokenizer, config)
    ids, docs, dispositions, strata = select_cohort(split)
    prop_count = sum(len(split.contexts[k].propositions) for k in docs)
    estimated_bytes = 2 * (len(docs) * 8 * 385 + len(ids) * 384) * 4 + prop_count * (384 * 4 + 264) + 128 * 2**20
    guard(estimated_bytes)
    manifest = {
        "split": "validation", "cohort_rule": "All queries with finetuning.validation_reason == eligible; sort IDs.",
        "seed": config["seed"], "sampling": "None", "query_ids": ids, "context_hashes": docs,
        "strata": strata, "dispositions": counter_rows(dispositions.values()),
        "input_sha256": hashes, "implementation_sha256": sha256(Path(__file__)),
        "model_identities": {"pretrained": config["reference_resolved"], "finetuned": receipt},
        "teacher": {**teacher, "device": device_name, "batch_size": config["teacher_batch_size"]},
        "document_batch_size": config["document_batch_size"], "query_batch_size": config["query_batch_size"],
        "tokenization": {"ape_limit": 128, "teacher_limit": config["teacher_token_limit"],
                         "truncation": False, "special_tokens": True},
        "query": {"prefix": config["query_prefix"], "slot": config["query_slot_index"]},
        "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": "float32", "tf32": False, "storage_allowance_bytes": estimated_bytes,
        "limits": {k: config[k] for k in ("host_memory_bytes", "cuda_reserved_bytes", "new_output_bytes", "free_disk_reserve_bytes")},
        "command": COMMAND.replace("--device cuda", f"--device {device_name}"),
    }
    locked_json(OUT / "cohort.json", manifest)
    progress("cohort_frozen", len(ids), len(ids), contexts=len(docs), storage_allowance_bytes=estimated_bytes)
    texts = [text for key in docs for _, text in split.contexts[key].propositions]
    teacher_path = OUT / "teacher-mean.npz"
    teacher_model, _ = load_frozen_teacher(str(folder), device) if not teacher_path.exists() else (None, None)

    def teacher_progress(**kw):
        if kw.get("force") or kw.get("cache_processed", 0) % 512 == 0:
            progress("teacher", kw.get("cache_processed"), kw.get("cache_total", len(set(texts))),
                     cache_reused=kw.get("cache_reused", False))

    targets = teacher_targets(teacher_path, manifest["teacher"], texts, teacher_model, tokenizer,
                              config["teacher_batch_size"], device, guard, teacher_progress)
    del teacher_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    contexts, queries = {}, {}
    threshold = config["reference_resolved"]["activity_threshold"]
    for name in ARMS:
        vectors = extract(name, docs, ids, split, config, tokenizer, device, guard)
        contexts[name], queries[name] = score_arm(name, docs, ids, split, vectors, targets, threshold, guard)
        del vectors
    require(all(list(queries[name]) == ids and list(contexts[name]) == docs for name in ARMS),
            "Arm coverage differs from cohort")
    progress("verify_and_write")
    require(protected_hashes() == before and source_hashes(map(Path, hashes)) == hashes, "Protected evidence changed")
    result = {"cohort": manifest, "query_summary": aggregate_queries(split, queries),
              "context_summary": aggregate_contexts(contexts), "context_results": contexts, "query_results": queries}
    guard()
    atomic_json(OUT / "results.json", result)
    (OUT / "report.md.tmp").write_text(report(result))
    (OUT / "report.md.tmp").replace(OUT / "report.md")
    guard()
    artifact_names = ["cohort.json", "results.json", "report.md", "teacher-mean.npz",
                      *(f"{name}-vectors.{ext}" for name in ARMS for ext in ("json", "npz"))]
    artifacts = source_hashes(OUT / name for name in artifact_names)
    atomic_json(OUT / "verification.json", {
        "queries": len(ids), "contexts": len(docs), "protected_sha256": before, "protected_unchanged": True,
        "output_sha256": artifacts, "resources": measure(),
        "artifact_bytes": sum(Path(path).stat().st_size for path in artifacts),
    })
    progress("finished", len(ids), len(ids), state="COMPLETE", contexts=len(docs), resources=measure())


def verify():
    receipt = read(OUT / "verification.json")
    require(source_hashes(map(Path, receipt["output_sha256"])) == receipt["output_sha256"], "Output hash differs")
    from ape_retrieval.benchmarks.comparison_report import COMPARISON, public_page

    for filename, expected in receipt["protected_sha256"].items():
        path = Path(filename)
        if path.parent == Path("docs/results") and sha256(path) != expected:
            # At execution, these pages presented the earlier frozen CLS comparison.
            historic = public_page((COMPARISON / path.name).read_text()).encode()
            actual = hashlib.sha256(historic).hexdigest()
        else:
            actual = sha256(path)
        if path.name == "review-v1.json" and actual != expected:
            # The independent human audit continued after this diagnostic.
            human = read(COMPARISON / "supportqa-human-v2/bootstrap-plan.json")
            require(actual == human["input_sha256"][filename], "Completed audit identity differs")
            print("Audit progressed after diagnostic execution. Verified the retained completed audit hash.")
        elif path.parent == COMPARISON and path.name in ("metrics.csv", "report.md") and actual != expected:
            successor = read(COMPARISON / "slot-ranking-exploratory-heldout-v1/protocol.json")
            require(actual == successor["preserved_report_sha256"][path.name], "Updated comparison identity differs")
            print(f"Verified the later frozen version of {path.name}.")
        else:
            require(actual == expected, f"Protected evidence hash differs: {path}")
    result = read(OUT / "results.json")
    cohort = read(OUT / "cohort.json")
    require(result["cohort"] == cohort
            and all(len(result["query_results"][arm]) == receipt["queries"]
                    and list(result["query_results"][arm]) == cohort["query_ids"]
                    and list(result["context_results"][arm]) == cohort["context_hashes"] for arm in ARMS),
            "Development result coverage differs")
    require((OUT / "report.md").read_text() == report(result), "Report differs from results")
    print(f"Verified {receipt['queries']:,} queries, {receipt['contexts']:,} contexts and protected hashes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify()
        return
    OUT.mkdir(exist_ok=True)
    requested_stop = False

    def stop(*_):
        nonlocal requested_stop
        requested_stop = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (OUT / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (OUT / "worker.pid").write_text(f"{os.getpid()}\n")
        try:
            run(args.device, lambda: requested_stop)
        except InterruptedError:
            status = read(OUT / "progress.json")
            progress(status["stage"], status["processed"], status["total"], state="STOPPED")
        except Exception as error:
            status = read(OUT / "progress.json")
            progress(status["stage"], status["processed"], status["total"], state="FAILED",
                     error=f"{type(error).__name__}: {error}")
            raise
        finally:
            (OUT / "worker.pid").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
