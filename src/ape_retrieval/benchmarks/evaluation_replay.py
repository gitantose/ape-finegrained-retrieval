"""Verify saved APE arms, corrected SupportQA cohorts, and baseline evidence."""

import hashlib
import math
from pathlib import Path

from ape_retrieval.benchmarks.ape_reference import (
    LABELS, PROVENANCE, ROOT, SPLITS, document_inputs, read, reference_path,
    require, saved_rows, replay_document_metrics,
)
from ape_retrieval.benchmarks.comparison_report import (
    METRICS, MODELS, document_rows, hash_input, rank_metrics, silver_rows, summarize,
)
from ape_retrieval.benchmarks.data import json_lines
from ape_retrieval.benchmarks.metrics import SUCCESS_KS
from ape_retrieval.benchmarks.receipts import historical_metric
from ape_retrieval.propsearch import sha256
from ape_retrieval.supportqa.diagnostics import support_metrics

PRIOR = ROOT / "comparison/slot-ranking-heldout-v1"
PREPARED = Path("data/benchmarks/supportqa/prepared")
REFERENCE = PROVENANCE / "matched-preflight.json"
PRIOR_CANDIDATES = ("hinge", "listwise", "preservation")
CLS_HINGE = ("sequential", "joint")
EXPLORATORY = ("hinge_listwise", "slot_bce")
EXPLORATORY_OUTPUT = PRIOR.with_name("slot-ranking-exploratory-heldout-v1")
CLS_HINGE_OUTPUT = PRIOR.with_name("slot-ranking-cls-hinge-heldout-v1")
INTERFACES = {"native": "Native multi-slot", "fixed": "Prefixed fixed-slot"}
SUPPORT_CLASSES = ("single_support", "multi_support")
COVERAGE = "Mapped coverage"
REVERSE_OUTPUT = PRIOR.with_name("slot-ranking-hinge-cls-heldout-v1")


def exact_exclusions(queries, documents):
    return [q["query_id"] for q in queries if documents[q["document_id"]] in q["answers"]]


def support_cohort(agreement, labels):
    docs = {}
    for doc in json_lines(PREPARED / "documents.jsonl"):
        require(hashlib.sha256(doc["document"].encode()).hexdigest() == doc["context_sha256"],
                "Frozen source context text differs from its hash")
        docs[doc["document_id"]] = doc["document"]
    queries = list(json_lines(PREPARED / "queries.jsonl"))
    ids = [q["query_id"] for q in queries]
    require(len(ids) == len(set(ids)) == 10142, "Unexpected canonical SupportQA population")
    excluded = exact_exclusions(queries, docs)
    original = read(reference_path("supportqa") / "results.json")["query_ids"]
    original_high = {qid for name in SUPPORT_CLASSES
                     for qid in agreement["groups"][f"high_agreement/{name}"]["query_ids"]}
    require((len(excluded), len(set(excluded) & set(original)), len(set(excluded) & original_high))
            == (15, 6, 4), "Unexpected reference_equals_context exclusion counts")
    dropped = set(excluded)
    primary = [qid for qid in original if qid not in dropped]
    high = [qid for qid in primary if qid in original_high]
    groups = {}
    for population, members in (("primary", primary), ("high_agreement", high)):
        groups[population] = members
        for support_class in SUPPORT_CLASSES:
            groups[f"{population}/{support_class}"] = [
                qid for qid in members if labels[qid]["support_type"] == support_class]
    return {"version": 1, "rule": "reference_equals_context",
            "comparison": "Exact Unicode string equality between any native answer and the original source context; no normalization.",
            "canonical_queries": len(ids), "corrected_dataset_queries": len(ids) - len(excluded),
            "excluded_query_ids": excluded,
            "excluded_primary_query_ids": [qid for qid in original if qid in dropped],
            "excluded_high_agreement_query_ids": [qid for qid in original if qid in dropped and qid in original_high],
            "primary_query_ids": primary, "high_agreement_query_ids": high, "groups": groups,
            "denominators": {group: len(members) for group, members in groups.items()},
            "sources": {**agreement["sources"], "queries_sha256": sha256(PREPARED / "queries.jsonl"),
                        "documents_sha256": sha256(PREPARED / "documents.jsonl")}}


def support_summary(rows, cohort, labels, decompositions):
    ids = cohort["primary_query_ids"] + cohort.get("additional_human_query_ids", [])
    require([row["query_id"] for row in rows] == ids, "Corrected SupportQA rank order or coverage differs")
    values, contexts = {}, {}
    silver_ids = set(cohort["primary_query_ids"])
    for row in rows:
        qid, context = row["query_id"], row["document_id"]
        mapping, slots, ranked = row["mapping"], row["active_slots"], row["ranked_slots"]
        require(context == labels[qid]["document_id"] and 1 <= slots <= 8 and sorted(ranked) == list(range(slots))
                and mapping.keys() <= decompositions[context][1] and set(mapping.values()) <= set(ranked)
                and len(set(mapping.values())) == len(mapping), f"Invalid SupportQA support map or ranks: {qid}")
        require(contexts.setdefault(context, (mapping, slots)) == (mapping, slots), "Inconsistent context mappings")
        if qid not in silver_ids:
            continue
        result = support_metrics(labels[qid]["support_sets"], mapping, ranked, SUCCESS_KS)
        metrics = result["best_sufficient_set_per_metric"]
        values[qid] = {key: metrics[key] for key in metrics if key != "completion_rank"}
    groups = {name: {"queries": len(qids), "metrics": {
        key: math.fsum(values[qid][key] for qid in qids) / len(qids) for key in next(iter(values.values()))}}
        for name, qids in cohort["groups"].items()}
    return groups, contexts


def dense_support(cohort, inputs):
    references = {}
    base = ROOT / "SupportQA/models"
    receipt = historical_metric(base / "BGE-small/metrics.json")
    prior = read(receipt)
    require(set(cohort["primary_query_ids"]) == set(prior["common_eligible_query_ids"]) -
            set(cohort["excluded_query_ids"]), "Baseline and corrected APE SupportQA populations differ")
    for model, info in prior["predictions"].items():
        path = base / MODELS[model] / f"{model}-predictions.jsonl.gz"
        hash_input(path, inputs, info["sha256"])
        target = set(cohort["primary_query_ids"])
        values = {}
        for row in json_lines(path):
            qid = row["query_id"]
            if qid in target:
                metrics = row["metrics"]
                require(qid not in values and metrics is not None, f"Missing or duplicate baseline prediction: {model}/{qid}")
                alternatives = metrics["alternatives"]
                values[qid] = {**rank_metrics([a["ranks"] for a in alternatives], support=True),
                               COVERAGE: metrics["best_sufficient_set_per_metric"]["mapped_support_coverage"]}
        require(set(values) == target, f"Baseline coverage differs: {model}")
        references[MODELS[model]] = {group: {"queries": len(qids), "metrics": summarize([values[qid] for qid in qids])["metrics"]}
                                     for group, qids in cohort["groups"].items()}
    return references


def normalize_support(row):
    fields = {"first_support_reciprocal_rank": "MRR", "mapped_support_coverage": COVERAGE}
    return {"queries": row["queries"], "metrics": {fields.get(key, key.removeprefix("all_required_")): value
                                                 for key, value in row["metrics"].items()}}


def frozen_references(agreement, labels, decompositions, ranks, cohort):
    inputs = {}
    document_baselines = [row for row in document_rows(inputs) if row["cohort"] ==
                          SPLITS[row["benchmark"].lower()]]
    # Replay archived silver metrics before deriving new, same-population scores.
    for _ in silver_rows(inputs):
        pass
    baselines = dense_support(cohort, inputs)
    support = {}
    eligible = set(cohort["primary_query_ids"])
    for arm, rows in ranks.items():
        filtered = [row for row in rows if row["query_id"] in eligible]
        groups, _ = support_summary(filtered, cohort, labels, decompositions)
        support[arm] = {key: normalize_support(row) for key, row in groups.items()}
    document = {name: {arm: row["groups"]["canonical"] for arm, row in
                       read(reference_path(name) / "results.json")["configuration"].items()} for name in SPLITS}
    return {"document": document, "supportqa": support, "historical_documents": document_baselines,
            "historical_supportqa": baselines, "rank_inputs_sha256": inputs,
            "agreement_inputs_sha256": agreement["sources"]}


def verify_protocol(protocol, output):
    require(protocol["reference_protocol_sha256"] == sha256(REFERENCE)
            and protocol["reference_receipt_sha256"] == sha256(PROVENANCE / "reference.json")
            and protocol["supportqa_cohort_sha256"] == sha256(output / "supportqa-cohort.json")
            and protocol["references_sha256"] == sha256(output / "references.json"), "Held-out protocol inputs changed")
    for filename, digest in protocol.get("prior_artifacts_sha256", {}).items():
        path = Path(filename)
        if path.is_absolute():
            # Historical receipts recorded the source checkout's absolute path.
            require("src" in path.parts, f"Unexpected absolute receipt path: {filename}")
            path = Path(*path.parts[path.parts.index("src"):])
            if path.parent == Path("src/ape_retrieval/benchmarks") and path.name in {
                    "human_grounded.py", "ranking_exploratory.py"}:
                path = output.parent / "provenance/source" / f"{path.name}.txt"
        require(sha256(path) == digest, f"Prior comparison artifact changed: {filename}")
    for filename, digest in protocol["preserved_report_sha256"].items():
        require(sha256(output.parent / filename) == digest, f"Original report changed: {filename}")


def checked_arm(path, name, interface, protocol, cohort, labels, decompositions, inputs=None):
    rows = saved_rows(path / "ranks")
    if name == "supportqa":
        groups, contexts = support_summary(rows, cohort, labels, decompositions)
        return groups, contexts
    if inputs is None:
        inputs = document_inputs(name, protocol["evaluation"][name]["processed_manifest_sha256"])
    flagged = set(read(REFERENCE)["overlap_query_ids"].get(name, []))
    return replay_document_metrics(name, rows, inputs, interface, flagged), None


def verify_arm(path, label, name, interface, protocol, cohort, labels, decompositions, inputs=None,
               *, protocol_path):
    metrics, contexts = checked_arm(path, name, interface, protocol, cohort, labels, decompositions, inputs)
    receipt = read(path / "receipt.json")
    require(receipt["protocol_sha256"] == sha256(protocol_path) and receipt["checkpoint"] == protocol["checkpoints"][label]
            and (receipt["benchmark"], receipt["interface"]) == (name, interface), "Saved arm protocol differs")
    for filename, digest in receipt["files_sha256"].items():
        require(sha256(path / filename) == digest, f"Saved artifact changed: {path / filename}")
    require(metrics == read(path / "metrics.json"), f"Saved metric replay differs: {path}")
    return metrics, contexts, receipt["corpus_embedding_progress_sha256"]


def signed_pp(value):
    return "0.00" if value == 0 else f"{value:+.2f}"
