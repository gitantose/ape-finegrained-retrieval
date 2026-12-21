"""Verify the frozen four-arm APE reference from canonical datasets and ranks."""

from collections import defaultdict
import json
from pathlib import Path

import pyarrow.parquet as pq

from ape_retrieval.benchmarks.data import json_lines
from ape_retrieval.benchmarks.metrics import SUCCESS_KS, aggregate_metrics
from ape_retrieval.benchmarks.scoring import RULES
from ape_retrieval.benchmarks.receipts import saved_rows
from ape_retrieval.propsearch import sha256
from ape_retrieval.checkpoints import checkpoint_path

ROOT = Path("runs/retrieval-benchmarks")
PROVENANCE = ROOT / "comparison/provenance"
CHECKPOINT = Path("models/ape-finetuned/cls")
TRAIN = Path("runs/fine-tuning")
SPLITS = {"nq": "test", "squad": "validation", "propsearch": "train"}
LABELS = {"nq": "NQ", "squad": "SQuAD", "propsearch": "PROPSEARCH", "supportqa": "SupportQA"}
ARMS = {f"{model}/{interface}" for model in ("pretrained", "finetuned") for interface in ("native", "fixed")}


def reference_path(name):
    model = "models/APE" if name == "supportqa" else "APE"
    return ROOT / LABELS[name] / model / "reference"

def read(path):
    return json.loads(Path(path).read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_document_rows(rows, queries, candidates, name, rules=RULES):
    require([r["query_id"] for r in rows] == [q["query_id"] for q in queries],
            f"{name} rank coverage/order differs")
    for row, query in zip(rows, queries, strict=True):
        require(row["split"] == query["split"] == SPLITS[name], "Rank split changed")
        require(set(row["aggregations"]) == set(rules), "Applicable scoring rule missing")
        for ranking in row["aggregations"].values():
            ranks = ranking["positive_ranks"]
            top = ranking["top_ids"]
            if not query["positive_ids"]:
                require(not ranks, "Ineligible query has positive ranks")
                continue
            require(len(ranks) == len(query["positive_ids"]) == len(set(ranks))
                    and all(type(rank) is int and 1 <= rank <= len(candidates) for rank in ranks)
                    and len(top) >= min(8, len(candidates)) and len(top) == len(set(top)) and set(top) <= candidates,
                    f"Malformed saved ranks: {row['query_id']}")
            for positive, rank in zip(query["positive_ids"], ranks, strict=True):
                require(top[rank-1] == positive if rank <= len(top) else positive not in top,
                        f"Positive rank differs from saved top-K: {row['query_id']}")


def document_summary(groups):
    return {group: {rule: aggregate_metrics([r["aggregations"][rule] for r in records], SUCCESS_KS,
                                            success_ks=SUCCESS_KS) for rule in RULES}
            for group, records in groups.items()}


def summarize_documents(name, rows, flagged):
    groups = {"canonical": rows}
    if name in ("nq", "squad"):
        groups["excluding_saved_train_overlap"] = [r for r in rows if r["query_id"] not in flagged]
    if name == "propsearch":
        sizes = pq.read_table(next(Path("data/benchmarks/propsearch/raw/source_sentences").glob("*.parquet")),
                              columns=["id", "n_atoms"]).to_pylist()
        raw = pq.read_table(next(Path("data/benchmarks/propsearch/raw/queries").glob("*.parquet")),
                            columns=["id", "sentence_id"]).to_pylist()
        by_doc = {row["id"]: row["n_atoms"] for row in sizes}
        by_query = {f"train:{row['id']}": by_doc[row["sentence_id"]] for row in raw}
        strata = defaultdict(list)
        for row in rows:
            strata[f"source_proposition_count/{by_query[row['query_id']]}"].append(row)
        groups.update(sorted(strata.items()))
    return document_summary(groups)


def replay_document_metrics(name, rows, inputs, interface, flagged):
    """Check the official population and apply the shared document metric grid."""
    corpus, queries = inputs
    verify_document_rows(rows, queries, {key for key, _ in corpus}, name)
    if interface == "fixed":
        require(all(row["aggregations"]["HA"] == row["aggregations"]["H2P"] for row in rows),
                "Fixed-slot HA and H2P rank parity failed")
    return summarize_documents(name, rows, flagged)


def prepared_benchmark(name, expected):
    root = Path("data/benchmarks") / name / "prepared"
    matches = [path for path in root.glob("*/manifest.json") if sha256(path) == expected]
    require(len(matches) == 1, f"Supply the frozen {name} manifest ({expected}) under {root}")
    manifest = matches[0]
    for filename, digest in read(manifest)["files"].items():
        require(sha256(manifest.with_name(filename)) == digest, f"Processed input changed: {filename}")
    return manifest.parent


def document_inputs(name, expected):
    path = prepared_benchmark(name, expected)
    corpus = [(row["document_id"], row["text"]) for row in json_lines(path / "corpus.jsonl")]
    queries = [row for row in json_lines(path / "queries.jsonl") if row["split"] == SPLITS[name]]
    return corpus, queries


def verify_checkpoint():
    receipt = read(CHECKPOINT / "reference-manifest.json")
    preflight = read(PROVENANCE / "matched-preflight.json")
    require(sha256(CHECKPOINT / "model.safetensors") == receipt["weight_sha256"] == preflight["model_sha256"]
            and sha256(CHECKPOINT / "config.json") == receipt["model_config_sha256"] == preflight["config_sha256"],
            "Epoch-4 checkpoint identity differs")
    for key, name, pin in (("training_configuration", "configuration.json", "training_config_sha256"),
                           ("selection_receipt", "status.json", "selection_status_sha256")):
        require(receipt[key]["path"] == str(TRAIN / name)
                and sha256(TRAIN / name) == receipt[key]["sha256"] == preflight[pin],
                f"Training evidence changed: {name}")
    scores = [item["validation"]["primary"] for item in read(TRAIN / "status.json")["epochs"]]
    require(scores == preflight["selection_scores"] and scores.index(max(scores)) == 3
            and scores[3] == scores[4] == receipt["selection_receipt"]["development_score"],
            "Development checkpoint selection differs")


def verify_reference():
    from ape_retrieval.benchmarks.supportqa_agreement import analyze

    proof = read(PROVENANCE / "reference.json")
    historical_audit = ROOT / "SupportQA/models/APE/historical-audit-mappings"
    for name, digest in proof["files_sha256"].items():
        path = Path(name)
        # Keep the original receipt intact. The retired human mappings are archival evidence.
        if path.is_relative_to(historical_audit):
            continue
        if path == TRAIN / "progress.log" and not path.exists():
            retired = read(TRAIN / "provenance/retired-runtime-artifacts.json")["retired_telemetry"][name]
            require(retired["sha256"] == digest, "Retired CLS progress identity differs")
            continue
        require(sha256(path) == digest, f"Saved artifact checksum differs: {name}")
    verify_checkpoint()
    preflight = read(PROVENANCE / "matched-preflight.json")
    overlap = read(PROVENANCE / "overlap-v1.json")
    require(overlap["source_sha256"] == preflight["overlap_sha256"]
            and overlap["query_ids"] == preflight["overlap_query_ids"], "Overlap evidence differs")
    supportqa = Path("data/benchmarks/supportqa/prepared")
    for filename, digest in preflight["supportqa_inputs"].items():
        require(sha256(supportqa / filename) == digest, f"SupportQA input differs: {filename}")
    for name, split in SPLITS.items():
        target = reference_path(name)
        result = read(target / "results.json")
        digest = preflight["processed_manifests"][name]
        require(overlap["processed_manifests"].get(name, digest) == digest, f"Overlap input differs: {name}")
        corpus, queries = document_inputs(name, digest)
        candidates = {key for key, _ in corpus}
        ids = [row["query_id"] for row in queries]
        flagged = set(overlap["query_ids"].get(name, []))
        require(len(candidates) == len(corpus) == result["candidates"] == preflight["populations"][name]["corpus_documents"]
                and len(ids) == len(set(ids)) and ids == result["query_ids"] and all(row["positive_ids"] for row in queries)
                and result["split"] == split and set(result["configuration"]) == ARMS
                and sorted(flagged) == result["overlap_flagged_query_ids"], f"Frozen population differs: {name}")
        for arm, source in result["configuration"].items():
            path = target / arm / "ranks"
            require(source["rank_source"] == str(path), f"Unexpected rank directory: {name}/{arm}")
            rows = saved_rows(path)
            require(replay_document_metrics(name, rows, (corpus, queries), arm.split("/")[1], flagged)
                    == source["groups"],
                    f"Saved rank metrics differ: {name}/{arm}")
        print(f"{LABELS[name]} {split}: {len(ids):,} queries in each of four configurations", flush=True)
    target = reference_path("supportqa")
    result = analyze()
    maps = read(target / "context-mappings.json")
    require(maps["agreement_sources"] == {**result["sources"],
            "rank_results_sha256": proof["source_result_sha256"]["supportqa"]},
            "Frozen SupportQA mapping provenance differs")
    counts = result["eligible_agreement_counts"]
    require(result == read(target / "agreement.json") and result["rank_eligible"] == 6022
            and (counts["identical_inventory"], counts["strict_containment"], counts["partial_inventory_overlap"])
            == (3877, 379, 13), "SupportQA agreement metrics or membership differ")
    print("SupportQA: four configurations, 6,022 rank-eligible queries and 4,269 high-agreement queries", flush=True)
