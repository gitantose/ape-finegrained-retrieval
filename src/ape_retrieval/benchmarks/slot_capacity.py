"""Analyze paired SupportQA slot capacity without loading a model."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

from ape_retrieval.benchmarks.ape_reference import (
    PROVENANCE, ROOT, TRAIN, read, reference_path, require, verify_checkpoint,
)
from ape_retrieval.benchmarks.metrics import SUCCESS_KS
from ape_retrieval.benchmarks.supportqa_agreement import ANNOTATION, DATA, replay
from ape_retrieval.checkpoints import checkpoint_path
from ape_retrieval.encode import atomic_json
from ape_retrieval.model import local_snapshot
from ape_retrieval.propsearch import sha256
from ape_retrieval.supportqa.diagnostics import support_metrics

TARGET = reference_path("supportqa")
COMPARISON = ROOT / "comparison"
COMMAND = ".venv/bin/python -B -m ape_retrieval.benchmarks.slot_capacity"
SEED = 42
REPLICATES = 2000
SPARSE = 30
MODELS = ("pretrained", "finetuned")
INTERFACES = ("native", "fixed")
HEADLINE = (1, 5, 8)
SUCCESS = {k: f"all_required_Success@{k}" for k in SUCCESS_KS}


def checksums():
    reference = read(PROVENANCE / "matched-preflight.json")["reference"]
    base = local_snapshot(reference["model_id"], reference["model_revision"])
    files = [TARGET / name for name in ("results.json", "agreement.json", "context-mappings.json")]
    files += sorted(TARGET.glob("*/**/ranks/progress.json"))
    files += sorted(TARGET.glob("*/**/ranks/*.jsonl.gz"))
    files += [DATA / name for name in ("annotations.jsonl", "queries.jsonl", "documents.jsonl")]
    files += [ANNOTATION / name for name in ("sol-6.2/manifest.json", "luna-6/manifest.json",
                                              "luna-6/annotations.jsonl")]
    files += [COMPARISON / name for name in ("report.md", "summary.md", "ape-metrics.csv", "metrics.csv")]
    historical = Path("models/ape-finetuned/epoch-04")
    files += [historical / name for name in ("model.safetensors", "config.json", "reference-manifest.json")]
    files += [TRAIN / "status.json", TRAIN / "configuration.json",
              PROVENANCE / "matched-preflight.json", PROVENANCE / "reference.json",
              base / "model.safetensors", base / "config.json"]
    hashes = {str(path): sha256(checkpoint_path(path)) for path in files}
    require(hashes[str(base / "model.safetensors")] == reference["model_sha256"]
            and hashes[str(base / "config.json")] == reference["config_sha256"], "Pretrained identity differs")
    for path, digest in read(PROVENANCE / "reference.json")["files_sha256"].items():
        if path in hashes:
            require(hashes[path] == digest, f"Reference hash differs: {path}")
    decomposition_inventory = hashlib.sha256()
    for path in sorted((DATA / "decompositions").glob("*.json")):
        decomposition_inventory.update(f"{sha256(path)}  {path.name}\n".encode())
    hashes[str(DATA / "decompositions") + "/"] = decomposition_inventory.hexdigest()
    return hashes


def query_metrics(alternatives, row, budget):
    ranked = row["ranked_slots"][:budget]
    # Changes only which saved ranks remain visible. Proposition-to-slot assignments stay fixed.
    mapping = {p: slot for p, slot in row["mapping"].items() if slot in ranked}
    metrics = support_metrics(alternatives, mapping, ranked, SUCCESS_KS)["best_sufficient_set_per_metric"]
    return {key: value for key, value in metrics.items()
            if key in SUCCESS.values() or key in ("first_support_reciprocal_rank", "mapped_support_coverage")}


def paired_outcome(alternatives, pretrained_slots, before, after):
    if before:
        return "both_success" if after else "loss"
    if not after:
        return "both_miss"
    if all(len(group) > pretrained_slots for group in alternatives):
        return "gain_no_alternative_fits"
    return "gain_fits_but_mapping_incomplete"


def bootstrap(rows, outcomes):
    """Percentile intervals for query-weighted paired differences, resampling whole contexts."""
    clustered = {}
    for row, values in zip(rows, outcomes, strict=True):
        doc = row["document_id"]
        if doc not in clustered:
            clustered[doc] = np.zeros(len(values) + 1, dtype=int)
        clustered[doc][0] += 1
        clustered[doc][1:] += values
    totals = np.stack(list(clustered.values()))
    rng = np.random.default_rng(SEED)
    estimates = []
    for start in range(0, REPLICATES, 64):
        indices = rng.integers(len(totals), size=(min(64, REPLICATES - start), len(totals)))
        samples = totals[indices].sum(axis=1)
        estimates.append(100 * samples[:, 1:] / samples[:, :1])
    return np.percentile(np.concatenate(estimates), [2.5, 97.5], axis=0).T.tolist()


def summarize(rows, before, after, uncertainty=False):
    n = len(rows)
    contexts = len({row["document_id"] for row in rows})
    result = {"queries": n, "contexts": contexts, "sparse": n < SPARSE or contexts < SPARSE}
    if not n:
        return result
    delta = {}
    for model, values in zip(MODELS, (before, after), strict=True):
        result[model] = {key: math.fsum(v[key] for v in values) / n for key in values[0]}
        result[model]["success_hits"] = {str(k): int(math.fsum(v[key] for v in values))
                                         for k, key in SUCCESS.items()}
    for key in before[0]:
        delta[key] = (result["finetuned"][key] - result["pretrained"][key]) * 100
    result["delta_pp"] = delta
    if uncertainty:
        keys = [SUCCESS[k] for k in HEADLINE]
        outcomes = [[int(b[key] - a[key]) for key in keys] for a, b in zip(before, after, strict=True)]
        result["clustered_95pct_delta_pp"] = dict(zip(keys, bootstrap(rows, outcomes), strict=True))
    return result


def compare(rows, interface):
    natural = [row[interface]["natural"] for row in rows]
    truncated = [row[interface]["truncated"] for row in rows]
    selectors = {
        "natural": [True for row in rows],
        "natural_equal_count": [row["pretrained_slots"] == row["finetuned_slots"] for row in rows],
        "query_ranked_truncation": [True for row in rows],
        "both_complete_mapping": [a[SUCCESS[8]] and b[SUCCESS[8]] for a, b in natural],
    }
    result = {}
    for name, mask in selectors.items():
        scores = truncated if name == "query_ranked_truncation" else natural
        selected = [row for row, keep in zip(rows, mask, strict=True) if keep]
        pairs = [pair for pair, keep in zip(scores, mask, strict=True) if keep]
        result[name] = summarize(selected, [p[0] for p in pairs], [p[1] for p in pairs], uncertainty=True)
    changes = [[int(b[i][SUCCESS[8]] - a[i][SUCCESS[8]]) for i in range(2)]
               for a, b in zip(natural, truncated, strict=True)]
    intervals = bootstrap(rows, changes)
    result["within_arm_truncation_change_at_8"] = {
        model: {"delta_pp": 100 * sum(d[i] for d in changes) / len(rows), "ci_pp": intervals[i],
                "lost_hits": -sum(d[i] for d in changes)}
        for i, model in enumerate(MODELS)
    }
    return result


def reconcile(agreement, slots):
    require(agreement == read(TARGET / "agreement.json"), "Saved agreement replay differs")
    require(agreement["rank_eligible"] == 6022, "Primary population differs")
    report = (COMPARISON / "report.md").read_text()
    for name, label in zip(MODELS, ("APE pretrained", "APE fine-tuned"), strict=True):
        values = [slots[name].get(k, 0) for k in range(1, 9)]
        count = sum(values)
        expected = "| " + " | ".join((label, f"{count:,}", *(f"{v:,}" for v in values),
                                     f"{values[-1] / count:.2%}")) + " |"
        require(count == 5294 and expected in report, f"Reported slot histogram differs: {name}")
    require("The exploratory filter retains 4,269 of 6,022" in report, "Report cohort summary differs")
    with (COMPARISON / "ape-metrics.csv").open(newline="") as stream:
        saved = {(r["population"], r["metric"]): r for r in csv.DictReader(stream) if r["benchmark"] == "SupportQA"}
    for cohort, sizes in (("full", (3758, 2264)), ("high_agreement", (3336, 933))):
        for support, size in zip(("single_support", "multi_support"), sizes, strict=True):
            group = agreement["groups"][f"{cohort}/{support}"]
            require(group["queries"] == size, f"Cohort size differs: {cohort}/{support}")
            for arm, rec in group["configurations"].items():
                if cohort == "full" and support == "multi_support":
                    require(rec["success_hits"]["8"] == (1536 if arm.startswith("pretrained") else 1997),
                            f"Expected multi-support Success@8 counts differ: {arm}")
                for key, value in rec["metrics"].items():
                    population = f"combined/{support}" if cohort == "full" else f"{cohort}/{support}"
                    row = saved[(population, key)]
                    require(int(row["queries"]) == size and float(row[arm]) == value,
                            f"Published metric differs: {population}/{key}/{arm}")


def analysis():
    print("Checking protected inputs and replaying the saved SupportQA reference.", flush=True)
    hashes = checksums()
    verify_checkpoint()
    agreement, labels, decompositions, ranks = replay()
    by_arm = {arm: {row["query_id"]: row for row in items} for arm, items in ranks.items()}
    slots = {name: {r["document_id"]: r["active_slots"] for r in ranks[f"{name}/native"]} for name in MODELS}
    histograms = {name: Counter(counts.values()) for name, counts in slots.items()}
    reconcile(agreement, histograms)
    print("Reconciled slot histograms, cohorts and the published SupportQA metrics.", flush=True)
    require(agreement["sources"]["decompositions_sha256"] == hashes[str(DATA / "decompositions") + "/"],
            "Decomposition inventory hash differs")
    result = {
        "replay_command": COMMAND, "input_sha256": hashes,
        "decomposition_inventory_method": "SHA-256 of sorted 'file SHA-256  filename\\n' lines",
        "bootstrap": {"seed": SEED, "replicates": REPLICATES, "confidence_level": 0.95,
                      "method": "Paired context-cluster percentile bootstrap, query-weighted within sample"},
        "sparse": f"Fewer than {SPARSE} queries or distinct contexts",
        "cohort_definitions": {
            "full": "All 6,022 shared rank-eligible SupportQA v1 silver queries scored with canonical Sol alternatives.",
            "high_agreement": "4,269 rank-eligible queries where Sol and Luna are answerable and share a complete "
                              "alternative. Scoring keeps all canonical Sol alternatives.",
        },
        "active_slot_histograms": histograms, "cohorts": {},
    }
    for cohort in ("full", "high_agreement"):
        result["cohorts"][cohort] = {}
        for support in ("single_support", "multi_support"):
            ids = agreement["groups"][f"{cohort}/{support}"]["query_ids"]
            rows = []
            paired = defaultdict(list)
            for qid in ids:
                label = labels[qid]
                doc = label["document_id"]
                alternatives = label["support_sets"]
                pre, fine = (slots[name][doc] for name in MODELS)
                count = len(decompositions[doc][1])
                row = {"document_id": doc, "pretrained_slots": pre, "finetuned_slots": fine,
                       "generated_count": "1–5" if count <= 5 else "6–8" if count <= 8 else "9+",
                       "minimum_support_size": str(min(map(len, alternatives))), "source": label["dataset"],
                       "slot_transition": f"{pre} → {fine}"}
                outcomes = set()
                for interface in INTERFACES:
                    pair = [by_arm[f"{name}/{interface}"][qid] for name in MODELS]
                    natural = [query_metrics(alternatives, item, 8) for item in pair]
                    truncated = [query_metrics(alternatives, item, min(pre, fine)) for item in pair]
                    row[interface] = {"natural": natural, "truncated": truncated}
                    outcomes.add(paired_outcome(alternatives, pre, *(p[SUCCESS[8]] for p in natural)))
                require(len(outcomes) == 1, f"Success@8 differs across interfaces: {qid}")
                paired[outcomes.pop()].append(qid)
                rows.append(row)
            breakdown = {}
            for dimension in ("generated_count", "minimum_support_size", "source", "slot_transition"):
                grouped = defaultdict(list)
                for row in rows:
                    grouped[row[dimension]].append(row)
                breakdown[dimension] = {
                    value: {interface: summarize(group,
                                                 [r[interface]["natural"][0] for r in group],
                                                 [r[interface]["natural"][1] for r in group])
                            for interface in INTERFACES}
                    for value, group in sorted(grouped.items())
                }
            paired_names = ("gain_no_alternative_fits", "gain_fits_but_mapping_incomplete",
                            "loss", "both_success", "both_miss")
            result["cohorts"][cohort][support] = {
                "paired_success_at_8": {name: {"queries": len(paired[name]), "query_ids": paired[name]}
                                        for name in paired_names},
                "interfaces": {interface: compare(rows, interface) for interface in INTERFACES},
                "strata": breakdown,
            }
            print(f"Analyzed {cohort} {support}: {len(rows):,} queries.", flush=True)
    require(checksums() == hashes, "Protected input changed during replay")
    result["frozen_inputs_verified_unchanged"] = True
    return result


def cells(summary):
    if not summary["queries"]:
        return ["—"] * 3
    return [
        f"{summary['pretrained']['success_hits'][str(k)]:,} → "
        f"{summary['finetuned']['success_hits'][str(k)]:,} ({summary['delta_pp'][SUCCESS[k]]:+.2f} pp)"
        for k in HEADLINE
    ]


def render(result):
    main = result["cohorts"]["full"]["multi_support"]
    paired = main["paired_success_at_8"]
    groups = {name: rec["queries"] for name, rec in paired.items()}
    gains = groups["gain_no_alternative_fits"] + groups["gain_fits_but_mapping_incomplete"]
    lines = [
        "# SupportQA paired slot-capacity analysis", "",
        f"On 2,264 shared multi-support queries, Success@8 rose from 1,536 to 1,997 at either interface. "
        f"Of {gains:,} recovered queries, **{groups['gain_no_alternative_fits']}** had no complete alternative "
        f"that could fit in the pretrained active slots and **{groups['gain_fits_but_mapping_incomplete']}** "
        "had at least one that could fit in principle but no complete alternative in the pretrained mapping. "
        f"There were {groups['loss']} losses, {groups['both_success']:,} successes for both and "
        f"{groups['both_miss']:,} misses for both.", "",
    ]
    for interface, comparisons in main["interfaces"].items():
        natural = comparisons["natural"]["delta_pp"][SUCCESS[8]]
        capped = comparisons["query_ranked_truncation"]
        changes = comparisons["within_arm_truncation_change_at_8"]
        low, high = capped["clustered_95pct_delta_pp"][SUCCESS[8]]
        lines.append(
            f"- **{interface.title()} queries.** Query-ranked truncation to the smaller active count "
            f"changed the Success@8 delta from {natural:+.2f} to {capped['delta_pp'][SUCCESS[8]]:+.2f} pp "
            f"(95% interval {low:+.2f} to {high:+.2f}). The pretrained arm changed by "
            f"{changes['pretrained']['delta_pp']:+.2f} pp and the fine-tuned arm by "
            f"{changes['finetuned']['delta_pp']:+.2f} pp."
        )
    lines += [
        "", "Success@8 with natural slot counts sees every available slot and measures whether the "
        "saved mapping contains at least one complete alternative. The feasibility split uses every Sol alternative. "
        "It establishes a count bound. A count-feasible miss can reflect representation, assignment, or both. "
        "Truncation drops later query-ranked slots while keeping each saved assignment. Its effect also depends "
        "on ranking order. These comparisons do not identify a causal contribution of cardinality or establish "
        "semantic validity. Generated proposition counts are silver references.", "",
        "## Active slots per distinct context", "",
        "| Checkpoint | Contexts | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in MODELS:
        counts = result["active_slot_histograms"][name]
        lines.append("| " + " | ".join(map(str, (name, f"{sum(counts.values()):,}",
                                                 *(counts.get(k, 0) for k in range(1, 9))))) + " |")
    lines += [
        "", "## Paired query results", "",
        "Cells show pretrained → fine-tuned hits and the signed percentage-point delta. Each row gives the "
        "shared query and distinct-context denominators. The full primary population contains 6,022 queries. "
        "The sensitivity population contains 4,269 jointly answerable Sol–Luna queries that share a complete "
        "alternative. Both use canonical Sol alternatives. Human judgments are outside this analysis.", "",
        "| Cohort | Support | Interface | Comparison | Queries | Contexts | Success@1 | Success@5 | Success@8 |",
        "| --- | --- | --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    comparisons = {"natural": "Natural", "natural_equal_count": "Natural equal count",
                   "query_ranked_truncation": "Query-ranked truncation", "both_complete_mapping": "Both complete mappings"}
    for cohort, classes in result["cohorts"].items():
        for support, data in classes.items():
            for interface, schemes in data["interfaces"].items():
                for key, label in comparisons.items():
                    stat = schemes[key]
                    lines.append("| " + " | ".join((cohort.replace("_", " "), support.replace("_support", ""),
                                                    interface, label, f"{stat['queries']:,}",
                                                    f"{stat['contexts']:,}", *cells(stat))) + " |")
    lines += [
        "", "## Full multi-support strata", "",
        "Each dimension partitions the same 2,264 queries. The JSON includes arm counts, denominators "
        "and all metrics for every stratum, cohort and support class. Asterisk marks fewer than 30 "
        "queries or distinct contexts.", "",
        "| Stratum | Queries | Contexts | Native Δ pp @1 / @5 / @8 | Fixed Δ pp @1 / @5 / @8 |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for dimension, strata in main["strata"].items():
        for value, stats in strata.items():
            label = f"{dimension.replace('_', ' ')} · {value}"
            native = stats["native"]
            if native["sparse"]:
                label += " *"
            deltas = [" / ".join(f"{stats[interface]['delta_pp'][SUCCESS[k]]:+.2f}" for k in HEADLINE)
                      for interface in INTERFACES]
            lines.append(f"| {label} | {native['queries']:,} | {native['contexts']:,} | {' | '.join(deltas)} |")
    lines += [
        "", "## Reproducibility and limits", "",
        f"The [machine-readable results](slot-capacity.json) retain the full Success@1–8 grid, first-support "
        f"MRR, visible mapped-support coverage, paired outcome IDs, input hashes and uncertainty intervals. "
        f"Intervals use {REPLICATES:,} paired bootstrap draws with seed {SEED}. Each draw resamples the original "
        "number of distinct contexts for that row with replacement and keeps all selected queries in each drawn "
        "context. Each estimate is weighted by its sampled query denominator. The 2.5th and 97.5th percentiles "
        "describe context variation for these saved checkpoints. Held-out results do not inform training choices.", "",
        "The saved ranks and mappings lack the original IDs and activity ordering of all eight decoder slots, "
        "their pre-threshold activity probabilities and vectors, and the per-proposition teacher vectors. "
        "A separately approved extraction would need those tensors for both pinned checkpoints on identical "
        "contexts, the frozen matching teacher identity and vectors, and the fixed-interface query vectors "
        "to rerank selected slots. These inputs are required for activity-based masking, rematching, cosine-margin "
        "analysis and redundancy measurements.", "",
        "The protected inputs and existing reports matched their pre-analysis hashes after replay.", "",
        "From the scientific repository root, replay with:", "", "```bash", COMMAND, "```", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = analysis()
    content = render(result)
    report = COMPARISON / "slot-capacity.md"
    if args.verify:
        import json

        saved = read(COMPARISON / "slot-capacity.json")
        for name in ("metrics.csv", "report.md"):
            key = str(COMPARISON / name)
            if result["input_sha256"][key] != saved["input_sha256"][key]:
                protocol = read(COMPARISON / "slot-ranking-exploratory-heldout-v1/protocol.json")
                require(result["input_sha256"][key] == protocol["preserved_report_sha256"][name],
                        f"Later comparison identity differs: {name}")
                result["input_sha256"][key] = saved["input_sha256"][key]
        require(saved == json.loads(json.dumps(result)) and report.read_text() == content,
                "Saved slot-capacity diagnostic differs")
        print(f"Verified {report}")
        return
    atomic_json(COMPARISON / "slot-capacity.json", result)
    temporary = report.with_suffix(".md.tmp")
    temporary.write_text(content)
    temporary.replace(report)
    print(f"COMPLETE: {report} and {COMPARISON / 'slot-capacity.json'}", flush=True)


if __name__ == "__main__":
    main()
