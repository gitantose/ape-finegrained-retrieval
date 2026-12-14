"""Recompute the active Recall and Success grids from frozen ranks without model execution."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import StringIO
import json
import math
import re
from pathlib import Path

from ape_retrieval.benchmarks.data import json_lines
from ape_retrieval.benchmarks.metrics import SUCCESS_KS
from ape_retrieval.benchmarks.receipts import historical_metric
from ape_retrieval.benchmarks.ape_reference import PROVENANCE, read, reference_path, verify_reference


ROOT = Path("runs/retrieval-benchmarks")
COMPARISON = ROOT / "comparison"
MODELS = {"ape": "APE", "bge": "BGE-small", "simcse": "SimCSE", "contriever": "Contriever"}
RECALL = SUCCESS_KS
CHECK_CUTOFFS = (*SUCCESS_KS, 10, 20)
DOCUMENT_SPLITS = {"NQ": "test", "SQuAD": "validation", "PROPSEARCH": "train"}
RULES = ("HA", "MaxSim", "H2P")
METRICS = ("MRR", *(f"Recall@{k}" for k in RECALL), *(f"Success@{k}" for k in SUCCESS_KS))
SILVER_GROUPS = {"combined/single_support": "Silver · single-support",
                 "combined/multi_support": "Silver · multi-support"}
PROPSEARCH_SPLIT = "Evaluation split (release label: train)"
FIXED_SLOT = "Prefixed fixed-slot queries"
ORIGINAL = "Original unprefixed multi-slot queries"


def metric_match(current, previous):
    if isinstance(previous, dict):
        return current.keys() == previous.keys() and all(metric_match(current[k], v) for k, v in previous.items())
    return math.isclose(current, previous, abs_tol=1e-14, rel_tol=0) if isinstance(previous, float) else current == previous


def hash_input(path, inputs, expected=None):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"Hash mismatch: {path}")
    if inputs.setdefault(str(path), digest) != digest:
        raise ValueError(f"Input changed during derivation: {path}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rank_metrics(alternatives, support=False):
    """Report exact success from the earliest complete set or first relevant rank."""
    present = [rank for group in alternatives for rank in group if rank is not None]
    if support:
        complete = [max(group) for group in alternatives if all(r is not None for r in group)]
        finish = min(complete, default=math.inf)
    else:
        finish = min(present, default=math.inf)
    values = {"MRR": 1 / min(present, default=math.inf)}
    for k in CHECK_CUTOFFS:
        values[f"Recall@{k}"] = max(sum(r is not None and r <= k for r in group) / len(group)
                                  for group in alternatives)
    for k in CHECK_CUTOFFS:
        # Independent test of each cutoff from the full positive ranks or saved sets.
        independent = (any(all(r is not None and r <= k for r in group) for group in alternatives)
                       if support else any(r <= k for r in present))
        require((finish <= k) == independent, f"Success disagreement at {k}")
        values[f"Success@{k}"] = int(independent)
    return values


def summarize(records, history=None):
    metrics = {key: math.fsum(record[key] for record in records) / len(records)
               for key in records[0]} if records else {}
    if history is not None:
        for key, old in history.items():
            name = key.removeprefix("all_required_")
            if name == "first_support_reciprocal_rank":
                name = "MRR"
            require(metric_match(metrics[name], old), f"Historical metric disagreement for {key}")
            if not name.startswith("Success@"):
                metrics[name] = old
    success = [metrics[f"Success@{k}"] for k in SUCCESS_KS] if metrics else []
    recall = [metrics[f"Recall@{k}"] for k in RECALL] if metrics else []
    require(all(all(a <= b + 1e-14 for a, b in zip(v, v[1:])) and all(0 <= score <= 1 for score in v)
                for v in (success, recall)),
            "Recall and Success must be monotonic fractions")
    return {"metrics": {k: v for k, v in metrics.items()
                        if "@" not in k or int(k.split("@")[1]) in SUCCESS_KS},
            "success_hits": {str(k): sum(row[f"Success@{k}"] for row in records) for k in SUCCESS_KS},
            "eligible_queries": len(records)}


def document_rows(inputs):
    closure = read(PROVENANCE / "baseline-closure.json")["benchmarks"]
    for benchmark in ("NQ", "SQuAD", "PROPSEARCH"):
        for model in MODELS.values():
            folder = ROOT / benchmark / model
            if model == "APE":
                folder /= "baseline"
            progress_path = folder / "progress.json"
            progress = read(progress_path)
            require(progress["status"].lower() in {"complete", "completed"}, str(progress_path))
            filter_path = historical_metric(progress_path.with_name("metrics.json"))
            hash_input(progress_path, inputs)
            hash_input(filter_path, inputs, progress["metrics_sha256"])
            if model == "APE":
                require(progress["metrics_sha256"] == closure[benchmark.lower()]["metrics_sha256"],
                        f"Historical APE receipt differs: {benchmark}")
            saved = read(filter_path)["by_split"]
            official_ids = set(read(reference_path(benchmark.lower()) / "results.json")["query_ids"])
            evaluation_ids = set()
            groups = defaultdict(list)
            counts = Counter()
            ids = set()
            cursor = 0
            for block in progress["blocks"]:
                path = progress_path.with_name(block["file"])
                hash_input(path, inputs, block["sha256"])
                require(cursor == block["start"], f"Rank block gap: {path}")
                for row in json_lines(path):
                    split = row["split"]
                    require(row["query_id"] not in ids, f"Duplicate query: {path}")
                    ids.add(row["query_id"])
                    counts[split] += 1
                    if split == DOCUMENT_SPLITS[benchmark]:
                        evaluation_ids.add(row["query_id"])
                    cursor += 1
                    require(row["aggregations"].keys() == saved[split].keys(), f"Rule coverage: {path}")
                    for rule, record in row["aggregations"].items():
                        ranks = record["positive_ranks"]
                        if ranks:
                            groups[split, rule].append(rank_metrics([ranks]))
                require(cursor == block["stop"], f"Rank block size: {path}")
            require(counts.keys() == saved.keys() and evaluation_ids == official_ids,
                    f"Split coverage: {filter_path}")
            for split, rules in saved.items():
                for rule, original in rules.items():
                    result = summarize(groups[split, rule], original["metrics"])
                    require((counts[split], result["eligible_queries"]) ==
                            (original["queries"], original["eligible_queries"]), f"Cohort: {filter_path}")
                    yield dict(benchmark=benchmark, cohort=split, model=model, scoring=rule, archive=str(progress_path.with_name("metrics.json")),
                               queries=counts[split], **result)


def support_records(groups, models, predictions, cases, cohort):
    for group, models_summary in groups.items():
        source, label = group.split("/")
        for model, original in models_summary.items():
            qids = [qid for qid, row in cases.items() if row["support_type"] == label
                    and source in ("combined", row["dataset"])]
            eligible = [q for q in qids if predictions[model][q]["metrics"] is not None
                        and all(predictions[m][q]["metrics"] is not None for m in models)]
            records = [predictions[model][q] for q in eligible]
            result = summarize([p["recomputed"] for p in records], original["metrics"])
            require((len(qids), len(records)) == (original["labeled_queries"], original["metric_queries"]),
                    f"SupportQA denominator: {cohort}/{group}/{model}")
            excluded = Counter(predictions[model][q]["eligibility"] for q in qids
                               if predictions[model][q]["metrics"] is None)
            lost_to_common = len(qids) - len(eligible) - excluded.total()
            if lost_to_common:
                excluded["ineligible_for_another_model"] = lost_to_common
            require(dict(excluded) == original["exclusions"], f"Exclusions changed: {cohort}/{group}/{model}")
            for k, count in original["queries_with_more_candidates_than_k"].items():
                require(sum(p["candidate_count"] > int(k) for p in records) == count, "Candidate counts changed")
            retained = {k: v for k, v in original.items()
                        if k not in {"metrics", "metric_queries", "labeled_queries"}}
            retained["queries_with_more_candidates_than_k"] = {
                str(k): sum(p["candidate_count"] > k for p in records) for k in CHECK_CUTOFFS}
            yield dict(benchmark="SupportQA", cohort=cohort, group=group, model=MODELS[model],
                       scoring="complete-set", queries=len(qids), **result, **retained)


def silver_rows(inputs):
    base = ROOT / "SupportQA/models"
    prior_path = base / "APE/baseline-metrics.json"
    extended_path = historical_metric(base / "BGE-small/metrics.json")
    prior, extended = read(prior_path), read(extended_path)
    for path in (prior_path, extended_path):
        hash_input(path, inputs)
    label_path = Path("data/benchmarks/supportqa/prepared/annotations.jsonl")
    hash_input(label_path, inputs)
    cases = {row["query_id"]: row for row in json_lines(label_path)}
    predictions = {}
    for model, receipt in extended["predictions"].items():
        path = base / MODELS[model] / f"{model}-predictions.jsonl.gz"
        hash_input(path, inputs, receipt["sha256"])
        data = {}
        for row in json_lines(path):
            qid = row["query_id"]
            require(qid not in data and qid in cases, f"Prediction query mismatch for {model}")
            data[qid] = row
            if row["metrics"] is None:
                require(row["eligibility"] != "eligible", f"Missing metrics for {model}/{qid}")
                continue
            ranked = {p: i for i, p in enumerate(row["ranked_ids"], 1)}
            require(len(ranked) == len(row["ranked_ids"]) == row["candidate_count"], f"Ranks: {qid}")
            alternatives = row["metrics"]["alternatives"]
            require([a["support_ids"] for a in alternatives] == cases[qid]["support_sets"], f"Silver sets: {qid}")
            ranks = [a["ranks"] for a in alternatives]
            for a in alternatives:
                require(len(a["ranks"]) == len(a["support_ids"]) and
                        all(r is None or 1 <= r <= len(ranked) for r in a["ranks"]), f"Support ranks: {qid}")
                if model != "ape":
                    require(a["ranks"] == [ranked[p] for p in a["support_ids"]], f"Ranked propositions: {qid}")
            calculated = rank_metrics(ranks, support=True)
            historical = row["metrics"]["best_sufficient_set_per_metric"]
            require(all(metric_match(calculated[k.removeprefix("all_required_")], v)
                        for k, v in historical.items() if k.startswith(("all_required_", "Recall@")))
                    and metric_match(calculated["MRR"], historical["first_support_reciprocal_rank"]),
                    f"Saved per-query metrics: {model}/{qid}")
            row["recomputed"] = calculated
        require(data.keys() == cases.keys(), f"Missing predictions: {model}")
        predictions[model] = data
    common = [q for q in cases if all(predictions[m][q]["metrics"] is not None for m in MODELS)]
    require(sorted(common) == extended["common_eligible_query_ids"], "Four-model cohort changed")
    by_model = {group: {**items, "bge": extended["groups"][group]} for group, items in prior["groups"].items()}
    yield from support_records(by_model, (), predictions, cases, "silver-model-eligible")
    yield from support_records(prior["common_eligible_groups"], tuple(prior["predictions"]),
                               predictions, cases, "silver-common-three")
    yield from support_records(extended["common_eligible_groups"], tuple(MODELS),
                               predictions, cases, "silver-common-four")


def human_rows(inputs):
    path = historical_metric(ROOT / "SupportQA/annotation/human/final-audit/audit.json")
    audit = read(path)
    hash_input(path, inputs)
    hash_input(path.with_name("new-predictions.json"), inputs, audit["new_predictions_sha256"])
    newly_saved = read(path.with_name("new-predictions.json"))["predictions"]
    cohort = audit["cohort"]
    qids = cohort["matched"]
    require(len(qids) == len(set(qids)) == len(cohort["supported"]) == 57
            and set(qids) == audit["queries"].keys() and len(cohort["confirmed"]) == 70,
            "Human matched cohort changed")
    confirmed_sources = Counter(q.split(":", 1)[0] for q in cohort["confirmed"])
    require(Counter(audit["queries"][q]["source"] for q in qids) == audit["source_counts"],
            "Human matched source counts changed")
    for model in MODELS:
        groups = defaultdict(list)
        baseline = {row["query_id"]: row for row in json_lines(ROOT / "SupportQA/models" / MODELS[model] / f"{model}-predictions.jsonl.gz")
                    if row["query_id"] in qids}
        for qid in qids:
            query = audit["queries"][qid]
            row = query["models"][model]
            saved = newly_saved[qid][model] if qid in newly_saved else baseline[qid]
            require(row["ranked_ids"] == saved["ranked_ids"], f"Human prediction order: {model}/{qid}")
            sets = query["support_alternatives"]
            positions = {p: i for i, p in enumerate(row["ranked_ids"], 1)}
            if model == "ape":
                mapping = {pair["reference_id"]: pair["slot_id"] for pair in query["ape_assignment"]["pairs"]}
                positions = {p: positions[s] for p, s in mapping.items()}
            ranks = [[positions.get(p) for p in group] for group in sets]
            require(ranks == [a["ranks"] for a in row["alternatives"]], f"Human support ranks: {model}/{qid}")
            metrics = rank_metrics(ranks, support=True)
            summarize([metrics], row["metrics"])
            label = "single_support" if min(map(len, sets)) == 1 else "multi_support"
            for group in ("combined", query["source"], f"combined/{label}", f"{query['source']}/{label}"):
                groups[group].append(metrics)
        for group, rows in groups.items():
            previous = audit["aggregate"][model] if group == "combined" else None
            result = summarize(rows, previous["mean_review_metrics"] if previous else None)
            if previous:
                require(all(result["success_hits"][str(k)] == previous["complete_by_cutoff"][str(k)] for k in (1, 5)),
                        f"Human success counts changed: {model}")
            total = (len(rows) if "/" in group else len(cohort["confirmed"]) if group == "combined"
                     else confirmed_sources[group])
            yield dict(benchmark="SupportQA", cohort="human-matched", group=group,
                       model=MODELS[model], scoring="complete-set", queries=total, **result)


def markdown_table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(str(value) for value in row) + " |" for row in rows], ""]


def baseline_csv(rows):
    fields = ("benchmark", "cohort", "group", "model", "scoring", "queries", "eligible_queries")
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=[*fields, *METRICS], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({**{key: row.get(key, "") for key in fields}, **row["metrics"]})
    return output.getvalue()


def score_table(rows, metrics, *, split_label=None, exact_highlights=False, support_counts=False, highlight=True):
    categories = not support_counts and any("category" in row for row in rows)
    best = {}
    for row in rows:
        scores = best.setdefault(row.get("category"), {})
        for metric, value in row["metrics"].items():
            scores[metric] = max(scores.get(metric, -math.inf), value)

    table = []
    for row in rows:
        label = f"{row['model']} ({row['scoring']})" if row["scoring"] in RULES else row["model"]
        labels = (label, split_label)
        if categories or support_counts:
            labels = (label, f"{row['eligible_queries']:,}/{row['queries']:,}")
        if categories:
            labels = (row["category"], *labels)
        scores = best[row.get("category")]
        values = []
        for metric in metrics:
            value = row["metrics"].get(metric)
            if value is None:
                values.append("—")
            elif highlight and math.isclose(value, scores[metric], rel_tol=0.0, abs_tol=0.0 if exact_highlights else 1e-14):
                values.append(f"**{value:.4f}**")
            else:
                values.append(f"{value:.4f}")
        table.append((*labels, *values))

    heading = ("Model", "Scored / total" if categories or support_counts else "Evaluation split")
    if categories:
        heading = ("Cohort", *heading)
    return markdown_table((*heading, *metrics), table)


def interface_reports(rows, inputs):
    names = {**DOCUMENT_SPLITS, "SupportQA": "Silver"}
    paths = {name: reference_path(name.lower()) / "results.json" for name in names}
    agreement_path = reference_path("supportqa") / "agreement.json"
    hash_input(agreement_path, inputs)
    agreement = read(agreement_path)
    hash_input(paths["SupportQA"], inputs, agreement["sources"]["rank_results_sha256"])
    configurations = ("pretrained/native", "pretrained/fixed", "finetuned/native", "finetuned/fixed")
    columns = ("Pretrained Native multi-slot", "Pretrained Prefixed fixed-slot",
               "Fine-tuned Native multi-slot", "Fine-tuned Prefixed fixed-slot")
    contrasts = ("Native tuning Δ", "Fixed-slot tuning Δ", "Pretrained interface Δ",
                 "Fine-tuned interface Δ", "Fine-tuned fixed vs pretrained native Δ")
    models = ("APE pretrained", "APE fine-tuned")
    effects = ("Native tuning compares checkpoints on Native multi-slot. Fixed-slot tuning compares checkpoints "
               "on Prefixed fixed-slot. Interface deltas compare Prefixed fixed-slot minus Native multi-slot within "
               "each checkpoint. The final delta compares complete systems. All deltas are in percentage points.")
    document_metrics = {key: key for key in METRICS}
    support_metrics = {"first_support_reciprocal_rank": "First-support MRR",
                       **{f"Recall@{k}": f"Recall@{k}" for k in RECALL},
                       **{f"all_required_Success@{k}": f"Complete-set Success@{k}" for k in SUCCESS_KS},
                       "mapped_support_coverage": "Mapped-support coverage"}
    headline_doc = {"MRR", "Success@1"}
    headline_support = {"combined/single_support": {"all_required_Success@1"},
                        "combined/multi_support": {"all_required_Success@5", "all_required_Success@8"}}

    def delta(values):
        a, b, c, d = values
        return tuple((after - before) * 100 for before, after in ((a, c), (b, d), (a, b), (c, d), (a, d)))

    def display(label, values):
        return (label, *(f"{value:.4f}" for value in values), *(f"{value:+.2f}" for value in delta(values)))

    overview = ["# APE checkpoint and query-interface comparison", "", "## Theory and protocol", "",
                "APE has eight learned decoder slots. The original paper's main training setup limits examples "
                "to five proposition targets. This fine-tuning retains the original architecture and uses whole "
                "contexts of at most 128 APE tokens with one to eight silver proposition targets. "
                "Active slots are those selected by the activity policy. The top-k cutoff limits how many ranked "
                "items can earn credit for a metric.", "",
                "Frozen BGE-small (`BAAI/bge-small-en-v1.5`) CLS embeddings supervise the document and query branches. Document-side "
                "Hungarian matching assigns proposition targets to slots, cosine alignment pulls matched vectors "
                "together, and activity BCE labels assigned slots as active. Slot repulsion penalizes positive cosine "
                "similarity between distinct slots when at least one is predicted active. The query branch uses "
                "embedding alignment alone between the selected APE "
                "slot and the BGE query vector. SupportQA evaluation uses a separate mean-pooled BGE mapping teacher.", "",
                "Native multi-slot uses the original unprefixed query and the activity-selected query slots, "
                "with the original 0.6 activity threshold and highest-activity fallback. "
                "Prefixed fixed-slot uses the literal `query: ` prefix and decoder slot 0. "
                "The fixed slot is read after the full decoder and independently of activity. "
                "The two interfaces bundle formatting and readout. HA and H2P give the same rankings with one query vector.", "",
                "For document retrieval, MRR uses the full first-positive rank. Success needs at least one relevant "
                "document and Recall measures the fraction of relevant documents retrieved. SupportQA scores evidence within "
                "the supplied context. Set Recall measures the fraction of an alternative retrieved, and complete-set "
                "Success requires all members of any sufficient alternative. Unmatched propositions count as misses. "
                "Teacher-space matches are a proxy for semantic coverage. Answer generation is outside the evaluation. "
                "The silver groups use the same query IDs across all four configurations.", "", effects, "",
                "[Findings](summary.md) · [Full-precision scores and deltas](ape-metrics.csv) · "
                "[Run identity](provenance/reference.json) · [Historical references CSV](metrics.csv)", ""]
    summary = ["# APE checkpoint and query-interface findings", "",
               "The document headline uses H2P MRR and Success@1. For SupportQA, the headline uses "
               "single-support Success@1 and multi-support complete-set Success@5 and Success@8.", "", effects, "",
               "[Complete report](report.md) · [Full-precision scores and deltas](ape-metrics.csv)", ""]
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("benchmark", "split", "population", "rule", "metric", "queries", *configurations, *contrasts))
    header = ("Metric", *columns, *contrasts)
    headlines = []
    secondary = {}
    for name, split in names.items():
        path = paths[name]
        hash_input(path, inputs)
        data = read(path)
        key = name.lower()
        coverage = "../" + str(path.relative_to(ROOT))
        arms = data["configuration"]
        require(set(arms) == set(configurations), f"Missing configurations: {name}")
        overview.extend([f"## {name}", "", f"{len(data['query_ids']):,} common queries. [Exact coverage and rank sources]({coverage})", ""])
        if name == "PROPSEARCH":
            overview.extend([f"{PROPSEARCH_SPLIT}. Native multi-slot is the primary preservation comparison. "
                             "Prefixed fixed-slot is a transfer diagnostic. The same 128-token right-truncation "
                             f"limit affects {len(data['truncations']['native'])} Native multi-slot queries and "
                             f"{len(data['truncations']['fixed'])} Prefixed fixed-slot queries. All query IDs are retained.", ""])
        if name == "SupportQA":
            full_multi = agreement["groups"]["full/multi_support"]
            values = tuple(full_multi["configurations"][arm]["metrics"]["all_required_Success@8"] for arm in configurations)
            overview.extend(["Silver labels determine sufficient alternatives. Each checkpoint shares its "
                             "query-independent context-to-proposition assignments across query interfaces. "
                             f"The {delta(values)[1]:+.2f} pp fixed-slot change in complete-set Success@8 covers the entire "
                             f"{full_multi['queries']:,}-query "
                             "shared multi-support group. Minimum support sizes are reported separately.", ""])
        if name not in ("PROPSEARCH", "SupportQA"):
            overview.extend([f"Official split `{split}`. The overlap sensitivity analysis is available in the linked CSV.", ""])
        for group in arms[configurations[0]]["groups"]:
            if name == "SupportQA":
                rule_groups = (("Within-context", [arms[c]["groups"][group] for c in configurations]),)
                visible = group in SILVER_GROUPS
                title = SILVER_GROUPS.get(group, group)
                metric_names = support_metrics
            else:
                rule_groups = ((rule, [arms[c]["groups"][group][rule] for c in configurations]) for rule in RULES)
                visible = group == "canonical"
                title = "Full evaluation population"
                metric_names = document_metrics
            for rule, comparisons in rule_groups:
                count = comparisons[0]["queries"]
                require(all(g["queries"] == count and set(g["metrics"]) == metric_names.keys() for g in comparisons),
                        f"Unmatched metrics or query counts: {name}/{group}/{rule}")
                table = []
                for metric, label in metric_names.items():
                    values = tuple(g["metrics"][metric] for g in comparisons)
                    writer.writerow((name, split, group, rule, metric, count, *values, *delta(values)))
                    table.append(display(label, values))
                    if visible and ((rule == "H2P" and metric in headline_doc)
                                    or metric in headline_support.get(group, set())):
                        label = f"{name} · {title} · {label}" if name == "SupportQA" else f"{name} · {label}"
                        headlines.append(display(label, values))
                        secondary[name, group, metric] = values
                    if name in ("NQ", "PROPSEARCH") and visible and rule == "MaxSim" and metric == "MRR":
                        secondary[name, "MaxSim", "MRR"] = values
                    if name in ("SQuAD", "PROPSEARCH") and visible and rule == "HA" and metric == "MRR":
                        secondary[name, "HA", "MRR"] = values
                if visible:
                    overview.extend([f"### {title} · {rule}", "", f"{count:,} evaluated queries.", ""])
                    if name != "SupportQA":
                        overview.extend(markdown_table(header, table))
                    else:
                        high = agreement["groups"][group.replace("combined/", "high_agreement/")]
                        high_count = high["queries"]
                        overview.extend([f"Full silver has {count:,} queries. High-agreement silver has {high_count:,}.", ""])
                        joint = []
                        for full_row, (metric, label) in zip(table, support_metrics.items(), strict=True):
                            values = tuple(high["configurations"][arm]["metrics"][metric] for arm in configurations)
                            joint.extend([("Full silver", *full_row), ("High agreement", *display(label, values))])
                            if metric in headline_support[group]:
                                headlines.append(display(f"SupportQA · {title} · high agreement (n={high_count:,}) · {label}", values))
                                secondary[name, group.replace("combined/", "high_agreement/"), metric] = values
                        overview.extend(markdown_table(("Population", *header), joint))
        overview.extend(["### Historical references", ""])
        if name == "SupportQA":
            eligible = agreement["eligible_agreement_counts"]
            high_total = sum(eligible[key] for key in ("identical_inventory", "strict_containment", "partial_inventory_overlap"))
            overview[-2:] = ["### Sol–Luna agreement sensitivity", ""]
            overview.extend([f"The exploratory filter retains {high_total:,} of {agreement['rank_eligible']:,} rank-eligible "
                             f"queries from {agreement['canonical_queries']:,} frozen silver queries. Both annotators "
                             "must judge the source answerable and share an identical complete support alternative. "
                             "Sol alternatives remain the scoring qrels. Agreement is silver evidence without human validation.", "",
                             f"{eligible['identical_inventory']:,} have identical inventories. "
                             f"{eligible['strict_containment'] + eligible['partial_inventory_overlap']:,} share a complete "
                             "alternative and have different inventories. Strict containment means one inventory is a "
                             "proper subset of the other. Partial inventory overlap means they intersect and neither "
                             "contains the other. Without a shared complete alternative, strict support-set containment "
                             "means one individual alternative is a proper subset of another. Remaining proposition "
                             "overlap is partial. Both proposition-level strata fall outside the high-agreement filter.", "",
                             "The full-cohort rank exclusions were " + ", ".join(
                                 f"{count:,} {reason.replace('_', ' ')}"
                                 for reason, count in sorted(agreement["rank_exclusions"].items())) + ".", "",
                             "[Subset IDs, exclusion counts, source hashes and full metric grids](../SupportQA/models/APE/reference/agreement.json)", ""])
            for prefix, section in (("agreement/", "Secondary agreement strata"), ("size/", "Minimum sufficient-set size")):
                overview.extend([f"#### {section}", "",
                                 "Counts and percentages are shown for the headline complete-set cutoffs. "
                                 "The linked CSV retains every cutoff, MRR, and mapped-support coverage.", ""])
                diagnostic = []
                for group, record in agreement["groups"].items():
                    if not group.startswith(prefix):
                        continue
                    parts = group.split("/")
                    count = record["queries"]
                    if prefix == "size/":
                        label = f"{parts[1].replace('_', ' ').capitalize()} · {parts[2]} propositions"
                        single = parts[2] == "1"
                    else:
                        label = f"{parts[1].replace('_', ' ').capitalize()} · {parts[2].replace('_', '-')}"
                        single = parts[2] == "single_support"
                    for k in (1,) if single else (5, 8):
                        metric = f"all_required_Success@{k}"
                        values = tuple(record["configurations"][arm]["metrics"][metric] for arm in configurations)
                        hits = [record["configurations"][arm]["success_hits"][str(k)] for arm in configurations]
                        diagnostic.append((label, count, f"Success@{k}",
                                           *(f"{hit:,}/{count:,} ({value:.2%})" for hit, value in zip(hits, values, strict=True)),
                                           *(f"{change:+.2f}" for change in delta(values))))
                overview.extend(markdown_table(("Group", "Queries", *header), diagnostic))
                if prefix == "size/":
                    missing_sizes = [size for size in range(1, 9)
                                     if f"size/high_agreement/{size}" not in agreement["groups"]]
                    if missing_sizes:
                        overview.extend(["Minimum support sizes with no high-agreement queries were " +
                                         ", ".join(map(str, missing_sizes)) + ".", ""])
            for group, record in agreement["groups"].items():
                if group.startswith("full/"):
                    continue
                for metric in support_metrics:
                    values = tuple(record["configurations"][arm]["metrics"][metric] for arm in configurations)
                    writer.writerow((name, split, group, "Within-context", metric, record["queries"], *values, *delta(values)))
            slot_rows = []
            for label, model in zip(models, ("pretrained", "finetuned"), strict=True):
                slots = arms[model + "/native"]["context_active_slots"]
                require(slots == arms[model + "/fixed"]["context_active_slots"], "SupportQA slot counts differ")
                total = sum(slots.values())
                slot_rows.append((label, f"{total:,}", *(f"{slots.get(str(k), 0):,}" for k in SUCCESS_KS),
                                  f"{slots.get('8', 0) / total:.2%}"))
            overview.extend(["### Active slots in distinct scored contexts", ""])
            overview.extend(markdown_table(("Checkpoint", "Contexts", *(str(k) for k in SUCCESS_KS), "Eight-slot saturation"),
                                           slot_rows))
            overview.extend(["### Historical silver references", "",
                             "APE uses its original query interface and historical document encodings. "
                             "Other models retain their historical evidence rankings.", ""])
            for group, title in SILVER_GROUPS.items():
                overview.extend([f"#### {title}", ""])
                references = [r for r in rows if r["cohort"] == "silver-common-four" and r["group"] == group]
                overview.extend(score_table(references, METRICS, support_counts=True, highlight=False))
            overview.extend(["### Historical human labels", ""])
            human = [r for r in rows if r["cohort"] == "human-matched" and r["group"] == "combined"]
            overview.extend(score_table(human, METRICS, support_counts=True, exact_highlights=True))
        else:
            overview.extend(["Historical APE uses the original unprefixed multi-slot query protocol and its "
                             "recorded encoding batches. Other baselines retain their historical protocols.", ""])
            references = [r for r in rows if r["benchmark"] == name and r["cohort"] == split]
            overview.extend(score_table(references, METRICS, split_label=PROPSEARCH_SPLIT if name == "PROPSEARCH" else split,
                                        highlight=False))

    summary.extend(markdown_table(header, headlines))
    summary.extend(["## Findings", ""])
    for name in DOCUMENT_SPLITS:
        mrr = delta(secondary[name, "canonical", "MRR"])
        first = delta(secondary[name, "canonical", "Success@1"])
        summary.extend([f"- **{name} against pretrained Native multi-slot.** Fine-tuned Native multi-slot changed "
                        f"H2P MRR by {mrr[0]:+.2f} pp and Success@1 by {first[0]:+.2f} pp. Fine-tuned Prefixed "
                        f"fixed-slot changed them by {mrr[4]:+.2f} pp and {first[4]:+.2f} pp across complete systems. "
                        f"Holding the fixed-slot interface constant, fine-tuning changed those metrics by "
                        f"{mrr[1]:+.2f} pp and {first[1]:+.2f} pp."])
    maxsim = delta(secondary["NQ", "MaxSim", "MRR"])
    prop_maxsim = delta(secondary["PROPSEARCH", "MaxSim", "MRR"])
    squad_ha = delta(secondary["SQuAD", "HA", "MRR"])
    prop_ha = delta(secondary["PROPSEARCH", "HA", "MRR"])
    single = delta(secondary["SupportQA", "combined/single_support", "all_required_Success@1"])
    fifth = delta(secondary["SupportQA", "combined/multi_support", "all_required_Success@5"])
    eighth = delta(secondary["SupportQA", "combined/multi_support", "all_required_Success@8"])
    high_single = delta(secondary["SupportQA", "high_agreement/single_support", "all_required_Success@1"])
    high_fifth = delta(secondary["SupportQA", "high_agreement/multi_support", "all_required_Success@5"])
    high_eighth = delta(secondary["SupportQA", "high_agreement/multi_support", "all_required_Success@8"])
    agreement_fraction = [agreement["groups"][f"high_agreement/{support}"]["queries"] /
                          agreement["groups"][f"full/{support}"]["queries"]
                          for support in ("single_support", "multi_support")]
    size_gains = []
    for group in ("size/full/2", "size/full/3", "full/multi_support"):
        arms = agreement["groups"][group]["configurations"]
        size_gains.append(arms["finetuned/fixed"]["success_hits"]["8"] - arms["pretrained/fixed"]["success_hits"]["8"])
    summary.extend([f"- **SupportQA.** Relative to pretrained Native multi-slot, fine-tuned Native multi-slot changed "
                    f"single-support Success@1 by {single[0]:+.2f} pp and multi-support Success@5 and @8 by "
                    f"{fifth[0]:+.2f} pp and {eighth[0]:+.2f} pp. Fine-tuned Prefixed fixed-slot changed those "
                    f"metrics by {single[4]:+.2f} pp, {fifth[4]:+.2f} pp and {eighth[4]:+.2f} pp across complete systems. "
                    f"Within Prefixed fixed-slot the changes were {single[1]:+.2f} pp, {fifth[1]:+.2f} pp and "
                    f"{eighth[1]:+.2f} pp. The Success@8 gain covers the full shared multi-support cohort.",
                    f"- **Support size.** Minimum sets of two or three propositions account for "
                    f"{sum(size_gains[:2]):,} of the {size_gains[2]:,} net additional fixed-slot successes at rank eight. "
                    "The larger minimum-set groups are sparse.",
                    f"- **High-agreement silver.** On the {high_total:,}-query Sol–Luna subset, single-support Success@1 "
                    f"changed by {high_single[0]:+.2f} pp on Native multi-slot and {high_single[1]:+.2f} pp on Prefixed fixed-slot. "
                    f"Multi-support Success@5 changed by {high_fifth[0]:+.2f} pp and {high_fifth[1]:+.2f} pp, "
                    f"while Success@8 changed by {high_eighth[0]:+.2f} pp and {high_eighth[1]:+.2f} pp. "
                    "The early single-support and deeper complete-set gains persist. The filter retains "
                    f"{agreement_fraction[0]:.1%} of single-support and {agreement_fraction[1]:.1%} of multi-support cases, "
                    "so these results describe a different mix of queries.",
                    "- **PROPSEARCH preservation.** Native multi-slot is the primary preservation test. "
                    f"Native HA and MaxSim MRR changed by {prop_ha[0]:+.2f} pp and {prop_maxsim[0]:+.2f} pp, respectively. "
                    "The prefixed fixed-slot results answer a separate transfer question on proposition statements.",
                    f"- **Secondary result.** NQ MaxSim MRR changed by {maxsim[0]:+.2f} pp within Native multi-slot "
                    f"and {maxsim[1]:+.2f} pp within Prefixed fixed-slot. SQuAD Native HA MRR changed by "
                    f"{squad_ha[0]:+.2f} pp, qualifying its H2P gain. The complete PROPSEARCH proposition-count "
                    "strata are in the full-precision CSV.", ""])
    return {COMPARISON / "report.md": "\n".join(overview), COMPARISON / "summary.md": "\n".join(summary),
            COMPARISON / "ape-metrics.csv": stream.getvalue()}


PAGES = ("report.md", "summary.md")
AUDIT_SECTION = "\n### Historical human labels\n"
LINK = re.compile(r"\[[^\]\n]+\]\(([^)\n]+)\)")


def public_page(name, content):
    if name == "report.md":
        content, marker, removed = content.partition(AUDIT_SECTION)
        if not marker or re.search(r"^#{1,3} ", removed, re.MULTILINE):
            raise ValueError("Expected the local-only section to be the final report section")

    def rewrite(match):
        target = match[1]
        if target in PAGES:
            return match[0]
        if target in {"ape-metrics.csv", "metrics.csv", "provenance/reference.json"} or target in {
            "../" + str((reference_path(name) / "results.json").relative_to(ROOT))
            for name in ("nq", "squad", "propsearch", "supportqa")
        } or target == "../SupportQA/models/APE/reference/agreement.json":
            return ""
        raise ValueError(f"Unexpected link in comparison page: {target}")

    content = LINK.sub(rewrite, content)
    content = re.sub(r"(?: · )+[ \t]*$", "", content, flags=re.MULTILINE)
    content = "\n".join(line.rstrip() for line in content.splitlines())
    content = content.replace("linked CSV", "local full-precision results")
    content = content.replace("in the full-precision CSV", "in the local full-precision results")
    content = re.sub(r"\n{3,}", "\n\n", content)
    return content.rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare existing reports without writing")
    args = parser.parse_args()
    verify_reference()
    inputs = {}
    rows = [*document_rows(inputs), *silver_rows(inputs), *human_rows(inputs)]
    outputs = interface_reports(rows, inputs)
    outputs[COMPARISON / "metrics.csv"] = baseline_csv(rows)
    for name in PAGES:
        outputs[Path("docs/results") / name] = public_page(name, outputs[COMPARISON / name])
    for path, content in outputs.items():
        data = content.encode()
        if path.is_file() and path.read_bytes() == data:
            continue
        require(not args.verify, f"Generated report differs: {path}")
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
    print(f"Verified {len(rows)} baseline aggregate rows and {len(outputs)} comparison outputs.")


if __name__ == "__main__":
    main()
