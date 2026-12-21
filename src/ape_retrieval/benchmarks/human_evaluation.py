"""Human qrel validation, SupportQA rank replay, and paired bootstrap."""

import math
from pathlib import Path

import numpy as np

from ape_retrieval.benchmarks import evaluation_replay as run
from ape_retrieval.benchmarks.ape_reference import read, require, saved_rows
from ape_retrieval.benchmarks.metrics import SUCCESS_KS, query_metrics
from ape_retrieval.benchmarks.supportqa_agreement import ANNOTATION, inventory, records
from ape_retrieval.propsearch import sha256
from ape_retrieval.supportqa.diagnostics import support_metrics

OUTPUT = run.ROOT / "comparison/supportqa-human-v1"
HUMAN = ANNOTATION / "human"
MODELS = {
    "pretrained": "Pretrained APE", "finetuned": "CLS epoch 4", "preservation": "Preservation",
    "hinge": "Hinge", "listwise": "Listwise", "sequential": "CLS → Hinge",
    "joint": "CLS + Hinge", "reverse": "Hinge → CLS",
}
CONTRASTS = (("hinge", "pretrained"), ("hinge", "preservation"),
             ("sequential", "finetuned"), ("sequential", "hinge"),
             ("sequential", "joint"), ("reverse", "sequential"))
SEED = 42
REPLICATES = 10_000


COMPLETED_HUMAN = run.PRIOR.with_name("supportqa-human-v2")
COMPLETION_CONTRASTS = tuple((model, base) for model, bases in (
    ("hinge_listwise", ("hinge", "listwise", "pretrained")),
    ("slot_bce", ("hinge", "listwise", "preservation", "pretrained")),
) for base in bases)
DISPLAY = {**MODELS, "hinge_listwise": "Hinge + Listwise", "slot_bce": "SlotBCE"}


def human_records(decomp, source=OUTPUT):
    snapshot = source / "blind-readback.json"
    frozen = read(source / "freeze.json")
    manifest = HUMAN / "blind-v1/manifest.json"
    audit = HUMAN / "review-v1.json"
    require(sha256(snapshot) == frozen["readback_sha256"] and not snapshot.stat().st_mode & 0o222
            and sha256(manifest) == frozen["manifest_sha256"]
            and sha256(audit) == "9a1972cdae5e6e38d83a43645427a854d8b2d38d4ac917fc67cfc219a05c1a09",
            "Frozen human input identity differs")
    blind = read(snapshot)
    sample = read(manifest)["sample"]
    require(len(sample) == len({row["document_id"] for row in sample}) == 100
            and {row["query_id"] for row in sample} == blind["decisions"].keys(),
            "Frozen blind membership differs")
    audit_rows = read(audit)
    require(audit_rows["selection"]["selected"].keys() == audit_rows["decisions"].keys(), "Audit queue differs")
    queries = {v["query_id"]: v["document_id"] for v in records(run.PREPARED / "queries.jsonl")}
    joined = {}
    for name, state in (("blind", blind), ("audit", audit_rows)):
        cases = {}
        for qid, row in state["decisions"].items():
            require(row["status"] == "complete", f"Unfinished human case: {qid}")
            judgment = row["judgment"]
            alt = judgment.get("alternatives", judgment.get("support_sets"))
            doc = queries[qid]
            sets = inventory({"support_sets": alt}, decomp[doc][1])
            require(len(sets) == len(alt) and not any(a < b for a in sets for b in sets), f"Invalid human sets: {qid}")
            answer = judgment.get("answerability") or judgment["source"]["answerability"]
            require(not alt or answer == "answerable", f"Invalid human support: {qid}")
            cases[qid] = {"document_id": doc, "answerability": answer, "alternatives": alt,
                          "defects": judgment["defects"]}
        joined[name] = cases
    require(all(joined["blind"][row["query_id"]]["document_id"] == row["document_id"] for row in sample),
            "Blind context identity changed")
    return joined, {str(path): sha256(path) for path in (snapshot, manifest, audit, source / "freeze.json")}


def arm_source(name, model, mode):
    if model in ("pretrained", "finetuned"):
        return run.reference_path(name) / model / mode, None
    root = (run.PRIOR if model in run.PRIOR_CANDIDATES else
            run.CLS_HINGE_OUTPUT if model in run.CLS_HINGE else run.REVERSE_OUTPUT if model == "reverse" else run.EXPLORATORY_OUTPUT)
    return root / "arms" / model / name / mode, root / "protocol.json"


def arm_rows(name, model, mode, protocol, pins):
    folder, source_protocol = arm_source(name, model, mode)
    if source_protocol is not None:
        receipt = read(folder / "receipt.json")
        require(receipt["protocol_sha256"] == sha256(source_protocol)
                and receipt["checkpoint"] == protocol["checkpoints"][model]
                and (receipt["benchmark"], receipt["interface"]) == (name, mode), f"Arm identity differs: {folder}")
        for path, digest in receipt["files_sha256"].items():
            require(sha256(folder / path) == digest, f"Arm artifact differs: {folder / path}")
        pins[str(folder / "receipt.json")] = sha256(folder / "receipt.json")
    else:
        path = folder / "ranks/progress.json"
        expected = read(run.PROVENANCE / "reference.json")["files_sha256"][str(path)]
        require(sha256(path) == expected, f"Frozen reference rank index differs: {path}")
        pins[str(path)] = expected
    return saved_rows(folder / "ranks")


def support_scores(qids, refs, ranks):
    result = {}
    for key, rows in ranks.items():
        result[key] = {}
        for qid in qids:
            row = rows[qid]
            values = support_metrics(refs[qid], row["mapping"], row["ranked_slots"], SUCCESS_KS)
            result[key][qid] = run.normalize_support({"queries": 1, "metrics": {
                k: v for k, v in values["best_sufficient_set_per_metric"].items() if k != "completion_rank"}})["metrics"]
    return result


def support_group(refs):
    return {qid: "single_support" if min(map(len, alt)) == 1 else "multi_support" for qid, alt in refs.items()}


def bootstrap(clusters, values):
    """Resample whole contexts and retain the query-macro denominator in each draw."""
    _, inverse = np.unique(clusters, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.zeros((len(counts), values.shape[1]))
    np.add.at(sums, inverse, values)
    rng = np.random.default_rng(SEED)
    distribution = np.empty((REPLICATES, values.shape[1]))
    for start in range(0, REPLICATES, 32):
        stop = min(start + 32, REPLICATES)
        draw = rng.integers(len(counts), size=(stop-start, len(counts)))
        distribution[start:stop] = 100 * sums[draw].sum(axis=1) / counts[draw].sum(axis=1)[:, None]
    return np.percentile(distribution, [2.5, 97.5], axis=0).T.tolist()


def compare(inputs, scores, *, contrasts=CONTRASTS):
    results = []
    for group, spec in inputs.items():
        ids, clusters = spec["query_ids"], spec["cluster_ids"]
        columns = [(mode, endpoint, model, base) for mode in spec["interfaces"]
                   for endpoint in spec["endpoints"] for model, base in contrasts]
        values = np.asarray([[scores[model, mode][qid][endpoint] - scores[base, mode][qid][endpoint]
                             for mode, endpoint, model, base in columns] for qid in ids])
        intervals = bootstrap(clusters, values) if ids else [None] * len(columns)
        for i, (mode, endpoint, model, base) in enumerate(columns):
            results.append({"group": group, "interface": mode, "metric": endpoint, "checkpoint": model, "reference": base,
                            "queries": len(ids), "clusters": len(set(clusters)),
                            "delta_pp": float(values[:, i].mean() * 100) if ids else None, "ci_95_pp": intervals[i]})
    return results


def support_ranks(models, protocol, pins):
    result = {}
    for model in models:
        for mode in run.INTERFACES:
            if model in run.EXPLORATORY:
                rows = saved_rows(arm_source("supportqa", model, mode)[0] / "ranks")
            else:
                rows = arm_rows("supportqa", model, mode, protocol, pins)
                folder = COMPLETED_HUMAN / "increment" / model / mode
                receipt = read(folder / "receipt.json")
                require(receipt["checkpoint"] == protocol["checkpoints"][model] and receipt["interface"] == mode,
                        f"Incremental evidence identity differs: {model}/{mode}")
                for path, digest in receipt["files_sha256"].items():
                    require(sha256(Path(path)) == digest, f"Incremental artifact differs: {path}")
                pins[str(folder / "receipt.json")] = sha256(folder / "receipt.json")
                rows += saved_rows(folder / "ranks")
            keyed = {row["query_id"]: row for row in rows}
            require(len(rows) == len(keyed), f"Duplicate SupportQA ranks: {model}/{mode}")
            result[model, mode] = keyed
    return result


def verify_completion(protocol, cohort, machine, sol, decomp):
    plan = read(run.EXPLORATORY_OUTPUT / "bootstrap-plan.json")
    contrasts = [tuple(pair) for pair in plan["contrasts"]]
    require(tuple(contrasts) == COMPLETION_CONTRASTS and plan["seed"] == SEED
            and plan["replicates"] == REPLICATES, "Frozen bootstrap settings differ")
    models = list(dict.fromkeys(model for pair in contrasts for model in pair))
    pins = {}
    ranks = support_ranks(models, protocol, pins)
    data = read(COMPLETED_HUMAN / "human-retrieval.json")
    audit_scores = read(COMPLETED_HUMAN / "audit-per-query.json")
    judgments, human_pins = human_records(decomp, OUTPUT)
    pins.update(human_pins)
    intervals = []
    human_rows, human_deltas = {}, {}
    for name, spec in plan["groups"].items():
        ids, clusters = spec["query_ids"], spec["cluster_ids"]
        group, _, support = name.partition("/")
        if support:
            if group in judgments:
                refs = {qid: judgments[group][qid]["alternatives"] for qid in ids}
                published = data[group]["groups"][support]
                require(ids == published["query_ids"] and all(support_group(refs)[qid] == support
                        and judgments[group][qid]["document_id"] == doc for qid, doc in zip(ids, clusters, strict=True)),
                        f"Human bootstrap/qrel membership differs: {name}")
            else:
                require(ids == cohort["groups"][name]
                        and all(sol[qid]["document_id"] == doc for qid, doc in zip(ids, clusters, strict=True)),
                        f"Silver bootstrap membership differs: {name}")
                refs = {qid: sol[qid]["support_sets"] for qid in ids}
            require(all(rows[qid]["document_id"] == doc for rows in ranks.values()
                        for qid, doc in zip(ids, clusters, strict=True)), f"SupportQA context identity differs: {name}")
            scores = support_scores(ids, refs, ranks)
            if group in judgments:
                human_rows[name], human_deltas[name] = {}, {}
                for mode in run.INTERFACES:
                    means = {}
                    for model in models:
                        scores_by_id = scores[model, mode]
                        metrics = {k: math.fsum(scores_by_id[qid][k] for qid in ids) / len(ids)
                                   for k in next(iter(scores_by_id.values()))}
                        if model not in run.EXPLORATORY:
                            require(metrics == published["metrics"][f"{model}/{mode}"], f"Human reference replay differs: {name}")
                            if group == "audit":
                                require(all(scores_by_id[qid] == audit_scores[f"{model}/{mode}"][qid] for qid in ids),
                                        f"Human audit per-query reference differs: {model}/{mode}")
                        means[model] = metrics
                    human_rows[name][mode] = means
                    human_deltas[name][mode] = {
                        f"{model}/{base}": {key: 100 * (means[model][key] - means[base][key]) for key in means[model]}
                        for model, base in contrasts}
            else:
                for (model, mode), scores_by_id in scores.items():
                    expected = machine["supportqa"][f"{mode}/{name}"][model]
                    require(expected["queries"] == len(ids) and all(
                        math.fsum(scores_by_id[qid][k] for qid in ids) / len(ids) == v
                        for k, v in expected["metrics"].items()), f"Silver metric replay differs: {name}/{model}/{mode}")
        else:
            _, queries = run.document_inputs(group, protocol["evaluation"][group]["processed_manifest_sha256"])
            require([q["query_id"] for q in queries] == ids and all(q["positive_ids"] == [doc]
                    for q, doc in zip(queries, clusters, strict=True)), f"Document bootstrap membership differs: {group}")
            scores = {}
            for model in models:
                for mode in spec["interfaces"]:
                    rows = (saved_rows(arm_source(group, model, mode)[0] / "ranks") if model in run.EXPLORATORY
                            else arm_rows(group, model, mode, protocol, pins))
                    require([r["query_id"] for r in rows] == ids, f"Document ranks differ: {group}/{model}/{mode}")
                    scores[model, mode] = {r["query_id"]: query_metrics(r["aggregations"]["H2P"]["positive_ranks"], (1,))
                                           for r in rows}
                    expected = machine[group][f"{mode}/H2P"][model]
                    require(expected["queries"] == len(ids) and math.isclose(
                        math.fsum(row["MRR"] for row in scores[model, mode].values()) / len(ids),
                        expected["metrics"]["MRR"], rel_tol=1e-14), f"Document MRR differs: {group}/{model}/{mode}")
        intervals.extend(compare({name: spec}, scores, contrasts=contrasts))

    require(read(run.EXPLORATORY_OUTPUT / "bootstrap.json") == {
        "plan_sha256": sha256(run.EXPLORATORY_OUTPUT / "bootstrap-plan.json"),
        "input_sha256": pins, "intervals": intervals}, "Completion bootstrap replay differs")
    return {"human_matched": human_rows, "human_deltas_percentage_points": human_deltas}


def format_interval(row):
    lo, hi = row["ci_95_pp"]
    return f"[{lo:+.2f}, {hi:+.2f}]"
