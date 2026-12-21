"""Replay completed fresh arms through the same metric and report pipeline."""

from pathlib import Path
import math

from ape_retrieval.benchmarks import ape_evaluation as evaluate
from ape_retrieval.benchmarks import human_evaluation as human
from ape_retrieval.benchmarks import evaluation_replay as run
from ape_retrieval.benchmarks.ape_reference import read, require, saved_rows, replay_document_metrics
from ape_retrieval.benchmarks.metrics import query_metrics
from ape_retrieval.encode import atomic_json
from ape_retrieval.propsearch import sha256
from ape_retrieval.supportqa.release import frozen_scoring


def checked_rows(folder, name, mode, digest, reference):
    status = read(folder / "status.json")
    receipt = read(folder / "arm.json")
    require(status["state"] == "complete" and receipt["protocol"] == "heldout-scoring-v1"
            and (receipt["benchmark"], receipt["interface"], receipt["input_sha256"]) == (name, mode, digest)
            and receipt["reference"] == reference and receipt["dtype"] == "float32"
            and not receipt["tf32"], f"Fresh arm identity differs: {folder}")
    for path, key in (("ranks/progress.json", "rank_index_sha256"), ("metrics.json", "metrics_sha256")):
        require(sha256(folder / path) == receipt[key], f"Fresh arm artifact differs: {folder / path}")
    rows = saved_rows(folder / "ranks")
    require(len(rows) == receipt["queries"] and len({r["query_id"] for r in rows}) == len(rows),
            f"Fresh arm query coverage differs: {folder}")
    return receipt, rows


def estimates(groups, ranks, queries, contrasts):
    results, intervals = {}, []
    for group, refs in groups.items():
        ids = list(refs)
        scores = human.support_scores(ids, refs, ranks)
        table = {}
        for (model, mode), values in scores.items():
            metrics = {k: math.fsum(values[q][k] for q in ids) / len(ids) for k in next(iter(values.values()))}
            table.setdefault(mode, {})[model] = {"queries": len(ids), "metrics": metrics}
        results[group] = table
        endpoints = ["Success@1" if group.endswith("single_support") else "Success@5",
                     "Success@8", run.COVERAGE]
        if "/" in group and contrasts:
            intervals.extend(human.compare({group: {"query_ids": ids, "cluster_ids": [queries[q] for q in ids],
                "interfaces": list(run.INTERFACES), "endpoints": endpoints}}, scores, contrasts=contrasts))
    return results, intervals


def replay_suite(suite, models, names):
    contrasts = [pair for pair in (*human.CONTRASTS, *human.COMPLETION_CONTRASTS) if set(pair) <= set(models)]
    matched, human_tables, intervals, receipts = {}, {}, [], {}
    identities, devices = {}, set()
    for name in names:
        view = frozen_scoring() if name == "supportqa" else None
        digest, corpus, queries, labels, props, identity = evaluate.fresh_inputs(name, scoring_view=view)
        ranks, scores = {}, {}
        ids = [row["query_id"] for row in queries]
        for model in models:
            corpora, mappings = [], []
            for mode in run.INTERFACES:
                folder = suite / model / name / mode
                receipt, rows = checked_rows(folder, name, mode, digest, identity["reference"])
                receipts[f"{model}/{name}/{mode}"] = sha256(folder / "arm.json")
                checkpoint = {k: v for k, v in receipt.items() if k in ("model_sha256", "model_config_sha256")}
                require(identities.setdefault(model, checkpoint) == checkpoint
                        and (model != "pretrained" or (receipt["model"] == "pretrained"
                             and checkpoint["model_sha256"] == identity["reference"]["model_sha256"])),
                        f"Inconsistent checkpoint identity: {model}")
                devices.add(receipt["device"].split(":")[0])
                require([row["query_id"] for row in rows] == ids, f"Fresh arm query order differs: {folder}")
                corpora.append(receipt["corpus_progress_sha256"])
                key = (model, mode)
                if view is not None:
                    _, maps = run.support_summary(rows, view["cohort"], labels,
                                                   {doc: (None, {p for p, _ in values}) for doc, values in props.items()})
                    mappings.append(maps)
                    ranks[key] = {row["query_id"]: row for row in rows}
                else:
                    aggregate = replay_document_metrics(name, rows, (corpus, queries), mode, set())
                    require(aggregate == read(folder / "metrics.json"), f"Fresh metrics differ: {folder}")
                    for rule, value in aggregate["canonical"].items():
                        matched.setdefault(name, {}).setdefault(f"{mode}/{rule}", {})[model] = value
                    if mode == "native" or name != "propsearch":
                        scores[key] = {r["query_id"]: query_metrics(r["aggregations"]["H2P"]["positive_ranks"], (1,))
                                       for r in rows}
            require(corpora[0] == corpora[1] and (not mappings or mappings[0] == mappings[1]),
                    f"Interfaces used different document evidence: {model}/{name}")
        if view is not None:
            query_docs = {q["query_id"]: q["document_id"] for q in queries}
            silver = {group: {qid: labels[qid]["support_sets"] for qid in members}
                      for group, members in view["cohort"]["groups"].items()}
            tables, paired = estimates(silver, ranks, query_docs, contrasts)
            matched[name] = {f"{mode}/{group}": rows for group, modes in tables.items() for mode, rows in modes.items()}
            intervals.extend(paired)
            human_groups = {}
            for population, cases in view["human"].items():
                refs = {qid: row["alternatives"] for qid, row in cases.items() if row["alternatives"]}
                classes = human.support_group(refs)
                human_groups.update({f"{population}/{group}": {qid: refs[qid] for qid in sorted(refs) if classes[qid] == group}
                                     for group in run.SUPPORT_CLASSES})
            human_tables, paired = estimates(human_groups, ranks, query_docs, contrasts)
            intervals.extend(paired)
        elif contrasts:
            require(all(len(q["positive_ids"]) == 1 for q in queries), f"Source-context cluster identity differs: {name}")
            intervals.extend(human.compare({name: {"query_ids": ids,
                "cluster_ids": [q["positive_ids"][0] for q in queries],
                "interfaces": ["native"] if name == "propsearch" else list(run.INTERFACES),
                "endpoints": ["MRR"]}}, scores, contrasts=contrasts))
    require(len(devices) == 1, "Fresh comparison mixes CPU and CUDA ranks")
    return {"fresh": True, "device_type": devices.pop(), "models": identities, "matched": matched, "human": human_tables,
            "historical_documents": [], "historical_supportqa": {}, "intervals": intervals,
            "arm_receipts_sha256": receipts, "bootstrap": {"seed": human.SEED, "replicates": human.REPLICATES}}



def dense_references(root, names, devices):
    from ape_retrieval.benchmarks import dense

    documents, support, receipts = [], {}, {}
    for folder in sorted((root / "dense").glob("*/*")):
        name, benchmark = folder.relative_to(root / "dense").parts
        require(name in dense.MODEL_NAMES and benchmark in names, f"Unexpected dense arm: {folder}")
        view = frozen_scoring() if benchmark == "supportqa" else None
        inputs = evaluate.fresh_inputs(benchmark, scoring_view=view)
        metrics, device = dense.checked_arm(folder, benchmark, name, inputs, view["cohort"]["groups"] if view else None)
        require(device in devices, f"Dense and APE devices differ: {folder}")
        model = dense.MODEL_NAMES[name]
        receipts[f"{name}/{benchmark}"] = sha256(folder / "arm.json")
        if view is None:
            rule = read(dense.CONFIG)["baselines"][name]["score"]
            documents.append(dict(metrics, benchmark=run.LABELS[benchmark], cohort=run.SPLITS[benchmark],
                                  model=model, scoring=rule))
        else:
            support[model] = metrics
    return documents, support, receipts

def generate(suite, output, verify, baselines=None):
    from ape_retrieval.benchmarks.final_report import ORDER, render

    root = suite.resolve()
    require(root.is_dir(), f"Fresh suite does not exist: {suite}")
    for path in root.glob("*/*/*/arm.json"):
        model, benchmark, mode, _ = path.relative_to(root).parts
        if model == "dense":
            continue
        require(model in ORDER and benchmark in (*run.SPLITS, "supportqa") and mode in run.INTERFACES,
                f"Unrecognized model, benchmark or interface path: {path}")
    models = [key for key in ORDER if (root / key).is_dir()]
    require("pretrained" in models, "Supply the pretrained reference in the fresh suite")
    names = [name for name in (*run.SPLITS, "supportqa") if any((root / key / name).is_dir() for key in models)]
    require(names, "Supply completed fresh evaluation arms")
    require(output.resolve().is_relative_to(root) and output.resolve() != root
            and not any(output.resolve().is_relative_to(root / model) for model in models),
            "Put fresh comparison reports in a separate directory inside the fresh suite")
    data = replay_suite(root, models, names)
    documents, support, dense_receipts = dense_references(root, names, {data["device_type"]})
    require(not dense_receipts or baselines is None, "Choose fresh dense arms or archived external aggregates")
    if dense_receipts:
        data.update(fresh_dense_documents=documents, fresh_dense_supportqa=support,
                    dense_arm_receipts_sha256=dense_receipts)
    if baselines is not None:
        from ape_retrieval.supportqa.release import CONFIG

        digest = sha256(baselines)
        require(digest == read(CONFIG)["external_reference_sha256"], "External baseline aggregates differ")
        reference = read(baselines)
        data["historical_documents"] = reference["historical_documents"]
        groups = {cell.split("/", 1)[1] for cell in data["matched"].get("supportqa", {})}
        data["historical_supportqa"] = {model: {key: value for key, value in rows.items() if key in groups}
                                        for model, rows in reference["historical_supportqa"].items()} if groups else {}
        data["external_reference_sha256"] = digest
    pages = render(data)
    if verify:
        require(read(output / "results.json") == data
                and all((output / name).read_text() == value for name, value in pages.items()),
                "Saved fresh report differs")
    else:
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / "results.json", data)
        for name, content in pages.items():
            path = output / name
            temp = path.with_suffix(".tmp")
            temp.write_text(content)
            temp.replace(path)
    print(f"Verified {len(models)} checkpoints across {len(names)} fresh benchmarks")
