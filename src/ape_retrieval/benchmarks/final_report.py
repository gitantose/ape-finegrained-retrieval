"""Verify the frozen ten-checkpoint comparison and render the two scientific reports."""

from pathlib import Path
import math

from ape_retrieval.benchmarks import human_evaluation as human
from ape_retrieval.benchmarks import evaluation_replay as run
from ape_retrieval.benchmarks.supportqa_agreement import replay
from ape_retrieval.benchmarks.ape_reference import read, require, verify_reference
from ape_retrieval.benchmarks.comparison_report import markdown_table, score_table
from ape_retrieval.checkpoints import checkpoint_identity, checkpoint_path, selected_checkpoints
from ape_retrieval.encode import atomic_json
from ape_retrieval.propsearch import sha256
from ape_retrieval.training_data.selection import selected_arm

ORDER = ("pretrained", "preservation", "finetuned", "hinge", "listwise", "sequential",
         "reverse", "joint", "hinge_listwise", "slot_bce")
SPEC = {
    "Preservation": "Document-side preservation only",
    "CLS epoch 4": "Preservation and query CLS alignment",
    "Hinge": "Preservation and pairwise Hinge",
    "Listwise": "Preservation and set-aware Listwise cross-entropy",
    "CLS → Hinge": "CLS initialization followed by Preservation and Hinge",
    "Hinge → CLS": "Hinge initialization followed by Preservation and CLS",
    "CLS + Hinge": "Joint Preservation, CLS and Hinge",
    "Hinge + Listwise": "Preservation and equal-weight Hinge/Listwise mixture",
    "SlotBCE": "Preservation and masked SlotBCE",
}


def verify_checkpoints(protocol):
    index = selected_checkpoints()
    require(set(index) == set(ORDER) - {"pretrained"}, "Checkpoint inventory differs")
    for model, entry in index.items():
        frozen = protocol["checkpoints"][model]
        local = checkpoint_path(frozen["path"])
        require(local == Path(entry["local_path"]) and all(entry[key] == value for key, value in frozen.items()),
                f"Checkpoint index differs: {model}")
        require(checkpoint_identity(local, frozen["model_sha256"])["model_config_sha256"]
                == frozen["model_config_sha256"], f"Model config differs: {model}")
        receipt = Path(entry["selection_receipt"])
        if model == "finetuned":
            manifest = read(receipt)
            require(manifest["selection_receipt"]["epoch"] == 4, "CLS checkpoint selection differs")
        else:
            require(sha256(receipt) == frozen["selection_sha256"], f"Selection receipt differs: {model}")
            selected_arm(receipt.parent)
    for model, parent in (("sequential", "finetuned"), ("reverse", "hinge")):
        receipt = Path(index[model]["selection_receipt"])
        init = read(receipt.with_name("configuration.json"))["student_initialization"]
        require(init.get("model_sha256", init.get("weight_sha256")) == index[parent]["model_sha256"]
                and checkpoint_path(init["path"]) == Path(index[parent]["local_path"]),
                f"Sequential initialization differs: {model}")


def verified_results():
    protocol = read((run.EXPLORATORY_OUTPUT / "protocol.json"))
    run.verify_protocol(protocol, run.EXPLORATORY_OUTPUT)
    verify_checkpoints(protocol)
    verify_reference()
    cohort = read((run.EXPLORATORY_OUTPUT / "supportqa-cohort.json"))
    agreement, labels, decompositions, ranks = replay()
    require(run.support_cohort(agreement, labels) == cohort, "Corrected SupportQA membership differs")
    reference = run.frozen_references(agreement, labels, decompositions, ranks, cohort)
    require(reference == read(run.EXPLORATORY_OUTPUT / "references.json"), "Frozen baseline replay differs")
    saved_path = run.EXPLORATORY_OUTPUT / "results.json"
    saved = read(saved_path)
    require(saved["protocol_sha256"] == sha256((run.EXPLORATORY_OUTPUT / "protocol.json"))
            and read(run.EXPLORATORY_OUTPUT / "progress.json")["state"] == "complete", "Exploratory result identity differs")
    previous = read(run.REVERSE_OUTPUT / "results.json")
    machine = saved["matched"]
    for name in (*run.SPLITS, "supportqa"):
        inputs = None if name == "supportqa" else run.document_inputs(
            name, protocol["evaluation"][name]["processed_manifest_sha256"])
        for model in ORDER:
            pair = []
            for mode in run.INTERFACES:
                if model in ("pretrained", "finetuned"):
                    key = f"{model}/{mode}"
                    scored = reference["supportqa"][key] if name == "supportqa" else reference["document"][name][key]
                else:
                    if model in run.EXPLORATORY:
                        root, population = run.EXPLORATORY_OUTPUT, read(run.EXPLORATORY_OUTPUT / "evaluation-cohort.json")
                    elif model == "reverse":
                        root, population = run.REVERSE_OUTPUT, cohort
                    else:
                        _, source_protocol = human.arm_source(name, model, mode)
                        root, population = source_protocol.parent, cohort
                    folder = root / "arms" / model / name / mode
                    source = root / "protocol.json"
                    on_disk = read(source)
                    require(on_disk["checkpoints"][model] == protocol["checkpoints"][model]
                            and sha256(root / "supportqa-cohort.json") == protocol["supportqa_cohort_sha256"],
                            f"Prior checkpoint or cohort identity differs: {model}")
                    results, maps, corpus = run.verify_arm(folder, model, name, mode, on_disk,
                        population, labels, decompositions, inputs, protocol_path=source)
                    pair.append((maps, corpus))
                    scored = ({k: run.normalize_support(v) for k,v in results.items()}
                              if name == "supportqa" else results["canonical"])
                for group, row in scored.items():
                    cell = machine[name][f"{mode}/{group}"]
                    require(set(cell) == set(ORDER) and row == cell[model]
                            and set(row["metrics"]) == set(run.METRICS) | ({run.COVERAGE} if name == "supportqa" else set()),
                            f"Final aggregate or metric grid differs: {name}/{model}/{mode}/{group}")
                    if model not in run.EXPLORATORY:
                        require(row == previous["matched"][name][f"{mode}/{group}"][model],
                                f"Historical matched score differs: {name}/{model}/{mode}/{group}")
            require(not pair or pair[0] == pair[1], f"Interface corpus evidence differs: {name}/{model}")
        print(f"Verified all 20 {name} rank sets", flush=True)
    for name, cells in saved["deltas_percentage_points"].items():
        for cell, candidates in cells.items():
            for model, baselines in candidates.items():
                for baseline, metrics in baselines.items():
                    scores = machine[name][cell]
                    require(metrics == {key: 100 * (value - scores[baseline]["metrics"][key])
                                        for key, value in scores[model]["metrics"].items()}, "Frozen signed deltas differ")

    supplemental = human.verify_completion(protocol, cohort, machine, labels, decompositions)
    require(all(saved[key] == value for key, value in supplemental.items()), "Exploratory human result differs")
    original_human = read(human.COMPLETED_HUMAN / "human-retrieval.json")
    original_plan = read(human.COMPLETED_HUMAN / "bootstrap-plan.json")
    human_ranks = human.support_ranks(ORDER, protocol, {})
    judgments, _ = human.human_records(decompositions)
    human_tables = {}
    for group, table in saved["human_matched"].items():
        population, support = group.split("/")
        prior = original_human[population]["groups"][support]
        ids = prior["query_ids"]
        refs = {qid: judgments[population][qid]["alternatives"] for qid in ids}
        require(ids == original_plan["groups"][group]["query_ids"]
                and set(human.support_group(refs).values()) == {support}, f"Invalid human group: {group}")
        scores = human.support_scores(ids, refs, human_ranks)
        by_mode = {}
        for mode in run.INTERFACES:
            by_mode[mode] = {}
            for model in ORDER:
                values = scores[model, mode]
                metrics = {k: math.fsum(values[q][k] for q in ids) / len(ids) for k in next(iter(values.values()))}
                expected = table[mode][model] if model in run.EXPLORATORY else prior["metrics"][f"{model}/{mode}"]
                require(metrics == expected, f"Human qrel replay differs: {group}/{model}/{mode}")
                by_mode[mode][model] = {"queries": len(ids), "metrics": metrics}
        human_tables[group] = by_mode
    sources = (saved_path, (run.EXPLORATORY_OUTPUT / "protocol.json"), (run.EXPLORATORY_OUTPUT / "supportqa-cohort.json"), run.EXPLORATORY_OUTPUT / "bootstrap.json",
               run.EXPLORATORY_OUTPUT / "bootstrap-plan.json", human.COMPLETED_HUMAN / "human-retrieval.json",
               human.COMPLETED_HUMAN / "bootstrap.json", human.COMPLETED_HUMAN / "bootstrap-plan.json")
    intervals = []
    for root in (human.COMPLETED_HUMAN, run.EXPLORATORY_OUTPUT):
        bootstrap = read(root / "bootstrap.json")
        plan = read(root / "bootstrap-plan.json")
        require((plan["seed"], plan["replicates"]) == (42, 10000), "Bootstrap settings differ")
        require(bootstrap["plan_sha256"] == sha256(root / "bootstrap-plan.json"), "Bootstrap plan differs")
        for interval in bootstrap["intervals"]:
            group, mode = interval["group"], interval["interface"]
            a, b = interval["checkpoint"], interval["reference"]
            scores = (human_tables[group][mode] if group.startswith(("blind/", "audit/")) else
                      machine["supportqa"][f"{mode}/{group}"] if "/" in group else machine[group][f"{mode}/H2P"])
            metric = interval["metric"]
            delta = 100 * (scores[a]["metrics"][metric] - scores[b]["metrics"][metric])
            require(math.isclose(delta, interval["delta_pp"], abs_tol=1e-12)
                    and scores[a]["queries"] == scores[b]["queries"] == interval["queries"] == len(plan["groups"][group]["query_ids"])
                    and interval["clusters"] == len(set(plan["groups"][group]["cluster_ids"]))
                    and interval["ci_95_pp"][0] <= interval["ci_95_pp"][1],
                    "Paired contrast differs from its published scores")
            intervals.append(interval)
    deltas = {cohort: {cell: {model: {key: 100 * (value - scores["pretrained"]["metrics"][key])
                                     for key, value in scores[model]["metrics"].items()}
                        for model in ORDER} for cell, scores in table.items()}
              for cohort, table in {**machine, **human_tables}.items()}
    return {"matched": machine, "human": human_tables, "deltas_vs_pretrained_pp": deltas,
            "historical_documents": reference["historical_documents"],
            "historical_supportqa": reference["historical_supportqa"],
            "intervals": intervals, "inputs_sha256": {str(path): sha256(path) for path in sources}}


def score_rows(scores):
    return [{"model": human.DISPLAY[key], "scoring": "", "queries": row["queries"],
             "eligible_queries": row["queries"], "metrics": row["metrics"]}
            for key, row in ((key, scores[key]) for key in ORDER if key in scores)]


def contrast_rows(data):
    intervals = {(r["group"], r["interface"], r["metric"], r["checkpoint"], r["reference"]): r
                 for r in data["intervals"]}
    picks = (
        ("nq", "native", "MRR", "finetuned", "pretrained"),
        ("nq", "fixed", "MRR", "finetuned", "pretrained"),
        ("squad", "native", "MRR", "finetuned", "pretrained"),
        ("squad", "fixed", "MRR", "finetuned", "pretrained"),
        ("nq", "fixed", "MRR", "reverse", "hinge"),
        ("primary/single_support", "fixed", "Success@1", "hinge", "preservation"),
        ("primary/multi_support", "fixed", "Success@5", "hinge", "preservation"),
        ("primary/multi_support", "fixed", "Success@8", "finetuned", "pretrained"),
        ("primary/multi_support", "fixed", "Success@5", "hinge_listwise", "hinge"),
        ("primary/multi_support", "fixed", "Success@5", "hinge_listwise", "listwise"),
        ("audit/multi_support", "fixed", "Success@5", "hinge_listwise", "hinge"),
        ("blind/multi_support", "fixed", "Success@5", "hinge_listwise", "hinge"),
        ("primary/single_support", "fixed", "Success@1", "slot_bce", "preservation"),
        ("primary/single_support", "fixed", "Success@1", "slot_bce", "hinge"),
        ("propsearch", "native", "MRR", "hinge", "pretrained"),
        ("propsearch", "native", "MRR", "hinge_listwise", "hinge"),
        ("propsearch", "native", "MRR", "hinge_listwise", "listwise"),
        ("propsearch", "native", "MRR", "slot_bce", "preservation"),
        ("propsearch", "native", "MRR", "reverse", "sequential"),
    )
    if data.get("fresh"):
        picks = []
        for name, cells in data["matched"].items():
            for mode in run.INTERFACES:
                endpoints = (("primary/single_support", "Success@1"), ("primary/multi_support", "Success@5")) if name == "supportqa" else (("H2P", "MRR"),)
                for group, metric in endpoints:
                    rows = cells.get(f"{mode}/{group}", {})
                    candidates = [m for m in rows if m != "pretrained"]
                    if candidates:
                        best = max(candidates, key=lambda m: rows[m]["metrics"][metric])
                        worst = min(candidates, key=lambda m: rows[m]["metrics"][metric])
                        picks.extend((group if name == "supportqa" else name, mode, metric, m, "pretrained")
                                     for m in dict.fromkeys((best, worst)))
        picks.extend((row["group"], row["interface"], row["metric"], row["checkpoint"], row["reference"])
                     for row in data["intervals"] if row["group"].startswith(("audit/", "blind/"))
                     and row["interface"] == "fixed" and row["metric"] in ("Success@1", "Success@5")
                     and row["reference"] == "pretrained")
    lines = []
    for group, mode, metric, model, base in picks:
        scores = (data["human"].get(group, {}).get(mode, {}) if group.startswith(("audit/", "blind/"))
                  else data["matched"].get("supportqa", {}).get(f"{mode}/{group}", {}) if "/" in group
                  else data["matched"].get(group, {}).get(f"{mode}/H2P", {}))
        if (model not in scores or base not in scores) and data.get("fresh"):
            continue
        before, after = scores[base]["metrics"][metric], scores[model]["metrics"][metric]
        interval = intervals.get((group, mode, metric, model, base))
        label = group.replace("primary/", "Silver · ").replace("audit/", "Risk audit · ").replace("blind/", "Blind · ")
        label = label.replace("_", " ")
        if group in run.SPLITS:
            label = run.LABELS[group]
        lines.append((label, run.INTERFACES[mode], scores[model]["queries"], metric,
                      f"{human.DISPLAY[model]} vs {human.DISPLAY[base]}",
                      f"{after:.4f}", f"{before:.4f}", run.signed_pp(100 * (after-before)),
                      human.format_interval(interval) if interval else "—"))
    return markdown_table(("Population", "Query interface", "Queries", "Endpoint", "Contrast",
                           "Checkpoint", "Reference", "Δ pp", "95% interval (pp)"), lines)


def render(data):
    protocol = [
        "Native multi-slot uses the unprefixed query and all active query slots. Prefixed fixed-slot uses "
        "the literal `query: ` prefix and decoder slot 0. Both interfaces share document vectors within a checkpoint.",
        "NQ and SQuAD measure retrieval over their complete native candidate populations. PROPSEARCH uses all "
        "release sentence candidates. Native PROPSEARCH H2P MRR is the primary preservation endpoint. "
        "Document retrieval reports first-positive mean reciprocal rank (MRR), Recall and Success at ranks 1–8.",
        "SupportQA ranks slots within the supplied context. A frozen mean-pooled BGE-small teacher and Hungarian "
        "assignment map propositions to slots independently of the query. Complete-set Success@k requires every "
        "member of at least one sufficient alternative within the first k slots. Single-support Success@1 "
        "measures early evidence ranking. Unmapped targets remain in the denominator.",
        "The corrected 6,016-query silver population uses Sol qrels. The 4,265-query high-agreement subset requires "
        "both judges to mark the source answerable and to share an identical complete alternative. The human "
        "qrel cohorts are separate: 150 supported cases from the model-visible risk audit and 99 supported cases "
        "from the blind high-agreement draw.",
    ]
    fresh = data.get("fresh", False)
    if fresh:
        protocol[3] = ("SupportQA silver uses frozen Sol alternatives. The high-agreement table requires pinned Luna "
                       "annotations. The risk-stratified audit and blind sample use separate human qrels.")
    full = ["# Complete APE held-out comparison", "", "## Protocol and checkpoints", "",
            *[line for paragraph in protocol for line in (paragraph, "")],
            "All adapted weights were selected on grouped development validation. The Hinge + Listwise and "
            "SlotBCE benchmarks were chosen after the earlier held-out results and are exploratory.", "",
            *markdown_table(("Checkpoint", "Training objective or sequence"),
                            [("Pretrained APE", "Original upstream checkpoint"), *SPEC.items()]),
            "[Reproduction and input requirements](../reproduction.md) · [Findings](summary.md)", ""]
    if fresh:
        full[0] = "# Fresh APE held-out comparison"
        full[12:] = ["Scores come from completed fresh arms. Missing benchmarks and label groups have no table. "
                     "The thesis report retains the historical external references.", "", "[Findings](summary.md)", ""]
    for name, cells in data["matched"].items():
        full += [f"## {run.LABELS[name]}", ""]
        if name != "supportqa":
            split = "Evaluation split (release label: train)" if name == "propsearch" else run.SPLITS[name].capitalize()
            size = cells["native/H2P"]["pretrained"]["queries"]
            full += [f"{split}, {size:,} queries.", ""]
        for mode, title in run.INTERFACES.items():
            full += [f"### {title}", ""]
            for cell, scores in cells.items():
                interface, group = cell.split("/", 1)
                if interface == mode:
                    label = group.replace("_", " ").replace("/", " · ")
                    full += [f"#### {label} ({scores['pretrained']['queries']:,} queries)", "",
                             *score_table(score_rows(scores), [*run.METRICS, *([run.COVERAGE] if name == "supportqa" else [])],
                                          support_counts=True)]
        dense_documents = [row for row in data.get("fresh_dense_documents", [])
                           if row["benchmark"] == run.LABELS[name]]
        dense_support = data.get("fresh_dense_supportqa", {})
        if name == "supportqa" and dense_support:
            full += ["### Fresh external baselines", "",
                     "The dense models use native queries and rank proposition text within the source context.", ""]
            for group in next(iter(dense_support.values())):
                rows = [dict(values[group], model=model, scoring="", eligible_queries=values[group]["queries"])
                        for model, values in dense_support.items()]
                full += [f"#### {group}", "", *score_table(rows, [*run.METRICS, run.COVERAGE], support_counts=True)]
        elif dense_documents:
            full += ["### Fresh external baselines · native queries", "",
                     *score_table(dense_documents, run.METRICS, split_label=run.SPLITS[name], highlight=False)]
        external = data["historical_supportqa"] if name == "supportqa" else data["historical_documents"]
        if external:
            full += ["### Historical external references", "",
                     "The frozen candidate populations match. The external models use their historical query "
                     "protocols and rank proposition text on SupportQA.", ""]
        if name == "supportqa":
            for group in data["historical_supportqa"].get("BGE-small", {}):
                scores = [dict(rows[group], model=model, scoring="", eligible_queries=rows[group]["queries"])
                          for model, rows in data["historical_supportqa"].items() if model != "APE"]
                full += [f"#### {group}", "", *score_table(scores, [*run.METRICS, run.COVERAGE], support_counts=True)]
            for population, title in (("audit", "Risk-stratified human audit"), ("blind", "Blind human review")):
                if not fresh or any(group.startswith(population + "/") for group in data["human"]):
                    full += [f"### {title}", ""]
                for group, modes in data["human"].items():
                    if group.startswith(population + "/"):
                        for mode, scores in modes.items():
                            support = group.split("/")[1].replace("_", " ")
                            full += [f"#### {run.INTERFACES[mode]} · {support}", "",
                                     *score_table(score_rows(scores), [*run.METRICS, run.COVERAGE], support_counts=True)]
        elif external:
            rows = [r for r in data["historical_documents"] if r["benchmark"] == run.LABELS[name] and r["model"] != "APE"]
            full += score_table(rows, run.METRICS, split_label=run.SPLITS[name], highlight=False)

    summary = ["# APE retrieval findings", "",
               "The ten-checkpoint comparison finds an interface-dependent trade-off between evidence ranking "
               "and preservation. Native PROPSEARCH H2P measures retrieval of the source sentence from an "
               "atomic proposition query. SupportQA measures the first sufficient single proposition at rank 1 "
               "and completion of any sufficient multi-proposition set by rank 5.", "",
               "- **Query interface matters.** CLS improves fixed-slot H2P MRR over pretrained on NQ and "
               "SQuAD. Under native queries, its NQ H2P MRR falls. The highest fixed-slot APE H2P MRR comes "
               "from CLS → Hinge on NQ and Hinge → CLS on SQuAD. Reverse Hinge → CLS improves document "
               "retrieval over starting Hinge and weakens early evidence ranking on SupportQA.",
               "- **Ranking supervision helps evidence retrieval.** Hinge outperforms Preservation on early "
               "fixed-slot silver endpoints and stays close to pretrained APE on native PROPSEARCH.",
               "- **The exploratory losses show trade-offs.** The mixture improves the early fixed-slot silver "
               "endpoints over Hinge with a native PROPSEARCH drop. Against Listwise, it improves preservation "
               "and single-support Success@1, while their multi-support Success@5 difference is uncertain. "
               "SlotBCE improves early silver evidence ranking over Preservation. Hinge retains a higher "
               "single-support Success@1 and native PROPSEARCH H2P MRR.", "",
               "## Selected matched contrasts", "", *contrast_rows(data),
               "Scores are fractions. Deltas are signed percentage points. The 95% paired context-cluster "
               "intervals describe evaluation-sample uncertainty for fixed checkpoints. All adaptations use "
               "one training seed. The two human populations have distinct sampling designs and do not "
               "estimate population prevalence. Human qrels assess retrieval under a teacher-based mapping. "
               "The sequential checkpoints have different update ancestries.", "",
               "[Complete results](report.md) · [Reproduction](../reproduction.md)", ""]
    if fresh:
        summary = ["# Fresh APE retrieval comparison", "",
                   "These comparisons use fresh ranks and matched query populations. The full report lists the "
                   "metrics for every scored checkpoint and interface.", "",
                   *contrast_rows(data),
                   "Deltas are signed percentage points. Paired context-cluster intervals quantify evaluation-sample "
                   "uncertainty for fixed checkpoints. The human cohorts follow distinct sampling designs.", "",
                   "[Complete results](report.md)", ""]
    return {"report.md": "\n".join(full), "summary.md": "\n".join(summary)}


def generate(verify):
    data = verified_results()
    output = run.EXPLORATORY_OUTPUT.parent / "final-results.json"
    pages = render(data)
    if verify:
        require(read(output) == data, "Final machine-readable results differ")
    else:
        atomic_json(output, data)
    for name, content in pages.items():
        path = Path("docs/results") / name
        if verify:
            require(path.read_text() == content, f"Generated report differs: {path}")
        else:
            stage = path.with_suffix(".tmp")
            stage.write_text(content)
            stage.replace(path)
    print("Verified 80 benchmark rank sets and both final reports.", flush=True)
