"""Replay exploratory SupportQA silver agreement and support-size results from frozen ranks."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

from ape_retrieval.supportqa.annotations import unique_object
from ape_retrieval.benchmarks.ape_reference import reference_path, saved_rows, read, require
from ape_retrieval.benchmarks.metrics import SUCCESS_KS
from ape_retrieval.propsearch import sha256
from ape_retrieval.supportqa.diagnostics import support_metrics

DATA = Path("data/benchmarks/supportqa/prepared")
ANNOTATION = Path("runs/retrieval-benchmarks/SupportQA/annotation")
HIGH_AGREEMENT = {"identical_inventory", "strict_containment", "partial_inventory_overlap"}


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line, object_pairs_hook=unique_object)


def inventory(judgment, allowed):
    alternatives = [frozenset(group) for group in judgment["support_sets"]]
    require(all(group and group <= allowed and len(group) == len(raw)
                for group, raw in zip(alternatives, judgment["support_sets"], strict=True)),
            "Invalid proposition IDs in a saved support set")
    return set(alternatives)


def agreement(sol_answerable, luna_answerable, sol, luna):
    if not (sol_answerable and luna_answerable):
        return "not_jointly_answerable"
    if sol & luna:
        if sol == luna:
            return "identical_inventory"
        if sol < luna or luna < sol:
            return "strict_containment"
        return "partial_inventory_overlap"
    if any(a < b or b < a for a in sol for b in luna):
        return "strict_support_set_containment"
    if set().union(*sol) & set().union(*luna):
        return "partial_proposition_overlap"
    return "no_shared_proposition"


def replay():
    sol_manifest = read(ANNOTATION / "sol-6.2/manifest.json")
    luna_manifest = read(ANNOTATION / "luna-6/manifest.json")
    sol_path = DATA / "annotations.jsonl"
    luna_path = ANNOTATION / "luna-6/annotations.jsonl"
    require(sha256(sol_path) == sol_manifest["labels_sha256"] and sha256(luna_path) == luna_manifest["annotations_sha256"],
            "Frozen annotation hashes differ")
    for name, digest in luna_manifest["inputs_sha256"].items():
        require(sha256(DATA / name) == digest, f"Canonical input changed: {name}")
    docs = {r["document_id"]: r for r in records(DATA / "documents.jsonl")}
    decompositions = {}
    checksum = hashlib.sha256()
    for path in sorted((DATA / "decompositions").glob("*.json")):
        checksum.update(f"{sha256(path)}  {path.name}\n".encode())
        row = read(path)
        doc_id = row["document_id"]
        require(doc_id not in decompositions and docs[doc_id]["context_sha256"] == row["context_sha256"],
                f"Decomposition context differs: {doc_id}")
        decompositions[doc_id] = (row["output_sha256"], {p["id"] for p in row["reference_propositions"]})
    require(decompositions.keys() == docs.keys() and checksum.hexdigest() == luna_manifest["decomposition_inventory_sha256"],
            "Frozen decomposition inventory changed")

    all_queries = list(records(DATA / "queries.jsonl"))
    ids = [r["query_id"] for r in all_queries]
    digest = hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    require(len(ids) == len(set(ids)) == sol_manifest["query_count"] == luna_manifest["query_count"]
            and digest == sol_manifest["ordered_query_ids_sha256"] == luna_manifest["ordered_query_ids_sha256"],
            "Canonical query identities differ")
    sol = {r["query_id"]: r for r in records(sol_path)}
    luna = {}
    for context in records(luna_path):
        doc_id = context["document_id"]
        require(context["document_sha256"] == docs[doc_id]["context_sha256"], "Luna document hash differs")
        for qid, row in context["queries"].items():
            require(qid not in luna, f"Duplicate Luna query: {qid}")
            luna[qid] = (doc_id, context["decomposition_version"], row)
    require(ids == list(sol) == list(luna), "Sol and Luna query coverage or order differs")

    classes = {}
    for query in all_queries:
        qid, doc_id = query["query_id"], query["document_id"]
        target = sol[qid]
        other_doc, other_version, other = luna[qid]
        version, allowed = decompositions[doc_id]
        require(doc_id == target["document_id"] == other_doc
                and version == target["decomposition_version"] == other_version
                and query["query"] == other["query"] and query["answers"] == other["native_answers"],
                f"Canonical annotation join differs: {qid}")
        first, second = inventory(target, allowed), inventory(other, allowed)
        classes[qid] = agreement(target["document_answerability"] == "answerable",
                                 other["document_answerability"] == "answerable", first, second)

    target = reference_path("supportqa")
    rank_receipt = target / "results.json"
    frozen_maps = read(target / "context-mappings.json")
    baseline = read(rank_receipt)
    eligible = baseline["query_ids"]
    require(len(eligible) == len(set(eligible)) and not set(eligible) & set(baseline["exclusions"])
            and set(eligible) | set(baseline["exclusions"]) == set(ids), "Rank eligibility differs")
    groups = defaultdict(list)
    for qid in eligible:
        label = sol[qid]
        minimum = min(map(len, label["support_sets"]))
        support = label["support_type"]
        category = classes[qid]
        require(support == ("single_support" if minimum == 1 else "multi_support")
                and minimum == label["minimum_support_cardinality"], f"Wrong Sol support size: {qid}")
        groups[f"full/{support}"].append(qid)
        groups[f"agreement/{category}/{support}"].append(qid)
        groups[f"size/full/{minimum}"].append(qid)
        if category in HIGH_AGREEMENT:
            groups[f"high_agreement/{support}"].append(qid)
            groups[f"size/high_agreement/{minimum}"].append(qid)

    output = {"rank_eligible": len(eligible), "canonical_queries": len(ids),
              "rank_exclusions": dict(Counter(baseline["exclusions"].values())),
              "canonical_agreement_counts": dict(Counter(classes.values())),
              "eligible_agreement_counts": dict(Counter(classes[qid] for qid in eligible)),
              "sources": {"rank_results_sha256": sha256(rank_receipt), "sol_sha256": sha256(sol_path),
                          "luna_sha256": sha256(luna_path), "decompositions_sha256": checksum.hexdigest()},
              "groups": {name: {"query_ids": qids, "queries": len(qids), "configurations": {}}
                         for name, qids in sorted(groups.items())}}
    maps = {}
    rank_rows = {}
    for arm, source in baseline["configuration"].items():
        path = target / arm / "ranks"
        require(source["rank_source"] == str(path), f"Unexpected SupportQA rank directory: {arm}")
        model = arm.split("/")[0]
        observed_slots = {}
        rows = saved_rows(path)
        rank_rows[arm] = rows
        require([r["query_id"] for r in rows] == eligible, f"Saved rank query order differs: {arm}")
        scores = {}
        for r in rows:
            qid, doc_id = r["query_id"], r["document_id"]
            mapping, ranks, slots = r["mapping"], r["ranked_slots"], r["active_slots"]
            require(doc_id == sol[qid]["document_id"] and 1 <= slots <= 8 and sorted(ranks) == list(range(slots))
                    and mapping.keys() <= decompositions[doc_id][1] and set(mapping.values()) <= set(ranks)
                    and len(mapping) == len(set(mapping.values())), f"Invalid saved ranks or mapping: {qid}")
            require(frozen_maps["mappings"][model][doc_id] == {
                "active_slots": slots, "proposition_to_slot": mapping}, f"Frozen SupportQA mapping differs: {qid}")
            observed_slots[doc_id] = slots
            require(maps.setdefault((model, doc_id), (mapping, slots)) == (mapping, slots),
                    f"Mapping changed across query interfaces: {qid}")
            scores[qid] = support_metrics(sol[qid]["support_sets"], mapping, ranks,
                                          SUCCESS_KS)["best_sufficient_set_per_metric"]
        require(observed_slots.keys() == frozen_maps["mappings"][model].keys()
                and len(observed_slots) == frozen_maps["context_counts"][model]
                and dict(Counter(map(str, observed_slots.values()))) == source["context_active_slots"],
                f"Context coverage or slot diagnostics differ: {arm}")
        for name, group in output["groups"].items():
            values = [scores[qid] for qid in group["query_ids"]]
            metrics = {k: math.fsum(row[k] for row in values) / len(values)
                       for k in values[0] if k != "completion_rank"}
            if name.startswith("full/"):
                require(source["groups"][name.replace("full/", "combined/")] == {
                    "queries": len(values), "metrics": metrics}, f"Full saved metrics differ: {arm}/{name}")
            group["configurations"][arm] = {"metrics": metrics,
                "success_hits": {str(k): int(math.fsum(row[f"all_required_Success@{k}"] for row in values)) for k in SUCCESS_KS}}
    require(set(baseline["configuration"]) == {"pretrained/native", "pretrained/fixed", "finetuned/native", "finetuned/fixed"},
            "Missing saved configurations")
    return output, sol, decompositions, rank_rows


def analyze():
    return replay()[0]
