"""Prepare the verified SupportQA scoring view from release records."""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from ape_retrieval.benchmarks.ape_reference import read, require
from ape_retrieval.benchmarks.supportqa_agreement import inventory, records
from ape_retrieval.encode import atomic_json
from ape_retrieval.propsearch import sha256

RAW = Path("data/benchmarks/supportqa/raw")
SCORING = RAW.parent / "prepared/scoring-v1.json"
AUDIT = Path("configs/supportqa-human-v1.json")
CONFIG = Path("configs/evaluation.json")
SUPPORT_CLASSES = ("single_support", "multi_support")


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def release_projection(raw):
    """Select the published fields used for ranking, cohort selection and qrels."""
    documents, queries = {}, []
    for name in ("nq-simplified.parquet", "squad.parquet"):
        path = raw / name
        require(path.is_file(), f"Supply SupportQA release file {path}")
        columns = ["query_id", "document_id", "context_sha256", "question", "answers", "context",
                   "propositions", "decomposition_version", "decomposition", "silver", "saved_retrieval_eligibility"]
        for row in pq.read_table(path, columns=columns).to_pylist():
            doc_id = row["document_id"]
            doc = {key: row[key] for key in ("context", "context_sha256", "propositions",
                                             "decomposition_version", "decomposition")}
            require(documents.setdefault(doc_id, doc) == doc, f"Conflicting release context: {doc_id}")
            query = {key: row[key] for key in ("query_id", "document_id", "answers")}
            query["query"] = row["question"]
            query["silver"] = {key: row["silver"][key] for key in
                               ("document_answerability", "support_type", "support_sets")}
            query["eligible"] = all(value == "eligible" for value in row["saved_retrieval_eligibility"].values())
            queries.append(query)
    return {"documents": documents, "queries": queries}


def audit_cases(projection, audit):
    require(audit["version"] == 1 and audit["dataset"] == "antoserra/supportqa-v1"
            and audit["scoring_projection_sha256"] == digest_json(projection), "Human qrels target another release")
    queries = {row["query_id"]: row for row in projection["queries"]}
    result = {}
    for cohort, expected in (("audit", (200, 80, 70)), ("blind", (100, 75, 24))):
        rows = audit["cohorts"][cohort]
        counts = dict.fromkeys(SUPPORT_CLASSES, 0)
        for qid, row in rows.items():
            doc = projection["documents"][queries[qid]["document_id"]]
            require(set(row) == {"document_id", "decomposition_version", "answerability", "alternatives", "defects"}
                    and row["document_id"] == queries[qid]["document_id"]
                    and row["decomposition_version"] == doc["decomposition_version"],
                    f"Human judgment identity differs: {qid}")
            alternatives = inventory({"support_sets": row["alternatives"]}, {p["id"] for p in doc["propositions"]})
            require(len(alternatives) == len(row["alternatives"]) and not any(a < b for a in alternatives for b in alternatives)
                    and (not alternatives or row["answerability"] == "answerable"), f"Invalid human qrels: {qid}")
            if alternatives:
                counts[SUPPORT_CLASSES[min(map(len, alternatives)) > 1]] += 1
        require((len(rows), *counts.values()) == expected, f"Human cohort counts differ: {cohort}")
        result[cohort] = rows
    require(not result["audit"].keys() & result["blind"].keys(), "Human cohort membership overlaps")
    return result


def high_agreement(projection, raw, expected):
    path = raw / "luna-annotations.jsonl"
    if not path.exists():
        return None
    require(sha256(path) == expected, "Supply the pinned Luna annotations")
    docs = projection["documents"]
    queries = {q["query_id"]: q for q in projection["queries"]}
    high, seen = set(), set()
    for block in records(path):
        doc_id = block["document_id"]
        doc = docs[doc_id]
        require((block["document_sha256"], block["decomposition_version"]) ==
                (doc["context_sha256"], doc["decomposition_version"]), "Luna decomposition identity differs")
        allowed = {p["id"] for p in doc["propositions"]}
        for qid, luna in block["queries"].items():
            query = queries[qid]
            require(qid not in seen and query["document_id"] == doc_id
                    and (luna["query"], luna["native_answers"]) == (query["query"], query["answers"]),
                    f"Luna query identity differs: {qid}")
            seen.add(qid)
            sol = query["silver"]
            if sol["document_answerability"] == luna["document_answerability"] == "answerable":
                if inventory(sol, allowed) & inventory(luna, allowed):
                    high.add(qid)
    require(seen == queries.keys(), "Luna query coverage differs")
    return high


def scoring_view(raw=RAW, *, settings=None, audit_path=AUDIT):
    settings = settings or read(CONFIG)["supportqa"]
    projection = release_projection(raw)
    require(digest_json(projection) == settings["scoring_projection_sha256"],
            "SupportQA release rows differ in scoring fields. Supply the verified local release Parquet.")
    human = audit_cases(projection, read(audit_path)) if audit_path.is_file() else {}
    high = high_agreement(projection, raw, settings["luna_sha256"])
    docs, queries = projection["documents"], projection["queries"]
    excluded = {q["query_id"] for q in queries if docs[q["document_id"]]["context"] in q["answers"]}
    primary = [q for q in queries if q["eligible"] and q["query_id"] not in excluded]
    groups = {"primary": [q["query_id"] for q in primary]}
    if high is not None:
        groups["high_agreement"] = [qid for qid in groups["primary"] if qid in high]
    for group, ids in tuple(groups.items()):
        members = set(ids)
        for support in SUPPORT_CLASSES:
            groups[f"{group}/{support}"] = [q["query_id"] for q in primary
                if q["query_id"] in members and q["silver"]["support_type"] == support]
    require(digest_json(groups["primary"]) == settings["primary_ids_sha256"], "Primary membership differs")
    if high is not None:
        require(digest_json(groups["high_agreement"]) == settings["high_ids_sha256"], "Agreement membership differs")
    supported = {qid for rows in human.values() for qid, row in rows.items() if row["alternatives"]}
    require(not supported & excluded, "Human qrels intersect reference-equals-context exclusions")
    extra = supported - set(groups["primary"])
    cohort = {"primary_query_ids": groups["primary"], "groups": groups,
              "additional_human_query_ids": [q["query_id"] for q in queries if q["query_id"] in extra]}
    return {"projection": projection, "cohort": cohort, "human": human}


def prepare_scoring(output=SCORING):
    view = scoring_view()
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, view)
    return output


def frozen_scoring(path=SCORING):
    saved = read(path)
    require(saved == scoring_view(), "SupportQA scoring inputs changed. Run datasets prepare supportqa again.")
    return saved


def arm_inputs(view):
    projection, cohort = view["projection"], view["cohort"]
    by_id = {q["query_id"]: q for q in projection["queries"]}
    ids = cohort["primary_query_ids"] + cohort["additional_human_query_ids"]
    eligible = set(ids)
    contexts = dict.fromkeys(q["document_id"] for q in projection["queries"] if q["query_id"] in eligible)
    docs = projection["documents"]
    require(all(not docs[key]["decomposition"]["potentially_incomplete"] for key in contexts),
            "An included context has an incomplete decomposition")
    corpus = [(key, docs[key]["context"]) for key in contexts]
    props = {key: [(p["id"], p["text"]) for p in docs[key]["propositions"]] for key in contexts}
    labels = {q["query_id"]: {**q["silver"], "document_id": q["document_id"]} for q in by_id.values()}
    return corpus, [by_id[qid] for qid in ids], labels, props
