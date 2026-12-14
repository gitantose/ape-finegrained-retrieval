"""Read and validate frozen NQ/SQuAD fine-tuning inputs without modifying them."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import pyarrow.parquet as pq


SPLITS = ("train", "validation")
SENTENCE_BOUNDARY = re.compile(r"""[.!?]["'”’\)\]]*\s+(?=["'“‘(]*[A-Z0-9])""")


@dataclass(frozen=True)
class Context:
    text: str
    propositions: tuple[tuple[str, str], ...]
    status: str
    complete_faithful: bool

    @property
    def sentences(self):
        return "multiple" if SENTENCE_BOUNDARY.search(self.text) else "single"

    @property
    def target_stratum(self):
        count = len(self.propositions)
        return "1–5" if 1 <= count <= 5 else "6–8" if 6 <= count <= 8 else "9+" if count else "0"


@dataclass(frozen=True)
class Query:
    context_id: str
    text: str
    source: str
    support_class: str
    alternatives: tuple[tuple[str, ...], ...]
    status: str


@dataclass
class Split:
    contexts: dict[str, Context]
    queries: dict[str, Query]

    @property
    def documents(self):
        return [row for row in self.contexts.values()
                if row.status == "usable" and row.complete_faithful and 1 <= len(row.propositions) <= 8]

    @property
    def native_queries(self):
        return [row for row in self.queries.values() if row.status == "usable"]

    def counts(self):
        return dict(contexts=len(self.contexts), queries=len(self.queries),
                    document_examples=len(self.documents), query_examples=len(self.native_queries),
                    context_dispositions=dict(Counter(row.status for row in self.contexts.values())),
                    query_dispositions=dict(Counter(row.status for row in self.queries.values())),
                    contexts_9_plus=sum(len(row.propositions) > 8 for row in self.contexts.values()))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parquet_rows(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(columns=columns):
        yield from batch.to_pylist()


def overlength(texts, tokenizer, limit):
    unique = list(dict.fromkeys(texts))
    overflow = set()
    for start in range(0, len(unique), 512):
        batch = unique[start:start + 512]
        lengths = tokenizer(batch, add_special_tokens=True, truncation=False,
                            return_attention_mask=False, return_length=True)["length"]
        overflow.update(text for text, length in zip(batch, lengths, strict=True) if length > limit)
    return overflow


def read_split(directory, split, tokenizer, teacher_tokenizer, config):
    if split not in SPLITS:
        raise ValueError(f"Only frozen development splits are supported: {split}")
    context_path = directory / f"contexts-{split}.parquet"
    query_path = directory / f"queries-{split}.parquet"
    contexts = {}
    groups, expected, document_ids = {}, {}, {}
    for row in parquet_rows(context_path, ("split", "context_sha256", "context", "group_id",
                                            "retained_query_ids", "document_id", "propositions",
                                            "generation_flags", "quality")):
        key, text = row["context_sha256"], row["context"]
        if (row["split"] != split or key in contexts or not row["group_id"]
                or hashlib.sha256(text.encode()).hexdigest() != key or row["document_id"] != f"d:{key}"):
            raise ValueError(f"Invalid context identity: {key}")
        propositions = tuple((p["id"], p["text"]) for p in row["propositions"])
        if len({key for key, _ in propositions}) != len(propositions) or any(
                not key or not text.strip() for key, text in propositions):
            raise ValueError(f"Invalid frozen propositions: {key}")
        flags = row["generation_flags"]
        intact = (flags["format_valid"] and flags["eos_reached"]
                  and not flags["token_cap_hit"] and not flags["potentially_incomplete"])
        quality = row["quality"]
        faithful = (quality["completeness"], quality["fidelity"]) == ("complete", "faithful")
        status = "generation_flags" if not intact else "empty_context" if not text.strip() else "usable"
        contexts[key] = Context(text, propositions, status, faithful)
        groups[key] = row["group_id"]
        document_ids[key] = row["document_id"]
        expected[key] = row["retained_query_ids"]

    context_overflow = overlength((r.text for r in contexts.values()), tokenizer, config["ape_token_limit"])
    prop_overflow = overlength((text for r in contexts.values() for _, text in r.propositions),
                               teacher_tokenizer, config["teacher_token_limit"])
    for key, row in contexts.items():
        if row.text in context_overflow:
            contexts[key] = Context(row.text, row.propositions, "context_token_overflow", row.complete_faithful)
        elif row.status == "usable" and any(t in prop_overflow for _, t in row.propositions):
            contexts[key] = Context(row.text, row.propositions, "teacher_proposition_overflow", row.complete_faithful)

    queries, linked = {}, defaultdict(list)
    for row in parquet_rows(query_path, ("query_id", "split", "context_sha256", "document_id",
                                         "group_id", "question", "source", "silver")):
        qid, context = row["query_id"], row["context_sha256"]
        source, silver = row["source"], row["silver"]
        if (row["split"] != split or qid in queries or context not in contexts
                or row["document_id"] != document_ids[context] or row["group_id"] != groups[context]
                or qid != source["row_id"] or source["dataset"] not in {"nq", "squad"} or qid != silver["row_id"]):
            raise ValueError(f"Invalid native query join: {qid}")
        sets = tuple(tuple(a["proposition_ids"]) for a in silver["alternatives"])
        known = {pid for pid, _ in contexts[context].propositions}
        if any(not a or len(set(a)) != len(a) or not set(a) <= known for a in sets):
            raise ValueError(f"Invalid support IDs: {qid}")
        label = "single_support" if sets and min(map(len, sets)) == 1 else "multi_support" if sets else "unsupported"
        if (silver["derived_support"] or "unsupported") != label:
            raise ValueError(f"Invalid support class: {qid}")
        raw = row["question"]
        status = "usable" if isinstance(raw, str) and raw.strip() else "empty_query"
        queries[qid] = Query(context, config["query_prefix"] + (raw or ""), source["dataset"], label, sets, status)
        linked[context].append(qid)
    if linked.keys() != contexts.keys() or any(
            sorted(linked[key]) != sorted(ids) for key, ids in expected.items()):
        raise ValueError(f"Context/query membership differs from the frozen {split} release")

    usable = [r.text for r in queries.values() if r.status == "usable"]
    query_overflow = overlength(usable, tokenizer, config["ape_token_limit"])
    teacher_overflow = overlength(usable, teacher_tokenizer, config["teacher_token_limit"])
    for key, row in queries.items():
        reason = "query_token_overflow" if row.text in query_overflow else "teacher_query_overflow"
        if row.text in query_overflow or row.text in teacher_overflow:
            queries[key] = Query(row.context_id, row.text, row.source, row.support_class, row.alternatives, reason)
    return Split(contexts, queries), set(groups.values())


def read_development(config, tokenizer, teacher_tokenizer):
    directory = Path(config["data_directory"])
    expected = {f"{kind}-{split}.parquet" for split in SPLITS for kind in ("contexts", "queries")}
    if config["data_sha256"].keys() != expected or any(
            digest(directory / file) != config["data_sha256"][file] for file in expected):
        raise ValueError("Frozen development Parquet identities differ")
    train, train_groups = read_split(directory, "train", tokenizer, teacher_tokenizer, config)
    val, val_groups = read_split(directory, "validation", tokenizer, teacher_tokenizer, config)
    if train.contexts.keys() & val.contexts.keys() or train.queries.keys() & val.queries.keys() or train_groups & val_groups:
        raise ValueError("Frozen development groups, queries or contexts cross the split")
    return train, val
