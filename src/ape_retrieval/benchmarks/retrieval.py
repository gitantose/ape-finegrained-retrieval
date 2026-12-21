"""Exact bounded multi-vector scoring, deterministic ranks and durable results."""

import numpy as np


def relevant_ranks(scores, positives, tie_priority):
    """A total ordering: descending raw FP32 score, then ascending stable ID."""
    return [int(1 + np.count_nonzero(scores > scores[p])
                + np.count_nonzero((scores == scores[p]) & (tie_priority < tie_priority[p])))
            for p in positives]


def top_positions(scores, tie_priority, k):
    if not len(scores):
        return np.empty(0, dtype=np.int64)
    k = min(k, len(scores))
    threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
    candidates = np.flatnonzero(scores >= threshold)
    order = np.lexsort((tie_priority[candidates], -scores[candidates]))
    return candidates[order[:k]]



def document_ranking(scores, positives, ids, tie_priority):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite corpus ranking score")
    return {"positive_ranks": relevant_ranks(scores, positives, tie_priority),
            "top_ids": [ids[index] for index in top_positions(scores, tie_priority, 8)]}


def load_vectors(directory, progress, split):
    ids, offsets = [], [0]
    for chunk in progress["shards"][split]:
        with np.load(directory / chunk["file"], allow_pickle=False) as arrays:
            ids.extend(arrays["ids"].tolist())
            offsets.extend((arrays["offsets"][1:] + chunk["vector_start"]).tolist())
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate embedding IDs")
    vectors = np.memmap(directory / f"{split}.f32", mode="r", dtype=np.float32, shape=(offsets[-1], 384))
    return ids, np.asarray(offsets, dtype=np.int64), vectors
