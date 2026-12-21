"""Source-offset segmentation and packed APE embedding verification."""

import hashlib
from pathlib import Path
import re

import numpy as np
from transformers import AutoTokenizer

from ape_retrieval.propsearch import sha256


def segments(text, tokenizer, limit):
    """Preserve short documents; split long ones at punctuation/newlines.

    Overlong sentences are subdivided on tokenizer offsets, never discarded.
    Offsets refer to the original text. Punctuation segmentation is a declared
    deterministic heuristic, not a linguistically validated sentence parser.
    """
    if len(tokenizer(text)["input_ids"]) <= limit:
        return [(0, len(text))]
    boundaries = [0, *[m.end() for m in re.finditer(r"(?<=[.!?])\s+|\n+", text)], len(text)]
    result = []
    for start, stop in zip(boundaries, boundaries[1:]):
        if not text[start:stop].strip():
            continue
        encoded = tokenizer(text[start:stop], add_special_tokens=False, return_offsets_mapping=True)
        ends = np.asarray([end + start for _, end in encoded["offset_mapping"]])
        cursor = start
        while cursor < stop:
            first = int(np.searchsorted(ends, cursor, side="right"))
            last = min(first + limit - tokenizer.num_special_tokens_to_add(), len(ends)) - 1
            end = stop if last == len(ends) - 1 else int(ends[last])
            while len(tokenizer(text[cursor:end])["input_ids"]) > limit:
                last -= 1
                end = int(ends[last])
            if end <= cursor:
                raise ValueError("Tokenizer subdivision made no progress")
            result.append((cursor, end))
            cursor = end
    if not result:
        raise ValueError("Document has no encodable nonempty segment")
    return result


def tokenizer_from_reference(reference):
    # Loading tokenizer metadata alone is sufficient for a complete shape audit.
    from huggingface_hub import snapshot_download
    path = snapshot_download(reference["backbone_id"], revision=reference["backbone_revision"],
                             cache_dir=Path(".cache/huggingface").resolve(), local_files_only=True,
                             allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
                                             "special_tokens_map.json", "vocab.txt", "README.md"])
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def verify_shards(directory, progress):
    for split, chunks in progress["shards"].items():
        position = 0
        for chunk in chunks:
            if chunk["start"] != position or chunk["stop"] <= position:
                raise ValueError("Noncontiguous embedding shards")
            path = directory / chunk["file"]
            if sha256(path) != chunk["sha256"]:
                raise ValueError("Embedding shard corruption")
            with np.load(path, allow_pickle=False) as arrays:
                offsets = arrays["offsets"]
                vectors = np.memmap(directory / f"{split}.f32", mode="r", dtype=np.float32,
                                    offset=chunk["vector_start"] * 384 * 4,
                                    shape=(chunk["vectors"], 384))
                if (hashlib.sha256(vectors.tobytes()).hexdigest() != chunk["vectors_sha256"]
                        or not np.isfinite(vectors).all() or offsets[0] != 0
                        or offsets[-1] != len(vectors) or (np.diff(offsets) < 1).any()
                        or len(offsets) != chunk["stop"] - position + 1
                        or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-5)):
                    raise ValueError("Invalid packed document/query embeddings")
            position = chunk["stop"]
        if position != progress["processed"][split]:
            raise ValueError("Embedding progress differs from committed shards")
