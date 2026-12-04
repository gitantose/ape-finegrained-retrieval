"""Resolve immutable receipt paths against the organized local run layout."""

from functools import lru_cache
import json
from pathlib import Path


@lru_cache
def layout():
    config = json.loads(Path('configs/run-layout.json').read_text())
    paths = sorted(config['paths'].items(), key=lambda pair: -len(Path(pair[0]).parts))
    return tuple((Path(old), Path(new)) for old, new in paths)


def receipt_path(value):
    path = Path(value)
    candidate = path
    if path.is_absolute() and 'ape-retrieval' in path.parts:
        candidate = Path(*path.parts[path.parts.index('ape-retrieval') + 1:])
    for former, current in layout():
        if candidate.is_relative_to(former):
            return current / candidate.relative_to(former)
    return path


def receipt_hashes(entries):
    return {str(receipt_path(name)): digest for name, digest in entries.items()}
