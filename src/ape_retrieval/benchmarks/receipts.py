"""Read and commit checksum-verified ranking blocks."""

import gzip
import json
import os
from pathlib import Path

from ape_retrieval.benchmarks.data import json_lines, write_line
from ape_retrieval.encode import atomic_json, sync_directory
from ape_retrieval.propsearch import sha256


def historical_metric(path):
    """Resolve the byte-preserved predecessor of a migrated aggregate."""
    path = Path(path)
    original = path.with_name(f"{path.stem}.historical{path.suffix}")
    return original if original.is_file() else path


def write_rank_block(path, rows):
    temporary = path.with_suffix('.tmp')
    with gzip.open(temporary, 'wt', encoding='utf-8', compresslevel=1) as stream:
        for row in rows:
            write_line(stream, row)
    with temporary.open('rb') as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def saved_rows(path):
    progress = json.loads((path / "progress.json").read_bytes())
    rows = []
    for block in progress:
        file = path / block["path"]
        if len(rows) != block["start"] or sha256(file) != block["sha256"]:
            raise ValueError(f"Invalid saved rank block: {file}")
        rows.extend(json_lines(file))
        if len(rows) != block["stop"]:
            raise ValueError(f"Wrong row count: {file}")
    return rows


def commit_rank_block(folder, blocks, rows):
    start = blocks[-1]["stop"] if blocks else 0
    file = f"queries-{start:07d}.jsonl.gz"
    write_rank_block(folder / file, rows)
    blocks.append({"start": start, "stop": start + len(rows), "path": file, "sha256": sha256(folder / file)})
    atomic_json(folder / "progress.json", blocks)
