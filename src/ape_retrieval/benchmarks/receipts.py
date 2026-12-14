"""Locate the original metric receipt beside expanded-cutoff results."""

from pathlib import Path


def historical_metric(path):
    """Resolve the byte-preserved predecessor of a migrated aggregate."""
    path = Path(path)
    original = path.with_name(f"{path.stem}.historical{path.suffix}")
    return original if original.is_file() else path
