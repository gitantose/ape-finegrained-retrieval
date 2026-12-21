"""Resolve the selected local weights and preserve historical receipt identities."""

from pathlib import Path
import json

from ape_retrieval.propsearch import sha256


INDEX = Path("configs/checkpoints.json")


def selected_checkpoints():
    return json.loads(INDEX.read_text())


def checkpoint_path(path):
    """Resolve only checkpoint paths named in the immutable run receipts."""
    candidate = Path(path)
    if not INDEX.is_file():
        return candidate
    for entry in selected_checkpoints().values():
        previous = Path(entry["path"]).resolve()
        absolute = candidate.resolve()
        if absolute.is_relative_to(previous):
            return Path(entry["local_path"]) / absolute.relative_to(previous)
    return candidate


def checkpoint_identity(path, expected):
    path = checkpoint_path(path)
    if not path.is_dir() or sha256(path / "model.safetensors") != expected:
        raise ValueError(f"Checkpoint weight SHA-256 differs: {path}")
    return {"model_sha256": expected, "model_config_sha256": sha256(path / "config.json")}
