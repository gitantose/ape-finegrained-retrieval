"""Acquire pinned release files or prepare a local dataset for APE retrieval."""

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

from ape_retrieval.benchmarks.data import prepare
from ape_retrieval.benchmarks.ape_reference import PROVENANCE, prepared_benchmark
from ape_retrieval.propsearch import sha256

SOURCES = Path("configs/datasets.json")


def read(path):
    return json.loads(Path(path).read_bytes())


def check_files(directory, hashes):
    for name, digest in hashes.items():
        path = directory / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Supply the exact release file {path}")


def benchmark(name, action, settings):
    config = read(settings["benchmarks"])
    source = config["datasets"][name]
    root = Path("data/benchmarks") / name
    raw = root / "raw"
    if name == "propsearch":
        manifest = read(source["config"])
        hashes = manifest["files"]
        dataset, revision = manifest["dataset_id"], manifest["dataset_revision"]
    else:
        paths = [file for files in source["splits"].values() for file in files]
        native = read(settings["development_split"])["native_sha256"]
        hashes = {name: native[str(Path(source["raw_dir"]) / name)] for name in paths}
        dataset, revision = source["dataset_id"], source["revision"]
    if action == "acquire" and any(not (raw / name).is_file() for name in hashes):
        snapshot_download(dataset, repo_type="dataset", revision=revision, local_dir=raw, allow_patterns=[*hashes, "README.md"])
    check_files(raw, hashes)
    if action != "prepare":
        return raw
    receipt = PROVENANCE / "matched-preflight.json"
    if receipt.is_file() and any((root / "prepared").glob("*/manifest.json")):
        return prepared_benchmark(name, read(receipt)["processed_manifests"][name])
    output = prepare(config, name)
    expected = read(Path("configs/evaluation.json"))["native"][name]["files"]
    check_files(output, expected)
    return output


def release(name, action, settings):
    if name == "supportqa":
        from ape_retrieval.supportqa.release import prepare_scoring, scoring_view

        if action == "acquire":
            scoring_view()
            return Path("data/benchmarks/supportqa/raw")
        return prepare_scoring()
    root = Path("data/training/supportqa-training-v1")
    hashes = read(settings["training"])["data_sha256"]
    raw, prepared = root / "raw", root / "prepared"
    check_files(raw, hashes)
    if action == "acquire":
        return raw
    prepared.mkdir(parents=True, exist_ok=True)
    for file in hashes:
        if not (prepared / file).exists():
            os.link(raw / file, prepared / file)
    check_files(prepared, hashes)
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "prepare"))
    names = ("nq", "squad", "propsearch", "supportqa", "supportqa-training-v1")
    parser.add_argument("dataset", choices=(*names, "all"))
    args = parser.parse_args()
    settings = read(SOURCES)
    for name in names if args.dataset == "all" else (args.dataset,):
        operation = benchmark if name in names[:3] else release
        print(f"{name}: {operation(name, args.action, settings)}", flush=True)


if __name__ == "__main__":
    main()
