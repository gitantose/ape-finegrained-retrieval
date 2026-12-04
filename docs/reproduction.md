# Reproduction and verification

Run the commands from the repository root. Install the pinned environment with
`uv sync --locked`. The Python pin is 3.12.16. The lock includes the official
APE source revision and the exact Python dependency versions. Use
`mkdir -p data models runs` to initialize the local directories. The acquisition
and run commands below also create their own destination directories.

## Acquire upstream inputs

The commands in this section use network access. Review the budgets in the
configuration files before starting an encoding or generation run.

```sh
.venv/bin/python -m ape_retrieval.training_data.split acquire
.venv/bin/python -m ape_retrieval.propsearch --download
.venv/bin/python -m ape_retrieval.training_data.generation acquire-model
.venv/bin/python -m ape_retrieval.check --device cpu --download
```

- The split acquisition command writes native NQ Simplified and SQuAD v1.1
  files, download metadata and snapshot inventories under
  `data/benchmarks/raw/`. It checks the four native SHA-256 values and acquires
  the pinned BGE tokenizer into `.cache/huggingface/`.
  [Benchmark revisions](../configs/benchmarks.json) · [Native SHA-256 values](../configs/training-data.json)
- PROPSEARCH is placed under `data/propsearch/` and checked against the three
  pinned Parquet hashes. [PROPSEARCH configuration](../configs/propsearch.json)
- Propositionizer is placed under `models/propositionizer/`. Revision and
  SHA-256 checks cover each expected file, including model, tokenizer and
  generation config. The prompt and greedy decoding are shared with the
  SupportQA configuration. The completed-generation verifier uses the six
  pinned files under `models/propositionizer-tokenizer/` supplied with the
  frozen artifacts. The complete checkpoint is needed for new generation.
  [Generation file hashes](../configs/training-data.json) · [Model and prompt](../configs/supportqa.json)
- The APE check acquires the pinned model and backbone metadata into
  `.cache/huggingface/`, checks the APE checkpoint hashes and runs a small
  encoding smoke test. For the full BGE baseline, also acquire its
  `model.safetensors` at the pinned backbone revision into the same cache.
  The SupportQA `acquire` phase obtains the pinned SimCSE and Contriever
  files and checks their weight hashes. Their model receipt directories are
  under `runs/retrieval-benchmarks/SupportQA/shared/models/`.
  [APE reference](../configs/reference.json) · [BGE checkpoint](../configs/bge.json) ·
  [Dense baseline checkpoints](../configs/supportqa.json)

## Held-out evaluation

The published SupportQA Parquet release includes the silver outcomes,
proposition text and the confirmed human subset. Obtain it at an immutable
release revision and check its own manifest.
[SupportQA dataset](https://huggingface.co/datasets/antoserra/supportqa-v1)

Document retrieval takes the pinned native corpora as input. The following
commands configure a separate document-retrieval run. Set `BUDGET_SECONDS`
to an explicit time allowance before launching it.

```sh
mkdir -p runs/retrieval-benchmarks/replays
replay=runs/retrieval-benchmarks/replays/document-config.json
.venv/bin/python - "$replay" <<'PY'
import json
import sys
from pathlib import Path
config = json.loads(Path("configs/benchmarks.json").read_text())
config["runs_dir"] = "runs/retrieval-benchmarks/replays/document-v2"
config["storage_roots"] = ["data/benchmarks", config["runs_dir"]]
with Path(sys.argv[1]).open("x") as stream:
    json.dump(config, stream, indent=2)
PY
.venv/bin/python -m ape_retrieval.benchmarks.data prepare all --config "$replay"
bash scripts/run_benchmarks.sh "$replay" "${BUDGET_SECONDS:?Set the replay time allowance}"
```

Preparation creates an identity-keyed corpus under
`data/benchmarks/processed/`. Encoding and retrieval create shards,
rank blocks and receipts in the fresh replay directory. For the frozen
SupportQA comparison, retain the selected documents and queries, generated
propositions, annotations, alignment and saved predictions. Rerunning a
reviewing model cannot recover the exact historical labels or human decisions.

## Development split and propositions

Obtain the frozen SupportQA inputs described in the artifact table below
before creating a split. Run the commands in order. Use new output paths for
a rerun when restoring any saved run that uses the defaults. The split builder
and the generation preparation command refuse to replace an existing output.
The split command reads the public, byte-identical policy.
[Training split policy](training-split-v1.md)

```sh
.venv/bin/python -m ape_retrieval.training_data.split build runs/training-data/development-split-replay
.venv/bin/python -m ape_retrieval.training_data.split verify runs/training-data/development-split-replay
.venv/bin/python -m ape_retrieval.training_data.generation prepare \
  --split runs/training-data/development-split-replay \
  --output runs/training-data/proposition-generation-replay --device cuda:0
bash scripts/run_training_generation.sh run runs/training-data/proposition-generation-replay
```

Use `--device cpu` at preparation for CPU execution. Generation uses the
same pinned FP32 weights, TF32-off settings, batch size one, question-blind
prompt, and greedy decode settings. CUDA uses available device memory
while the host and disk guards apply. Use `resume` with the same prepared
output path for detached execution, `status` to inspect it, and `stop` to request
an orderly interruption. A resume verifies saved records before decoding.
The output contains the source-linked context inventory, preflight and
execution receipts, per-context raw and parsed generations, and the final
index and verification receipt. Training-data annotation takes place later.

## Verify existing results

After restoring the frozen artifacts, the following commands validate the
historical split and generations and check the saved rankings and annotations.
They read existing outputs and do not run model inference.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -m ape_retrieval.training_data.split verify
.venv/bin/python -m ape_retrieval.training_data.generation verify
.venv/bin/python scripts/verify_saved_results.py --checksums-only
```

The split verifier matches saved hashes, replayed joins and the leakage audit.
The generation verifier confirms each file against the saved index, checks
the original source links and checks the CPU and CUDA execution identities.
Without `--checksums-only`, the results checker recomputes document metrics from the saved ranks,
checks the four-model SupportQA prediction coverage and BGE support
aggregates, and verifies human-audit scientific input and prediction hashes
when provided. To include the human audit, restore the referenced encoding
cache first and pass `--human-audit runs/retrieval-benchmarks/SupportQA/Human/final-audit/audit.json`.
The mutable review-screen cursor is outside this check.

## Restore transferred encoding caches

The separately supplied cache archive has a `drive-transfer/` directory.
Extract it, run `python3 restore.py` inside it to check every checksum, then
run `python3 restore.py --project /path/to/project --dry-run` from the same
directory. Omit `--dry-run` to restore. Select a single cache with
`--item` and its exact restoration destination in the bundle manifest.
Restore the required cache before any check or operation that reads it.
BGE-small, Contriever and SimCSE document caches are stored as benchmark
partitions. A historical reader that expects the original global row order
needs all three partitions of its model restored first. Run
`python3 restore.py --project /path/to/project --reconstruct BGE-small`
(or `Contriever` or `SimCSE`) to recover the exact original cache under
`runs/archive/reconstructed-encodings/`. The bundle README describes
the partition files and disk requirements.
The checksums-only ranking command above works with the compact rankings.
Frozen receipts keep their original byte content and use a path map.
[Run and cache path map](../configs/run-layout.json)

## Artifacts supplied separately

| Purpose | Restore or obtain |
| --- | --- |
| Rebuild the split with the frozen held-out population | Canonical `data/supportqa/documents.jsonl` and `queries.jsonl`, and `runs/retrieval-benchmarks/SupportQA/shared/selection.json` from a separately supplied SupportQA input bundle. The adapter checks exact hashes, including the selection receipt hash. The released Parquet files require a separately verified conversion and provenance mapping to recover these byte-identical files. |
| Verify the completed split and generation | Restore `runs/training-data/development-split-v1/` and `runs/training-data/proposition-generation-v1/`, including both execution identities and all generation files. The split needs original `hub-info.json` and download metadata from the exact acquisition. The small archived Propositionizer tokenizer snapshot is sufficient for readback verification. |
| Verify the frozen retrieval and human results | Restore canonical `data/supportqa/`, processed benchmark corpora, `runs/retrieval-benchmarks/` and the receipts under `runs/archive/provenance/`. Restore the encoding caches referenced by the human audit before running its full check. |
| Audit historical source identity | Obtain the original source snapshot matching the implementation hashes in the receipts. The reorganized sources are used for current verification. |

The canonical SupportQA input bundle, original source snapshot and exact
run artifacts above are separate from the Git checkout and do not have a
public acquisition route here. Processed corpora and embeddings can be
regenerated from pinned inputs and code. Exact verification of the reported
experiment uses the saved artifacts. A new decoding or retrieval run can
vary with software or hardware. Structural checks do not establish semantic
quality.
