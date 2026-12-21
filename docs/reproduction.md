# Reproduce the APE comparison

## Environment and tests

Clone the private repository using the URL from GitHub’s **Code** menu.
Run the commands below from the checkout root with [uv](https://docs.astral.sh/uv/getting-started/installation/).
The project pins Python 3.12.16 in `.python-version`.

```bash
uv sync --locked
.venv/bin/python --version
```

The tests use the [BAAI/bge-small-en-v1.5 tokenizer](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a).
While online, cache its six small files with the following command.
The download uses the public tokenizer repository without model weights.

```bash
.venv/bin/python -B - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "BAAI/bge-small-en-v1.5",
    revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    cache_dir=".cache/huggingface",
    allow_patterns=[
        "config.json", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "vocab.txt", "README.md",
    ],
    token=False,
)
PY
```

For offline setup, supply the six files in
`.cache/huggingface/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/`
or copy the complete cache entry, including any blobs used by snapshot
symlinks. The tests read this cache relative to the repository root.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m unittest discover -s tests
```

## Dataset releases

Download the listed files from each revision and preserve the relative file
names under its local `raw/` directory. The native releases are public.
SupportQA and Training v1 use [Hugging Face gated access](https://huggingface.co/docs/hub/datasets-gated).
Sign in and request access on those dataset pages.

| Source and recorded revision | Required files | Local directory |
| --- | --- | --- |
| [NQ Simplified](https://huggingface.co/datasets/LLukas22/nq-simplified/tree/d0b4aa2c6b142fda852d4f4f371c1134560b69fa) · `d0b4aa2c6b142fda852d4f4f371c1134560b69fa` | `train.json`, `test.json` | `data/benchmarks/nq/raw/` |
| [SQuAD v1.1](https://huggingface.co/datasets/rajpurkar/squad/tree/7b6d24c440a36b6815f21b70d25016731768db1f) · `7b6d24c440a36b6815f21b70d25016731768db1f` | `plain_text/train-00000-of-00001.parquet`, `plain_text/validation-00000-of-00001.parquet` | `data/benchmarks/squad/raw/` |
| [PROPSEARCH](https://huggingface.co/datasets/sapienzanlp/propsearch/tree/37802225e3c9795200f3695404e00a22acdb4a31) · `37802225e3c9795200f3695404e00a22acdb4a31` | `train-00000-of-00001.parquet` in each of `source_sentences/`, `corpus/`, and `queries/` | `data/benchmarks/propsearch/raw/` |
| [SupportQA v1](https://huggingface.co/datasets/antoserra/supportqa-v1/tree/b6a8b4b24272bec67c4cfc993440704dd98afdaa/data) · listed revision `b6a8b4b24272bec67c4cfc993440704dd98afdaa` | `nq-simplified.parquet`, `squad.parquet` for fresh scoring | `data/benchmarks/supportqa/raw/` |
| [SupportQA Training v1](https://huggingface.co/datasets/antoserra/supportqa-training-v1/tree/3b6f0f09b236b1b87e826b149951ff2021fa1431/data) · listed revision `3b6f0f09b236b1b87e826b149951ff2021fa1431` | `contexts-train.parquet`, `contexts-validation.parquet`, `queries-train.parquet`, `queries-validation.parquet` | `data/training/supportqa-training-v1/raw/` |

The optional acquisition command downloads the native files from their
pinned revisions. Run it before preparation when downloading through the CLI.

```bash
for dataset in nq squad propsearch; do
  .venv/bin/python -B -m ape_retrieval.datasets acquire "$dataset"
done
.venv/bin/python -B -m ape_retrieval.datasets prepare all
```

With files placed manually, run just the preparation command or name one
dataset in place of `all`. Native preparation checks release hashes and
produces checksum-verified corpus, query and origin files under
`data/benchmarks/<benchmark>/prepared/<identity>/`. Training preparation
checks the four release hashes and links them under
`data/training/supportqa-training-v1/prepared/`. The Training v1 Hub file
sizes match the local copies. The actual download must pass the hash checks.

### SupportQA scoring inputs and release mismatch

The verified local Parquet projects all 10,142 canonical query IDs, question
and answer text, all 8,967 original contexts, ordered proposition IDs and
texts, decomposition versions and generation flags, Sol scoring fields and
original ranking eligibility. Preparation validates a canonical digest of
these scoring fields and writes `data/benchmarks/supportqa/prepared/scoring-v1.json`.
This check accepts an alternative Parquet encoding only if all scoring fields
match. The original decomposition JSON also contains raw Propositionizer
output and source-span fields. History replay requires the exact frozen
`decompositions/<context_sha256>.json` bundle and canonical annotation records.

The researcher confirmed that SupportQA v1 and SupportQA Training v1 were
uploaded manually from the corresponding local project folders. This
establishes the reported upload provenance. Separately, read-only replay
from the actual local Parquet verified the question, context, Sol scoring
fields and proposition IDs and text. The local Training v1 Parquet matches
all four recorded hashes and supplies the grouped data, Terra judgments
and decomposition fields used by training.

The public file listing for the recorded SupportQA revision showed
6,418,866 bytes for `nq-simplified.parquet` and 778,640 for `squad.parquet`.
The original local copies are 6,419,192 and 778,959 bytes. The two exclusion
tables match by size. The previous anonymous file request returned HTTP 401. This review found
no existing Hugging Face authentication. Row-level equivalence of the
downloadable Hub files remains unverified. If the scoring digest fails, obtain the local checksum-matched
Parquet identified in [datasets.json](../configs/datasets.json).
The listed `human-review.parquet` is separate from the compact evaluation
labels below.
[SupportQA file listing](https://huggingface.co/api/datasets/antoserra/supportqa-v1/tree/b6a8b4b24272bec67c4cfc993440704dd98afdaa/data)

The local SupportQA release Parquet supplies Sol scoring fields and ordered
propositions. It has no independent Luna judgments. For the corrected
Sol–Luna high-agreement table, supply the independently
archived `runs/retrieval-benchmarks/SupportQA/annotation/luna-6/annotations.jsonl`
as `data/benchmarks/supportqa/raw/luna-annotations.jsonl` before preparation.
The pinned hash is in [evaluation.json](../configs/evaluation.json).
The Luna file is a separately supplied local research artifact. No download URL
has been established for it. Preparation reproduced the exact 4,265 IDs from
the local archive and verified release Parquet. Both annotators must mark the
source answerable and share an identical complete alternative. The query must
also be eligible for ranking in the corrected silver population. With the verified scoring release alone, it builds the
6,016-query primary silver cohort.

The [compact audit](../configs/supportqa-human-v1.json) supplies versioned
human qrels for fresh runs. It contains query and document IDs, decomposition
versions, judgments, sufficient alternatives, and defect tags. The two
memberships contain 200 risk-stratified and 100 blind cases. Of those, 150
and 99 have human support. Preparation checks proposition identity and adds
the 27 supported cases outside primary silver to the rank input. Their
metrics stay in the human groups. This file is intended for the private
repository.

### Exact saved-result replay

Supply the original prepared corpus manifests and SupportQA selection, Sol
records and raw decomposition bundle, the original rank receipts across
`runs/retrieval-benchmarks/`, and the selected local weights and training
receipts. Retain the historical relative links from the comparison suite to
the benchmark arm directories. For audit replay also supply the original
risk-audit store and blind draw under
`runs/retrieval-benchmarks/SupportQA/annotation/human/`, the blind readback
under `runs/retrieval-benchmarks/comparison/supportqa-human-v1/`, and the
incremental human ranks, coverage and bootstrap provenance under
`supportqa-human-v2/` in that comparison directory. The archived Luna
annotations and manifests are required for exact historical replay. Supply the
two original source files retained as text under
`runs/retrieval-benchmarks/comparison/provenance/source/`. The immutable
protocol pins their SHA-256 values. The verifier checks those bytes without
executing the historical launchers.
The compact audit plus verified scoring files suffice for scoring a fresh
model.

## Pinned models

[reference.json](../configs/reference.json) pins the original APE and BGE-small
snapshots. To acquire the two model snapshots into the expected cache while
online, run:

```bash
.venv/bin/python -B - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download

config = json.loads(Path("configs/reference.json").read_text())
for name in ("model", "backbone"):
    snapshot_download(config[f"{name}_id"], revision=config[f"{name}_revision"],
                      cache_dir=".cache/huggingface",
                      allow_patterns=["*.json", "vocab.txt", "model.safetensors", "README.md"])
PY
```

The [selected checkpoint inventory](../configs/checkpoints.json) identifies
the nine local weight directories and architecture hashes. Retain each local
`config.json` and `model.safetensors` with its corresponding training
configuration, status and selection evidence, including
`runs/fine-tuning/provenance/retired-runtime-artifacts.json`. Original
receipt paths remain part of the experimental record. The retired derivative
teacher caches are reproducible as new training inputs from the pinned
teacher. Their recorded checksums identify the historical bytes.

## Verify or regenerate the final reports

From the repository root with the frozen inputs supplied:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -B -m ape_retrieval.benchmarks.comparison_report --verify
```

This replays 80 APE benchmark rank sets across the two interfaces, checks the
historical baseline evidence, and verifies human scores and paired contrasts
without inference. Drop `--verify` to regenerate the two pages in
`docs/results/` and `runs/retrieval-benchmarks/comparison/final-results.json`.
The original four-configuration CLS report is retained as historical evidence
bound to earlier receipts. Replay it with the same command and
`--historical-cls --verify`.

## Encode and rank fresh evaluation arms

### Pretrained APE

Prepare the datasets first. The fresh evaluator uses the pinned input
contracts and weights directly. Keep each suite under
`runs/fresh-evaluation/<suite>/`. The report reads
`<checkpoint>/<benchmark>/<interface>/arm.json` and its saved ranks. Run
each included checkpoint on each included benchmark with both interfaces.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
suite=runs/fresh-evaluation/ape-comparison

run_pair() {
  local model="$1" benchmark="$2" mode phase
  shift 2
  local pair="$suite/$model/$benchmark"
  for mode in native fixed; do
    for phase in encode rank; do
      .venv/bin/python -B scripts/evaluate_ape_interfaces.py "$phase" "$benchmark" \
        "$@" --interface "$mode" --device cuda \
        --corpus-cache "$pair/shared/corpus" --output "$pair/$mode" || return
    done
  done
  .venv/bin/python -B scripts/evaluate_ape_interfaces.py reclaim "$pair"
}

for benchmark in nq squad propsearch supportqa; do
  run_pair pretrained "$benchmark" --model pretrained || break
done
```

### Dense baselines

Use the same suite for the dense arms. The baseline pins come from the
original benchmark configurations. Dense models use
unprefixed queries, source-offset segmentation, FP32 with TF32 disabled, and
ascending candidate IDs to break score ties. BGE-small and SimCSE use final
hidden-state CLS with cosine similarity. Contriever uses attention-masked
mean pooling with raw dot product. The frozen limits are 512, 128 and 512
tokens, respectively. On SupportQA they rank proposition text within the
supplied context.

Download the [pinned dense checkpoints](../configs/dense-baselines.json)
while online. This command verifies the checkpoint hashes and uses the same
snapshot cache as APE.

```bash
for model in bge simcse contriever; do
  .venv/bin/python -B -m ape_retrieval.benchmarks.dense acquire "$model" || break
done
```

Then run one model and benchmark at a time. Repeat an interrupted command
with the same output, model and device to resume completed blocks.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
suite=runs/fresh-evaluation/ape-comparison

run_dense() {
  local model="$1" benchmark="$2" phase
  for phase in encode rank verify reclaim; do
    .venv/bin/python -B -m ape_retrieval.benchmarks.dense "$phase" "$benchmark" \
      --model "$model" --device cuda --output "$suite/dense/$model/$benchmark" || return
  done
}

for model in bge simcse contriever; do
  for benchmark in nq squad propsearch supportqa; do
    run_dense "$model" "$benchmark" || break 2
  done
done
```

A completed dense arm saves model and input identities, block checksums,
ranks, a full metric grid and `arm.json`. Its corpus and query vectors are
regenerable. The reclaim command removes only the scratch vector file after
verifying the durable ranks and metrics. Report replay uses those receipts. Keep the dense baseline references separate from the two APE
query interfaces. The completed human cohorts use APE ranks and shared human
qrels.

## Train a new checkpoint

Prepare the checksum-matched Training v1 files:

```bash
.venv/bin/python -B -m ape_retrieval.datasets prepare supportqa-training-v1
.venv/bin/python -B -m ape_retrieval.training_data.finetuning inspect --recipe hinge
```

| Recipe | Training objective | Initial weight dependency |
| --- | --- | --- |
| `cls` | Document Preservation plus query CLS alignment | Pretrained |
| `preservation` | Document Preservation | Pretrained |
| `hinge` | Document Preservation plus Pairwise Hinge | Pretrained |
| `listwise` | Document Preservation plus set-aware cross-entropy | Pretrained |
| `slot-bce` | Document Preservation plus masked SlotBCE | Pretrained |
| `hinge-listwise` | Document Preservation plus within-alternative 0.5/0.5 mixture | Pretrained |
| `cls-hinge` | Document Preservation plus Pairwise Hinge | Selected CLS |
| `cls-plus-hinge` | Document Preservation plus query CLS and Hinge | Pretrained |
| `hinge-cls` | Document Preservation plus query CLS | Selected Hinge |

The shared ranking parameters are in [ape-four-arm.json](../configs/ape-four-arm.json).
The original resolved settings and metrics stay with each historical run.
Select a recipe and an unused output path:

```bash
recipe=hinge
.venv/bin/python -B -m ape_retrieval.training_data.finetuning run \
  --recipe "$recipe" --device cuda --output "runs/training-replay/$recipe"
```

Use `resume` with the same arguments after a recoverable interruption.
For a sequential run from a freshly trained parent, pass its
`best-epoch-*` directory as `--initialize`. The parent must have a passing
selection receipt. Both sequential recipes create a fresh optimizer.
For example, after training the two parent recipes into `runs/training-replay/`:

```bash
read_selected() {
  .venv/bin/python -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$1/selection.json"
}
for recipe in cls-hinge hinge-cls; do
  parent=cls
  if [ "$recipe" = hinge-cls ]; then parent=hinge; fi
  .venv/bin/python -B -m ape_retrieval.training_data.finetuning run \
    --recipe "$recipe" --device cuda --output "runs/training-replay/$recipe" \
    --initialize "$(read_selected "runs/training-replay/$parent")"
done
```

Run the evaluation below after selection to create a separate set of ranks
and receipts.

## Evaluate fine-tuned checkpoints and report results

For a selected local run, set the report key and use its selection receipt.
For example, the following evaluates a newly trained Hinge checkpoint.

```bash
read -r checkpoint sha < <(.venv/bin/python -B -c 'import json, sys; s=json.load(open(sys.argv[1])); print(s["checkpoint"], s["sha256"])' runs/training-replay/hinge/selection.json)
for benchmark in nq squad propsearch supportqa; do
  run_pair hinge "$benchmark" --model local --checkpoint "$checkpoint" --checkpoint-sha256 "$sha" || break
done
```

To use an existing thesis checkpoint, read its `local_path` and
`model_sha256` from [checkpoints.json](../configs/checkpoints.json).

Use the report keys `pretrained`, `preservation`,
`finetuned` (CLS), `hinge`, `listwise`, `sequential` (CLS → Hinge),
`reverse` (Hinge → CLS), `joint`, `hinge_listwise`, and `slot_bce`.
Benchmark keys are `nq`, `squad`, `propsearch`, and `supportqa`.
Both interfaces share the same document cache for a checkpoint and benchmark.
Resume an incomplete arm by repeating its commands with the same arguments.
After both rank sets pass coverage and checksum checks, `reclaim`
removes their temporary vectors and keeps their receipts and metrics.

Generate and verify a fresh report:

```bash
.venv/bin/python -B -m ape_retrieval.benchmarks.comparison_report --fresh-suite "$suite"
.venv/bin/python -B -m ape_retrieval.benchmarks.comparison_report --fresh-suite "$suite" --verify
```

The `comparison/` subdirectory of the suite receives `report.md`,
`summary.md`, and full-precision `results.json` with paired intervals
for applicable contrasts. Verified fresh dense arms under `$suite/dense/`
appear in their own reference blocks. A fresh report can instead include
the archived external references with `--external-baselines path/to/references.json`
on both commands. The saved exploratory comparison's `references.json` is
pinned in [evaluation.json](../configs/evaluation.json).

For human-grounded retrieval, prepare SupportQA with the compact audit and
evaluate its `supportqa` arms in both interfaces. The report scores all 150
risk-stratified and 99 blind supported cases as separate groups, including the
27 human-supported cases outside corrected silver. A valid ranking with missing
mapped human evidence counts as a miss.

## Capacity diagnostics

Replay the held-out slot-capacity and development five-slot diagnostics
from their retained evidence bundles:

```bash
.venv/bin/python -B -m ape_retrieval.benchmarks.slot_capacity --verify
.venv/bin/python -B -m ape_retrieval.training_data.slot_capacity --verify
```
