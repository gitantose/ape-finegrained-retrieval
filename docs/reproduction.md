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

Both datasets use [Hugging Face gated access](https://huggingface.co/docs/hub/datasets-gated).
Sign in with your own account, request access on the dataset page, and
download the required Parquet files from its `data/` directory after access
is granted. Put the files directly into the local directories below.
The project CLI validates local copies of both releases. Its network
acquisition command is for the native NQ, SQuAD and PROPSEARCH sources.

| Hub dataset | Verified Hub revision | Local destination |
| --- | --- | --- |
| [`antoserra/supportqa-v1`](https://huggingface.co/datasets/antoserra/supportqa-v1/tree/b6a8b4b24272bec67c4cfc993440704dd98afdaa) | `b6a8b4b24272bec67c4cfc993440704dd98afdaa` | `data/benchmarks/supportqa/raw/` |
| [`antoserra/supportqa-training-v1`](https://huggingface.co/datasets/antoserra/supportqa-training-v1/tree/3b6f0f09b236b1b87e826b149951ff2021fa1431) | `3b6f0f09b236b1b87e826b149951ff2021fa1431` | `data/training/supportqa-training-v1/raw/` |

The revisions identify the current Hub snapshots. For SupportQA v1, the
Hub versions of `nq-simplified.parquet` and `squad.parquet` differ in byte
size from the frozen local copies. The Hub revision matching all four frozen
Parquet checksums is unconfirmed. Keep or obtain the checksum-matched
benchmark files listed in [datasets.json](../configs/datasets.json) for
`datasets prepare supportqa). The training snapshot lists the four expected
Parquet files with matching sizes. Confirm their content by running
`datasets prepare supportqa-training-v1`, which uses the SHA-256 values in
[ape-finetuning.json](../configs/ape-finetuning.json). The public Hub metadata
does not expose the gated files’ SHA-256 values.

## Choose a workflow

| Goal | Inputs |
| --- | --- |
| Read the results | Open the [complete aggregate report](results/report.md) and [findings summary](results/summary.md) in GitHub or the checkout. The Markdown pages are self-contained. |
| Replay the frozen metrics | Supply the exact prepared document corpora, queries and manifests under `data/benchmarks/{nq,squad,propsearch}/prepared/`, the native PROPSEARCH files under `data/benchmarks/propsearch/raw/`, and the frozen SupportQA evidence under `data/benchmarks/supportqa/prepared/`. Supply `runs/retrieval-benchmarks/` with all 16 APE rank sets, historical baseline ranks and predictions, SupportQA Sol/Luna records and mappings, and the receipts and overlap IDs in `comparison/provenance/`. The full local report also uses the historical human-audit evidence. Supply the selected checkpoint and training receipts across `models/ape-finetuned/epoch-04/` and `runs/fine-tuning/`. |
| Run a fresh evaluation | Supply the prepared inputs for the selected benchmark, the pinned pretrained APE and BGE-small snapshots in `.cache/huggingface/`, and the local checkpoint and evaluation provenance used by the runner. Encode and rank into a separate scratch output. SupportQA also uses the frozen decomposition files and saved query eligibility. |
| Run a fresh fine-tuning job | Supply the four checksum-matched training Parquet files, and the pinned original APE and BGE-small snapshots. Run dataset preparation and the training input inspection before starting a separate job. |

The selected epoch-4 checkpoint stays local while experiments continue.
The [benchmark configuration](../configs/benchmarks.json) pins the native
dataset revisions. The [reference configuration](../configs/reference.json)
pins pretrained APE and BGE-small.

### SupportQA agreement subset

The sensitivity filter retains a query when both Sol and Luna judged it
answerable, their alternatives contain at least one identical complete set
of proposition IDs, and the query is eligible in the saved ranking cohort.
The join checks both query and decomposition identity. A shared proposition
or a proper subset of a support set is insufficient unless the two annotators
also share a complete set. Human labels play no role in the filter.

The frozen replay verifies the 4,269 selected IDs. The checksum-matched
SupportQA release Parquet contains the canonical Sol judgment, but it does
not contain the independent Luna judgments. Rebuilding the exact subset
requires those judgments and the saved ranking-eligibility cohort in
addition to the frozen evidence. The sensitivity metrics retain Sol’s qrels.

## Validate local inputs and replay

To prepare the local training release and inspect its splits, run:

```bash
.venv/bin/python -B -m ape_retrieval.datasets prepare supportqa-training-v1
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m ape_retrieval.training_data.finetuning inspect
```

For all five datasets, `.venv/bin/python -B -m ape_retrieval.datasets prepare all`
requires the original checksum-matched local files. To obtain missing
native releases while online, use
`.venv/bin/python -B -m ape_retrieval.datasets acquire nq`, substituting
`squad` or `propsearch`.

To replay the ranks and verify the reports, run:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -B -m ape_retrieval.benchmarks.comparison_report --verify
```

The report command verifies the checkpoint identity and replays positive
ranks against the original qrels and top IDs. It checks the baseline
comparators, mappings, agreement subset and exact overlap cohorts without
running inference. For the 16 APE arms alone, run
`.venv/bin/python -B scripts/evaluate_ape_interfaces.py verify`.
To also load the epoch-4 checkpoint on CPU, run
`.venv/bin/python -B scripts/evaluate_ape_interfaces.py checkpoint` with
the pinned backbone snapshot available locally.

Drop `--verify` from the report command to regenerate the complete report,
summary and CSVs under `runs/retrieval-benchmarks/comparison/`. The same
command updates the aggregate pages under `docs/results/`. The historical
human table remains in the local report.

## Encode and rank an evaluation arm

Use a separate output directory for each benchmark, checkpoint and query
interface. These commands perform inference and ranking. They leave the
saved references intact.

```bash
.venv/bin/python -B scripts/evaluate_ape_interfaces.py encode nq \
  --model finetuned --interface fixed --device cuda --output runs/evaluation-scratch/nq-finetuned-fixed
.venv/bin/python -B scripts/evaluate_ape_interfaces.py rank nq \
  --model finetuned --interface fixed --device cuda --output runs/evaluation-scratch/nq-finetuned-fixed
```

The benchmarks are `nq`, `squad`, `propsearch` and `supportqa`. Use
`--model pretrained` for the original checkpoint and `--interface native`
for the original unprefixed query representation. Use matching arguments
for both steps. Saved corpus and query vectors stay in the scratch output,
and rank blocks can resume from their verified progress. The fresh output
is separate from the results used by the report. Historical BGE-small,
SimCSE and Contriever comparisons replay from the supplied ranks and
prediction files.

## Fine-tuning and local audit

The split-construction module `ape_retrieval.training_data.split` can build
a separate split from the pinned sources. The completed fine-tuning
record under `runs/fine-tuning/` contains its resolved configuration,
metrics and development selection receipt.

```bash
.venv/bin/python -B -m ape_retrieval.training_data.finetuning run \
  --config configs/ape-finetuning.json --device cuda --output runs/ape-finetuning-next
```

The locally supplied SupportQA review GUI reads the stable audit store at
`runs/retrieval-benchmarks/SupportQA/annotation/human/review-v1.json`.
Run `python3 -B scripts/review_supportqa.py` from the repository root and
open `http://127.0.0.1:8765/` to continue the existing queue.
