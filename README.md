# Fine-grained retrieval with Atomic Proposition Embeddings

Can retrieval-aware fine-tuning improve evidence retrieval while preserving
APE's ability to retrieve source sentences from atomic proposition queries?
This study compares [Atomic Proposition Embeddings (APE)](https://github.com/SapienzaNLP/APE)
before and after fine-tuning, with the query format and readout held fixed
within each checkpoint comparison.

## Four configurations

| Checkpoint | Query interface |
| --- | --- |
| [Pretrained APE](https://huggingface.co/sapienzanlp/ape-bge-small/tree/e6dc09deb8c9e18323f17bbfd35b9025d89d8044) | Native multi-slot |
| Pretrained APE | Prefixed fixed-slot |
| Fine-tuned APE, development-selected epoch 4 | Native multi-slot |
| Fine-tuned APE, development-selected epoch 4 | Prefixed fixed-slot |

Native multi-slot uses the original unprefixed query and ranks with all
activity-selected query slots, including the original fallback. Prefixed
fixed-slot prepends the literal prefix `query: ` and reads slot 0 after the
full eight-slot decoder. These interfaces change formatting and readout
together. Each checkpoint uses the same document vectors across its two
query interfaces.

Fine-tuning retains APE's eight-slot architecture. A frozen BGE-small teacher
provides CLS targets. The document objective uses Hungarian assignment,
embedding alignment, activity supervision and slot repulsion. The query
objective aligns the fixed-slot embedding to the teacher's query embedding.

## Evaluation protocol

| Benchmark | Evaluation population | Task |
| --- | --- | --- |
| NQ Simplified | Test, 16,039 queries | Retrieve the relevant passage from the full native corpus |
| SQuAD v1.1 | Validation, 10,570 queries | Retrieve the relevant paragraph from the full native corpus |
| PROPSEARCH | Release label `train`, 36,337 queries | Retrieve the source sentence from the complete corpus |
| SupportQA v1 | 6,022 rank-eligible silver queries | Rank evidence within the supplied context |

Document retrieval reports full first-positive MRR, Recall@1–8 and
Success@1–8 under Hungarian Average, symmetric MaxSim and query-as-hypothesis
H2P. Native multi-slot PROPSEARCH is the main preservation test. Its
fixed-slot result measures transfer to proposition queries.

SupportQA separates single-support and multi-support. Complete-set Success@k
requires every proposition from at least one sufficient alternative in the
top k. A frozen mean-pooled BGE teacher supplies the query-independent slot
mapping. Missing mapped evidence counts as a miss. The primary analysis uses
the full shared silver cohort. The 4,269-query sensitivity subset consists of
rank-eligible queries that both Sol and Luna marked answerable and for
which they recorded at least one identical complete support set. Human
labels play no role in the filter. These tasks measure retrieval.

See the [complete aggregate results](docs/results/report.md) and the
[findings summary](docs/results/summary.md). Both come from the same
verified comparison. Benchmark and model revisions are in
[the benchmark configuration](configs/benchmarks.json) and
[the APE reference configuration](configs/reference.json).

## Get started

Clone the private repository using the URL from GitHub’s **Code** menu.
From the checkout root, use Python 3.12.16 and run `uv sync --locked`.
Follow the [tokenizer and test setup](docs/reproduction.md#environment-and-tests)
to run the offline tests. The aggregate results and summary above are ready
to read directly in GitHub.

## Datasets and reproducibility

- [SupportQA v1 benchmark](https://huggingface.co/datasets/antoserra/supportqa-v1/tree/b6a8b4b24272bec67c4cfc993440704dd98afdaa)
- [SupportQA Training v1](https://huggingface.co/datasets/antoserra/supportqa-training-v1/tree/3b6f0f09b236b1b87e826b149951ff2021fa1431)

Use your Hugging Face account to request access and download the files.
The [reproduction guide](docs/reproduction.md#dataset-releases) lists the
local destinations and explains the difference between the current Hub
releases and the checksum-pinned inputs.

Exact offline replay also requires the frozen ranks, mappings and
provenance files. A fresh evaluation encodes and ranks the prepared inputs.
A fresh training job uses the released train and validation files with the
original APE and BGE-small snapshots. The selected epoch-4 checkpoint stays
local while experiments continue. See the [workflow requirements](docs/reproduction.md#choose-a-workflow).
