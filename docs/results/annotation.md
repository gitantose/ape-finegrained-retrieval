# SupportQA annotation findings

## Dataset construction and silver labels

SupportQA v1 uses original NQ Simplified test and SQuAD v1.1 validation
questions. The frozen selection contains 10,142 questions and 8,967 whole
contexts. The construction filtered out contexts exceeding 128 APE
tokenizer tokens, including special tokens. Propositionizer decomposed each
retained context without seeing the question. The canonical silver layer
is attributed to GPT-6.2 Sol. It includes compatible labels reused from
an earlier run and a historical spot-check batch without a recorded CLI
model field. GPT-6 Luna independently annotated the same population. Both tasks separated source answerability from sufficient
support in the generated propositions. The smallest sufficient alternative
determines single-support or multi-support. Some historical request prompts
were reconstructed from the common protocol.

Sol recorded 3,759 single-support and 2,264 multi-support questions.
The remaining outcomes were insufficient document (2,297), ambiguous
(1,001), and decomposition error (821). The corrected ranking cohort has
6,016 questions after the mapping eligibility check and exact
answer-equals-context exclusions. Its 4,265-query high-agreement subset
requires both annotators to mark the source answerable and share at least
one identical complete alternative. The sensitivity analysis retains Sol
support sets and changes the query population.

SupportQA Training v1 comes from the native training splits of the same
sources. It uses grouped train and development validation splits, the same
128-token filtering policy, and frozen question-blind decompositions.
GPT-6.1 Terra recorded support alternatives and decomposition-quality
judgments. The release preserves ambiguous outcomes and explicit deferrals.

| Training release split | Questions | Contexts | Single-support | Multi-support | Unreviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 49,205 | 40,064 | 20,019 | 9,034 | 94 |
| Development validation | 5,473 | 3,292 | 2,310 | 1,057 | 12 |

These are silver annotation counts. Training eligibility also depends on
decomposition quality and the supervision required by the recipe.

## Human review

The thesis author made the final human judgments. The model-visible risk
audit retained completed judgments and filled a stratified queue of 92
potential false positives, 46 potential false negatives, and 62 residual
controls. The blind audit sampled 100 distinct contexts from the corrected
high-agreement frame using previously unreviewed queries, then drew one
eligible query per context. The reviewer saw the question, context and
numbered propositions. The judgments were frozen before joining model
labels. One context had appeared in the earlier audit under another query ID.

| Cohort | Human sufficient support | Defect recorded | Binary agreement with Sol / Luna | Shared complete alternative with Sol / Luna | Identical inventory with Sol / Luna |
| --- | ---: | ---: | ---: | ---: | ---: |
| Model-visible risk audit | 150/200 | 33/200 | 157/200 · 99/200 | 107/123 · 46/71 | 101/123 · 41/71 |
| Blind high-agreement audit | 99/100 | 1/100 | 99/100 · 99/100 | 88/99 · 87/99 | 78/99 · 85/99 |

Binary agreement uses all reviewed queries. The last two columns use
human–model jointly supported cases for each annotator. A shared alternative
requires equality of the whole set of proposition IDs. An identical
inventory requires equality of all sufficient alternatives. In the risk
audit, 16 of the 33 cases with defects still had sufficient support.
The blind supportability estimate has a 95% Wilson interval of 94.6–99.8%
within its sampling frame. The risk-enriched, model-visible design and the
restricted blind frame limit generalization. These cohorts offer no
inter-annotator reliability estimate.

## What the labels support

Silver and human alternatives support within-context evidence ranking.
Complete-set Success@k requires every member of one sufficient alternative
among the first k ranked slots. The human retrieval tables use 150 risk-audit
queries (80 single-support and 70 multi-support) and 99 blind queries
(75 single-support and 24 multi-support). A valid ranking with unmapped
human evidence retains that case in the denominator. The teacher-based
alignment still mediates the measurement, leaving slot faithfulness,
missed alternatives and performance outside the sampled frames open.

[Retrieval results](report.md) · [Compact human qrels](../../configs/supportqa-human-v1.json)
· [Prompt](../supportqa-annotation/prompt.txt) · [Schema](../supportqa-annotation/schema.json)
· [Protocol](../supportqa-annotation/protocol.md) · [Reproduction and input requirements](../reproduction.md)
