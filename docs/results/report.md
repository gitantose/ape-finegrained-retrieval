# APE checkpoint and query-interface comparison

## Theory and protocol

APE has eight learned decoder slots. The original paper's main training setup limits examples to five proposition targets. This fine-tuning retains the original architecture and uses whole contexts of at most 128 APE tokens with one to eight silver proposition targets. Active slots are those selected by the activity policy. The top-k cutoff limits how many ranked items can earn credit for a metric.

Frozen BGE-small (`BAAI/bge-small-en-v1.5`) CLS embeddings supervise the document and query branches. Document-side Hungarian matching assigns proposition targets to slots, cosine alignment pulls matched vectors together, and activity BCE labels assigned slots as active. Slot repulsion penalizes positive cosine similarity between distinct slots when at least one is predicted active. The query branch uses embedding alignment alone between the selected APE slot and the BGE query vector. SupportQA evaluation uses a separate mean-pooled BGE mapping teacher.

Native multi-slot uses the original unprefixed query and the activity-selected query slots, with the original 0.6 activity threshold and highest-activity fallback. Prefixed fixed-slot uses the literal `query: ` prefix and decoder slot 0. The fixed slot is read after the full decoder and independently of activity. The two interfaces bundle formatting and readout. HA and H2P give the same rankings with one query vector.

For document retrieval, MRR uses the full first-positive rank. Success needs at least one relevant document and Recall measures the fraction of relevant documents retrieved. SupportQA scores evidence within the supplied context. Set Recall measures the fraction of an alternative retrieved, and complete-set Success requires all members of any sufficient alternative. Unmatched propositions count as misses. Teacher-space matches are a proxy for semantic coverage. Answer generation is outside the evaluation. The silver groups use the same query IDs across all four configurations.

Native tuning compares checkpoints on Native multi-slot. Fixed-slot tuning compares checkpoints on Prefixed fixed-slot. Interface deltas compare Prefixed fixed-slot minus Native multi-slot within each checkpoint. The final delta compares complete systems. All deltas are in percentage points.

[Findings](summary.md)

## NQ

16,039 common queries.

Official split `test`. The overlap sensitivity analysis is available in the local full-precision results.

### Full evaluation population · HA

16,039 evaluated queries.

| Metric | Pretrained Native multi-slot | Pretrained Prefixed fixed-slot | Fine-tuned Native multi-slot | Fine-tuned Prefixed fixed-slot | Native tuning Δ | Fixed-slot tuning Δ | Pretrained interface Δ | Fine-tuned interface Δ | Fine-tuned fixed vs pretrained native Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MRR | 0.4252 | 0.2190 | 0.4064 | 0.2824 | -1.88 | +6.34 | -20.62 | -12.41 | -14.28 |
| Recall@1 | 0.3139 | 0.1488 | 0.2973 | 0.1910 | -1.66 | +4.22 | -16.50 | -10.62 | -12.28 |
| Recall@2 | 0.4222 | 0.2068 | 0.3996 | 0.2678 | -2.26 | +6.10 | -21.54 | -13.17 | -15.44 |
| Recall@3 | 0.4829 | 0.2446 | 0.4582 | 0.3143 | -2.47 | +6.97 | -23.83 | -14.39 | -16.86 |
| Recall@4 | 0.5230 | 0.2718 | 0.5026 | 0.3503 | -2.03 | +7.85 | -25.11 | -15.23 | -17.26 |
| Recall@5 | 0.5537 | 0.2922 | 0.5338 | 0.3798 | -2.00 | +8.75 | -26.15 | -15.40 | -17.40 |
| Recall@6 | 0.5787 | 0.3071 | 0.5583 | 0.4016 | -2.05 | +9.45 | -27.16 | -15.67 | -17.71 |
| Recall@7 | 0.5985 | 0.3222 | 0.5773 | 0.4203 | -2.13 | +9.81 | -27.63 | -15.70 | -17.83 |
| Recall@8 | 0.6166 | 0.3352 | 0.5951 | 0.4368 | -2.14 | +10.16 | -28.13 | -15.83 | -17.97 |
| Success@1 | 0.3139 | 0.1488 | 0.2973 | 0.1910 | -1.66 | +4.22 | -16.50 | -10.62 | -12.28 |
| Success@2 | 0.4222 | 0.2068 | 0.3996 | 0.2678 | -2.26 | +6.10 | -21.54 | -13.17 | -15.44 |
| Success@3 | 0.4829 | 0.2446 | 0.4582 | 0.3143 | -2.47 | +6.97 | -23.83 | -14.39 | -16.86 |
| Success@4 | 0.5230 | 0.2718 | 0.5026 | 0.3503 | -2.03 | +7.85 | -25.11 | -15.23 | -17.26 |
| Success@5 | 0.5537 | 0.2922 | 0.5338 | 0.3798 | -2.00 | +8.75 | -26.15 | -15.40 | -17.40 |
| Success@6 | 0.5787 | 0.3071 | 0.5583 | 0.4016 | -2.05 | +9.45 | -27.16 | -15.67 | -17.71 |
| Success@7 | 0.5985 | 0.3222 | 0.5773 | 0.4203 | -2.13 | +9.81 | -27.63 | -15.70 | -17.83 |
| Success@8 | 0.6166 | 0.3352 | 0.5951 | 0.4368 | -2.14 | +10.16 | -28.13 | -15.83 | -17.97 |

### Full evaluation population · MaxSim

16,039 evaluated queries.

| Metric | Pretrained Native multi-slot | Pretrained Prefixed fixed-slot | Fine-tuned Native multi-slot | Fine-tuned Prefixed fixed-slot | Native tuning Δ | Fixed-slot tuning Δ | Pretrained interface Δ | Fine-tuned interface Δ | Fine-tuned fixed vs pretrained native Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MRR | 0.4427 | 0.3201 | 0.4061 | 0.2856 | -3.66 | -3.45 | -12.26 | -12.05 | -15.71 |
| Recall@1 | 0.3300 | 0.2255 | 0.2991 | 0.1935 | -3.09 | -3.20 | -10.45 | -10.56 | -13.65 |
| Recall@2 | 0.4407 | 0.3139 | 0.4004 | 0.2718 | -4.03 | -4.21 | -12.68 | -12.86 | -16.89 |
| Recall@3 | 0.5053 | 0.3642 | 0.4593 | 0.3216 | -4.60 | -4.26 | -14.10 | -13.77 | -18.37 |
| Recall@4 | 0.5445 | 0.3992 | 0.4992 | 0.3560 | -4.53 | -4.31 | -14.53 | -14.32 | -18.85 |
| Recall@5 | 0.5750 | 0.4229 | 0.5290 | 0.3833 | -4.60 | -3.96 | -15.21 | -14.57 | -19.17 |
| Recall@6 | 0.5977 | 0.4439 | 0.5545 | 0.4053 | -4.32 | -3.85 | -15.39 | -14.92 | -19.24 |
| Recall@7 | 0.6169 | 0.4603 | 0.5723 | 0.4248 | -4.46 | -3.55 | -15.66 | -14.75 | -19.20 |
| Recall@8 | 0.6327 | 0.4749 | 0.5876 | 0.4419 | -4.51 | -3.30 | -15.78 | -14.57 | -19.08 |
| Success@1 | 0.3300 | 0.2255 | 0.2991 | 0.1935 | -3.09 | -3.20 | -10.45 | -10.56 | -13.65 |
| Success@2 | 0.4407 | 0.3139 | 0.4004 | 0.2718 | -4.03 | -4.21 | -12.68 | -12.86 | -16.89 |
| Success@3 | 0.5053 | 0.3642 | 0.4593 | 0.3216 | -4.60 | -4.26 | -14.10 | -13.77 | -18.37 |
| Success@4 | 0.5445 | 0.3992 | 0.4992 | 0.3560 | -4.53 | -4.31 | -14.53 | -14.32 | -18.85 |
| Success@5 | 0.5750 | 0.4229 | 0.5290 | 0.3833 | -4.60 | -3.96 | -15.21 | -14.57 | -19.17 |
| Success@6 | 0.5977 | 0.4439 | 0.5545 | 0.4053 | -4.32 | -3.85 | -15.39 | -14.92 | -19.24 |
| Success@7 | 0.6169 | 0.4603 | 0.5723 | 0.4248 | -4.46 | -3.55 | -15.66 | -14.75 | -19.20 |
| Success@8 | 0.6327 | 0.4749 | 0.5876 | 0.4419 | -4.51 | -3.30 | -15.78 | -14.57 | -19.08 |

### Full evaluation population · H2P

16,039 evaluated queries.

| Metric | Pretrained Native multi-slot | Pretrained Prefixed fixed-slot | Fine-tuned Native multi-slot | Fine-tuned Prefixed fixed-slot | Native tuning Δ | Fixed-slot tuning Δ | Pretrained interface Δ | Fine-tuned interface Δ | Fine-tuned fixed vs pretrained native Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MRR | 0.4235 | 0.2190 | 0.4062 | 0.2824 | -1.73 | +6.34 | -20.45 | -12.39 | -14.11 |
| Recall@1 | 0.3124 | 0.1488 | 0.2972 | 0.1910 | -1.53 | +4.22 | -16.36 | -10.61 | -12.14 |
| Recall@2 | 0.4204 | 0.2068 | 0.3995 | 0.2678 | -2.09 | +6.10 | -21.35 | -13.16 | -15.25 |
| Recall@3 | 0.4802 | 0.2446 | 0.4575 | 0.3143 | -2.27 | +6.97 | -23.56 | -14.32 | -16.59 |
| Recall@4 | 0.5200 | 0.2718 | 0.5017 | 0.3503 | -1.83 | +7.85 | -24.82 | -15.14 | -16.97 |
| Recall@5 | 0.5519 | 0.2922 | 0.5333 | 0.3798 | -1.86 | +8.75 | -25.97 | -15.36 | -17.21 |
| Recall@6 | 0.5773 | 0.3071 | 0.5586 | 0.4016 | -1.88 | +9.45 | -27.02 | -15.70 | -17.58 |
| Recall@7 | 0.5973 | 0.3222 | 0.5793 | 0.4203 | -1.80 | +9.81 | -27.51 | -15.90 | -17.70 |
| Recall@8 | 0.6151 | 0.3352 | 0.5956 | 0.4368 | -1.95 | +10.16 | -27.99 | -15.88 | -17.83 |
| Success@1 | 0.3124 | 0.1488 | 0.2972 | 0.1910 | -1.53 | +4.22 | -16.36 | -10.61 | -12.14 |
| Success@2 | 0.4204 | 0.2068 | 0.3995 | 0.2678 | -2.09 | +6.10 | -21.35 | -13.16 | -15.25 |
| Success@3 | 0.4802 | 0.2446 | 0.4575 | 0.3143 | -2.27 | +6.97 | -23.56 | -14.32 | -16.59 |
| Success@4 | 0.5200 | 0.2718 | 0.5017 | 0.3503 | -1.83 | +7.85 | -24.82 | -15.14 | -16.97 |
| Success@5 | 0.5519 | 0.2922 | 0.5333 | 0.3798 | -1.86 | +8.75 | -25.97 | -15.36 | -17.21 |
| Success@6 | 0.5773 | 0.3071 | 0.5586 | 0.4016 | -1.88 | +9.45 | -27.02 | -15.70 | -17.58 |
| Success@7 | 0.5973 | 0.3222 | 0.5793 | 0.4203 | -1.80 | +9.81 | -27.51 | -15.90 | -17.70 |
| Success@8 | 0.6151 | 0.3352 | 0.5956 | 0.4368 | -1.95 | +10.16 | -27.99 | -15.88 | -17.83 |

### Historical references

Historical APE uses the original unprefixed multi-slot query protocol and its recorded encoding batches. Other baselines retain their historical protocols.

| Model | Evaluation split | MRR | Recall@1 | Recall@2 | Recall@3 | Recall@4 | Recall@5 | Recall@6 | Recall@7 | Recall@8 | Success@1 | Success@2 | Success@3 | Success@4 | Success@5 | Success@6 | Success@7 | Success@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| APE (HA) | test | 0.4253 | 0.3140 | 0.4225 | 0.4833 | 0.5230 | 0.5538 | 0.5785 | 0.5985 | 0.6161 | 0.3140 | 0.4225 | 0.4833 | 0.5230 | 0.5538 | 0.5785 | 0.5985 | 0.6161 |
| APE (MaxSim) | test | 0.4427 | 0.3301 | 0.4407 | 0.5053 | 0.5445 | 0.5750 | 0.5977 | 0.6169 | 0.6327 | 0.3301 | 0.4407 | 0.5053 | 0.5445 | 0.5750 | 0.5977 | 0.6169 | 0.6327 |
| APE (H2P) | test | 0.4236 | 0.3124 | 0.4206 | 0.4806 | 0.5200 | 0.5520 | 0.5772 | 0.5973 | 0.6147 | 0.3124 | 0.4206 | 0.4806 | 0.5200 | 0.5520 | 0.5772 | 0.5973 | 0.6147 |
| BGE-small | test | 0.4921 | 0.3791 | 0.4978 | 0.5601 | 0.5979 | 0.6280 | 0.6489 | 0.6665 | 0.6818 | 0.3791 | 0.4978 | 0.5601 | 0.5979 | 0.6280 | 0.6489 | 0.6665 | 0.6818 |
| SimCSE | test | 0.2322 | 0.1570 | 0.2223 | 0.2622 | 0.2904 | 0.3117 | 0.3322 | 0.3472 | 0.3609 | 0.1570 | 0.2223 | 0.2622 | 0.2904 | 0.3117 | 0.3322 | 0.3472 | 0.3609 |
| Contriever | test | 0.4383 | 0.3208 | 0.4384 | 0.5039 | 0.5465 | 0.5774 | 0.6008 | 0.6195 | 0.6373 | 0.3208 | 0.4384 | 0.5039 | 0.5465 | 0.5774 | 0.6008 | 0.6195 | 0.6373 |

## SQuAD

10,570 common queries.

Official split `validation`. The overlap sensitivity analysis is available in the local full-precision results.

### Full evaluation population · HA

10,570 evaluated queries.

| Metric | Pretrained Native multi-slot | Pretrained Prefixed fixed-slot | Fine-tuned Native multi-slot | Fine-tuned Prefixed fixed-slot | Native tuning Δ | Fixed-slot tuning Δ | Pretrained interface Δ | Fine-tuned interface Δ | Fine-tuned fixed vs pretrained native Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MRR | 0.7239 | 0.5281 | 0.7028 | 0.6840 | -2.11 | +15.59 | -19.58 | -1.88 | -3.99 |
| Recall@1 | 0.6333 | 0.4310 | 0.6058 | 0.5817 | -2.75 | +15.07 | -20.23 | -2.40 | -5.16 |
| Recall@2 | 0.7385 | 0.5272 | 0.7162 | 0.6979 | -2.23 | +17.08 | -21.14 | -1.83 | -4.06 |
| Recall@3 | 0.7870 | 0.5813 | 0.7698 | 0.7530 | -1.72 | +17.17 | -20.58 | -1.68 | -3.41 |
| Recall@4 | 0.8150 | 0.6157 | 0.8009 | 0.7880 | -1.42 | +17.23 | -19.93 | -1.29 | -2.71 |
| Recall@5 | 0.8350 | 0.6436 | 0.8222 | 0.8117 | -1.28 | +16.81 | -19.14 | -1.05 | -2.33 |
| Recall@6 | 0.8496 | 0.6617 | 0.8383 | 0.8284 | -1.13 | +16.67 | -18.79 | -0.99 | -2.12 |
| Recall@7 | 0.8614 | 0.6791 | 0.8525 | 0.8418 | -0.89 | +16.27 | -18.23 | -1.07 | -1.96 |
| Recall@8 | 0.8725 | 0.6913 | 0.8624 | 0.8519 | -1.00 | +16.06 | -18.12 | -1.05 | -2.05 |
| Success@1 | 0.6333 | 0.4310 | 0.6058 | 0.5817 | -2.75 | +15.07 | -20.23 | -2.40 | -5.16 |
| Success@2 | 0.7385 | 0.5272 | 0.7162 | 0.6979 | -2.23 | +17.08 | -21.14 | -1.83 | -4.06 |
| Success@3 | 0.7870 | 0.5813 | 0.7698 | 0.7530 | -1.72 | +17.17 | -20.58 | -1.68 | -3.41 |
| Success@4 | 0.8150 | 0.6157 | 0.8009 | 0.7880 | -1.42 | +17.23 | -19.93 | -1.29 | -2.71 |
| Success@5 | 0.8350 | 0.6436 | 0.8222 | 0.8117 | -1.28 | +16.81 | -19.14 | -1.05 | -2.33 |
| Success@6 | 0.8496 | 0.6617 | 0.8383 | 0.8284 | -1.13 | +16.67 | -18.79 | -0.99 | -2.12 |
| Success@7 | 0.8614 | 0.6791 | 0.8525 | 0.8418 | -0.89 | +16.27 | -18.23 | -1.07 | -1.96 |
| Success@8 | 0.8725 | 0.6913 | 0.8624 | 0.8519 | -1.00 | +16.06 | -18.12 | -1.05 | -2.05 |

### Full evaluation population · MaxSim

10,570 evaluated queries.

| Metric | Pretrained Native multi-slot | Pretrained Prefixed fixed-slot | Fine-tuned Native multi-slot | Fine-tuned Prefixed fixed-slot | Native tuning Δ | Fixed-slot tuning Δ | Pretrained interface Δ | Fine-tuned interface Δ | Fine-tuned fixed vs pretrained native Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MRR | 0.6889 | 0.5682 | 0.6959 | 0.6460 | +0.70 | +7.78 | -12.07 | -4.99 | -4.30 |
| Recall@1 | 0.5841 | 0.4559 | 0.5934 | 0.5366 | +0.93 | +8.07 | -12.82 | -5.68 | -4.75 |
| Recall@2 | 0.7002 | 0.5738 | 0.7086 | 0.6550 | +0.84 | +8.12 | -12.64 | -5.36 | -4.52 |
| Recall@3 | 0.7618 | 0.6323 | 0.7671 | 0.7158 | +0.53 | +8.35 | -12.95 | -5.13 | -4.60 |
| Recall@4 | 0.7984 | 0.6749 | 0.8004 | 0.7545 | +0.20 | +7.96 | -12.35 | -4.59 | -4.39 |
| Recall@5 | 0.8203 | 0.7064 | 0.8231 | 0.7812 | +0.27 | +7.47 | -11.39 | -4.19 | -3.92 |
| Recall@6 | 0.8389 | 0.7282 | 0.8406 | 0.8023 | +0.17 | +7.41 | -11.07 | -3.83 | -3.66 |
| Recall@7 | 0.8538 | 0.7456 | 0.8546 | 0.8168 | +0.08 | +7.12 | -10.82 | -3.77 | -3.70 |
| Recall@8 | 0.8641 | 0.7590 | 0.8658 | 0.8287 | +0.17 | +6.96 | -10.51 | -3.72 | -3.55 |
| Success@1 | 0.5841 | 0.4559 | 0.5934 | 0.5366 | +0.93 | +8.07 | -12.82 | -5.68 | -4.75 |
| Success@2 | 0.7002 | 0.5738 | 0.7086 | 0.6550 | +0.84 | +8.12 | -12.64 | -5.36 | -4.52 |
| Success@3 | 0.7618 | 0.6323 | 0.7671 | 0.7158 | +0.53 | +8.35 | -12.95 | -5.13 | -4.60 |
| Success@4 | 0.7984 | 0.6749 | 0.8004 | 0.7545 | +0.20 | +7.96 | -12.35 | -4.59 | -4.39 |
| Success@5 | 0.8203 | 0.7064 | 0.8231 | 0.7812 | +0.27 | +7.47 | -11.39 | -4.19 | -3.92 |
| Success@6 | 0.8389 | 0.7282 | 0.8406 | 0.8023 | +0.17 | +7.41 | -11.07 | -3.83 | -3.66 |
| Success@7 | 0.8538 | 0.7456 | 0.8546 | 0.8168 | +0.08 | +7.12 | -10.82 | -3.77 | -3.70 |
| Success@8 | 0.8641 | 0.7590 | 0.8658 | 0.8287 | +0.17 | +6.96 | -10.51 | -3.72 | -3.55 |

### Full evaluation population · H2P

10,570 evaluated queries.

| Metric | Pretrained Native multi-slot | Pretrained Prefixed fixed-slot | Fine-tuned Native multi-slot | Fine-tuned Prefixed fixed-slot | Native tuning Δ | Fixed-slot tuning Δ | Pretrained interface Δ | Fine-tuned interface Δ | Fine-tuned fixed vs pretrained native Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MRR | 0.7235 | 0.5281 | 0.7345 | 0.6840 | +1.11 | +15.59 | -19.54 | -5.05 | -3.95 |
| Recall@1 | 0.6333 | 0.4310 | 0.6425 | 0.5817 | +0.92 | +15.07 | -20.23 | -6.07 | -5.16 |
| Recall@2 | 0.7376 | 0.5272 | 0.7497 | 0.6979 | +1.21 | +17.08 | -21.04 | -5.18 | -3.96 |
| Recall@3 | 0.7869 | 0.5813 | 0.8016 | 0.7530 | +1.47 | +17.17 | -20.57 | -4.86 | -3.40 |
| Recall@4 | 0.8141 | 0.6157 | 0.8309 | 0.7880 | +1.68 | +17.23 | -19.84 | -4.30 | -2.61 |
| Recall@5 | 0.8342 | 0.6436 | 0.8498 | 0.8117 | +1.56 | +16.81 | -19.05 | -3.80 | -2.24 |
| Recall@6 | 0.8496 | 0.6617 | 0.8626 | 0.8284 | +1.31 | +16.67 | -18.79 | -3.42 | -2.12 |
| Recall@7 | 0.8606 | 0.6791 | 0.8734 | 0.8418 | +1.28 | +16.27 | -18.16 | -3.16 | -1.88 |
| Recall@8 | 0.8724 | 0.6913 | 0.8827 | 0.8519 | +1.03 | +16.06 | -18.11 | -3.07 | -2.04 |
| Success@1 | 0.6333 | 0.4310 | 0.6425 | 0.5817 | +0.92 | +15.07 | -20.23 | -6.07 | -5.16 |
| Success@2 | 0.7376 | 0.5272 | 0.7497 | 0.6979 | +1.21 | +17.08 | -21.04 | -5.18 | -3.96 |
| Success@3 | 0.7869 | 0.5813 | 0.8016 | 0.7530 | +1.47 | +17.17 | -20.57 | -4.86 | -3.40 |
| Success@4 | 0.8141 | 0.6157 | 0.8309 | 0.7880 | +1.68 | +17.23 | -19.84 | -4.30 | -2.61 |
| Success@5 | 0.8342 | 0.6436 | 0.8498 | 0.8117 | +1.56 | +16.81 | -19.05 | -3.80 | -2.24 |
| Success@6 | 0.8496 | 0.6617 | 0.8626 | 0.8284 | +1.31 | +16.67 | -18.79 | -3.42 | -2.12 |
| Success@7 | 0.8606 | 0.6791 | 0.8734 | 0.8418 | +1.28 | +16.27 | -18.16 | -3.16 | -1.88 |
| Success@8 | 0.8724 | 0.6913 | 0.8827 | 0.8519 | +1.03 | +16.06 | -18.11 | -3.07 | -2.04 |

### Historical references

Historical APE uses the original unprefixed multi-slot query protocol and its recorded encoding batches. Other baselines retain their historical protocols.

| Model | Evaluation split | MRR | Recall@1 | Recall@2 | Recall@3 | Recall@4 | Recall@5 | Recall@6 | Recall@7 | Recall@8 | Success@1 | Success@2 | Success@3 | Success@4 | Success@5 | Success@6 | Success@7 | Success@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| APE (HA) | validation | 0.7239 | 0.6334 | 0.7385 | 0.7870 | 0.8150 | 0.8350 | 0.8496 | 0.8614 | 0.8725 | 0.6334 | 0.7385 | 0.7870 | 0.8150 | 0.8350 | 0.8496 | 0.8614 | 0.8725 |
| APE (MaxSim) | validation | 0.6889 | 0.5841 | 0.7002 | 0.7618 | 0.7984 | 0.8203 | 0.8389 | 0.8538 | 0.8641 | 0.5841 | 0.7002 | 0.7618 | 0.7984 | 0.8203 | 0.8389 | 0.8538 | 0.8641 |
| APE (H2P) | validation | 0.7235 | 0.6333 | 0.7376 | 0.7869 | 0.8141 | 0.8342 | 0.8496 | 0.8606 | 0.8724 | 0.6333 | 0.7376 | 0.7869 | 0.8141 | 0.8342 | 0.8496 | 0.8606 | 0.8724 |
| BGE-small | validation | 0.6976 | 0.6015 | 0.7113 | 0.7622 | 0.7931 | 0.8154 | 0.8329 | 0.8459 | 0.8562 | 0.6015 | 0.7113 | 0.7622 | 0.7931 | 0.8154 | 0.8329 | 0.8459 | 0.8562 |
| SimCSE | validation | 0.4149 | 0.3077 | 0.4079 | 0.4665 | 0.5051 | 0.5368 | 0.5607 | 0.5806 | 0.5981 | 0.3077 | 0.4079 | 0.4665 | 0.5051 | 0.5368 | 0.5607 | 0.5806 | 0.5981 |
| Contriever | validation | 0.6463 | 0.5339 | 0.6605 | 0.7177 | 0.7575 | 0.7838 | 0.8029 | 0.8184 | 0.8318 | 0.5339 | 0.6605 | 0.7177 | 0.7575 | 0.7838 | 0.8029 | 0.8184 | 0.8318 |

## PROPSEARCH

36,337 common queries.

Evaluation split (release label: train). Native multi-slot is the primary preservation comparison. Prefixed fixed-slot is a transfer diagnostic. The same 128-token right-truncation limit affects 4 Native multi-slot queries and 5 Prefixed fixed-slot queries. All query IDs are retained.

### Full evaluation population · HA

36,337 evaluated queries.

| Metric | Pretrained Native multi-slot | Pretrained Prefixed fixed-slot | Fine-tuned Native multi-slot | Fine-tuned Prefixed fixed-slot | Native tuning Δ | Fixed-slot tuning Δ | Pretrained interface Δ | Fine-tuned interface Δ | Fine-tuned fixed vs pretrained native Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MRR | 0.9645 | 0.7514 | 0.9651 | 0.8739 | +0.06 | +12.26 | -21.31 | -9.12 | -9.06 |
| Recall@1 | 0.9558 | 0.7304 | 0.9561 | 0.8609 | +0.03 | +13.05 | -22.54 | -9.52 | -9.49 |
| Recall@2 | 0.9666 | 0.7506 | 0.9676 | 0.8768 | +0.10 | +12.62 | -21.60 | -9.08 | -8.97 |
| Recall@3 | 0.9708 | 0.7633 | 0.9717 | 0.8824 | +0.09 | +11.90 | -20.75 | -8.93 | -8.85 |
| Recall@4 | 0.9729 | 0.7702 | 0.9739 | 0.8860 | +0.10 | +11.58 | -20.28 | -8.80 | -8.70 |
| Recall@5 | 0.9745 | 0.7749 | 0.9758 | 0.8884 | +0.12 | +11.35 | -19.97 | -8.73 | -8.61 |
| Recall@6 | 0.9759 | 0.7780 | 0.9769 | 0.8902 | +0.10 | +11.22 | -19.80 | -8.67 | -8.58 |
| Recall@7 | 0.9770 | 0.7804 | 0.9777 | 0.8918 | +0.07 | +11.14 | -19.65 | -8.58 | -8.51 |
| Recall@8 | 0.9778 | 0.7827 | 0.9783 | 0.8934 | +0.06 | +11.07 | -19.51 | -8.50 | -8.44 |
| Success@1 | 0.9558 | 0.7304 | 0.9561 | 0.8609 | +0.03 | +13.05 | -22.54 | -9.52 | -9.49 |
| Success@2 | 0.9666 | 0.7506 | 0.9676 | 0.8768 | +0.10 | +12.62 | -21.60 | -9.08 | -8.97 |
| Success@3 | 0.9708 | 0.7633 | 0.9717 | 0.8824 | +0.09 | +11.90 | -20.75 | -8.93 | -8.85 |
| Success@4 | 0.9729 | 0.7702 | 0.9739 | 0.8860 | +0.10 | +11.58 | -20.28 | -8.80 | -8.70 |
| Success@5 | 0.9745 | 0.7749 | 0.9758 | 0.8884 | +0.12 | +11.35 | -19.97 | -8.73 | -8.61 |
| Success@6 | 0.9759 | 0.7780 | 0.9769 | 0.8902 | +0.10 | +11.22 | -19.80 | -8.67 | -8.58 |
| Success@7 | 0.9770 | 0.7804 | 0.9777 | 0.8918 | +0.07 | +11.14 | -19.65 | -8.58 | -8.51 |
| Success@8 | 0.9778 | 0.7827 | 0.9783 | 0.8934 | +0.06 | +11.07 | -19.51 | -8.50 | -8.44 |

### Full evaluation population · MaxSim

36,337 evaluated queries.

| Metric | Pretrained Native multi-slot | Pretrained Prefixed fixed-slot | Fine-tuned Native multi-slot | Fine-tuned Prefixed fixed-slot | Native tuning Δ | Fixed-slot tuning Δ | Pretrained interface Δ | Fine-tuned interface Δ | Fine-tuned fixed vs pretrained native Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MRR | 0.9529 | 0.7427 | 0.9502 | 0.8388 | -0.27 | +9.60 | -21.02 | -11.14 | -11.41 |
| Recall@1 | 0.9397 | 0.7176 | 0.9357 | 0.8125 | -0.40 | +9.49 | -22.22 | -12.32 | -12.72 |
| Recall@2 | 0.9561 | 0.7450 | 0.9540 | 0.8442 | -0.21 | +9.92 | -21.11 | -10.98 | -11.19 |
| Recall@3 | 0.9625 | 0.7571 | 0.9605 | 0.8574 | -0.20 | +10.03 | -20.54 | -10.31 | -10.51 |
| Recall@4 | 0.9660 | 0.7651 | 0.9646 | 0.8651 | -0.14 | +10.00 | -20.09 | -9.95 | -10.09 |
| Recall@5 | 0.9685 | 0.7698 | 0.9677 | 0.8696 | -0.07 | +9.97 | -19.86 | -9.81 | -9.89 |
| Recall@6 | 0.9704 | 0.7738 | 0.9696 | 0.8731 | -0.08 | +9.94 | -19.67 | -9.65 | -9.73 |
| Recall@7 | 0.9717 | 0.7773 | 0.9709 | 0.8760 | -0.09 | +9.86 | -19.44 | -9.49 | -9.58 |
| Recall@8 | 0.9731 | 0.7801 | 0.9723 | 0.8779 | -0.08 | +9.78 | -19.30 | -9.44 | -9.52 |
| Success@1 | 0.9397 | 0.7176 | 0.9357 | 0.8125 | -0.40 | +9.49 | -22.22 | -12.32 | -12.72 |
| Success@2 | 0.9561 | 0.7450 | 0.9540 | 0.8442 | -0.21 | +9.92 | -21.11 | -10.98 | -11.19 |
| Success@3 | 0.9625 | 0.7571 | 0.9605 | 0.8574 | -0.20 | +10.03 | -20.54 | -10.31 | -10.51 |
| Success@4 | 0.9660 | 0.7651 | 0.9646 | 0.8651 | -0.14 | +10.00 | -20.09 | -9.95 | -10.09 |
| Success@5 | 0.9685 | 0.7698 | 0.9677 | 0.8696 | -0.07 | +9.97 | -19.86 | -9.81 | -9.89 |
| Success@6 | 0.9704 | 0.7738 | 0.9696 | 0.8731 | -0.08 | +9.94 | -19.67 | -9.65 | -9.73 |
| Success@7 | 0.9717 | 0.7773 | 0.9709 | 0.8760 | -0.09 | +9.86 | -19.44 | -9.49 | -9.58 |
| Success@8 | 0.9731 | 0.7801 | 0.9723 | 0.8779 | -0.08 | +9.78 | -19.30 | -9.44 | -9.52 |

### Full evaluation population · H2P

36,337 evaluated queries.

| Metric | Pretrained Native multi-slot | Pretrained Prefixed fixed-slot | Fine-tuned Native multi-slot | Fine-tuned Prefixed fixed-slot | Native tuning Δ | Fixed-slot tuning Δ | Pretrained interface Δ | Fine-tuned interface Δ | Fine-tuned fixed vs pretrained native Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MRR | 0.9685 | 0.7514 | 0.9666 | 0.8739 | -0.18 | +12.26 | -21.71 | -9.27 | -9.45 |
| Recall@1 | 0.9611 | 0.7304 | 0.9581 | 0.8609 | -0.29 | +13.05 | -23.07 | -9.73 | -10.02 |
| Recall@2 | 0.9702 | 0.7506 | 0.9690 | 0.8768 | -0.12 | +12.62 | -21.96 | -9.21 | -9.34 |
| Recall@3 | 0.9737 | 0.7633 | 0.9727 | 0.8824 | -0.10 | +11.90 | -21.04 | -9.03 | -9.14 |
| Recall@4 | 0.9755 | 0.7702 | 0.9747 | 0.8860 | -0.08 | +11.58 | -20.54 | -8.88 | -8.96 |
| Recall@5 | 0.9769 | 0.7749 | 0.9764 | 0.8884 | -0.05 | +11.35 | -20.20 | -8.80 | -8.85 |
| Recall@6 | 0.9780 | 0.7780 | 0.9776 | 0.8902 | -0.04 | +11.22 | -20.00 | -8.74 | -8.78 |
| Recall@7 | 0.9789 | 0.7804 | 0.9784 | 0.8918 | -0.05 | +11.14 | -19.85 | -8.66 | -8.71 |
| Recall@8 | 0.9797 | 0.7827 | 0.9790 | 0.8934 | -0.07 | +11.07 | -19.71 | -8.57 | -8.64 |
| Success@1 | 0.9611 | 0.7304 | 0.9581 | 0.8609 | -0.29 | +13.05 | -23.07 | -9.73 | -10.02 |
| Success@2 | 0.9702 | 0.7506 | 0.9690 | 0.8768 | -0.12 | +12.62 | -21.96 | -9.21 | -9.34 |
| Success@3 | 0.9737 | 0.7633 | 0.9727 | 0.8824 | -0.10 | +11.90 | -21.04 | -9.03 | -9.14 |
| Success@4 | 0.9755 | 0.7702 | 0.9747 | 0.8860 | -0.08 | +11.58 | -20.54 | -8.88 | -8.96 |
| Success@5 | 0.9769 | 0.7749 | 0.9764 | 0.8884 | -0.05 | +11.35 | -20.20 | -8.80 | -8.85 |
| Success@6 | 0.9780 | 0.7780 | 0.9776 | 0.8902 | -0.04 | +11.22 | -20.00 | -8.74 | -8.78 |
| Success@7 | 0.9789 | 0.7804 | 0.9784 | 0.8918 | -0.05 | +11.14 | -19.85 | -8.66 | -8.71 |
| Success@8 | 0.9797 | 0.7827 | 0.9790 | 0.8934 | -0.07 | +11.07 | -19.71 | -8.57 | -8.64 |

### Historical references

Historical APE uses the original unprefixed multi-slot query protocol and its recorded encoding batches. Other baselines retain their historical protocols.

| Model | Evaluation split | MRR | Recall@1 | Recall@2 | Recall@3 | Recall@4 | Recall@5 | Recall@6 | Recall@7 | Recall@8 | Success@1 | Success@2 | Success@3 | Success@4 | Success@5 | Success@6 | Success@7 | Success@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| APE (HA) | Evaluation split (release label: train) | 0.9645 | 0.9558 | 0.9666 | 0.9708 | 0.9729 | 0.9745 | 0.9759 | 0.9770 | 0.9778 | 0.9558 | 0.9666 | 0.9708 | 0.9729 | 0.9745 | 0.9759 | 0.9770 | 0.9778 |
| APE (MaxSim) | Evaluation split (release label: train) | 0.9529 | 0.9397 | 0.9561 | 0.9625 | 0.9660 | 0.9685 | 0.9704 | 0.9717 | 0.9731 | 0.9397 | 0.9561 | 0.9625 | 0.9660 | 0.9685 | 0.9704 | 0.9717 | 0.9731 |
| APE (H2P) | Evaluation split (release label: train) | 0.9685 | 0.9611 | 0.9702 | 0.9737 | 0.9755 | 0.9769 | 0.9780 | 0.9789 | 0.9797 | 0.9611 | 0.9702 | 0.9737 | 0.9755 | 0.9769 | 0.9780 | 0.9789 | 0.9797 |
| BGE-small | Evaluation split (release label: train) | 0.8853 | 0.8591 | 0.8891 | 0.9024 | 0.9109 | 0.9162 | 0.9204 | 0.9241 | 0.9268 | 0.8591 | 0.8891 | 0.9024 | 0.9109 | 0.9162 | 0.9204 | 0.9241 | 0.9268 |
| SimCSE | Evaluation split (release label: train) | 0.7680 | 0.7314 | 0.7694 | 0.7880 | 0.8004 | 0.8095 | 0.8161 | 0.8221 | 0.8270 | 0.7314 | 0.7694 | 0.7880 | 0.8004 | 0.8095 | 0.8161 | 0.8221 | 0.8270 |
| Contriever | Evaluation split (release label: train) | 0.9508 | 0.9333 | 0.9553 | 0.9634 | 0.9689 | 0.9723 | 0.9747 | 0.9764 | 0.9780 | 0.9333 | 0.9553 | 0.9634 | 0.9689 | 0.9723 | 0.9747 | 0.9764 | 0.9780 |

## SupportQA

6,022 common queries.

Silver labels determine sufficient alternatives. Each checkpoint shares its query-independent context-to-proposition assignments across query interfaces. The +20.36 pp fixed-slot change in complete-set Success@8 covers the entire 2,264-query shared multi-support group. Minimum support sizes are reported separately.

### Silver · single-support · Within-context

3,758 evaluated queries.

Full silver has 3,758 queries. High-agreement silver has 3,336.

| Population | Metric | Pretrained Native multi-slot | Pretrained Prefixed fixed-slot | Fine-tuned Native multi-slot | Fine-tuned Prefixed fixed-slot | Native tuning Δ | Fixed-slot tuning Δ | Pretrained interface Δ | Fine-tuned interface Δ | Fine-tuned fixed vs pretrained native Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full silver | First-support MRR | 0.6976 | 0.6747 | 0.7554 | 0.7446 | +5.78 | +6.99 | -2.29 | -1.08 | +4.70 |
| High agreement | First-support MRR | 0.7055 | 0.6836 | 0.7668 | 0.7565 | +6.13 | +7.29 | -2.19 | -1.03 | +5.10 |
| Full silver | Recall@1 | 0.5512 | 0.5153 | 0.6170 | 0.6020 | +6.58 | +8.68 | -3.60 | -1.50 | +5.08 |
| High agreement | Recall@1 | 0.5646 | 0.5306 | 0.6341 | 0.6192 | +6.95 | +8.86 | -3.41 | -1.49 | +5.46 |
| Full silver | Recall@2 | 0.7440 | 0.7220 | 0.7960 | 0.7847 | +5.20 | +6.28 | -2.20 | -1.13 | +4.07 |
| High agreement | Recall@2 | 0.7522 | 0.7312 | 0.8088 | 0.7983 | +5.65 | +6.71 | -2.11 | -1.04 | +4.61 |
| Full silver | Recall@3 | 0.8317 | 0.8187 | 0.8707 | 0.8603 | +3.90 | +4.16 | -1.30 | -1.05 | +2.86 |
| High agreement | Recall@3 | 0.8379 | 0.8261 | 0.8801 | 0.8715 | +4.22 | +4.54 | -1.18 | -0.86 | +3.35 |
| Full silver | Recall@4 | 0.8746 | 0.8726 | 0.9123 | 0.9054 | +3.77 | +3.27 | -0.20 | -0.70 | +3.07 |
| High agreement | Recall@4 | 0.8773 | 0.8754 | 0.9191 | 0.9135 | +4.17 | +3.81 | -0.19 | -0.56 | +3.61 |
| Full silver | Recall@5 | 0.9072 | 0.9072 | 0.9386 | 0.9362 | +3.13 | +2.90 | +0.00 | -0.24 | +2.90 |
| High agreement | Recall@5 | 0.9069 | 0.9069 | 0.9419 | 0.9405 | +3.50 | +3.37 | +0.00 | -0.13 | +3.37 |
| Full silver | Recall@6 | 0.9072 | 0.9072 | 0.9545 | 0.9544 | +4.73 | +4.72 | +0.00 | -0.01 | +4.72 |
| High agreement | Recall@6 | 0.9069 | 0.9069 | 0.9581 | 0.9573 | +5.12 | +5.04 | +0.00 | -0.07 | +5.04 |
| Full silver | Recall@7 | 0.9072 | 0.9072 | 0.9660 | 0.9645 | +5.88 | +5.73 | +0.00 | -0.15 | +5.73 |
| High agreement | Recall@7 | 0.9069 | 0.9069 | 0.9683 | 0.9672 | +6.14 | +6.03 | +0.00 | -0.10 | +6.03 |
| Full silver | Recall@8 | 0.9072 | 0.9072 | 0.9702 | 0.9702 | +6.30 | +6.30 | +0.00 | +0.00 | +6.30 |
| High agreement | Recall@8 | 0.9069 | 0.9069 | 0.9716 | 0.9716 | +6.47 | +6.47 | +0.00 | +0.00 | +6.47 |
| Full silver | Complete-set Success@1 | 0.5460 | 0.5101 | 0.6120 | 0.5971 | +6.60 | +8.70 | -3.59 | -1.49 | +5.11 |
| High agreement | Complete-set Success@1 | 0.5609 | 0.5273 | 0.6304 | 0.6154 | +6.95 | +8.81 | -3.36 | -1.50 | +5.46 |
| Full silver | Complete-set Success@2 | 0.7408 | 0.7187 | 0.7932 | 0.7821 | +5.24 | +6.33 | -2.21 | -1.12 | +4.12 |
| High agreement | Complete-set Success@2 | 0.7494 | 0.7284 | 0.8067 | 0.7962 | +5.73 | +6.77 | -2.10 | -1.05 | +4.68 |
| Full silver | Complete-set Success@3 | 0.8302 | 0.8167 | 0.8685 | 0.8584 | +3.83 | +4.18 | -1.36 | -1.01 | +2.82 |
| High agreement | Complete-set Success@3 | 0.8366 | 0.8240 | 0.8783 | 0.8699 | +4.17 | +4.59 | -1.26 | -0.84 | +3.33 |
| Full silver | Complete-set Success@4 | 0.8739 | 0.8720 | 0.9106 | 0.9034 | +3.67 | +3.14 | -0.19 | -0.72 | +2.95 |
| High agreement | Complete-set Success@4 | 0.8765 | 0.8747 | 0.9176 | 0.9119 | +4.11 | +3.72 | -0.18 | -0.57 | +3.54 |
| Full silver | Complete-set Success@5 | 0.9066 | 0.9066 | 0.9375 | 0.9348 | +3.09 | +2.82 | +0.00 | -0.27 | +2.82 |
| High agreement | Complete-set Success@5 | 0.9062 | 0.9062 | 0.9409 | 0.9394 | +3.48 | +3.33 | +0.00 | -0.15 | +3.33 |
| Full silver | Complete-set Success@6 | 0.9066 | 0.9066 | 0.9540 | 0.9537 | +4.74 | +4.71 | +0.00 | -0.03 | +4.71 |
| High agreement | Complete-set Success@6 | 0.9062 | 0.9062 | 0.9574 | 0.9565 | +5.13 | +5.04 | +0.00 | -0.09 | +5.04 |
| Full silver | Complete-set Success@7 | 0.9066 | 0.9066 | 0.9657 | 0.9641 | +5.91 | +5.75 | +0.00 | -0.16 | +5.75 |
| High agreement | Complete-set Success@7 | 0.9062 | 0.9062 | 0.9679 | 0.9667 | +6.18 | +6.06 | +0.00 | -0.12 | +6.06 |
| Full silver | Complete-set Success@8 | 0.9066 | 0.9066 | 0.9699 | 0.9699 | +6.33 | +6.33 | +0.00 | +0.00 | +6.33 |
| High agreement | Complete-set Success@8 | 0.9062 | 0.9062 | 0.9712 | 0.9712 | +6.50 | +6.50 | +0.00 | +0.00 | +6.50 |
| Full silver | Mapped-support coverage | 0.9072 | 0.9072 | 0.9702 | 0.9702 | +6.30 | +6.30 | +0.00 | +0.00 | +6.30 |
| High agreement | Mapped-support coverage | 0.9069 | 0.9069 | 0.9716 | 0.9716 | +6.47 | +6.47 | +0.00 | +0.00 | +6.47 |

### Silver · multi-support · Within-context

2,264 evaluated queries.

Full silver has 2,264 queries. High-agreement silver has 933.

| Population | Metric | Pretrained Native multi-slot | Pretrained Prefixed fixed-slot | Fine-tuned Native multi-slot | Fine-tuned Prefixed fixed-slot | Native tuning Δ | Fixed-slot tuning Δ | Pretrained interface Δ | Fine-tuned interface Δ | Fine-tuned fixed vs pretrained native Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full silver | First-support MRR | 0.8172 | 0.7969 | 0.8563 | 0.8397 | +3.91 | +4.28 | -2.03 | -1.66 | +2.25 |
| High agreement | First-support MRR | 0.8066 | 0.7952 | 0.8544 | 0.8326 | +4.78 | +3.74 | -1.14 | -2.17 | +2.60 |
| Full silver | Recall@1 | 0.3189 | 0.3033 | 0.3473 | 0.3345 | +2.85 | +3.12 | -1.56 | -1.28 | +1.56 |
| High agreement | Recall@1 | 0.3159 | 0.3071 | 0.3507 | 0.3342 | +3.48 | +2.71 | -0.88 | -1.65 | +1.83 |
| Full silver | Recall@2 | 0.5256 | 0.5068 | 0.5651 | 0.5520 | +3.95 | +4.52 | -1.87 | -1.31 | +2.64 |
| High agreement | Recall@2 | 0.5253 | 0.5199 | 0.5756 | 0.5624 | +5.03 | +4.25 | -0.54 | -1.32 | +3.71 |
| Full silver | Recall@3 | 0.6750 | 0.6656 | 0.7014 | 0.6920 | +2.64 | +2.64 | -0.94 | -0.94 | +1.70 |
| High agreement | Recall@3 | 0.6823 | 0.6744 | 0.7044 | 0.6952 | +2.21 | +2.08 | -0.79 | -0.92 | +1.29 |
| Full silver | Recall@4 | 0.7810 | 0.7746 | 0.7929 | 0.7832 | +1.19 | +0.86 | -0.64 | -0.97 | +0.22 |
| High agreement | Recall@4 | 0.7846 | 0.7783 | 0.7852 | 0.7787 | +0.06 | +0.04 | -0.63 | -0.65 | -0.59 |
| Full silver | Recall@5 | 0.8443 | 0.8443 | 0.8589 | 0.8538 | +1.46 | +0.96 | +0.00 | -0.51 | +0.96 |
| High agreement | Recall@5 | 0.8446 | 0.8446 | 0.8497 | 0.8463 | +0.51 | +0.17 | +0.00 | -0.34 | +0.17 |
| Full silver | Recall@6 | 0.8443 | 0.8443 | 0.9018 | 0.9038 | +5.76 | +5.95 | +0.00 | +0.19 | +5.95 |
| High agreement | Recall@6 | 0.8446 | 0.8446 | 0.8860 | 0.8878 | +4.14 | +4.32 | +0.00 | +0.18 | +4.32 |
| Full silver | Recall@7 | 0.8443 | 0.8443 | 0.9306 | 0.9301 | +8.63 | +8.59 | +0.00 | -0.05 | +8.59 |
| High agreement | Recall@7 | 0.8446 | 0.8446 | 0.9152 | 0.9165 | +7.06 | +7.19 | +0.00 | +0.13 | +7.19 |
| Full silver | Recall@8 | 0.8443 | 0.8443 | 0.9474 | 0.9474 | +10.31 | +10.31 | +0.00 | +0.00 | +10.31 |
| High agreement | Recall@8 | 0.8446 | 0.8446 | 0.9357 | 0.9357 | +9.11 | +9.11 | +0.00 | +0.00 | +9.11 |
| Full silver | Complete-set Success@1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| High agreement | Complete-set Success@1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| Full silver | Complete-set Success@2 | 0.1952 | 0.1745 | 0.2363 | 0.2270 | +4.11 | +5.26 | -2.08 | -0.93 | +3.18 |
| High agreement | Complete-set Success@2 | 0.2004 | 0.1972 | 0.2626 | 0.2615 | +6.22 | +6.43 | -0.32 | -0.11 | +6.11 |
| Full silver | Complete-set Success@3 | 0.3909 | 0.3825 | 0.4399 | 0.4298 | +4.90 | +4.73 | -0.84 | -1.02 | +3.89 |
| High agreement | Complete-set Success@3 | 0.4191 | 0.4105 | 0.4555 | 0.4534 | +3.64 | +4.29 | -0.86 | -0.21 | +3.43 |
| Full silver | Complete-set Success@4 | 0.5601 | 0.5504 | 0.5852 | 0.5707 | +2.52 | +2.03 | -0.97 | -1.46 | +1.06 |
| High agreement | Complete-set Success@4 | 0.5766 | 0.5638 | 0.5809 | 0.5702 | +0.43 | +0.64 | -1.29 | -1.07 | -0.64 |
| Full silver | Complete-set Success@5 | 0.6784 | 0.6784 | 0.7023 | 0.6921 | +2.39 | +1.37 | +0.00 | -1.02 | +1.37 |
| High agreement | Complete-set Success@5 | 0.6913 | 0.6913 | 0.6892 | 0.6763 | -0.21 | -1.50 | +0.00 | -1.29 | -1.50 |
| Full silver | Complete-set Success@6 | 0.6784 | 0.6784 | 0.7858 | 0.7893 | +10.73 | +11.09 | +0.00 | +0.35 | +11.09 |
| High agreement | Complete-set Success@6 | 0.6913 | 0.6913 | 0.7556 | 0.7610 | +6.43 | +6.97 | +0.00 | +0.54 | +6.97 |
| Full silver | Complete-set Success@7 | 0.6784 | 0.6784 | 0.8432 | 0.8419 | +16.48 | +16.34 | +0.00 | -0.13 | +16.34 |
| High agreement | Complete-set Success@7 | 0.6913 | 0.6913 | 0.8124 | 0.8146 | +12.11 | +12.33 | +0.00 | +0.21 | +12.33 |
| Full silver | Complete-set Success@8 | 0.6784 | 0.6784 | 0.8821 | 0.8821 | +20.36 | +20.36 | +0.00 | +0.00 | +20.36 |
| High agreement | Complete-set Success@8 | 0.6913 | 0.6913 | 0.8585 | 0.8585 | +16.72 | +16.72 | +0.00 | +0.00 | +16.72 |
| Full silver | Mapped-support coverage | 0.8443 | 0.8443 | 0.9474 | 0.9474 | +10.31 | +10.31 | +0.00 | +0.00 | +10.31 |
| High agreement | Mapped-support coverage | 0.8446 | 0.8446 | 0.9357 | 0.9357 | +9.11 | +9.11 | +0.00 | +0.00 | +9.11 |

### Sol–Luna agreement sensitivity

The exploratory filter retains 4,269 of 6,022 rank-eligible queries from 10,142 frozen silver queries. Both annotators must judge the source answerable and share an identical complete support alternative. Sol alternatives remain the scoring qrels. Agreement is silver evidence without human validation.

3,877 have identical inventories. 392 share a complete alternative and have different inventories. Strict containment means one inventory is a proper subset of the other. Partial inventory overlap means they intersect and neither contains the other. Without a shared complete alternative, strict support-set containment means one individual alternative is a proper subset of another. Remaining proposition overlap is partial. Both proposition-level strata fall outside the high-agreement filter.

The full-cohort rank exclusions were 1,001 ambiguous, 821 decomposition error, 2,297 insufficient document, 1 reference overflow.

#### Secondary agreement strata

Counts and percentages are shown for the headline complete-set cutoffs. The local full-precision results retains every cutoff, MRR, and mapped-support coverage.

| Group | Queries | Metric | Pretrained Native multi-slot | Pretrained Prefixed fixed-slot | Fine-tuned Native multi-slot | Fine-tuned Prefixed fixed-slot | Native tuning Δ | Fixed-slot tuning Δ | Pretrained interface Δ | Fine-tuned interface Δ | Fine-tuned fixed vs pretrained native Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Identical inventory · multi-support | 767 | Success@5 | 531/767 (69.23%) | 531/767 (69.23%) | 525/767 (68.45%) | 516/767 (67.28%) | -0.78 | -1.96 | +0.00 | -1.17 | -1.96 |
| Identical inventory · multi-support | 767 | Success@8 | 531/767 (69.23%) | 531/767 (69.23%) | 652/767 (85.01%) | 652/767 (85.01%) | +15.78 | +15.78 | +0.00 | +0.00 | +15.78 |
| Identical inventory · single-support | 3110 | Success@1 | 1,734/3,110 (55.76%) | 1,635/3,110 (52.57%) | 1,960/3,110 (63.02%) | 1,918/3,110 (61.67%) | +7.27 | +9.10 | -3.18 | -1.35 | +5.92 |
| No shared proposition · multi-support | 61 | Success@5 | 34/61 (55.74%) | 34/61 (55.74%) | 39/61 (63.93%) | 40/61 (65.57%) | +8.20 | +9.84 | +0.00 | +1.64 | +9.84 |
| No shared proposition · multi-support | 61 | Success@8 | 34/61 (55.74%) | 34/61 (55.74%) | 52/61 (85.25%) | 52/61 (85.25%) | +29.51 | +29.51 | +0.00 | +0.00 | +29.51 |
| No shared proposition · single-support | 43 | Success@1 | 14/43 (32.56%) | 14/43 (32.56%) | 15/43 (34.88%) | 14/43 (32.56%) | +2.33 | +0.00 | +0.00 | -2.33 | +0.00 |
| Not jointly answerable · multi-support | 202 | Success@5 | 133/202 (65.84%) | 133/202 (65.84%) | 133/202 (65.84%) | 132/202 (65.35%) | +0.00 | -0.50 | +0.00 | -0.50 | -0.50 |
| Not jointly answerable · multi-support | 202 | Success@8 | 133/202 (65.84%) | 133/202 (65.84%) | 173/202 (85.64%) | 173/202 (85.64%) | +19.80 | +19.80 | +0.00 | +0.00 | +19.80 |
| Not jointly answerable · single-support | 232 | Success@1 | 101/232 (43.53%) | 86/232 (37.07%) | 118/232 (50.86%) | 115/232 (49.57%) | +7.33 | +12.50 | -6.47 | -1.29 | +6.03 |
| Partial inventory overlap · multi-support | 4 | Success@5 | 3/4 (75.00%) | 3/4 (75.00%) | 2/4 (50.00%) | 2/4 (50.00%) | -25.00 | -25.00 | +0.00 | +0.00 | -25.00 |
| Partial inventory overlap · multi-support | 4 | Success@8 | 3/4 (75.00%) | 3/4 (75.00%) | 4/4 (100.00%) | 4/4 (100.00%) | +25.00 | +25.00 | +0.00 | +0.00 | +25.00 |
| Partial inventory overlap · single-support | 9 | Success@1 | 1/9 (11.11%) | 2/9 (22.22%) | 2/9 (22.22%) | 1/9 (11.11%) | +11.11 | -11.11 | +11.11 | -11.11 | +0.00 |
| Partial proposition overlap · multi-support | 18 | Success@5 | 9/18 (50.00%) | 9/18 (50.00%) | 9/18 (50.00%) | 10/18 (55.56%) | +0.00 | +5.56 | +0.00 | +5.56 | +5.56 |
| Partial proposition overlap · multi-support | 18 | Success@8 | 9/18 (50.00%) | 9/18 (50.00%) | 15/18 (83.33%) | 15/18 (83.33%) | +33.33 | +33.33 | +0.00 | +0.00 | +33.33 |
| Strict containment · multi-support | 162 | Success@5 | 111/162 (68.52%) | 111/162 (68.52%) | 116/162 (71.60%) | 113/162 (69.75%) | +3.09 | +1.23 | +0.00 | -1.85 | +1.23 |
| Strict containment · multi-support | 162 | Success@8 | 111/162 (68.52%) | 111/162 (68.52%) | 145/162 (89.51%) | 145/162 (89.51%) | +20.99 | +20.99 | +0.00 | +0.00 | +20.99 |
| Strict containment · single-support | 217 | Success@1 | 136/217 (62.67%) | 122/217 (56.22%) | 141/217 (64.98%) | 134/217 (61.75%) | +2.30 | +5.53 | -6.45 | -3.23 | -0.92 |
| Strict support set containment · multi-support | 1050 | Success@5 | 715/1,050 (68.10%) | 715/1,050 (68.10%) | 766/1,050 (72.95%) | 754/1,050 (71.81%) | +4.86 | +3.71 | +0.00 | -1.14 | +3.71 |
| Strict support set containment · multi-support | 1050 | Success@8 | 715/1,050 (68.10%) | 715/1,050 (68.10%) | 956/1,050 (91.05%) | 956/1,050 (91.05%) | +22.95 | +22.95 | +0.00 | +0.00 | +22.95 |
| Strict support set containment · single-support | 147 | Success@1 | 66/147 (44.90%) | 58/147 (39.46%) | 64/147 (43.54%) | 62/147 (42.18%) | -1.36 | +2.72 | -5.44 | -1.36 | -2.72 |

#### Minimum sufficient-set size

Counts and percentages are shown for the headline complete-set cutoffs. The local full-precision results retains every cutoff, MRR, and mapped-support coverage.

| Group | Queries | Metric | Pretrained Native multi-slot | Pretrained Prefixed fixed-slot | Fine-tuned Native multi-slot | Fine-tuned Prefixed fixed-slot | Native tuning Δ | Fixed-slot tuning Δ | Pretrained interface Δ | Fine-tuned interface Δ | Fine-tuned fixed vs pretrained native Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full · 1 propositions | 3758 | Success@1 | 2,052/3,758 (54.60%) | 1,917/3,758 (51.01%) | 2,300/3,758 (61.20%) | 2,244/3,758 (59.71%) | +6.60 | +8.70 | -3.59 | -1.49 | +5.11 |
| Full · 2 propositions | 1830 | Success@5 | 1,338/1,830 (73.11%) | 1,338/1,830 (73.11%) | 1,390/1,830 (75.96%) | 1,375/1,830 (75.14%) | +2.84 | +2.02 | +0.00 | -0.82 | +2.02 |
| Full · 2 propositions | 1830 | Success@8 | 1,338/1,830 (73.11%) | 1,338/1,830 (73.11%) | 1,662/1,830 (90.82%) | 1,662/1,830 (90.82%) | +17.70 | +17.70 | +0.00 | +0.00 | +17.70 |
| Full · 3 propositions | 342 | Success@5 | 182/342 (53.22%) | 182/342 (53.22%) | 182/342 (53.22%) | 174/342 (50.88%) | +0.00 | -2.34 | +0.00 | -2.34 | -2.34 |
| Full · 3 propositions | 342 | Success@8 | 182/342 (53.22%) | 182/342 (53.22%) | 274/342 (80.12%) | 274/342 (80.12%) | +26.90 | +26.90 | +0.00 | +0.00 | +26.90 |
| Full · 4 propositions | 64 | Success@5 | 15/64 (23.44%) | 15/64 (23.44%) | 17/64 (26.56%) | 17/64 (26.56%) | +3.12 | +3.12 | +0.00 | +0.00 | +3.12 |
| Full · 4 propositions | 64 | Success@8 | 15/64 (23.44%) | 15/64 (23.44%) | 49/64 (76.56%) | 49/64 (76.56%) | +53.12 | +53.12 | +0.00 | +0.00 | +53.12 |
| Full · 5 propositions | 18 | Success@5 | 1/18 (5.56%) | 1/18 (5.56%) | 1/18 (5.56%) | 1/18 (5.56%) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| Full · 5 propositions | 18 | Success@8 | 1/18 (5.56%) | 1/18 (5.56%) | 11/18 (61.11%) | 11/18 (61.11%) | +55.56 | +55.56 | +0.00 | +0.00 | +55.56 |
| Full · 6 propositions | 6 | Success@5 | 0/6 (0.00%) | 0/6 (0.00%) | 0/6 (0.00%) | 0/6 (0.00%) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| Full · 6 propositions | 6 | Success@8 | 0/6 (0.00%) | 0/6 (0.00%) | 1/6 (16.67%) | 1/6 (16.67%) | +16.67 | +16.67 | +0.00 | +0.00 | +16.67 |
| Full · 7 propositions | 3 | Success@5 | 0/3 (0.00%) | 0/3 (0.00%) | 0/3 (0.00%) | 0/3 (0.00%) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| Full · 7 propositions | 3 | Success@8 | 0/3 (0.00%) | 0/3 (0.00%) | 0/3 (0.00%) | 0/3 (0.00%) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| Full · 8 propositions | 1 | Success@5 | 0/1 (0.00%) | 0/1 (0.00%) | 0/1 (0.00%) | 0/1 (0.00%) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| Full · 8 propositions | 1 | Success@8 | 0/1 (0.00%) | 0/1 (0.00%) | 0/1 (0.00%) | 0/1 (0.00%) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| High agreement · 1 propositions | 3336 | Success@1 | 1,871/3,336 (56.09%) | 1,759/3,336 (52.73%) | 2,103/3,336 (63.04%) | 2,053/3,336 (61.54%) | +6.95 | +8.81 | -3.36 | -1.50 | +5.46 |
| High agreement · 2 propositions | 774 | Success@5 | 567/774 (73.26%) | 567/774 (73.26%) | 572/774 (73.90%) | 566/774 (73.13%) | +0.65 | -0.13 | +0.00 | -0.78 | -0.13 |
| High agreement · 2 propositions | 774 | Success@8 | 567/774 (73.26%) | 567/774 (73.26%) | 685/774 (88.50%) | 685/774 (88.50%) | +15.25 | +15.25 | +0.00 | +0.00 | +15.25 |
| High agreement · 3 propositions | 122 | Success@5 | 72/122 (59.02%) | 72/122 (59.02%) | 66/122 (54.10%) | 60/122 (49.18%) | -4.92 | -9.84 | +0.00 | -4.92 | -9.84 |
| High agreement · 3 propositions | 122 | Success@8 | 72/122 (59.02%) | 72/122 (59.02%) | 96/122 (78.69%) | 96/122 (78.69%) | +19.67 | +19.67 | +0.00 | +0.00 | +19.67 |
| High agreement · 4 propositions | 26 | Success@5 | 6/26 (23.08%) | 6/26 (23.08%) | 5/26 (19.23%) | 5/26 (19.23%) | -3.85 | -3.85 | +0.00 | +0.00 | -3.85 |
| High agreement · 4 propositions | 26 | Success@8 | 6/26 (23.08%) | 6/26 (23.08%) | 19/26 (73.08%) | 19/26 (73.08%) | +50.00 | +50.00 | +0.00 | +0.00 | +50.00 |
| High agreement · 5 propositions | 6 | Success@5 | 0/6 (0.00%) | 0/6 (0.00%) | 0/6 (0.00%) | 0/6 (0.00%) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| High agreement · 5 propositions | 6 | Success@8 | 0/6 (0.00%) | 0/6 (0.00%) | 1/6 (16.67%) | 1/6 (16.67%) | +16.67 | +16.67 | +0.00 | +0.00 | +16.67 |
| High agreement · 6 propositions | 2 | Success@5 | 0/2 (0.00%) | 0/2 (0.00%) | 0/2 (0.00%) | 0/2 (0.00%) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| High agreement · 6 propositions | 2 | Success@8 | 0/2 (0.00%) | 0/2 (0.00%) | 0/2 (0.00%) | 0/2 (0.00%) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| High agreement · 7 propositions | 3 | Success@5 | 0/3 (0.00%) | 0/3 (0.00%) | 0/3 (0.00%) | 0/3 (0.00%) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| High agreement · 7 propositions | 3 | Success@8 | 0/3 (0.00%) | 0/3 (0.00%) | 0/3 (0.00%) | 0/3 (0.00%) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |

Minimum support sizes with no high-agreement queries were 8.

### Active slots in distinct scored contexts

| Checkpoint | Contexts | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Eight-slot saturation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| APE pretrained | 5,294 | 35 | 89 | 193 | 425 | 4,552 | 0 | 0 | 0 | 0.00% |
| APE fine-tuned | 5,294 | 56 | 156 | 340 | 465 | 606 | 721 | 856 | 2,094 | 39.55% |

### Historical silver references

APE uses its original query interface and historical document encodings. Other models retain their historical evidence rankings.

#### Silver · single-support

| Model | Scored / total | MRR | Recall@1 | Recall@2 | Recall@3 | Recall@4 | Recall@5 | Recall@6 | Recall@7 | Recall@8 | Success@1 | Success@2 | Success@3 | Success@4 | Success@5 | Success@6 | Success@7 | Success@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| APE | 3,758/3,759 | 0.6976 | 0.5512 | 0.7440 | 0.8317 | 0.8746 | 0.9072 | 0.9072 | 0.9072 | 0.9072 | 0.5460 | 0.7408 | 0.8302 | 0.8739 | 0.9066 | 0.9066 | 0.9066 | 0.9066 |
| SimCSE | 3,758/3,759 | 0.7729 | 0.6305 | 0.8097 | 0.8920 | 0.9383 | 0.9674 | 0.9830 | 0.9920 | 0.9965 | 0.6261 | 0.8063 | 0.8898 | 0.9369 | 0.9673 | 0.9830 | 0.9920 | 0.9965 |
| Contriever | 3,758/3,759 | 0.7580 | 0.6103 | 0.7927 | 0.8785 | 0.9258 | 0.9602 | 0.9790 | 0.9910 | 0.9947 | 0.6051 | 0.7890 | 0.8765 | 0.9250 | 0.9598 | 0.9790 | 0.9910 | 0.9947 |
| BGE-small | 3,758/3,759 | 0.8651 | 0.7637 | 0.9106 | 0.9585 | 0.9802 | 0.9895 | 0.9961 | 0.9979 | 0.9989 | 0.7586 | 0.9085 | 0.9577 | 0.9798 | 0.9891 | 0.9957 | 0.9979 | 0.9989 |

#### Silver · multi-support

| Model | Scored / total | MRR | Recall@1 | Recall@2 | Recall@3 | Recall@4 | Recall@5 | Recall@6 | Recall@7 | Recall@8 | Success@1 | Success@2 | Success@3 | Success@4 | Success@5 | Success@6 | Success@7 | Success@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| APE | 2,264/2,264 | 0.8172 | 0.3189 | 0.5256 | 0.6750 | 0.7810 | 0.8443 | 0.8443 | 0.8443 | 0.8443 | 0.0000 | 0.1952 | 0.3909 | 0.5601 | 0.6784 | 0.6784 | 0.6784 | 0.6784 |
| SimCSE | 2,264/2,264 | 0.8712 | 0.3590 | 0.5770 | 0.7190 | 0.8147 | 0.8855 | 0.9371 | 0.9647 | 0.9817 | 0.0000 | 0.2500 | 0.4549 | 0.6179 | 0.7597 | 0.8626 | 0.9209 | 0.9589 |
| Contriever | 2,264/2,264 | 0.8614 | 0.3531 | 0.5561 | 0.6936 | 0.7957 | 0.8701 | 0.9230 | 0.9556 | 0.9788 | 0.0000 | 0.2182 | 0.4187 | 0.5910 | 0.7301 | 0.8344 | 0.9028 | 0.9527 |
| BGE-small | 2,264/2,264 | 0.9129 | 0.3940 | 0.6170 | 0.7638 | 0.8544 | 0.9157 | 0.9529 | 0.9731 | 0.9868 | 0.0000 | 0.2951 | 0.5358 | 0.6970 | 0.8180 | 0.8931 | 0.9377 | 0.9708 |
