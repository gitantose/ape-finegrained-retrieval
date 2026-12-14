# APE checkpoint and query-interface findings

The document headline uses H2P MRR and Success@1. For SupportQA, the headline uses single-support Success@1 and multi-support complete-set Success@5 and Success@8.

Native tuning compares checkpoints on Native multi-slot. Fixed-slot tuning compares checkpoints on Prefixed fixed-slot. Interface deltas compare Prefixed fixed-slot minus Native multi-slot within each checkpoint. The final delta compares complete systems. All deltas are in percentage points.

[Complete report](report.md)

| Metric | Pretrained Native multi-slot | Pretrained Prefixed fixed-slot | Fine-tuned Native multi-slot | Fine-tuned Prefixed fixed-slot | Native tuning Δ | Fixed-slot tuning Δ | Pretrained interface Δ | Fine-tuned interface Δ | Fine-tuned fixed vs pretrained native Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NQ · MRR | 0.4235 | 0.2190 | 0.4062 | 0.2824 | -1.73 | +6.34 | -20.45 | -12.39 | -14.11 |
| NQ · Success@1 | 0.3124 | 0.1488 | 0.2972 | 0.1910 | -1.53 | +4.22 | -16.36 | -10.61 | -12.14 |
| SQuAD · MRR | 0.7235 | 0.5281 | 0.7345 | 0.6840 | +1.11 | +15.59 | -19.54 | -5.05 | -3.95 |
| SQuAD · Success@1 | 0.6333 | 0.4310 | 0.6425 | 0.5817 | +0.92 | +15.07 | -20.23 | -6.07 | -5.16 |
| PROPSEARCH · MRR | 0.9685 | 0.7514 | 0.9666 | 0.8739 | -0.18 | +12.26 | -21.71 | -9.27 | -9.45 |
| PROPSEARCH · Success@1 | 0.9611 | 0.7304 | 0.9581 | 0.8609 | -0.29 | +13.05 | -23.07 | -9.73 | -10.02 |
| SupportQA · Silver · single-support · Complete-set Success@1 | 0.5460 | 0.5101 | 0.6120 | 0.5971 | +6.60 | +8.70 | -3.59 | -1.49 | +5.11 |
| SupportQA · Silver · single-support · high agreement (n=3,336) · Complete-set Success@1 | 0.5609 | 0.5273 | 0.6304 | 0.6154 | +6.95 | +8.81 | -3.36 | -1.50 | +5.46 |
| SupportQA · Silver · multi-support · Complete-set Success@5 | 0.6784 | 0.6784 | 0.7023 | 0.6921 | +2.39 | +1.37 | +0.00 | -1.02 | +1.37 |
| SupportQA · Silver · multi-support · Complete-set Success@8 | 0.6784 | 0.6784 | 0.8821 | 0.8821 | +20.36 | +20.36 | +0.00 | +0.00 | +20.36 |
| SupportQA · Silver · multi-support · high agreement (n=933) · Complete-set Success@5 | 0.6913 | 0.6913 | 0.6892 | 0.6763 | -0.21 | -1.50 | +0.00 | -1.29 | -1.50 |
| SupportQA · Silver · multi-support · high agreement (n=933) · Complete-set Success@8 | 0.6913 | 0.6913 | 0.8585 | 0.8585 | +16.72 | +16.72 | +0.00 | +0.00 | +16.72 |

## Findings

- **NQ against pretrained Native multi-slot.** Fine-tuned Native multi-slot changed H2P MRR by -1.73 pp and Success@1 by -1.53 pp. Fine-tuned Prefixed fixed-slot changed them by -14.11 pp and -12.14 pp across complete systems. Holding the fixed-slot interface constant, fine-tuning changed those metrics by +6.34 pp and +4.22 pp.
- **SQuAD against pretrained Native multi-slot.** Fine-tuned Native multi-slot changed H2P MRR by +1.11 pp and Success@1 by +0.92 pp. Fine-tuned Prefixed fixed-slot changed them by -3.95 pp and -5.16 pp across complete systems. Holding the fixed-slot interface constant, fine-tuning changed those metrics by +15.59 pp and +15.07 pp.
- **PROPSEARCH against pretrained Native multi-slot.** Fine-tuned Native multi-slot changed H2P MRR by -0.18 pp and Success@1 by -0.29 pp. Fine-tuned Prefixed fixed-slot changed them by -9.45 pp and -10.02 pp across complete systems. Holding the fixed-slot interface constant, fine-tuning changed those metrics by +12.26 pp and +13.05 pp.
- **SupportQA.** Relative to pretrained Native multi-slot, fine-tuned Native multi-slot changed single-support Success@1 by +6.60 pp and multi-support Success@5 and @8 by +2.39 pp and +20.36 pp. Fine-tuned Prefixed fixed-slot changed those metrics by +5.11 pp, +1.37 pp and +20.36 pp across complete systems. Within Prefixed fixed-slot the changes were +8.70 pp, +1.37 pp and +20.36 pp. The Success@8 gain covers the full shared multi-support cohort.
- **Support size.** Minimum sets of two or three propositions account for 416 of the 461 net additional fixed-slot successes at rank eight. The larger minimum-set groups are sparse.
- **High-agreement silver.** On the 4,269-query Sol–Luna subset, single-support Success@1 changed by +6.95 pp on Native multi-slot and +8.81 pp on Prefixed fixed-slot. Multi-support Success@5 changed by -0.21 pp and -1.50 pp, while Success@8 changed by +16.72 pp and +16.72 pp. The early single-support and deeper complete-set gains persist. The filter retains 88.8% of single-support and 41.2% of multi-support cases, so these results describe a different mix of queries.
- **PROPSEARCH preservation.** Native multi-slot is the primary preservation test. Native HA and MaxSim MRR changed by +0.06 pp and -0.27 pp, respectively. The prefixed fixed-slot results answer a separate transfer question on proposition statements.
- **Secondary result.** NQ MaxSim MRR changed by -3.66 pp within Native multi-slot and -3.45 pp within Prefixed fixed-slot. SQuAD Native HA MRR changed by -2.11 pp, qualifying its H2P gain. The complete PROPSEARCH proposition-count strata are in the local full-precision results.
