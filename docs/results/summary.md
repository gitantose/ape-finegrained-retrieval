# APE retrieval findings

The ten-checkpoint comparison finds an interface-dependent trade-off between evidence ranking and preservation. Native PROPSEARCH H2P measures retrieval of the source sentence from an atomic proposition query. SupportQA measures the first sufficient single proposition at rank 1 and completion of any sufficient multi-proposition set by rank 5.

- **Query interface matters.** CLS improves fixed-slot H2P MRR over pretrained on NQ and SQuAD. Under native queries, its NQ H2P MRR falls. The highest fixed-slot APE H2P MRR comes from CLS → Hinge on NQ and Hinge → CLS on SQuAD. Reverse Hinge → CLS improves document retrieval over starting Hinge and weakens early evidence ranking on SupportQA.
- **Ranking supervision helps evidence retrieval.** Hinge outperforms Preservation on early fixed-slot silver endpoints and stays close to pretrained APE on native PROPSEARCH.
- **The exploratory losses show trade-offs.** The mixture improves the early fixed-slot silver endpoints over Hinge with a native PROPSEARCH drop. Against Listwise, it improves preservation and single-support Success@1, while their multi-support Success@5 difference is uncertain. SlotBCE improves early silver evidence ranking over Preservation. Hinge retains a higher single-support Success@1 and native PROPSEARCH H2P MRR.

## Selected matched contrasts

| Population | Query interface | Queries | Endpoint | Contrast | Checkpoint | Reference | Δ pp | 95% interval (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NQ | Native multi-slot | 16039 | MRR | CLS epoch 4 vs Pretrained APE | 0.4062 | 0.4235 | -1.73 | — |
| NQ | Prefixed fixed-slot | 16039 | MRR | CLS epoch 4 vs Pretrained APE | 0.2824 | 0.2190 | +6.34 | — |
| SQuAD | Native multi-slot | 10570 | MRR | CLS epoch 4 vs Pretrained APE | 0.7345 | 0.7235 | +1.11 | — |
| SQuAD | Prefixed fixed-slot | 10570 | MRR | CLS epoch 4 vs Pretrained APE | 0.6840 | 0.5281 | +15.59 | — |
| NQ | Prefixed fixed-slot | 16039 | MRR | Hinge → CLS vs Hinge | 0.3293 | 0.2406 | +8.87 | — |
| Silver · single support | Prefixed fixed-slot | 3755 | Success@1 | Hinge vs Preservation | 0.6746 | 0.3744 | +30.01 | [+28.15, +31.88] |
| Silver · multi support | Prefixed fixed-slot | 2261 | Success@5 | Hinge vs Preservation | 0.7921 | 0.6572 | +13.49 | [+11.56, +15.46] |
| Silver · multi support | Prefixed fixed-slot | 2261 | Success@8 | CLS epoch 4 vs Pretrained APE | 0.8819 | 0.6780 | +20.39 | — |
| Silver · multi support | Prefixed fixed-slot | 2261 | Success@5 | Hinge + Listwise vs Hinge | 0.8120 | 0.7921 | +1.99 | [+0.66, +3.27] |
| Silver · multi support | Prefixed fixed-slot | 2261 | Success@5 | Hinge + Listwise vs Listwise | 0.8120 | 0.8147 | -0.27 | [-1.46, +0.96] |
| Risk audit · multi support | Prefixed fixed-slot | 70 | Success@5 | Hinge + Listwise vs Hinge | 0.7429 | 0.6571 | +8.57 | [+2.86, +15.71] |
| Blind · multi support | Prefixed fixed-slot | 24 | Success@5 | Hinge + Listwise vs Hinge | 0.7500 | 0.6250 | +12.50 | [+0.00, +25.00] |
| Silver · single support | Prefixed fixed-slot | 3755 | Success@1 | SlotBCE vs Preservation | 0.5952 | 0.3744 | +22.08 | [+20.18, +23.97] |
| Silver · single support | Prefixed fixed-slot | 3755 | Success@1 | SlotBCE vs Hinge | 0.5952 | 0.6746 | -7.94 | [-9.29, -6.55] |
| PROPSEARCH | Native multi-slot | 36337 | MRR | Hinge vs Pretrained APE | 0.9680 | 0.9685 | -0.04 | [-0.22, +0.13] |
| PROPSEARCH | Native multi-slot | 36337 | MRR | Hinge + Listwise vs Hinge | 0.9610 | 0.9680 | -0.70 | [-0.84, -0.57] |
| PROPSEARCH | Native multi-slot | 36337 | MRR | Hinge + Listwise vs Listwise | 0.9610 | 0.9270 | +3.40 | [+3.16, +3.64] |
| PROPSEARCH | Native multi-slot | 36337 | MRR | SlotBCE vs Preservation | 0.9567 | 0.9721 | -1.53 | [-1.70, -1.37] |
| PROPSEARCH | Native multi-slot | 36337 | MRR | Hinge → CLS vs CLS → Hinge | 0.9660 | 0.9693 | -0.33 | [-0.48, -0.19] |

Scores are fractions. Deltas are signed percentage points. The 95% paired context-cluster intervals describe evaluation-sample uncertainty for fixed checkpoints. All adaptations use one training seed. The two human populations have distinct sampling designs and do not estimate population prevalence. Human qrels assess retrieval under a teacher-based mapping. The sequential checkpoints have different update ancestries.

[Complete results](report.md) · [Reproduction](../reproduction.md)
