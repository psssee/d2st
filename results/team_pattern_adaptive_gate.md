# TEAM_PATTERN_ADAPTIVE_GATE

Configuration: `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_TEAM_PATTERN_ADAPTIVE_GATE.yaml`

Dataset: SSv2 Full. Training completed at 30,000 iterations with the existing
training-time evaluation protocol. No standalone test run was enabled.

| Epoch | Top-1 accuracy | Task-match weight | Multi-velocity weight | Pattern weight | Effective pattern gate | Pattern diversity | Logit delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 59.934 | 0.039473 | 0.039975 | 0.105867 | 0.095338 | 0.021176 | 1.779081 |
| 2 | 65.368 | 0.048522 | 0.038294 | 0.256207 | 0.233177 | 0.009811 | 1.891236 |
| 3 | 65.960 | 0.050788 | 0.037689 | 0.277952 | 0.255317 | 0.014044 | 1.985945 |

Comparison with the same-protocol `TASK_MATCH + MULTI_VELOCITY` baseline:

| Epoch | Adaptive gate | Baseline | Delta |
| ---: | ---: | ---: | ---: |
| 1 | 59.934 | 61.496 | -1.562 |
| 2 | 65.368 | 66.508 | -1.140 |
| 3 | 65.960 | 67.386 | -1.426 |

Interpretation: training completed normally, but the adaptive pattern residual
did not recover the baseline. The pattern branch becomes stronger over training
while slot diversity remains low and its logit delta stays large, which is
consistent with redundant or noisy evidence rather than a useful complementary
signal.
