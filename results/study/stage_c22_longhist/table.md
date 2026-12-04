# stage_c22_longhist: relative WQL vs seasonal naive (95% CI); paired ratio vs `C_512` (<1 = better)

## shapes_ctx2048 (200 windows)

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| C_512 | 0.776 | [0.676, 0.906] | – | 0.87 |
| B_ms_2048 | 0.806 | [0.723, 0.910] | 1.038 [0.976, 1.106] | 0.81 |
| A_p32_2048 | 0.907 | [0.803, 1.036] | 1.168 [1.098, 1.245] | 0.88 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.77 |

zero-shot models (same suite, same baseline): timestral-28m 0.399, timestral-5m 0.431, toto-2.0-4m 0.481

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| 2048-step history (32-step patches) vs 512, same windows and labels: `A_p32_2048` vs `C_512` | 1.168 | [1.098, 1.245] | b better |
| 2048-step multi-scale history vs 512, same windows and labels: `B_ms_2048` vs `C_512` | 1.038 | [0.976, 1.106] | no detectable difference |
| multi-scale vs uniform 32-step patches at 2048: `B_ms_2048` vs `A_p32_2048` | 0.888 | [0.859, 0.918] | a better |

## multidomain_test_ctx2048 (600 windows)  — public datasets: teachers may have seen them in pretraining

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| B_ms_2048 | 0.659 | [0.631, 0.693] | 0.994 [0.975, 1.016] | 0.83 |
| C_512 | 0.663 | [0.631, 0.699] | – | 0.80 |
| A_p32_2048 | 0.675 | [0.641, 0.715] | 1.018 [0.983, 1.055] | 0.81 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.67 |

zero-shot models (same suite, same baseline): timestral-28m 0.592, timestral-5m 0.606, toto-2.0-4m 0.645

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| 2048-step history (32-step patches) vs 512, same windows and labels: `A_p32_2048` vs `C_512` | 1.018 | [0.983, 1.055] | no detectable difference |
| 2048-step multi-scale history vs 512, same windows and labels: `B_ms_2048` vs `C_512` | 0.994 | [0.975, 1.016] | no detectable difference |
| multi-scale vs uniform 32-step patches at 2048: `B_ms_2048` vs `A_p32_2048` | 0.976 | [0.954, 1.000] | a better |

## fresh_fr_power_ctx2048 (494 windows)

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| B_ms_2048 | 0.700 | [0.661, 0.740] | 0.988 [0.975, 1.001] | 0.67 |
| C_512 | 0.709 | [0.668, 0.750] | – | 0.73 |
| A_p32_2048 | 0.771 | [0.727, 0.814] | 1.087 [1.072, 1.104] | 0.67 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.72 |

zero-shot models (same suite, same baseline): timestral-28m 0.626, timestral-5m 0.645, toto-2.0-4m 0.705

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| 2048-step history (32-step patches) vs 512, same windows and labels: `A_p32_2048` vs `C_512` | 1.087 | [1.072, 1.104] | b better |
| 2048-step multi-scale history vs 512, same windows and labels: `B_ms_2048` vs `C_512` | 0.988 | [0.975, 1.001] | no detectable difference |
| multi-scale vs uniform 32-step patches at 2048: `B_ms_2048` vs `A_p32_2048` | 0.909 | [0.895, 0.921] | a better |
