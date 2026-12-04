# stage_c23_finepatch: relative WQL vs seasonal naive (95% CI); paired ratio vs `B_ms_2048` (<1 = better)

## shapes_ctx2048 (200 windows)

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| E_fine8 | 0.723 | [0.650, 0.814] | 0.898 [0.868, 0.929] | 0.88 |
| D_fine4 | 0.751 | [0.669, 0.851] | 0.932 [0.892, 0.972] | 0.85 |
| C_512 | 0.776 | [0.676, 0.906] | 0.963 [0.904, 1.024] | 0.87 |
| B_ms_2048 | 0.806 | [0.723, 0.910] | – | 0.81 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.77 |

zero-shot models (same suite, same baseline): timestral-28m 0.399, timestral-5m 0.431, toto-2.0-4m 0.481

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| last 64 steps in 4-step patches vs last 512 in 16-step: `D_fine4` vs `B_ms_2048` | 0.932 | [0.892, 0.972] | a better |
| last 128 steps in 8-step patches vs last 512 in 16-step: `E_fine8` vs `B_ms_2048` | 0.898 | [0.868, 0.929] | a better |
| 3-scale 2048 vs 512 only: `D_fine4` vs `C_512` | 0.967 | [0.908, 1.028] | no detectable difference |
| 3-scale 2048 vs 512 only: `E_fine8` vs `C_512` | 0.932 | [0.881, 0.983] | a better |

## multidomain_test_ctx2048 (600 windows)  — public datasets: teachers may have seen them in pretraining

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| D_fine4 | 0.645 | [0.617, 0.680] | 0.979 [0.967, 0.992] | 0.81 |
| E_fine8 | 0.650 | [0.620, 0.686] | 0.986 [0.973, 1.000] | 0.83 |
| B_ms_2048 | 0.659 | [0.631, 0.693] | – | 0.83 |
| C_512 | 0.663 | [0.631, 0.699] | 1.006 [0.984, 1.026] | 0.80 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.67 |

zero-shot models (same suite, same baseline): timestral-28m 0.592, timestral-5m 0.606, toto-2.0-4m 0.645

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| last 64 steps in 4-step patches vs last 512 in 16-step: `D_fine4` vs `B_ms_2048` | 0.979 | [0.967, 0.992] | a better |
| last 128 steps in 8-step patches vs last 512 in 16-step: `E_fine8` vs `B_ms_2048` | 0.986 | [0.973, 1.000] | no detectable difference |
| 3-scale 2048 vs 512 only: `D_fine4` vs `C_512` | 0.972 | [0.952, 0.996] | a better |
| 3-scale 2048 vs 512 only: `E_fine8` vs `C_512` | 0.980 | [0.956, 1.006] | no detectable difference |

## fresh_fr_power_ctx2048 (494 windows)

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| D_fine4 | 0.691 | [0.650, 0.732] | 0.987 [0.979, 0.994] | 0.69 |
| B_ms_2048 | 0.700 | [0.661, 0.740] | – | 0.67 |
| E_fine8 | 0.707 | [0.670, 0.744] | 1.010 [0.999, 1.019] | 0.66 |
| C_512 | 0.709 | [0.668, 0.750] | 1.012 [0.999, 1.026] | 0.73 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.72 |

zero-shot models (same suite, same baseline): timestral-28m 0.626, timestral-5m 0.645, toto-2.0-4m 0.705

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| last 64 steps in 4-step patches vs last 512 in 16-step: `D_fine4` vs `B_ms_2048` | 0.987 | [0.979, 0.994] | a better |
| last 128 steps in 8-step patches vs last 512 in 16-step: `E_fine8` vs `B_ms_2048` | 1.010 | [0.999, 1.019] | no detectable difference |
| 3-scale 2048 vs 512 only: `D_fine4` vs `C_512` | 0.975 | [0.962, 0.987] | a better |
| 3-scale 2048 vs 512 only: `E_fine8` vs `C_512` | 0.998 | [0.986, 1.010] | no detectable difference |
