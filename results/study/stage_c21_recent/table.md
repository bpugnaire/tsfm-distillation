# stage_c21_recent: relative WQL vs seasonal naive (95% CI); paired ratio vs `kd5m_1m` (<1 = better)

## shapes (200 windows)

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| rec32_1m | 0.495 | [0.450, 0.546] | 0.990 [0.967, 1.012] | 0.79 |
| kd5m_1m | 0.500 | [0.453, 0.556] | – | 0.84 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.76 |

zero-shot models (same suite, same baseline): timestral-209m 0.402, toto-2.0-313m 0.439, timestral-28m 0.447, toto-2.0-22m 0.475, t0-gamma 0.485, timestral-5m 0.492, chronos-2-small 0.494, chronos-2 0.504, toto-2.0-4m 0.519, chronos-bolt-mini 0.651, chronos-bolt-tiny 0.686, ets 1.246, ttm-r2 1.380, ttm-r2.1-l1 1.790

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| recent-values path (32 steps) vs none, same recipe: `rec32_1m` vs `kd5m_1m` | 0.990 | [0.967, 1.012] | no detectable difference |

## multidomain_test (600 windows)  — public datasets: teachers may have seen them in pretraining

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| rec32_1m | 0.681 | [0.650, 0.716] | 0.993 [0.980, 1.004] | 0.79 |
| kd5m_1m | 0.686 | [0.654, 0.723] | – | 0.80 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.81 |

zero-shot models (same suite, same baseline): t0-gamma 0.511, chronos-2 0.614, timestral-209m 0.628, chronos-bolt-mini 0.637, timestral-28m 0.638, chronos-2-small 0.642, chronos-bolt-tiny 0.651, timestral-5m 0.660, toto-2.0-313m 0.667, toto-2.0-22m 0.681, toto-2.0-4m 0.721, ttm-r2.1-l1 0.884, ttm-r2 0.973, ets 1.220

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| recent-values path (32 steps) vs none, same recipe: `rec32_1m` vs `kd5m_1m` | 0.993 | [0.980, 1.004] | no detectable difference |

## fresh_fr_power (494 windows)

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| rec32_1m | 0.681 | [0.643, 0.719] | 0.961 [0.954, 0.968] | 0.68 |
| kd5m_1m | 0.709 | [0.669, 0.748] | – | 0.68 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.75 |

zero-shot models (same suite, same baseline): timestral-209m 0.618, timestral-28m 0.625, chronos-2 0.629, toto-2.0-313m 0.635, chronos-bolt-mini 0.643, chronos-2-small 0.651, timestral-5m 0.653, chronos-bolt-tiny 0.656, t0-gamma 0.663, toto-2.0-22m 0.668, toto-2.0-4m 0.727, ets 1.361

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| recent-values path (32 steps) vs none, same recipe: `rec32_1m` vs `kd5m_1m` | 0.961 | [0.954, 0.968] | a better |
