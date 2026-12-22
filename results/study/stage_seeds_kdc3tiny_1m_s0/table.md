# stage_seeds_kdc3tiny_1m_s0: relative WQL vs seasonal naive (95% CI); paired ratio vs `kdc3tiny_1m_s0` (<1 = better)

## shapes (200 windows)

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| kdc3tiny_1m_s0 | 0.526 | [0.474, 0.585] | – | 0.92 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.76 |

zero-shot models (same suite, same baseline): timestral-209m 0.402, toto-2.0-313m 0.439, timestral-28m 0.447, toto-2.0-22m 0.475, chronos-3-small 0.476, chronos-3-base 0.479, t0-gamma 0.485, chronos-3-mini 0.487, timestral-5m 0.492, chronos-2-small 0.494, chronos-2 0.504, chronos-3-tiny 0.515, toto-2.0-4m 0.519, chronos-bolt-mini 0.651, chronos-bolt-tiny 0.686, ets 1.246, ttm-r2 1.380, ttm-r2.1-l1 1.790

## multidomain_test (600 windows)  — public datasets: teachers may have seen them in pretraining

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| kdc3tiny_1m_s0 | 0.684 | [0.652, 0.717] | – | 0.83 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.81 |

zero-shot models (same suite, same baseline): t0-gamma 0.511, chronos-3-base 0.592, chronos-3-small 0.605, chronos-2 0.614, chronos-3-mini 0.625, timestral-209m 0.628, chronos-bolt-mini 0.637, timestral-28m 0.638, chronos-3-tiny 0.640, chronos-2-small 0.642, chronos-bolt-tiny 0.651, timestral-5m 0.660, toto-2.0-313m 0.667, toto-2.0-22m 0.681, toto-2.0-4m 0.721, ttm-r2.1-l1 0.884, ttm-r2 0.973, ets 1.220

## fresh_fr_power (494 windows)

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| kdc3tiny_1m_s0 | 0.682 | [0.639, 0.724] | – | 0.82 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.75 |

zero-shot models (same suite, same baseline): chronos-3-base 0.600, chronos-3-small 0.607, timestral-209m 0.618, timestral-28m 0.625, chronos-3-mini 0.628, chronos-2 0.629, toto-2.0-313m 0.635, chronos-bolt-mini 0.643, chronos-2-small 0.651, timestral-5m 0.653, chronos-bolt-tiny 0.656, chronos-3-tiny 0.663, t0-gamma 0.663, toto-2.0-22m 0.668, toto-2.0-4m 0.727, ets 1.361
