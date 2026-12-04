# stage_c24_fineout: relative WQL vs seasonal naive (95% CI); paired ratio vs `B_ms_2048` (<1 = better)

## shapes_ctx2048 (200 windows)

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| F_fineout | 0.777 | [0.696, 0.877] | 0.964 [0.929, 1.000] | 0.88 |
| B_ms_2048 | 0.806 | [0.723, 0.910] | – | 0.81 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.77 |

zero-shot models (same suite, same baseline): timestral-28m 0.399, timestral-5m 0.431, toto-2.0-4m 0.481

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| fine output tokens for steps 1-16 vs 16-step blocks throughout: `F_fineout` vs `B_ms_2048` | 0.964 | [0.929, 1.000] | a better |

## multidomain_test_ctx2048 (600 windows)  — public datasets: teachers may have seen them in pretraining

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| F_fineout | 0.651 | [0.624, 0.683] | 0.988 [0.976, 0.999] | 0.82 |
| B_ms_2048 | 0.659 | [0.631, 0.693] | – | 0.83 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.67 |

zero-shot models (same suite, same baseline): timestral-28m 0.592, timestral-5m 0.606, toto-2.0-4m 0.645

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| fine output tokens for steps 1-16 vs 16-step blocks throughout: `F_fineout` vs `B_ms_2048` | 0.988 | [0.976, 0.999] | a better |

## fresh_fr_power_ctx2048 (494 windows)

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| F_fineout | 0.694 | [0.654, 0.735] | 0.991 [0.984, 1.000] | 0.69 |
| B_ms_2048 | 0.700 | [0.661, 0.740] | – | 0.67 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.72 |

zero-shot models (same suite, same baseline): timestral-28m 0.626, timestral-5m 0.645, toto-2.0-4m 0.705

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| fine output tokens for steps 1-16 vs 16-step blocks throughout: `F_fineout` vs `B_ms_2048` | 0.991 | [0.984, 1.000] | a better |
