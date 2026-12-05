# stage_i_fresh_patterns: relative WQL vs seasonal naive (95% CI); paired ratio vs `zero_shot` (<1 = better)

## fresh_paris_traffic (2386 windows)

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| full_traffic_1y_s1 | 0.483 | [0.471, 0.497] | 0.878 [0.867, 0.890] | 0.76 |
| replay_traffic_1y_s1 | 0.483 | [0.472, 0.496] | 0.879 [0.869, 0.889] | 0.78 |
| full_traffic_1y_s2 | 0.484 | [0.472, 0.497] | 0.880 [0.869, 0.891] | 0.77 |
| full_traffic_1y_s0 | 0.486 | [0.474, 0.499] | 0.884 [0.873, 0.896] | 0.73 |
| replay_traffic_1y_s0 | 0.486 | [0.475, 0.499] | 0.884 [0.874, 0.895] | 0.75 |
| replay_traffic_1y_s2 | 0.487 | [0.476, 0.501] | 0.886 [0.876, 0.897] | 0.76 |
| kd_traffic_1y_s1 | 0.534 | [0.522, 0.546] | 0.970 [0.966, 0.973] | 0.86 |
| kd_traffic_1y_s2 | 0.536 | [0.525, 0.548] | 0.974 [0.970, 0.979] | 0.86 |
| kd_traffic_1y_s0 | 0.537 | [0.526, 0.549] | 0.977 [0.973, 0.981] | 0.86 |
| zero_shot | 0.550 | [0.538, 0.563] | – | 0.86 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.82 |

zero-shot models (same suite, same baseline): chronos-2 0.444, t0-gamma 0.447, chronos-2-small 0.461, timestral-209m 0.476, chronos-bolt-mini 0.479, chronos-bolt-tiny 0.505, timestral-28m 0.506, timestral-5m 0.557, toto-2.0-313m 0.567, toto-2.0-22m 0.619, toto-2.0-4m 0.750, ets 1.758

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| paris_traffic 1y: replay vs zero-shot student: `replay_traffic_1y` vs `zero_shot` | 0.884 | [0.874, 0.895] | a better |
| paris_traffic 1y: replay fine-tuning vs toto-2.0-4m zero-shot: `replay_traffic_1y` vs `zoo:toto-2.0-4m` | 0.648 | [0.634, 0.665] | a better |
| paris_traffic 1y: replay fine-tuning vs toto-2.0-22m zero-shot: `replay_traffic_1y` vs `zoo:toto-2.0-22m` | 0.786 | [0.771, 0.804] | a better |
| paris_traffic 1y: replay fine-tuning vs toto-2.0-313m zero-shot: `replay_traffic_1y` vs `zoo:toto-2.0-313m` | 0.857 | [0.842, 0.875] | a better |
| paris_traffic 1y: replay fine-tuning vs timestral-5m zero-shot: `replay_traffic_1y` vs `zoo:timestral-5m` | 0.873 | [0.863, 0.884] | a better |
| paris_traffic 1y: replay fine-tuning vs timestral-28m zero-shot: `replay_traffic_1y` vs `zoo:timestral-28m` | 0.962 | [0.954, 0.970] | a better |
| paris_traffic 1y: replay fine-tuning vs timestral-209m zero-shot: `replay_traffic_1y` vs `zoo:timestral-209m` | 1.021 | [1.012, 1.029] | b better |
| paris_traffic 1y: replay fine-tuning vs chronos-2 zero-shot: `replay_traffic_1y` vs `zoo:chronos-2` | 1.096 | [1.084, 1.108] | b better |
| paris_traffic 1y: replay fine-tuning vs t0-gamma zero-shot: `replay_traffic_1y` vs `zoo:t0-gamma` | 1.088 | [1.074, 1.101] | b better |
| paris_traffic 1y: full vs zero-shot student: `full_traffic_1y` vs `zero_shot` | 0.881 | [0.871, 0.893] | a better |
| paris_traffic 1y: full fine-tuning vs toto-2.0-4m zero-shot: `full_traffic_1y` vs `zoo:toto-2.0-4m` | 0.646 | [0.631, 0.664] | a better |
| paris_traffic 1y: full fine-tuning vs toto-2.0-22m zero-shot: `full_traffic_1y` vs `zoo:toto-2.0-22m` | 0.784 | [0.768, 0.803] | a better |
| paris_traffic 1y: full fine-tuning vs toto-2.0-313m zero-shot: `full_traffic_1y` vs `zoo:toto-2.0-313m` | 0.854 | [0.839, 0.873] | a better |
| paris_traffic 1y: full fine-tuning vs timestral-5m zero-shot: `full_traffic_1y` vs `zoo:timestral-5m` | 0.870 | [0.860, 0.882] | a better |
| paris_traffic 1y: full fine-tuning vs timestral-28m zero-shot: `full_traffic_1y` vs `zoo:timestral-28m` | 0.959 | [0.951, 0.968] | a better |
| paris_traffic 1y: full fine-tuning vs timestral-209m zero-shot: `full_traffic_1y` vs `zoo:timestral-209m` | 1.018 | [1.009, 1.026] | b better |
| paris_traffic 1y: full fine-tuning vs chronos-2 zero-shot: `full_traffic_1y` vs `zoo:chronos-2` | 1.092 | [1.081, 1.104] | b better |
| paris_traffic 1y: full fine-tuning vs t0-gamma zero-shot: `full_traffic_1y` vs `zoo:t0-gamma` | 1.084 | [1.071, 1.098] | b better |
| paris_traffic 1y: kd vs zero-shot student: `kd_traffic_1y` vs `zero_shot` | 0.974 | [0.970, 0.978] | a better |
| paris_traffic 1y: kd fine-tuning vs toto-2.0-4m zero-shot: `kd_traffic_1y` vs `zoo:toto-2.0-4m` | 0.714 | [0.701, 0.728] | a better |
| paris_traffic 1y: kd fine-tuning vs toto-2.0-22m zero-shot: `kd_traffic_1y` vs `zoo:toto-2.0-22m` | 0.866 | [0.853, 0.881] | a better |
| paris_traffic 1y: kd fine-tuning vs toto-2.0-313m zero-shot: `kd_traffic_1y` vs `zoo:toto-2.0-313m` | 0.944 | [0.930, 0.960] | a better |
| paris_traffic 1y: kd fine-tuning vs timestral-5m zero-shot: `kd_traffic_1y` vs `zoo:timestral-5m` | 0.962 | [0.957, 0.966] | a better |
| paris_traffic 1y: kd fine-tuning vs timestral-28m zero-shot: `kd_traffic_1y` vs `zoo:timestral-28m` | 1.060 | [1.053, 1.066] | b better |
| paris_traffic 1y: kd fine-tuning vs timestral-209m zero-shot: `kd_traffic_1y` vs `zoo:timestral-209m` | 1.124 | [1.115, 1.134] | b better |
| paris_traffic 1y: kd fine-tuning vs chronos-2 zero-shot: `kd_traffic_1y` vs `zoo:chronos-2` | 1.207 | [1.191, 1.221] | b better |
| paris_traffic 1y: kd fine-tuning vs t0-gamma zero-shot: `kd_traffic_1y` vs `zoo:t0-gamma` | 1.198 | [1.181, 1.214] | b better |

## fresh_wiki (2820 windows)

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| full_wiki_1y_s0 | 0.476 | [0.444, 0.513] | 0.810 [0.778, 0.841] | 0.76 |
| full_wiki_1y_s2 | 0.478 | [0.446, 0.514] | 0.812 [0.780, 0.843] | 0.76 |
| replay_wiki_1y_s2 | 0.480 | [0.449, 0.515] | 0.815 [0.784, 0.847] | 0.77 |
| replay_wiki_1y_s1 | 0.484 | [0.454, 0.520] | 0.823 [0.792, 0.852] | 0.76 |
| full_wiki_1y_s1 | 0.484 | [0.454, 0.521] | 0.823 [0.792, 0.853] | 0.76 |
| replay_wiki_1y_s0 | 0.488 | [0.458, 0.524] | 0.830 [0.800, 0.859] | 0.78 |
| kd_wiki_1y_s1 | 0.531 | [0.502, 0.565] | 0.903 [0.880, 0.926] | 0.83 |
| kd_wiki_1y_s2 | 0.531 | [0.502, 0.565] | 0.903 [0.881, 0.926] | 0.83 |
| kd_wiki_1y_s0 | 0.532 | [0.504, 0.565] | 0.905 [0.883, 0.927] | 0.84 |
| zero_shot | 0.588 | [0.557, 0.623] | – | 0.79 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.77 |

zero-shot models (same suite, same baseline): t0-gamma 0.448, toto-2.0-313m 0.455, timestral-209m 0.459, chronos-2 0.460, chronos-2-small 0.492, timestral-28m 0.508, chronos-bolt-mini 0.528, toto-2.0-22m 0.541, timestral-5m 0.544, chronos-bolt-tiny 0.577, toto-2.0-4m 0.685, ets 1.388

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| wiki 1y: replay vs zero-shot student: `replay_wiki_1y` vs `zero_shot` | 0.824 | [0.793, 0.854] | a better |
| wiki 1y: replay fine-tuning vs toto-2.0-4m zero-shot: `replay_wiki_1y` vs `zoo:toto-2.0-4m` | 0.708 | [0.677, 0.740] | a better |
| wiki 1y: replay fine-tuning vs toto-2.0-22m zero-shot: `replay_wiki_1y` vs `zoo:toto-2.0-22m` | 0.896 | [0.870, 0.920] | a better |
| wiki 1y: replay fine-tuning vs toto-2.0-313m zero-shot: `replay_wiki_1y` vs `zoo:toto-2.0-313m` | 1.065 | [1.047, 1.083] | b better |
| wiki 1y: replay fine-tuning vs timestral-5m zero-shot: `replay_wiki_1y` vs `zoo:timestral-5m` | 0.890 | [0.872, 0.908] | a better |
| wiki 1y: replay fine-tuning vs timestral-28m zero-shot: `replay_wiki_1y` vs `zoo:timestral-28m` | 0.954 | [0.937, 0.971] | a better |
| wiki 1y: replay fine-tuning vs timestral-209m zero-shot: `replay_wiki_1y` vs `zoo:timestral-209m` | 1.056 | [1.038, 1.074] | b better |
| wiki 1y: replay fine-tuning vs chronos-2 zero-shot: `replay_wiki_1y` vs `zoo:chronos-2` | 1.054 | [1.036, 1.071] | b better |
| wiki 1y: replay fine-tuning vs t0-gamma zero-shot: `replay_wiki_1y` vs `zoo:t0-gamma` | 1.083 | [1.064, 1.103] | b better |
| wiki 1y: full vs zero-shot student: `full_wiki_1y` vs `zero_shot` | 0.817 | [0.786, 0.848] | a better |
| wiki 1y: full fine-tuning vs toto-2.0-4m zero-shot: `full_wiki_1y` vs `zoo:toto-2.0-4m` | 0.701 | [0.670, 0.734] | a better |
| wiki 1y: full fine-tuning vs toto-2.0-22m zero-shot: `full_wiki_1y` vs `zoo:toto-2.0-22m` | 0.888 | [0.861, 0.914] | a better |
| wiki 1y: full fine-tuning vs toto-2.0-313m zero-shot: `full_wiki_1y` vs `zoo:toto-2.0-313m` | 1.056 | [1.038, 1.073] | b better |
| wiki 1y: full fine-tuning vs timestral-5m zero-shot: `full_wiki_1y` vs `zoo:timestral-5m` | 0.883 | [0.863, 0.903] | a better |
| wiki 1y: full fine-tuning vs timestral-28m zero-shot: `full_wiki_1y` vs `zoo:timestral-28m` | 0.946 | [0.929, 0.965] | a better |
| wiki 1y: full fine-tuning vs timestral-209m zero-shot: `full_wiki_1y` vs `zoo:timestral-209m` | 1.047 | [1.030, 1.066] | b better |
| wiki 1y: full fine-tuning vs chronos-2 zero-shot: `full_wiki_1y` vs `zoo:chronos-2` | 1.045 | [1.027, 1.063] | b better |
| wiki 1y: full fine-tuning vs t0-gamma zero-shot: `full_wiki_1y` vs `zoo:t0-gamma` | 1.073 | [1.054, 1.094] | b better |
| wiki 1y: kd vs zero-shot student: `kd_wiki_1y` vs `zero_shot` | 0.904 | [0.882, 0.926] | a better |
| wiki 1y: kd fine-tuning vs toto-2.0-4m zero-shot: `kd_wiki_1y` vs `zoo:toto-2.0-4m` | 0.777 | [0.750, 0.804] | a better |
| wiki 1y: kd fine-tuning vs toto-2.0-22m zero-shot: `kd_wiki_1y` vs `zoo:toto-2.0-22m` | 0.983 | [0.966, 1.000] | no detectable difference |
| wiki 1y: kd fine-tuning vs toto-2.0-313m zero-shot: `kd_wiki_1y` vs `zoo:toto-2.0-313m` | 1.169 | [1.147, 1.190] | b better |
| wiki 1y: kd fine-tuning vs timestral-5m zero-shot: `kd_wiki_1y` vs `zoo:timestral-5m` | 0.977 | [0.969, 0.985] | a better |
| wiki 1y: kd fine-tuning vs timestral-28m zero-shot: `kd_wiki_1y` vs `zoo:timestral-28m` | 1.048 | [1.034, 1.062] | b better |
| wiki 1y: kd fine-tuning vs timestral-209m zero-shot: `kd_wiki_1y` vs `zoo:timestral-209m` | 1.159 | [1.138, 1.182] | b better |
| wiki 1y: kd fine-tuning vs chronos-2 zero-shot: `kd_wiki_1y` vs `zoo:chronos-2` | 1.157 | [1.135, 1.178] | b better |
| wiki 1y: kd fine-tuning vs t0-gamma zero-shot: `kd_wiki_1y` vs `zoo:t0-gamma` | 1.188 | [1.162, 1.215] | b better |

## multidomain_test (600 windows)  — public datasets: teachers may have seen them in pretraining

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| replay_traffic_1y_s0 | 0.673 | [0.641, 0.710] | 0.995 [0.983, 1.007] | 0.81 |
| replay_wiki_1y_s0 | 0.676 | [0.645, 0.711] | 0.999 [0.989, 1.008] | 0.81 |
| zero_shot | 0.676 | [0.644, 0.712] | – | 0.80 |
| replay_traffic_1y_s2 | 0.677 | [0.646, 0.712] | 1.000 [0.987, 1.015] | 0.80 |
| replay_wiki_1y_s1 | 0.677 | [0.645, 0.715] | 1.001 [0.993, 1.011] | 0.80 |
| replay_wiki_1y_s2 | 0.678 | [0.645, 0.715] | 1.002 [0.992, 1.013] | 0.80 |
| kd_traffic_1y_s1 | 0.686 | [0.656, 0.720] | 1.014 [1.000, 1.028] | 0.80 |
| replay_traffic_1y_s1 | 0.686 | [0.653, 0.724] | 1.015 [0.998, 1.031] | 0.80 |
| kd_wiki_1y_s0 | 0.702 | [0.672, 0.734] | 1.037 [1.015, 1.059] | 0.82 |
| kd_wiki_1y_s2 | 0.706 | [0.675, 0.740] | 1.044 [1.021, 1.068] | 0.81 |
| kd_wiki_1y_s1 | 0.706 | [0.676, 0.740] | 1.044 [1.021, 1.070] | 0.82 |
| kd_traffic_1y_s0 | 0.714 | [0.681, 0.751] | 1.055 [1.029, 1.086] | 0.80 |
| kd_traffic_1y_s2 | 0.723 | [0.690, 0.761] | 1.069 [1.042, 1.101] | 0.80 |
| full_traffic_1y_s1 | 0.751 | [0.718, 0.784] | 1.110 [1.070, 1.150] | 0.67 |
| full_traffic_1y_s0 | 0.761 | [0.725, 0.801] | 1.125 [1.083, 1.169] | 0.62 |
| full_traffic_1y_s2 | 0.772 | [0.733, 0.817] | 1.142 [1.100, 1.189] | 0.65 |
| full_wiki_1y_s2 | 0.791 | [0.743, 0.842] | 1.169 [1.120, 1.227] | 0.66 |
| full_wiki_1y_s0 | 0.801 | [0.752, 0.856] | 1.184 [1.138, 1.241] | 0.63 |
| full_wiki_1y_s1 | 0.820 | [0.771, 0.877] | 1.212 [1.164, 1.272] | 0.61 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.81 |

zero-shot models (same suite, same baseline): t0-gamma 0.511, chronos-2 0.614, timestral-209m 0.628, chronos-bolt-mini 0.637, timestral-28m 0.638, chronos-2-small 0.642, chronos-bolt-tiny 0.651, timestral-5m 0.660, toto-2.0-313m 0.667, toto-2.0-22m 0.681, toto-2.0-4m 0.721, ttm-r2.1-l1 0.884, ttm-r2 0.973, ets 1.220

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| paris_traffic 1y: replay vs zero-shot student: `replay_traffic_1y` vs `zero_shot` | 1.009 | [0.998, 1.020] | no detectable difference |
| paris_traffic 1y: replay fine-tuning vs toto-2.0-4m zero-shot: `replay_traffic_1y` vs `zoo:toto-2.0-4m` | 0.947 | [0.923, 0.971] | a better |
| paris_traffic 1y: replay fine-tuning vs toto-2.0-22m zero-shot: `replay_traffic_1y` vs `zoo:toto-2.0-22m` | 1.002 | [0.982, 1.023] | no detectable difference |
| paris_traffic 1y: replay fine-tuning vs toto-2.0-313m zero-shot: `replay_traffic_1y` vs `zoo:toto-2.0-313m` | 1.023 | [1.001, 1.047] | b better |
| paris_traffic 1y: replay fine-tuning vs timestral-5m zero-shot: `replay_traffic_1y` vs `zoo:timestral-5m` | 1.034 | [1.017, 1.051] | b better |
| paris_traffic 1y: replay fine-tuning vs timestral-28m zero-shot: `replay_traffic_1y` vs `zoo:timestral-28m` | 1.070 | [1.052, 1.087] | b better |
| paris_traffic 1y: replay fine-tuning vs timestral-209m zero-shot: `replay_traffic_1y` vs `zoo:timestral-209m` | 1.087 | [1.067, 1.106] | b better |
| paris_traffic 1y: replay fine-tuning vs chronos-2 zero-shot: `replay_traffic_1y` vs `zoo:chronos-2` | 1.111 | [1.086, 1.136] | b better |
| paris_traffic 1y: replay fine-tuning vs t0-gamma zero-shot: `replay_traffic_1y` vs `zoo:t0-gamma` | 1.336 | [1.226, 1.461] | b better |
| paris_traffic 1y: full vs zero-shot student: `full_traffic_1y` vs `zero_shot` | 1.133 | [1.094, 1.174] | b better |
| paris_traffic 1y: full fine-tuning vs toto-2.0-4m zero-shot: `full_traffic_1y` vs `zoo:toto-2.0-4m` | 1.064 | [1.026, 1.101] | b better |
| paris_traffic 1y: full fine-tuning vs toto-2.0-22m zero-shot: `full_traffic_1y` vs `zoo:toto-2.0-22m` | 1.125 | [1.089, 1.164] | b better |
| paris_traffic 1y: full fine-tuning vs toto-2.0-313m zero-shot: `full_traffic_1y` vs `zoo:toto-2.0-313m` | 1.150 | [1.110, 1.193] | b better |
| paris_traffic 1y: full fine-tuning vs timestral-5m zero-shot: `full_traffic_1y` vs `zoo:timestral-5m` | 1.162 | [1.123, 1.204] | b better |
| paris_traffic 1y: full fine-tuning vs timestral-28m zero-shot: `full_traffic_1y` vs `zoo:timestral-28m` | 1.202 | [1.161, 1.245] | b better |
| paris_traffic 1y: full fine-tuning vs timestral-209m zero-shot: `full_traffic_1y` vs `zoo:timestral-209m` | 1.221 | [1.178, 1.266] | b better |
| paris_traffic 1y: full fine-tuning vs chronos-2 zero-shot: `full_traffic_1y` vs `zoo:chronos-2` | 1.248 | [1.201, 1.295] | b better |
| paris_traffic 1y: full fine-tuning vs t0-gamma zero-shot: `full_traffic_1y` vs `zoo:t0-gamma` | 1.501 | [1.379, 1.643] | b better |
| paris_traffic 1y: kd vs zero-shot student: `kd_traffic_1y` vs `zero_shot` | 1.051 | [1.028, 1.077] | b better |
| paris_traffic 1y: kd fine-tuning vs toto-2.0-4m zero-shot: `kd_traffic_1y` vs `zoo:toto-2.0-4m` | 0.986 | [0.960, 1.013] | no detectable difference |
| paris_traffic 1y: kd fine-tuning vs toto-2.0-22m zero-shot: `kd_traffic_1y` vs `zoo:toto-2.0-22m` | 1.043 | [1.018, 1.072] | b better |
| paris_traffic 1y: kd fine-tuning vs toto-2.0-313m zero-shot: `kd_traffic_1y` vs `zoo:toto-2.0-313m` | 1.066 | [1.039, 1.095] | b better |
| paris_traffic 1y: kd fine-tuning vs timestral-5m zero-shot: `kd_traffic_1y` vs `zoo:timestral-5m` | 1.077 | [1.055, 1.102] | b better |
| paris_traffic 1y: kd fine-tuning vs timestral-28m zero-shot: `kd_traffic_1y` vs `zoo:timestral-28m` | 1.114 | [1.090, 1.140] | b better |
| paris_traffic 1y: kd fine-tuning vs timestral-209m zero-shot: `kd_traffic_1y` vs `zoo:timestral-209m` | 1.132 | [1.108, 1.159] | b better |
| paris_traffic 1y: kd fine-tuning vs chronos-2 zero-shot: `kd_traffic_1y` vs `zoo:chronos-2` | 1.157 | [1.129, 1.186] | b better |
| paris_traffic 1y: kd fine-tuning vs t0-gamma zero-shot: `kd_traffic_1y` vs `zoo:t0-gamma` | 1.392 | [1.274, 1.530] | b better |
| wiki 1y: replay vs zero-shot student: `replay_wiki_1y` vs `zero_shot` | 1.002 | [0.993, 1.011] | no detectable difference |
| wiki 1y: replay fine-tuning vs toto-2.0-4m zero-shot: `replay_wiki_1y` vs `zoo:toto-2.0-4m` | 0.940 | [0.917, 0.965] | a better |
| wiki 1y: replay fine-tuning vs toto-2.0-22m zero-shot: `replay_wiki_1y` vs `zoo:toto-2.0-22m` | 0.995 | [0.974, 1.019] | no detectable difference |
| wiki 1y: replay fine-tuning vs toto-2.0-313m zero-shot: `replay_wiki_1y` vs `zoo:toto-2.0-313m` | 1.016 | [0.993, 1.041] | no detectable difference |
| wiki 1y: replay fine-tuning vs timestral-5m zero-shot: `replay_wiki_1y` vs `zoo:timestral-5m` | 1.027 | [1.010, 1.047] | b better |
| wiki 1y: replay fine-tuning vs timestral-28m zero-shot: `replay_wiki_1y` vs `zoo:timestral-28m` | 1.063 | [1.044, 1.081] | b better |
| wiki 1y: replay fine-tuning vs timestral-209m zero-shot: `replay_wiki_1y` vs `zoo:timestral-209m` | 1.080 | [1.060, 1.099] | b better |
| wiki 1y: replay fine-tuning vs chronos-2 zero-shot: `replay_wiki_1y` vs `zoo:chronos-2` | 1.103 | [1.078, 1.128] | b better |
| wiki 1y: replay fine-tuning vs t0-gamma zero-shot: `replay_wiki_1y` vs `zoo:t0-gamma` | 1.327 | [1.216, 1.451] | b better |
| wiki 1y: full vs zero-shot student: `full_wiki_1y` vs `zero_shot` | 1.197 | [1.150, 1.253] | b better |
| wiki 1y: full fine-tuning vs toto-2.0-4m zero-shot: `full_wiki_1y` vs `zoo:toto-2.0-4m` | 1.124 | [1.080, 1.174] | b better |
| wiki 1y: full fine-tuning vs toto-2.0-22m zero-shot: `full_wiki_1y` vs `zoo:toto-2.0-22m` | 1.189 | [1.136, 1.247] | b better |
| wiki 1y: full fine-tuning vs toto-2.0-313m zero-shot: `full_wiki_1y` vs `zoo:toto-2.0-313m` | 1.214 | [1.163, 1.272] | b better |
| wiki 1y: full fine-tuning vs timestral-5m zero-shot: `full_wiki_1y` vs `zoo:timestral-5m` | 1.227 | [1.181, 1.281] | b better |
| wiki 1y: full fine-tuning vs timestral-28m zero-shot: `full_wiki_1y` vs `zoo:timestral-28m` | 1.270 | [1.224, 1.326] | b better |
| wiki 1y: full fine-tuning vs timestral-209m zero-shot: `full_wiki_1y` vs `zoo:timestral-209m` | 1.290 | [1.243, 1.345] | b better |
| wiki 1y: full fine-tuning vs chronos-2 zero-shot: `full_wiki_1y` vs `zoo:chronos-2` | 1.318 | [1.270, 1.374] | b better |
| wiki 1y: full fine-tuning vs t0-gamma zero-shot: `full_wiki_1y` vs `zoo:t0-gamma` | 1.585 | [1.440, 1.748] | b better |
| wiki 1y: kd vs zero-shot student: `kd_wiki_1y` vs `zero_shot` | 1.043 | [1.020, 1.066] | b better |
| wiki 1y: kd fine-tuning vs toto-2.0-4m zero-shot: `kd_wiki_1y` vs `zoo:toto-2.0-4m` | 0.979 | [0.954, 1.002] | no detectable difference |
| wiki 1y: kd fine-tuning vs toto-2.0-22m zero-shot: `kd_wiki_1y` vs `zoo:toto-2.0-22m` | 1.035 | [1.013, 1.059] | b better |
| wiki 1y: kd fine-tuning vs toto-2.0-313m zero-shot: `kd_wiki_1y` vs `zoo:toto-2.0-313m` | 1.058 | [1.033, 1.084] | b better |
| wiki 1y: kd fine-tuning vs timestral-5m zero-shot: `kd_wiki_1y` vs `zoo:timestral-5m` | 1.069 | [1.048, 1.091] | b better |
| wiki 1y: kd fine-tuning vs timestral-28m zero-shot: `kd_wiki_1y` vs `zoo:timestral-28m` | 1.106 | [1.084, 1.129] | b better |
| wiki 1y: kd fine-tuning vs timestral-209m zero-shot: `kd_wiki_1y` vs `zoo:timestral-209m` | 1.123 | [1.100, 1.148] | b better |
| wiki 1y: kd fine-tuning vs chronos-2 zero-shot: `kd_wiki_1y` vs `zoo:chronos-2` | 1.148 | [1.120, 1.178] | b better |
| wiki 1y: kd fine-tuning vs t0-gamma zero-shot: `kd_wiki_1y` vs `zoo:t0-gamma` | 1.381 | [1.266, 1.516] | b better |

## shapes (200 windows)

| arm | rel. WQL | 95% CI | vs reference | 80% cov. |
|---|---|---|---|---|
| zero_shot | 0.481 | [0.436, 0.533] | – | 0.83 |
| replay_traffic_1y_s0 | 0.485 | [0.440, 0.537] | 1.009 [0.995, 1.022] | 0.85 |
| replay_wiki_1y_s2 | 0.492 | [0.447, 0.545] | 1.022 [1.008, 1.035] | 0.83 |
| replay_wiki_1y_s0 | 0.493 | [0.448, 0.546] | 1.023 [1.008, 1.039] | 0.83 |
| replay_wiki_1y_s1 | 0.493 | [0.446, 0.547] | 1.024 [1.010, 1.036] | 0.82 |
| replay_traffic_1y_s2 | 0.497 | [0.451, 0.551] | 1.033 [1.008, 1.060] | 0.84 |
| replay_traffic_1y_s1 | 0.556 | [0.500, 0.622] | 1.154 [1.110, 1.202] | 0.79 |
| kd_traffic_1y_s1 | 0.569 | [0.523, 0.621] | 1.182 [1.123, 1.249] | 0.76 |
| kd_wiki_1y_s0 | 0.810 | [0.731, 0.906] | 1.682 [1.531, 1.847] | 0.74 |
| kd_wiki_1y_s2 | 0.827 | [0.744, 0.931] | 1.718 [1.556, 1.898] | 0.73 |
| kd_wiki_1y_s1 | 0.837 | [0.752, 0.943] | 1.740 [1.569, 1.932] | 0.74 |
| kd_traffic_1y_s0 | 0.952 | [0.849, 1.081] | 1.977 [1.764, 2.213] | 0.62 |
| kd_traffic_1y_s2 | 0.958 | [0.851, 1.094] | 1.991 [1.772, 2.237] | 0.64 |
| seasonal_naive | 1.000 | [1.000, 1.000] | – | 0.76 |
| full_traffic_1y_s1 | 1.026 | [0.926, 1.150] | 2.132 [1.918, 2.371] | 0.52 |
| full_wiki_1y_s2 | 1.040 | [0.924, 1.178] | 2.160 [1.924, 2.412] | 0.54 |
| full_wiki_1y_s0 | 1.103 | [0.979, 1.250] | 2.291 [2.018, 2.593] | 0.49 |
| full_wiki_1y_s1 | 1.190 | [1.053, 1.350] | 2.473 [2.175, 2.793] | 0.45 |
| full_traffic_1y_s0 | 1.201 | [1.063, 1.372] | 2.495 [2.201, 2.827] | 0.44 |
| full_traffic_1y_s2 | 1.223 | [1.074, 1.407] | 2.541 [2.218, 2.918] | 0.45 |

zero-shot models (same suite, same baseline): timestral-209m 0.402, toto-2.0-313m 0.439, timestral-28m 0.447, toto-2.0-22m 0.475, t0-gamma 0.485, timestral-5m 0.492, chronos-2-small 0.494, chronos-2 0.504, toto-2.0-4m 0.519, chronos-bolt-mini 0.651, chronos-bolt-tiny 0.686, ets 1.246, ttm-r2 1.380, ttm-r2.1-l1 1.790

| contrast (paired, same windows) | ratio a/b | 95% CI | verdict |
|---|---|---|---|
| paris_traffic 1y: replay vs zero-shot student: `replay_traffic_1y` vs `zero_shot` | 1.073 | [1.048, 1.102] | b better |
| paris_traffic 1y: replay fine-tuning vs toto-2.0-4m zero-shot: `replay_traffic_1y` vs `zoo:toto-2.0-4m` | 0.994 | [0.954, 1.038] | no detectable difference |
| paris_traffic 1y: replay fine-tuning vs toto-2.0-22m zero-shot: `replay_traffic_1y` vs `zoo:toto-2.0-22m` | 1.087 | [1.033, 1.145] | b better |
| paris_traffic 1y: replay fine-tuning vs toto-2.0-313m zero-shot: `replay_traffic_1y` vs `zoo:toto-2.0-313m` | 1.176 | [1.126, 1.236] | b better |
| paris_traffic 1y: replay fine-tuning vs timestral-5m zero-shot: `replay_traffic_1y` vs `zoo:timestral-5m` | 1.050 | [1.018, 1.085] | b better |
| paris_traffic 1y: replay fine-tuning vs timestral-28m zero-shot: `replay_traffic_1y` vs `zoo:timestral-28m` | 1.156 | [1.115, 1.202] | b better |
| paris_traffic 1y: replay fine-tuning vs timestral-209m zero-shot: `replay_traffic_1y` vs `zoo:timestral-209m` | 1.284 | [1.236, 1.342] | b better |
| paris_traffic 1y: replay fine-tuning vs chronos-2 zero-shot: `replay_traffic_1y` vs `zoo:chronos-2` | 1.025 | [0.963, 1.092] | no detectable difference |
| paris_traffic 1y: replay fine-tuning vs t0-gamma zero-shot: `replay_traffic_1y` vs `zoo:t0-gamma` | 1.064 | [1.010, 1.120] | b better |
| paris_traffic 1y: full vs zero-shot student: `full_traffic_1y` vs `zero_shot` | 2.420 | [2.142, 2.739] | b better |
| paris_traffic 1y: full fine-tuning vs toto-2.0-4m zero-shot: `full_traffic_1y` vs `zoo:toto-2.0-4m` | 2.243 | [2.025, 2.488] | b better |
| paris_traffic 1y: full fine-tuning vs toto-2.0-22m zero-shot: `full_traffic_1y` vs `zoo:toto-2.0-22m` | 2.451 | [2.192, 2.743] | b better |
| paris_traffic 1y: full fine-tuning vs toto-2.0-313m zero-shot: `full_traffic_1y` vs `zoo:toto-2.0-313m` | 2.652 | [2.349, 2.980] | b better |
| paris_traffic 1y: full fine-tuning vs timestral-5m zero-shot: `full_traffic_1y` vs `zoo:timestral-5m` | 2.368 | [2.091, 2.672] | b better |
| paris_traffic 1y: full fine-tuning vs timestral-28m zero-shot: `full_traffic_1y` vs `zoo:timestral-28m` | 2.607 | [2.302, 2.947] | b better |
| paris_traffic 1y: full fine-tuning vs timestral-209m zero-shot: `full_traffic_1y` vs `zoo:timestral-209m` | 2.896 | [2.549, 3.288] | b better |
| paris_traffic 1y: full fine-tuning vs chronos-2 zero-shot: `full_traffic_1y` vs `zoo:chronos-2` | 2.312 | [2.031, 2.629] | b better |
| paris_traffic 1y: full fine-tuning vs t0-gamma zero-shot: `full_traffic_1y` vs `zoo:t0-gamma` | 2.400 | [2.103, 2.733] | b better |
| paris_traffic 1y: kd vs zero-shot student: `kd_traffic_1y` vs `zero_shot` | 1.771 | [1.605, 1.961] | b better |
| paris_traffic 1y: kd fine-tuning vs toto-2.0-4m zero-shot: `kd_traffic_1y` vs `zoo:toto-2.0-4m` | 1.641 | [1.513, 1.780] | b better |
| paris_traffic 1y: kd fine-tuning vs toto-2.0-22m zero-shot: `kd_traffic_1y` vs `zoo:toto-2.0-22m` | 1.794 | [1.638, 1.965] | b better |
| paris_traffic 1y: kd fine-tuning vs toto-2.0-313m zero-shot: `kd_traffic_1y` vs `zoo:toto-2.0-313m` | 1.940 | [1.763, 2.144] | b better |
| paris_traffic 1y: kd fine-tuning vs timestral-5m zero-shot: `kd_traffic_1y` vs `zoo:timestral-5m` | 1.733 | [1.569, 1.913] | b better |
| paris_traffic 1y: kd fine-tuning vs timestral-28m zero-shot: `kd_traffic_1y` vs `zoo:timestral-28m` | 1.908 | [1.728, 2.109] | b better |
| paris_traffic 1y: kd fine-tuning vs timestral-209m zero-shot: `kd_traffic_1y` vs `zoo:timestral-209m` | 2.119 | [1.906, 2.362] | b better |
| paris_traffic 1y: kd fine-tuning vs chronos-2 zero-shot: `kd_traffic_1y` vs `zoo:chronos-2` | 1.692 | [1.518, 1.882] | b better |
| paris_traffic 1y: kd fine-tuning vs t0-gamma zero-shot: `kd_traffic_1y` vs `zoo:t0-gamma` | 1.757 | [1.579, 1.965] | b better |
| wiki 1y: replay vs zero-shot student: `replay_wiki_1y` vs `zero_shot` | 1.025 | [1.013, 1.036] | b better |
| wiki 1y: replay fine-tuning vs toto-2.0-4m zero-shot: `replay_wiki_1y` vs `zoo:toto-2.0-4m` | 0.949 | [0.914, 0.986] | a better |
| wiki 1y: replay fine-tuning vs toto-2.0-22m zero-shot: `replay_wiki_1y` vs `zoo:toto-2.0-22m` | 1.038 | [0.988, 1.087] | no detectable difference |
| wiki 1y: replay fine-tuning vs toto-2.0-313m zero-shot: `replay_wiki_1y` vs `zoo:toto-2.0-313m` | 1.122 | [1.077, 1.174] | b better |
| wiki 1y: replay fine-tuning vs timestral-5m zero-shot: `replay_wiki_1y` vs `zoo:timestral-5m` | 1.003 | [0.981, 1.026] | no detectable difference |
| wiki 1y: replay fine-tuning vs timestral-28m zero-shot: `replay_wiki_1y` vs `zoo:timestral-28m` | 1.104 | [1.069, 1.140] | b better |
| wiki 1y: replay fine-tuning vs timestral-209m zero-shot: `replay_wiki_1y` vs `zoo:timestral-209m` | 1.226 | [1.181, 1.276] | b better |
| wiki 1y: replay fine-tuning vs chronos-2 zero-shot: `replay_wiki_1y` vs `zoo:chronos-2` | 0.979 | [0.919, 1.040] | no detectable difference |
| wiki 1y: replay fine-tuning vs t0-gamma zero-shot: `replay_wiki_1y` vs `zoo:t0-gamma` | 1.016 | [0.966, 1.067] | no detectable difference |
| wiki 1y: full vs zero-shot student: `full_wiki_1y` vs `zero_shot` | 2.328 | [2.058, 2.618] | b better |
| wiki 1y: full fine-tuning vs toto-2.0-4m zero-shot: `full_wiki_1y` vs `zoo:toto-2.0-4m` | 2.157 | [1.929, 2.395] | b better |
| wiki 1y: full fine-tuning vs toto-2.0-22m zero-shot: `full_wiki_1y` vs `zoo:toto-2.0-22m` | 2.358 | [2.095, 2.643] | b better |
| wiki 1y: full fine-tuning vs toto-2.0-313m zero-shot: `full_wiki_1y` vs `zoo:toto-2.0-313m` | 2.551 | [2.255, 2.872] | b better |
| wiki 1y: full fine-tuning vs timestral-5m zero-shot: `full_wiki_1y` vs `zoo:timestral-5m` | 2.278 | [2.007, 2.557] | b better |
| wiki 1y: full fine-tuning vs timestral-28m zero-shot: `full_wiki_1y` vs `zoo:timestral-28m` | 2.508 | [2.214, 2.828] | b better |
| wiki 1y: full fine-tuning vs timestral-209m zero-shot: `full_wiki_1y` vs `zoo:timestral-209m` | 2.785 | [2.441, 3.162] | b better |
| wiki 1y: full fine-tuning vs chronos-2 zero-shot: `full_wiki_1y` vs `zoo:chronos-2` | 2.224 | [1.957, 2.516] | b better |
| wiki 1y: full fine-tuning vs t0-gamma zero-shot: `full_wiki_1y` vs `zoo:t0-gamma` | 2.309 | [2.023, 2.625] | b better |
| wiki 1y: kd vs zero-shot student: `kd_wiki_1y` vs `zero_shot` | 1.715 | [1.556, 1.895] | b better |
| wiki 1y: kd fine-tuning vs toto-2.0-4m zero-shot: `kd_wiki_1y` vs `zoo:toto-2.0-4m` | 1.589 | [1.460, 1.725] | b better |
| wiki 1y: kd fine-tuning vs toto-2.0-22m zero-shot: `kd_wiki_1y` vs `zoo:toto-2.0-22m` | 1.737 | [1.590, 1.903] | b better |
| wiki 1y: kd fine-tuning vs toto-2.0-313m zero-shot: `kd_wiki_1y` vs `zoo:toto-2.0-313m` | 1.879 | [1.704, 2.072] | b better |
| wiki 1y: kd fine-tuning vs timestral-5m zero-shot: `kd_wiki_1y` vs `zoo:timestral-5m` | 1.678 | [1.517, 1.856] | b better |
| wiki 1y: kd fine-tuning vs timestral-28m zero-shot: `kd_wiki_1y` vs `zoo:timestral-28m` | 1.847 | [1.677, 2.047] | b better |
| wiki 1y: kd fine-tuning vs timestral-209m zero-shot: `kd_wiki_1y` vs `zoo:timestral-209m` | 2.052 | [1.836, 2.290] | b better |
| wiki 1y: kd fine-tuning vs chronos-2 zero-shot: `kd_wiki_1y` vs `zoo:chronos-2` | 1.638 | [1.472, 1.824] | b better |
| wiki 1y: kd fine-tuning vs t0-gamma zero-shot: `kd_wiki_1y` vs `zoo:t0-gamma` | 1.701 | [1.521, 1.912] | b better |
