# Literature check: which of our five candidate questions are open? (2026-12-04)

Web searches only (titles, abstracts, search summaries); full papers NOT read yet. Most are recent arXiv preprints.
Verify every claim against the paper before citing it.

## 1. Contamination-free ("fresh") evaluation: CROWDED, not a contribution on its own
- TIME benchmark (ICML 2026; arXiv 2602.12147): 50 fresh datasets, 98 tasks, 12 TSFMs, leaderboard on Hugging Face.
- TS-Arena (arXiv 2512.20761, ICLR 2026 workshop page): live pre-registration, forecasts committed before the truth exists;
  186 energy series, 5000+ rounds, quarterly archive.
- LiveHouse-TS (arXiv 2608.17299): an open-world living benchmark.
- Leakage audits: TSFMAudit (arXiv 2605.26161); "Rethinking evaluation ... information leakage" (arXiv 2510.13654: only 6%
  of 401 datasets unused by 22 TSFMs); "How much does pretraining contamination help TSFMs?" (arXiv 2611.35071).
- What we could still add: our old-vs-fresh gap for the same source (t0-gamma 0.346 -> 0.460 on Melbourne pedestrians) is
  one data point for these audits, not a paper.

## 2. Distillation of TSFMs into small students: PARTLY OPEN
- DistilTS (ICASSP 2026; arXiv 2601.12785): first TSFM distillation framework; teachers TimeMoE, Moirai, Chronos, TimesFM,
  Moment; up to 1/150 parameters; horizon-weighted objectives; teacher size beyond a point adds little.
- "When to Trust, How to Distill" (arXiv 2606.19363): multi-teacher routing by reliability, scientific forecasting.
- "Distillation of Synthetic Data for TSFMs" (arXiv 2609.09586): not read.
- Apparently NOT covered (to confirm by reading DistilTS): distillation vs real-future training **at equal windows, as data
  grows, with seeds** (our 0.903 / 0.880, only distillation improving with data), and a weak teacher giving an equally good
  student (our 0.986 [0.970, 1.000]). This is our strongest candidate.

## 3. Fine-tuning and forgetting: PARTLY COVERED
- "Foundation vs. Specialized Models: catastrophic forgetting in continual TS forecasting" (arXiv 2510.00809; TimesFM-2.0,
  Chronos-2); "Are TSFMs susceptible to catastrophic forgetting?" (HAL hal-05306471); "Evaluating temporal plasticity"
  (arXiv 2504.14677: foundation models forget less than small models).
- Contrast worth testing: arXiv 2610.08118 reports that mixing unrelated univariate series into fine-tuning did NOT prevent
  forgetting; our replay of teacher-labelled distillation windows did (shapes 1.02x, public data 1.00x). Replaying the
  pretraining distribution WITH teacher labels may be the difference.
- Apparently open: which dataset properties predict when fine-tuning a small TSFM pays (our 3 of 5 fresh datasets).

## 4. Multi-scale history: NOT NOVEL as an architecture
- Coarse-old / fine-recent patching exists: S2TX (arXiv 2502.11340), SST (arXiv 2404.14757), MTST (arXiv 2311.04147),
  Pathformer (arXiv 2402.05956), TimeSQL (arXiv 2311.11285). Our C22 result is a controlled replication for a tiny distilled
  student (same windows and labels), useful as an ablation, not a contribution.

## 5. Forecast stability: PARTLY COVERED
- Scaled Multi-Quantile Change metric for probabilistic stability (Zanotti 2025, arXiv 2506.05776); "On forecast stability"
  (arXiv 2310.17332); StableSQF (arXiv 2605.28531); a NeurIPS 2026 paper on TSFM stability under intermittent demand.
- Open-ish: stability of TSFMs vs distilled students on fresh, non-retail data. Cheap for us, but secondary.

## Recommendation
Focus the paper on question 2 (distillation vs real-future supervision as data grows; teacher size), using fresh data and
GIFT-Eval as evaluation, with question 3's replay result as a second contribution. Next: read DistilTS, arXiv 2609.09586,
arXiv 2610.08118 and arXiv 2510.00809 in full to confirm the gaps.
