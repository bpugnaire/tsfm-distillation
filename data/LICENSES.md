# Data and model licences

| Asset | Source | Licence | Use | Checked |
|---|---|---|---|---|
| RTE éCO2mix national/regional (real-time + consolidated) | https://odre.opendatasoft.com (datasets `eco2mix-national-tr`, `eco2mix-regional-tr`, `eco2mix-national-cons-def`, `eco2mix-regional-cons-def`) | Licence Ouverte v2.0 (Etalab) | train / val / fresh test | 2026-11-12 |
| Synthetic shapes + KernelSynth-style series | generated (this repo) | MIT (repo) | train / gallery | 2026-11-12 |
| Toto 2.0 (4m, 22m, 313m) | https://huggingface.co/Datadog | Apache-2.0 | teacher / comparator | 2026-11-12 |
| t0-gamma | https://huggingface.co/theforecastingcompany/t0-gamma | Apache-2.0 (not gated) | teacher | 2026-11-12 |
| Chronos-2, Chronos-2-small | https://huggingface.co/amazon/chronos-2, autogluon/chronos-2-small | Apache-2.0 | comparator only | 2026-11-12 |
| Timestral 5M/28M/123M/209M | https://huggingface.co/mistralai | Modified MIT (revenue clause > $20M/month); code Apache-2.0 | comparator (owner confirmed eligibility 2026-11-13, personal project) | 2026-11-13 |
| GIFT-Eval test data + harness | https://huggingface.co/datasets/Salesforce/GiftEval, https://github.com/SalesforceAIResearch/gift-eval (commit 0b57dd6) | Apache-2.0 (dataset card + LICENSE.txt) | evaluation only (public benchmark, flagged) | 2026-11-16 |
| Chronos-Bolt tiny / mini | https://huggingface.co/amazon/chronos-bolt-tiny, amazon/chronos-bolt-mini | Apache-2.0 | comparator only | 2026-11-16 |
| IBM Granite TTM-r2 | https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2 | Apache-2.0 | comparator only | 2026-11-16 |
| raws-labs/tinycast (146k params; not this project) | https://huggingface.co/raws-labs/tinycast (rev 9635a27), https://github.com/raws-labs/tinycast (commit 628c0be) | Apache-2.0 | comparator only (GIFT-Eval) | 2026-11-21 |

## Note on distillation from Timestral (2026-11-13)
The Timestral licence does not mention distillation or training on its outputs. Its revenue restriction "applies to the Model and any
derivatives, modifications, or combined works based on it"; whether a distilled student is a "derivative" is undefined. Until clarified,
a student distilled (even partly) from Timestral is released with Timestral's attribution notice and licence conditions, or the released
model is distilled from Apache-2.0 teachers only (pending owner decision, docs/status.yaml).

## City of Melbourne pedestrian counts (fresh pedestrian test, `fresh_mel_ped`, fine-tuning domain `mel_ped`)
- Source: City of Melbourne Open Data, "Pedestrian Counting System (counts per hour)",
  https://data.melbourne.vic.gov.au/explore/dataset/pedestrian-counting-system-monthly-counts-per-hour
- Licence: CC BY (Creative Commons Attribution). Downloaded 2026-11-27 (rolling two years, 2024-11-27 to 2026-11-26).
- Use: evaluation (targets after splits.fresh_start) and fine-tuning on the history before it; never in distillation.

## RTE éCO2mix production by source (fresh solar / wind tests, `fresh_fr_solar`, `fresh_fr_wind`)
- Source: ODRÉ, datasets eco2mix-regional-cons-def and eco2mix-regional-tr (fields `solaire`, `eolien`),
  https://odre.opendatasoft.com. Licence Ouverte v2.0 (Etalab), as RTE consumption. Downloaded 2026-11-28.
- Use: evaluation (targets after splits.fresh_start) and fine-tuning on the history before it; never in distillation.

## Paris bike counters (fresh test `fresh_paris_bike`, fine-tuning domain `paris_bike`)
- Source: Ville de Paris open data, "Comptage vélo - Données compteurs",
  https://opendata.paris.fr/explore/dataset/comptage-velo-donnees-compteurs. Licence: ODbL. Downloaded 2026-11-28
  (rolling ~13 months: 2025-10-28 to 2026-11-27). ODbL: derived databases must stay under ODbL if redistributed; we
  publish only aggregate scores and forecasts.
- Use: evaluation (targets after splits.fresh_start) and fine-tuning on the history before it; never in distillation.

## Hub'Eau hydrometry, real-time river flow (fresh test `fresh_fr_river`)
- Source: Hub'Eau API "Hydrométrie" (observations_tr), https://hubeau.eaufrance.fr, Licence Ouverte v2.0 (Etalab).
  The API keeps one month; archived daily since 2026-11-28 (`tinycast/data/sources/hubeau.py`).
- Use: evaluation only (targets after splits.fresh_start); never in distillation.

## Paris road traffic counts (fresh test `fresh_paris_traffic`, fine-tuning domain `paris_traffic`)
- Source: Ville de Paris open data, "Comptage routier - Données trafic issues des capteurs permanents",
  https://opendata.paris.fr/explore/dataset/comptages-routiers-permanents (field `q`, vehicles per hour). Licence: ODbL.
  Downloaded 2026-12-04 (rolling ~13 months: 2025-11-01 to 2026-12-02). We publish only aggregate scores and forecasts.
- Use: evaluation (targets after splits.fresh_start) and fine-tuning on the history before it; never in distillation.

## Wikipedia page views (fresh test `fresh_wiki`, fine-tuning domain `wiki`)
- Source: Wikimedia Pageviews API (REST v1, metrics/pageviews/aggregate, agent "user", hourly), https://wikimedia.org/api/rest_v1/.
  Data licence: CC0 1.0. Downloaded 2026-12-04 (2025-09-01 to 2026-12-03), 30 editions x desktop / mobile-web.
- Use: evaluation (targets after splits.fresh_start) and fine-tuning on the history before it; never in distillation.
  Overlap check (configs/data/gift_pretrain_v*.yaml): the distillation corpus has older page-view data, daily per article
  (wiki-rolling_nips) and weekly (kaggle_web_traffic_weekly), so the domain is not new to the student (nor, likely, to the
  other models); no hourly per-edition series and no target near splits.fresh_start.
