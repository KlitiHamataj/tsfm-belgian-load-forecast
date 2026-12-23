# TSFM Belgian Load Benchmark

This benchmark compares zero-shot time series foundation models (Chronos-3-Synth
Small and Base, Chronos-3 Small, Chronos-2, four sizes of Timestral, t0-gamma and TS-ICL v2) with
simple baselines and Elia's own day-ahead forecast on Belgian electricity load,
using Elia's public 15-minute data.

Over all 365 days of 2025, the best foundation models beat Elia's published
day-ahead forecast. With calendar and temperature covariates and 90 days of
context, Chronos-3-Synth Base and Small score 2.65% and 2.66% WAPE against
Elia's 3.04%: 0.38 points lower, with 95% confidence intervals that exclude
zero. According to Amazon, both were trained on synthetic data only, so they
cannot have seen the 2025 Elia data. Chronos-3 Small (trained on real data) also scores 2.65%, but
according to Amazon its training data includes Elia's open data up to 15 January 2025 (marked ‡). The next scores, about 2.88% from Timestral 123M and t0-gamma,
come with a caveat: their weights were released after the test year and their
real training data is undisclosed, so contamination is not ruled out. The next
step is a rerun on Elia data from after 18 December 2026.

**[Interactive dashboard](https://klitihamataj.github.io/tsfm-belgian-load-forecast/dashboard/)**: every 15-minute
forecast of 2025 against the actual load, daily WAPE through the year, holidays marked.

![Pooled WAPE on 2025, best configuration per model, with 95% confidence intervals](docs/img/wape_by_model.png)

Models: Amazon Chronos-3-Synth Small/Base, Chronos-3 Small and Chronos-2, Mistral Timestral 5M/28M/123M/209M, t0-gamma and EDF TS-ICL v2,
versus baselines and Elia's published day-ahead forecast.
CPU only, `uv`, Python 3.12. Adding a model = one adapter file + one model card + its id in the `tsfm-all` group.
Full experiment summaries (context sweeps, slices, paired tests, figures) are tracked in [results/](results/);
`bench summarize` writes them there. Regenerate the chart with `uv run python scripts/plot_leaderboard.py` after
`bench summarize`.

## Results
<!-- results:start -->
_Auto-filled by `bench summarize` (2026-12-23 10:45 UTC). Best configuration per model on 2025 (365 daily windows), pooled over all scored points; Δ is paired over the same days (negative = better than Elia (published)). Context and covariates were selected on 2025 itself, so the best-per-model WAPE is optimistic; see the full context sweep in [the experiment summary](results/leaderboard/summary.md)._

| model                   | covariates   | ctx (days)   |   WAPE ↓ % | CI95 %         |   median-window WAPE ↓ % | Δ vs Elia (published) (pp) [CI95]   | days better   | CRPS≈ ↓ MW   |   per window ↓ s |
|:------------------------|:-------------|:-------------|-----------:|:---------------|-------------------------:|:------------------------------------|:--------------|:-------------|-----------------:|
| Chronos-3 S ‡           | full         | 90           |       2.65 | [2.44, 2.85]   |                     2.15 | -0.39 [-0.57, -0.20]                | 235/365       | 192          |              9   |
| Chronos-3 Synth B       | full         | 90           |       2.65 | [2.45, 2.86]   |                     2.09 | -0.38 [-0.57, -0.20]                | 241/365       | 192          |             28   |
| Chronos-3 Synth S       | full         | 90           |       2.66 | [2.47, 2.85]   |                     2.17 | -0.38 [-0.55, -0.20]                | 230/365       | 192          |             11   |
| timestral-123m †        | full         | 75           |       2.88 | [2.67, 3.09]   |                     2.32 | -0.16 [-0.36, +0.04]                | 215/365       | 208          |              7   |
| t0-gamma †              | full         | 75           |       2.88 | [2.68, 3.10]   |                     2.2  | -0.15 [-0.35, +0.04]                | 224/365       | 210          |              6   |
| chronos-2               | full         | 60           |       2.96 | [2.75, 3.17]   |                     2.38 | -0.07 [-0.27, +0.12]                | 211/365       | 214          |              2   |
| timestral-209m †        | full         | 60           |       2.97 | [2.75, 3.19]   |                     2.35 | -0.07 [-0.28, +0.14]                | 214/365       | 216          |              8   |
| timestral-28m †         | full         | 60           |       3.02 | [2.78, 3.25]   |                     2.29 | -0.02 [-0.24, +0.20]                | 212/365       | 220          |              1   |
| Elia (published)        | -            | -            |       3.04 | [2.85, 3.23]   |                     2.55 | ref                                 | -             | -            |              0   |
| TS-ICL v2 †             | none         | 60           |       3.08 | [2.84, 3.31]   |                     2.36 | +0.04 [-0.18, +0.28]                | 199/365       | 225          |              9   |
| timestral-5m †          | full         | 90           |       3.29 | [3.06, 3.54]   |                     2.56 | +0.25 [+0.03, +0.48]                | 182/365       | 238          |              0.6 |
| exp_weighted_seasonal   | -            | -            |       3.84 | [3.57, 4.12]   |                     3    | +0.80 [+0.56, +1.04]                | 142/365       | -            |              0   |
| seasonal_moving_average | -            | -            |       4.24 | [3.94, 4.56]   |                     3.21 | +1.21 [+0.93, +1.48]                | 127/365       | -            |              0   |
| weekly_persistence      | -            | -            |       4.99 | [4.60, 5.39]   |                     3.61 | +1.95 [+1.59, +2.31]                | 92/365        | -            |              0   |
| daily_persistence       | -            | -            |       6.21 | [5.81, 6.63]   |                     5.08 | +3.18 [+2.77, +3.61]                | 86/365        | -            |              0   |
| last_value              | -            | -            |      12.22 | [11.84, 12.59] |                    11.55 | +9.18 [+8.78, +9.58]                | 2/365         | -            |              0   |

† Weights date after the scored period (> 2025-12-31) and real training data not disclosed: the 2025 Elia data may have been seen in training (see each card's "Training data and cutoff"). **Contamination caveat: timestral-123m, t0-gamma score below chronos-2 (within noise with covariates) here. The weights of chronos-2 date from 2025-10-30 and its disclosed training data lists no Belgian load, so this ranking is not contamination-safe.** ‡ Elia Open Data is among its listed training sources, and its stated training cutoff falls inside the scored period (chronos-3-small until 2025-01-15, as stated by the publisher): the scored days up to that date may have been in its training data, and it may have learned from Belgian load before the test year (see its card's "Training data and cutoff").

Gate: Elia (published) WAPE 3.036% (target 3.036% ± 0.001) → PASS. Leakage and determinism: all recorded gates pass. 8 configured cell(s) not aggregated.
<!-- results:end -->

## Findings
- **Chronos-3-Synth (Small 156M, Base 473M) is the most accurate model without a contamination caveat.** According
  to Amazon, both were trained only on synthetic data. Paired against chronos-2 at the same covariates and context, Small is better in 10 of 12
  cells with the 95% CI excluding 0 (Base: 11 of 12); only the shortest contexts without covariates are within noise.
  The gap grows with context, up to −0.32 pp at `full`/90d (CI [−0.42, −0.21], better on 238/365 days), because
  Chronos-3 keeps improving up to 90 days while chronos-2 levels off at 30-45 days. Against Elia's published forecast
  both are better with `full` covariates from 45 days of context (−0.28 to −0.38 pp, CIs exclude 0); without covariates
  they are on par (−0.06 to +0.05 pp from 30 days). At `full`/90d, Base vs Small is within noise (−0.005 pp, CI
  [−0.06, +0.06]), at about 2.6x the CPU time at full/90d and 3-4x in most other cells. The adapter passes `cross_learning=False`: the
  library default lets the windows of a batch attend to each other, which here would leak other origins' data (see
  [model_cards/chronos-3-synth-small.md](model_cards/chronos-3-synth-small.md)).
- **Chronos-3 Small (156M, real training data) ties Chronos-3-Synth, with a caveat (‡).** At `full`/90d it scores
  2.65% WAPE, −0.39 pp vs Elia's published forecast (CI [−0.57, −0.20], better on 235/365 days). Paired against
  chronos-2 at the same covariates and context it is better in all 12 cells, with the 95% CI excluding 0 (−0.09 to
  −0.33 pp). Against Elia it is better with `full` covariates from 30 days of context (−0.22 to −0.39 pp, CIs exclude
  0); without covariates it is on par (−0.07 to +0.16 pp, CIs include 0). Paired against Synth Small at the same
  covariates and context, it is better at 15 days (`full` −0.17 pp, CI [−0.25, −0.08]; `none` −0.15 pp, CI [−0.23,
  −0.08]) and at `none`/30d (−0.05 pp, CI just excludes 0). In the other 8 cells the difference is within noise (−0.07
  to −0.01 pp, CIs include 0). The same holds on the days after 2025-01-15 only (15 days: −0.17 and −0.15 pp;
  `none`/30d −0.05 pp, CI just excludes 0; the other 8 cells −0.05 to +0.00 pp, CIs include 0). Source: "chronos-3-small
  vs chronos-3-synth-small, every context" in [results/leaderboard/summary.md](results/leaderboard/summary.md).
  **⚠ ‡ caveat:** according to Amazon, its training data includes Elia's open data (which Elia datasets is not stated)
  up to 2025-01-15, so the first 15 scored days may have been in training, and it may have learned from Belgian load before
  the test year (see [model_cards/chronos-3-small.md](model_cards/chronos-3-small.md)). Split at that cutoff, its lead
  over Synth is in the first 15 days: 2.34% vs 2.41% (Base) and 2.59% (Small) on 1-15 January. On the 350 days after
  the cutoff all three score 2.66%, and paired over those days it is level with both (Base −0.00 pp, CI [−0.05, +0.04];
  Small +0.00 pp, CI [−0.06, +0.06]). It stays ahead of Elia on those days (−0.40 pp, CI [−0.58, −0.19]). So on this
  data, real-data training brings no measurable gain over synthetic-only training at `full`/90d. Source: "Training-data
  cutoff split" in [results/leaderboard/summary.md](results/leaderboard/summary.md).
- **Timestral `symmetric_averaging` (library default: on).** Turning it off roughly halves CPU inference time
  (0.46-0.59x) with no measurable accuracy loss at 60d. 123M: ΔWAPE within ±0.01 pp with and without covariates (CIs
  include 0). 209M: a small gain, −0.035 pp without covariates (CI just excludes 0) and −0.045 pp with `full` (CI
  includes 0). Tested as the separate ids `timestral-123m-nosym` and `timestral-209m-nosym`; every `timestral-*` id keeps
  the library default. Details (paired ΔWAPE/ΔCRPS, mirrored-pass test):
  [results/symmetric_averaging_ablation/summary.md](results/symmetric_averaging_ablation/summary.md), config
  `configs/experiments/symmetric_averaging_ablation.yaml`.
- **Timestral vs Chronos-2 (paired, same covariates and context, 2025).** Without covariates, timestral-123m and
  timestral-209m beat chronos-2 at 60-75d (ΔWAPE −0.14 to −0.18 pp, 95% CIs exclude 0); with `full` covariates the
  pooled differences are within noise (−0.10 to 0.00 pp, CIs include 0), although for 123M the sign test favours it on
  days (209-215/365, p < 0.01). timestral-28m does not reliably beat chronos-2 (Mistral's claim): only `none` at 75d has a
  CI excluding 0 (−0.09 pp). timestral-5m is worse at 60-75d (+0.13 to +0.37 pp, CIs exclude 0).
  **⚠ Contamination caveat (applies to every result in this bullet):** Timestral's weights date from 2026-10-15, after
  all of 2025, and its real post-training data is undisclosed, so the 2025 Elia data may have been in its training set.
  Chronos-2's weights date from 2025-10-30 and its disclosed training data lists no Belgian load. These Timestral wins are
  therefore not contamination-safe; see "Future work".
- **t0-gamma vs Chronos-2 (paired, same covariates and context, 2025).** Without covariates, t0-gamma beats chronos-2
  at 60-90d (ΔWAPE −0.09 pp, 95% CIs just exclude 0); with `full` covariates the pooled differences are within noise
  (−0.04 to −0.09 pp at 45-90d, CIs include 0), although the sign test favours it at 75-90d (204-206/365, p < 0.03).
  At ≤30d it is worse (up to +0.26 pp at 15d without covariates). t0-gamma runs with `symmetric_averaging` on, the
  publisher-recommended setting (see its card). symmetric_averaging is expected to roughly double its CPU cost (two
  forward passes); not measured here. Its best configuration (`full`, 75d, 2.88%) ties
  timestral-123m on pooled WAPE and has the best median-window WAPE (2.20%). Covariates help at every context
  (−0.12 to −0.21 pp). At 90d the adapter caps the context at 85.3 days (reported `effective_context`).
  **⚠ Same contamination caveat as Timestral:** weights dated 2026-10-15, real training data undisclosed.
- **Weekday public holidays are the weak spot of every foundation model.** On the 9 Mon-Fri Belgian holidays of 2025,
  Elia scores 3.42% WAPE. Best configuration per model: Chronos-3-Synth Small 4.33%, Chronos-3 Small 6.35%,
  Chronos-3-Synth Base 6.52%, chronos-2 7.06%,
  t0-gamma 7.16%, timestral-123m 7.78%,
  timestral-209m 9.24%, timestral-28m 11.77%, timestral-5m 12.19% (the day-type-matched baselines
  `exp_weighted_seasonal` and `seasonal_moving_average` get 4.07% and 4.13%). Without covariates every foundation model is at
  11.7-12.6% on these days (30-90d contexts); the `full` set (which includes `be_holidays`) brings Chronos-3-Synth Small
  down to 4.3% (the closest any foundation model gets to Elia), Chronos-3 Small, Synth Base, chronos-2, t0-gamma and
  timestral-123m to 6.3-8%
  and timestral-209m to 9.2%, but barely moves timestral-28m/5m. On non-holiday days all foundation models except
  timestral-5m are below Elia (2.56-2.87% vs 3.02%), so part of the overall comparison with Elia is decided on
  these few days. 9 days is a small sample: no CI is reported for this slice.
  Source: "Slices" in [results/leaderboard/summary.md](results/leaderboard/summary.md).

## Dashboard
[klitihamataj.github.io/tsfm-belgian-load-forecast/dashboard/](https://klitihamataj.github.io/tsfm-belgian-load-forecast/dashboard/)
(GitHub Pages, served from `docs/` on `main`). The series shown are set in `configs/dashboard.yaml`. To regenerate:
```bash
uv run bench export-dashboard             # outputs/runs -> docs/dashboard/data.json + daily.json (WAPE checked vs results/)
uv run python scripts/plot_linkedin.py    # docs/img/linkedin_week.png, linkedin_year.png (from the exported JSON)
uv run python -m http.server -d docs      # then open http://localhost:8000/dashboard/
```
The page loads its JSON with `fetch`, which browsers block for files opened from disk, hence the local server.
The export (≈3.5 MB, integer MW, scored points only) is committed; raw data is not.

## Holidays
<!-- holidays:start -->
_Auto-filled by `bench summarize`. Same rows as the results table (best configuration per model), pooled WAPE on the slices of 2025: non-holiday = all days that are not public holidays; weekday holidays = the 9 public holidays on Mon–Fri. †/‡ = contamination caveats (see Results)._

| model                   | ctx (days)   |   full year ↓ % |   non-holiday ↓ % |   weekday holidays (9 days) ↓ % |
|:------------------------|:-------------|----------------:|------------------:|--------------------------------:|
| Chronos-3 S ‡           | 90           |            2.65 |              2.56 |                            6.35 |
| Chronos-3 Synth B       | 90           |            2.65 |              2.56 |                            6.52 |
| Chronos-3 Synth S       | 90           |            2.66 |              2.61 |                            4.33 |
| timestral-123m †        | 75           |            2.88 |              2.77 |                            7.78 |
| t0-gamma †              | 75           |            2.88 |              2.76 |                            7.16 |
| chronos-2               | 60           |            2.96 |              2.87 |                            7.06 |
| timestral-209m †        | 60           |            2.97 |              2.83 |                            9.24 |
| timestral-28m †         | 60           |            3.02 |              2.82 |                           11.77 |
| Elia (published)        | -            |            3.04 |              3.02 |                            3.42 |
| TS-ICL v2 †             | 60           |            3.08 |              2.87 |                           12.47 |
| timestral-5m †          | 90           |            3.29 |              3.09 |                           12.19 |
| exp_weighted_seasonal   | -            |            3.84 |              3.83 |                            4.07 |
| seasonal_moving_average | -            |            4.24 |              4.24 |                            4.13 |
| weekly_persistence      | -            |            4.99 |              4.81 |                           13.07 |
| daily_persistence       | -            |            6.21 |              6.13 |                            9.24 |
| last_value              | -            |           12.22 |             12.13 |                           15.52 |

Daily WAPE on every 2025 Belgian public holiday (scored local day, P50, best configuration per model):

| date       | weekday       | holiday         |   Chronos-3 Synth B ↓ % |   Chronos-3 Synth S ↓ % |   Chronos-3 S ‡ ↓ % |   timestral-123m † ↓ % |   t0-gamma † ↓ % |   chronos-2 ↓ % |   Elia (published) ↓ % |
|:-----------|:--------------|:----------------|------------------------:|------------------------:|--------------------:|-----------------------:|-----------------:|----------------:|-----------------------:|
| 2025-01-01 | Wed           | New Year's Day  |                    2.84 |                    2.59 |                3.23 |                   4.15 |             3.53 |            4.44 |                   5.24 |
| 2025-04-20 | Sun (weekend) | Easter Sunday   |                    2.41 |                    3.45 |                2.21 |                   2.50 |            11.64 |            3.30 |                   2.62 |
| 2025-04-21 | Mon           | Easter Monday   |                   12.29 |                   10.29 |               11.79 |                   6.30 |             6.63 |            6.80 |                   2.29 |
| 2025-05-01 | Thu           | Labour Day      |                   12.99 |                    9.30 |               11.99 |                  12.04 |            11.34 |           10.89 |                   2.24 |
| 2025-05-29 | Thu           | Ascension Day   |                    2.54 |                    1.98 |                2.27 |                   3.50 |             3.69 |            4.86 |                   1.99 |
| 2025-06-08 | Sun (weekend) | Whit Sunday     |                    3.76 |                    3.92 |                3.55 |                   3.34 |             6.87 |            5.48 |                   3.33 |
| 2025-06-09 | Mon           | Whit Monday     |                    6.52 |                    2.67 |                3.13 |                   8.79 |             4.52 |           10.54 |                   2.59 |
| 2025-07-21 | Mon           | National Day    |                    3.87 |                    2.45 |                2.99 |                   5.73 |             4.51 |            7.13 |                   3.54 |
| 2025-08-15 | Fri           | Assumption Day  |                    3.27 |                    3.20 |                5.58 |                  14.77 |            15.32 |            8.38 |                   2.18 |
| 2025-11-01 | Sat (weekend) | All Saints' Day |                    4.22 |                    3.12 |                2.30 |                   2.71 |             2.53 |            3.28 |                   4.24 |
| 2025-11-11 | Tue           | Armistice Day   |                    6.77 |                    2.91 |                7.16 |                   6.87 |             9.04 |            7.80 |                   4.97 |
| 2025-12-25 | Thu           | Christmas Day   |                    7.51 |                    3.77 |                8.50 |                   7.75 |             5.59 |            3.48 |                   5.24 |

Single days are noisy; this table is descriptive. Holidays come from the `holidays` package (Belgium).
<!-- holidays:end -->

## Quickstart
```bash
uv sync                                   # CPU torch from the PyTorch CPU index; no CUDA wheels
uv sync --project envs/tsicl              # separate env for TS-ICL (tsicl needs torch<2.10); used via a sidecar
uv run python scripts/download_data.py    # raw CSVs into data/ (Elia ods001 + Open-Meteo), hashes checked
uv run bench prepare                      # raw CSVs -> data/processed/*.parquet + manifest.json
uv run bench list-models
uv run pytest
uv run bench run --config configs/experiments/smoke_test.yaml
uv run bench run --config configs/experiments/leaderboard.yaml
uv run bench summarize --config configs/experiments/leaderboard.yaml
uv run bench gates --config configs/experiments/leaderboard.yaml   # leakage + determinism per model
```

## Data provenance
Raw files are read-only, in `data/` and **not committed**. Their SHA-256 hashes are in `configs/protocol.yaml`;
`bench prepare` refuses a mismatch, except that `load.csv` is also accepted when only its row order differs (its
row-order-independent content hash, `raw_load_content_sha256`, matches). `uv run python scripts/download_data.py` downloads both files with the exact
requests below and checks their hashes, printing a WARNING (not an error) on a mismatch:
- Elia: `https://opendata.elia.be/api/explore/v2.1/catalog/datasets/ods001/exports/csv` with `lang=en`,
  `timezone=Europe/Brussels`, `use_labels=true`, `delimiter=;`,
  `where=datetime >= date'2024-01-01T00:00:00+01:00' and datetime < date'2026-01-01T00:00:00+01:00'`.
  The export does not return rows in a stable order, so a fresh download normally has a different SHA-256 than the
  benchmark file. The script then compares the content hash and says whether the rows and values are identical
  (checked 2026-11-13: identical, so `bench prepare` accepts it) or whether Elia has changed the data.
- Open-Meteo: `https://previous-runs-api.open-meteo.com/v1/forecast` with `latitude=50.458`, `longitude=4.437`,
  `hourly=temperature_2m_previous_day1`, `start_date=2024-01-01`, `end_date=2025-12-31`, `timezone=GMT`,
  `format=csv` (checked 2026-11-13: byte-identical to the benchmark file).
- `data/load.csv`: Elia Open Data ods001 (downloaded 2026-10-19), 15-min, 2024-01-01 to 2025-12-31 Brussels, 70,176 rows.
  Target = `Total Load` (MW); reference forecaster = `Day-ahead 6PM forecast` (+P10/P90).
- `data/weather_cov.csv`: Open-Meteo Previous Runs API, Charleroi, `temperature_2m_previous_day1`, hourly UTC,
  linearly interpolated to 15 min; the leading NaN block (before 2024-01-19 12:00 UTC) is left NaN and asserted
  absent from every context/horizon used.
- **Caveat:** Open-Meteo has no issue timestamps, so availability of the temperature at 18:00 the day before cannot be proven.
- Elia open data is reusable with attribution; cite Elia when publishing results.

## Protocol
- One origin per day at 18:00 Europe/Brussels; the last observed value is 17:45. Nothing at/after 18:00 enters the context.
- Horizon = 24 bridge steps (18:00-23:45, predicted, **not scored**) + the next local calendar day.
- **DST:** the scored day has 92/96/100 steps, so horizons are 116/120/124 and the full local day is scored.
- Scored days: every day of 2025 (365 windows). Context may reach into 2024; nothing before 2024-01-01 is ever read.
- Metrics: pooled WAPE (primary), MAE, RMSE, sMAPE, median-window WAPE (labelled), bootstrap 95% CI over days,
  paired deltas + sign test, slices, probabilistic metrics on the common quantile set 0.1..0.9, latency.
- Covariate sets: `none`, `calendar` (day_of_week, hour_of_day, be_holidays), `full` (+ be_temperature). All numeric.

## Adding a model
See [docs/adding_a_model.md](docs/adding_a_model.md).

## Limitations
- Models read the historical load as published at download time (2026-10-19). At 18:00 on each real day, Elia's
  forecasters only had the data available then. Elia can update measured values after the fact; whether the 2025
  values were revised is not known here. If they were, the models may have had slightly cleaner history than Elia did.
- Temperature from one Open-Meteo point (Charleroi); no solar or wind inputs. Open-Meteo has no issue timestamps, so
  its availability at 18:00 the day before cannot be proven.
- Only zero-shot models and naive baselines; no trained ML baseline. Baseline definitions are in their cards.
- CPU-only latency, dependent on thread count (in `run_meta.json`); Timestral with covariates is ~10x slower than
  without (the library's covariate path).
- **Training-data contamination is not ruled out** for most models. The exception is Chronos-3-Synth (Small and
  Base): according to Amazon it was trained only on synthetic data, so it cannot have seen 2025 Elia data. Chronos-3
  Small is the only model that states a training-data cutoff (2025-01-15), and its sources include Elia's open data:
  rows marked ‡. Timestral (all sizes)
  and t0-gamma have weights dated 2026-10-15, after the 2025 test year, and do not name their real training data (nor
  does the Timestral tech report, arXiv:2610.37585). Chronos-2's weights date from 2025-10-30 and its disclosed datasets
  include no Belgian load. Public 2025 Elia data may have been in training, which would favour those models. Rows
  marked † carry this caveat; sources in each card's "Training data and cutoff".

## Future work
- Contamination-safe evaluation on Elia data after 2026-12-18 (after all weight dates), same frozen settings.

## Licence and data
Code is released under the [MIT License](LICENSE). Load data is reused from Elia Open Data (ods001) with
attribution to Elia. [Weather data by Open-Meteo.com](https://open-meteo.com/), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Raw data is not redistributed in this repository.

**TS-ICL is not open-source.** Its weights and code are under the TS-ICL Non-Commercial License v1.0 (EDF SA):
research, evaluation and benchmarking only; no commercial or production use of the model or its outputs, and no
hosted service. This repository does not include TS-ICL code or weights: `envs/tsicl` installs `tsicl` from PyPI and
the checkpoint is downloaded from Hugging Face at a pinned revision. The MIT licence above does not cover TS-ICL. See
[model_cards/ts-icl-v2.md](model_cards/ts-icl-v2.md).
