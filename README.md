# ThetaRF

**A two-line forecaster combining the Theta method with a global Random Forest.**

Not novel science — forecast combination is 50+ years old (Bates & Granger, 1969),
and "equal weights are hard to beat" is one of the most replicated findings in
forecasting. This repo makes a specific, deliberately boring version of that
finding convenient: a per-series statistical model (Theta, the M3 competition
winner) averaged 50/50 with a global machine-learning model (Random Forest on
lag features). Structurally opposite models, complementary failure modes, one
line of arithmetic to combine.

```python
from thetarf import ThetaRF

model = ThetaRF(season_length=7)
model.fit(df)               # long format: unique_id, ds, y (+ optional statics)
fc = model.predict(h=14)    # columns: unique_id, ds, theta, rf, forecast
```

Single file (`thetarf.py`, ~230 lines). Dependencies: numpy, pandas, scipy,
scikit-learn. Copy it into your project; there is nothing to install.

## Does it work?

Benchmarked against 11 alternatives on 150 synthetic daily ad-campaign series
(60–180 days each, with launch ramps, creative-fatigue decay, channel-specific
weekly seasonality, viral spikes, and Poisson count noise). Task: forecast the
final 14 days of every series. Metric: MASE scaled by each series' in-sample
weekly seasonal-naive error. ML models forecast recursively (predictions feed
back as lags — no teacher forcing).

| Rank | Model | Mean MASE | Beats seasonal naive | Time (s) |
|---|---|---|---|---|
| 1 | **ThetaRF (this repo)** | **0.593** | **81%** | 45 |
| 2 | Random Forest (global) | 0.602 | 79% | 45 |
| 3 | Gradient-boosted trees (global) | 0.635 | 75% | 3.0 |
| 4 | Theta, seasonally adjusted | 0.645 | 69% | 0.15 |
| 5 | MLP (global) | 0.662 | 65% | 12 |
| 6 | Holt damped | 0.691 | 64% | 1.8 |
| 7 | SES | 0.707 | 59% | 0.12 |
| 8 | Ridge (global) | 0.709 | 58% | 0.9 |
| 9 | Seasonal naive | 0.752 | — | 0.01 |
| 10 | Holt-Winters additive | 0.762 | 56% | 4.3 |
| 11 | Naive | 0.898 | 38% | 0.01 |
| 12 | Drift | 1.010 | 31% | 0.01 |

Reproduce everything:

```bash
python data/make_campaigns.py   # regenerate the dataset (seeded)
python benchmark.py             # rerun all 12 models, print the leaderboard
```

**Honesty note on scope:** this leaderboard is one synthetic dataset with
lifecycle-shaped series (ramp → decay → weekly seasonality). That is exactly the
shape of much marketing/product/engagement data, but it is not everything.
Expect the ensemble to add little on pure white-noise series (nothing beats
naive there) or on long series with multiple complex seasonalities (where the
forest's daily lag features are too crude). Public-benchmark evaluation (M3,
tourism) is on the roadmap; PRs with results welcome.

## Why this specific pair?

The two components fail in opposite ways, which is what makes averaging work:

|  | Theta | Random Forest |
|---|---|---|
| Scope | one series at a time | one global model, all series pooled |
| Learns | trend + seasonality of *this* series | shared dynamics: recent level + calendar → next value |
| Extrapolation | smooth, damped-trend — follows decay down | cannot predict outside training range — anchors high on decaying series |
| Cold history | fine with ~2 seasonal cycles | needs pooled data, shines on short series |
| Features | none | lags, rolling stats, calendar, static covariates |

Diagnostics from the benchmark: the two models' per-series errors correlate at
only **0.70**; Theta wins the head-to-head on **43%** of series despite the
forest's better average; and the 50/50 blend beats **both** parents
simultaneously on **27%** of series — the signature of errors on opposite sides
of the truth cancelling. Full analysis in [`article.md`](article.md).

A finding worth knowing before you add covariates: in the benchmark, the
forest's feature importances put **0.82 on the 7-day rolling mean and ~0.001 on
each static attribute** (channel/creative/audience). Once history features
exist, static covariates are largely redundant — recent level already encodes
what the attributes cause. They matter for cold-start series, which this
benchmark (and this model) does not address.

## API

```python
ThetaRF(
    season_length=7,   # seasonal period (7 = daily data, weekly cycle)
    weight=0.5,        # weight on Theta; 1-weight on the forest
    rf_params=None,    # dict passed to sklearn RandomForestRegressor
)

.fit(df, id_col="unique_id", date_col="ds", target_col="y",
     static_cols=None)     # optional per-series constants (numeric or categorical)

.predict(h)                # -> DataFrame: unique_id, ds, theta, rf, forecast
```

Input expectations: long format, contiguous daily observations within each
series, at least 15 observations per series for the forest (shorter series
still get a Theta forecast through the pooled model's fallback behavior in
future versions — currently they must be filtered out). Forecasts are clipped
at zero, which suits count data; remove the clip in `thetarf.py` for signed
series.

Keep `weight=0.5` unless a held-out validation window clearly says otherwise —
the forecast-combination literature's most persistent result is that estimated
weights rarely beat equal ones.

## When to use something else

- **You want probabilistic forecasts / prediction intervals** → Nixtla
  `statsforecast` (statistical intervals) or `neuralforecast` (quantile heads).
- **You have thousands of series and need speed** → `statsforecast` AutoTheta +
  LightGBM via `mlforecast`, combined the same way; this repo is the pattern,
  not the fastest implementation.
- **You want zero-shot, no training at all** → time series foundation models
  (TimesFM, Chronos, TiRex). The leaderboard above is the bar they need to
  clear on this kind of data.
- **You want a maintained framework with ensembling built in** → Darts
  (`RegressionEnsembleModel`) or AutoGluon-TimeSeries. This repo exists because
  the specific stat+ML cross-ecosystem combo deserves a default you can read in
  one sitting.

## Repo contents

```
thetarf.py            the model, single file
benchmark.py          full 12-model bake-off, reproducible
data/make_campaigns.py  seeded synthetic data generator
results/leaderboard.csv
article.md            the full write-up: methodology, diagnostics, failure autopsies
```

## Citation & license

MIT. If this saved you time, a star is the currency. The underlying ideas:
Assimakopoulos & Nikolopoulos (2000) for Theta; Bates & Granger (1969) for
combination; the M-competitions (Makridakis et al.) for the evidence that
simple combinations endure.
