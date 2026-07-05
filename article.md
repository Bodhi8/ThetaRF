# Twelve Forecasters, 150 Ad Campaigns, One Winner

*A full bake-off across the statistical and machine-learning forecasting tiers on synthetic digital-media data — methodology, error rates, diagnostics, failure autopsies, and the bar the foundation models now have to clear.*

---

## Why this experiment

The time series toolkit in 2026 sorts into three tiers. The **classical statistical tier** — exponential smoothing, Holt-Winters, Theta — fits one series at a time from first principles. The **machine-learning tier** — gradient-boosted trees, random forests, and friends over engineered lag features — trains one global model across many series. And the new **foundation-model tier** — TimesFM, Chronos, TiRex, TabFM — promises zero-shot forecasts from pretrained weights, no training loop at all.

Most comparisons of these tiers are vibes: a benchmark table from a paper with unclear preprocessing, or a blog post that tuned one contender and used defaults for the rest. So I ran the first two tiers myself — twelve methods, one dataset, one scoring function, one temporal split — to establish, with numbers I can defend, exactly what the foundation models have to beat. Digital-media data is the arena because it genuinely straddles the tiers: a campaign's daily conversions are a *sequence* (launch ramp, creative fatigue, weekly rhythm) but a campaign is also a *row* (channel, creative, audience, budget), and those attributes explain a lot of cross-campaign variance.

The results reproduce, in miniature, twenty years of forecasting-competition wisdom — including one finding that genuinely surprised me and one respected method that embarrassed itself.

## The dataset: synthetic on purpose

150 simulated ad campaigns, daily conversion counts, 60–180 days each, ~17,700 observations total. Synthetic isn't a limitation here; it's the point. Because I wrote the generating process, every model's wins and losses are *diagnosable* — I know exactly which structure a model exploited or missed. Each campaign is built from five layers:

**Attribute-driven base level.** Multiplicative effects on daily budget: channel (search 1.6× down to display 0.6×), creative type (UGC video 1.5× down to static 0.8×), audience (retargeting 1.8× down to prospecting 0.7×). These interactions are catnip for a tabular model — *if* it can find them.

**Lifecycle shape.** An exponential ramp-up over the first ~3–10 days, then a slow creative-fatigue decay with a half-life of months. This is smooth trend structure — the thing sequence models are built for and trees notoriously cannot extrapolate.

**Channel-specific weekly seasonality.** Search dips ~30% on weekends; social peaks Friday–Saturday; display is nearly flat. Learnable either as a seasonal component or as a day-of-week feature — a fair fight.

**Viral spikes.** 30% of campaigns get a random 3-day promo/viral burst (2–5× for a day, decaying over three). Unforecastable by construction; this layer tests robustness, not accuracy.

**Poisson noise.** Conversions are counts drawn from a Poisson around the structural mean, so small campaigns are proportionally much noisier than large ones — which turns out to matter more than any modeling choice (see the budget-tercile result below).

## The task and the scoring

**Task.** Forecast the final 14 days of every campaign, given all prior history plus static attributes. Every method sees the same information; they differ only in how they consume it.

**Split.** Strictly temporal, per campaign: the last 14 days are never seen during fitting. For the ML models, all training rows from all campaigns come from the pre-horizon period.

**Primary metric: MASE** (mean absolute scaled error), computed per campaign by dividing the mean absolute forecast error by that campaign's *in-sample* weekly seasonal-naive error (lag-7 differences), then averaged across the 150 campaigns. Why MASE: it's scale-free (a 500-conversion campaign and a 5-conversion campaign contribute equally), and it's zero-safe. MAPE — the metric everyone reaches for first — divides by actuals and detonates on count data where actuals are frequently zero. It was disqualified before the race started.

**Secondary metrics:** WAPE (volume-weighted, so big campaigns dominate — a useful business-side complement), win rate versus seasonal naive, and wall-clock time for fit + forecast on all 150 campaigns.

**Multi-step honesty.** The ML models forecast recursively: day 1's prediction becomes day 2's lag-1 feature, and so on for 14 steps. Errors compound exactly the way they do in production. No teacher forcing, no peeking.

## The twelve contenders

**Statistical tier (per-series, hand-implemented from the standard formulations — statsmodels isn't in this environment, so smoothing parameters are fit by direct SSE minimization, which is what the libraries do under the hood anyway):**

1. **Naive** — repeat the last observed value.
2. **Seasonal naive** — repeat last week. The baseline everything is scored against.
3. **Drift** — line from first to last observation, extended.
4. **SES** — simple exponential smoothing, α optimized per series.
5. **Holt damped** — exponential smoothing with damped linear trend (φ=0.9).
6. **Holt-Winters additive** — level + trend + additive weekly seasonality, all three smoothing parameters optimized.
7. **Theta, seasonally adjusted** — multiplicative weekly adjustment, then the classic two-theta-line method (linear trend line averaged with SES on the theta=2 line), reseasonalized.

**ML tier (global models, shared feature pipeline: lags 1/2/3/7/14, 7-day rolling mean/std, 28-day rolling mean, days-live, day-of-week, weekend flag, budget, and the three categorical attributes):**

8. **Ridge regression** — the linear floor for the feature set.
9. **Random Forest** — 200 trees, min 5 samples per leaf.
10. **Gradient-boosted trees** — sklearn's `HistGradientBoostingRegressor`, the same histogram-binning algorithm as LightGBM; swap in XGBoost with `enable_categorical=True` for identical structure.
11. **MLP** — two hidden layers (64, 32), standardized inputs; the small-neural-net representative.
12. **Ensemble** — the unweighted mean of the best statistical and best ML forecast, chosen by mean MASE.

## The leaderboard

| Rank | Model | Mean MASE | Median MASE | WAPE | Beats snaive | Time (s) |
|---|---|---|---|---|---|---|
| 1 | **Ensemble (Theta + Random Forest)** | **0.593** | **0.569** | **0.214** | **81%** | 44.9 |
| 2 | Random Forest (global) | 0.602 | 0.572 | 0.218 | 79% | 44.7 |
| 3 | GBDT (global) | 0.635 | 0.594 | 0.239 | 75% | 3.0 |
| 4 | Theta (seasonally adj.) | 0.645 | 0.596 | 0.230 | 69% | **0.15** |
| 5 | MLP (global) | 0.662 | 0.624 | 0.255 | 65% | 11.7 |
| 6 | Holt damped | 0.691 | 0.613 | 0.238 | 64% | 1.8 |
| 7 | SES | 0.707 | 0.632 | 0.241 | 59% | 0.12 |
| 8 | Ridge (global) | 0.709 | 0.686 | 0.255 | 58% | 0.9 |
| 9 | Seasonal naive | 0.752 | 0.707 | 0.273 | — | 0.007 |
| 10 | Holt-Winters additive | 0.762 | 0.689 | 0.271 | 56% | 4.3 |
| 11 | Naive | 0.898 | 0.777 | 0.307 | 38% | 0.007 |
| 12 | Drift | 1.010 | 0.883 | 0.344 | 31% | 0.007 |

A note before the analysis: seasonal naive scoring *below* 1.0 MASE looks paradoxical (MASE is scaled by seasonal-naive error, so shouldn't it be exactly 1?). No — the scaling denominator is the *in-sample* error over the full noisy history, while the test window sits in each campaign's calm, fatigue-decayed tail. This is a standing reminder that MASE values are only comparable within one evaluation setup; a 0.75 in this experiment and a 0.75 in a paper are not the same number.

## Finding 1: The ensemble won, and it beat both of its own parents

Averaging Theta (0.645) with the Random Forest (0.602) produced 0.593 — better than either component, with the highest win rate on the board. This is the single most durable result in the forecasting literature; the M-competitions have reproduced it for decades, and it fell out of this experiment on the first attempt.

The diagnostics explain *why* it works, and the mechanism is more interesting than "diversification." The per-campaign MASE correlation between Theta and the forest is **0.697** — meaningfully correlated (both fail on the same genuinely-hard campaigns, mostly the spike-afflicted ones) but far from redundant. Theta actually beats the forest outright on **43% of campaigns** — the leaderboard gap of 0.043 MASE hides a nearly even head-to-head. And on **27% of campaigns the ensemble beats both of its parents simultaneously**: on those series the two models err on *opposite sides* of the truth, and the average lands closer than either. The forest tends to anchor high on decaying campaigns (it can't extrapolate below its training experience); Theta's damped trend follows the decay down but wobbles on level. Averaging cancels exactly that pair of biases.

The production takeaway is almost embarrassingly cheap: one line of numpy — `0.5 * (theta_fc + rf_fc)` — bought a 1.5% improvement over the best single model and an 8% improvement over the popular default (the GBDT). If you deploy one idea from this article, deploy that line.

## Finding 2: Theta is the efficiency scandal of the table

Fourth place overall. Within 7% of the Random Forest's accuracy. **0.15 seconds versus 44.7** — roughly 300× less compute — with no feature engineering, no training corpus, no hyperparameters beyond one smoothing constant fit per series, and fully parallelizable because every series is independent.

This is not a fluke of my implementation; it's why Theta won the M3 competition in 2000 and why it's still the default sanity check in Nixtla's `statsforecast` a quarter-century later. The method is nearly trivial: seasonally adjust, fit a straight line for long-run trend, fit SES to an amplified-curvature copy of the series for local level, average the two, reseasonalize. That's the whole trick.

The uncomfortable question Theta poses to every fancier method: *what exactly is your extra compute buying?* Here the forest's extra 44.5 seconds bought 0.043 MASE and 10 points of win rate — real, but modest. When the next tier costs GPU-hours instead of CPU-seconds, that question gets sharper, not softer.

## Finding 3: The global-model advantage is real — but it's not where I said it was

Going in, my story for why global ML models beat per-series methods was *attribute pooling*: the forest sees 150 campaigns, learns that UGC-video retargeting runs hot and display prospecting runs cold, and applies that knowledge to every forecast. A per-series method can't, by construction.

Then I looked at the feature importances, and the story fell apart in the most instructive way:

| Feature | Importance |
|---|---|
| roll7_mean (7-day rolling mean) | **0.818** |
| lag_1 | 0.066 |
| lag_7 | 0.055 |
| lag_14 | 0.018 |
| roll28_mean, days_live, roll7_std, lag_2, lag_3 | ~0.006–0.008 each |
| budget | 0.003 |
| dow | 0.002 |
| **channel, creative, audience** | **~0.001 each** |

The campaign attributes — the features I built the entire dataset around — carry almost **zero** importance. The forest ignores channel, creative, and audience nearly completely, and leans overwhelmingly on the 7-day rolling mean.

Once you see it, it's obvious: *the rolling mean already encodes everything the attributes cause.* Attributes determine a campaign's level; the recent rolling mean *is* the campaign's level, observed directly, with fresher information (it also reflects ramp, fatigue, and spikes). The attributes are informationally redundant given the history — they'd only matter for a cold-start campaign with no history, which this evaluation doesn't contain. (Standard caveat: impurity-based importances get diluted across correlated features, so lag_1/lag_7 are somewhat undercredited — but not by enough to resurrect the attributes.)

So the pooling advantage is real — the forest did beat every per-series method — but the thing being pooled isn't attribute knowledge. It's the *shared functional form*: 150 campaigns of evidence about how "recent level + day-of-week + days-live" maps to tomorrow, learned once with far less variance than any single 60–180-day series could support. That's a subtler and more transferable lesson than "trees find interactions": **global models win by pooling the dynamics, and your static covariates may be worth far less than your intuition says once history features exist.** For real cold-start forecasting (new campaign, day zero — a core media use case), you'd need to evaluate that scenario explicitly; this benchmark silently gives every model a warm start.

## Finding 4: Holt-Winters lost to "just repeat last week" — the misspecification autopsy

Full additive Holt-Winters — level, trend, and additive weekly seasonality, every smoothing parameter optimized — scored 0.762, *worse* than the seasonal naive baseline at 0.752, and dead last among methods that do any modeling at all besides naive and drift.

The autopsy is clean because the ground truth is known. Two compounding misspecifications:

**Additive seasonality on multiplicative data.** In the generator, weekend dips are proportional — a big search campaign loses ~150 conversions on Sunday, a small one loses ~3. Additive HW estimates one fixed-size seasonal offset per weekday, dominated by the loud early-campaign period. As the campaign's level decays, those full-sized offsets keep getting applied to a shrunken base, so late-campaign forecasts oscillate far too hard — sometimes below zero before clipping.

**Undamped linear trend on decaying data.** HW's trend component extrapolates the recent slope as a straight line. Exponential decay flattens; a straight line doesn't. Fourteen days of compounding takes the forecast progressively below where the decay actually levels off.

Meanwhile Theta — a *simpler* method — handled the identical data comfortably, because I seasonally adjusted multiplicatively before fitting and its trend blend is effectively damped. Same family of ideas, opposite outcomes. The lesson generalizes beyond this table: **a wrong strong assumption loses to no assumption at all.** Seasonal naive assumes nothing except "next week resembles last week" and beat the sophisticated model that assumed the wrong functional form. Model *specification* — additive vs. multiplicative, damped vs. linear — matters more than model *sophistication*, and it's checkable in one decomposition plot before you fit anything.

## Finding 5: Drift finished last, below "repeat yesterday" — the extrapolation cautionary tale

Drift draws a line from each campaign's first observation to its last and extends it 14 days. Mean MASE **1.010** — literally worse than the baseline it's scaled against, and the only method to cross that line.

On lifecycle-shaped data the failure is structural: the first-to-last slope is dominated by the launch ramp, so drift confidently extrapolates *upward* into a test window where nearly every campaign is gently decaying. It is the purest possible demonstration of why undamped global-trend extrapolation is poison on ramp-and-decay data — and it's a warning label for every model on the board. The HW failure above is drift's failure in fancier clothes. The trees have the mirror-image problem (they can't extrapolate *at all*). Getting trend behavior right — damped, local, or absent — separated the top half of this table from the bottom half more than any other single choice.

## The small print: five secondary results

**Error growth across the horizon is milder than feared.** Scaled per-step error for the recursive forest: day 1 = 0.565, day 7 = 0.613, day 14 = 0.607 — about 7% degradation over 14 recursive steps. The stabilizing culprit is the same roll7_mean feature: a 7-day average of mostly-predicted values drifts slowly, anchoring the forecast. Recursive error compounding is real but, with rolling-mean features, not the catastrophe folklore suggests. The ensemble's per-step profile is the flattest on the board (0.544 → 0.569), which is exactly what you want operationally: accuracy that doesn't quietly rot across the horizon.

**Noise, not modeling, sets the floor.** Ensemble MASE by budget tercile: small campaigns (~$148/day) 0.659, medium (~$290) 0.589, large (~$422) 0.533. Nothing about the modeling changes across terciles — only the Poisson signal-to-noise ratio. A 19% accuracy gap driven purely by scale is larger than the gap between half the models on the leaderboard. When someone asks why forecasts for small campaigns are worse, the honest answer is usually "physics," not "the model."

**One concrete failure trace.** Campaign 41 — display/carousel/prospecting, 174 days old, deep in fatigue decay, actuals bouncing between 2 and 9 conversions a day. Theta forecasts a flat, seasonal ~5.0–6.0 (MASE 0.439). The forest forecasts 6.3–8.3 (MASE 0.725) — anchored visibly *above* the actuals for the entire horizon, because a 174-day-old display campaign this small is at the sparse edge of its training distribution, and trees revert toward the average of whatever training rows look vaguely similar. This is the tree-extrapolation failure not as theory but as fourteen consecutive over-predictions, and it's precisely the profile of campaign the ensemble rescues.

**The naive-to-seasonal-naive gap is the cheapest win on the board.** 0.898 → 0.752, an 16% improvement from a one-line change (repeat last week instead of yesterday). Weekly seasonality is worth more here than most of the modeling stacked on top of it — always price the seasonality before pricing the model.

**Ridge ≈ SES, and the MLP disappointed.** The linear model on lag features (0.709) landed within noise of simple exponential smoothing (0.707) — a linear combination of lags is roughly exponential smoothing in different clothes, so the feature set without nonlinearity adds nothing. The MLP (0.662) beat the linear floor but lost to both tree models, the usual story for small neural nets on modest tabular data; its capacity went into fitting noise the trees' regularization refused.

## Round two: the bar the foundation models must clear

Everything above is the incumbent field, fully run and diagnosed. The open question is whether the zero-shot tier clears it, and this benchmark now defines three precise matchups:

**TimesFM 2.5 vs. Theta — the fair fight.** Both are per-series, zero-setup, feature-free. TimesFM's pitch amounts to: Theta's convenience plus pretrained pattern knowledge from 100 billion time-points, heavily Google Trends and Wikipedia pageviews — data that looks suspiciously like ad-campaign attention curves. The number to beat is **0.645**, and given the training-data affinity plus native handling of ramp-and-decay shapes, I'd expect it to beat that. Whether it beats the forest's 0.602 *without* seeing covariates is the more interesting question.

```python
# pip install timesfm[torch]
import timesfm
tfm = timesfm.TimesFm(
    hparams=timesfm.TimesFmHparams(horizon_len=14),
    checkpoint=timesfm.TimesFmCheckpoint(
        huggingface_repo_id="google/timesfm-2.5-200m-pytorch"))
series = [df[df.campaign_id == c].conversions.to_numpy()[:-14]
          for c in df.campaign_id.unique()]
point_fc, _ = tfm.forecast(series, freq=[0] * len(series))
```

**TabFM vs. Random Forest — same features, no training.** TabFM (Google, June 30, 2026) receives the *identical* feature matrix as the forest but predicts via in-context learning: labeled rows plus query rows in one prompt, frozen weights, single forward pass. The number to beat is **0.602**. Two things to watch: the context cap (my ~13.5k training rows may need subsampling, and the sampling scheme becomes the hyperparameter you were promised you wouldn't have), and — given Finding 3 — whether it, too, learns to lean on roll7_mean and ignore the attributes. Note the weights are non-commercially licensed: fine for this benchmark, not for production.

**The ensemble question — the sleeper test.** Finding 1 showed that a 0.697 error correlation still left enough disagreement for the blend to win. So the production-relevant question for any foundation model isn't its leaderboard rank; it's the correlation of its errors with Theta's and the forest's. A model that scores 0.63 solo but errs *differently* could push the ensemble below 0.57 — worth more than a model that scores 0.60 by making the same mistakes the forest already makes.

Everything ships with this article — `campaigns.csv` (the exact 150 series), the full bake-off harness, the scoring function, and the leaderboard CSV — so round two runs against the same data and slots directly into the table above.

**Current champion: a 25-year-old statistical method averaged with a random forest. 0.593 MASE, 81% win rate, 45 seconds, zero GPUs.** The bar is set, and it is not a soft one.

---

*Methodology notes: statistical models hand-implemented from standard formulations with SSE-optimized parameters (results may differ marginally from statsmodels/statsforecast implementations); ML models are scikit-learn 1.8; the GBDT is HistGradientBoostingRegressor (LightGBM-family histogram algorithm); all forecasts clipped at zero; all randomness seeded (data seed 42, model seed 0) for full reproducibility.*
