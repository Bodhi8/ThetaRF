"""
ThetaRF benchmark: 12 forecasting methods on 150 synthetic ad campaigns.
Horizon: last 14 days per campaign. Metric: MASE (m=7 in-sample scaling).

Per-series statistical tier (hand-rolled, no statsmodels available):
  naive, seasonal naive, drift, SES, Holt damped, Holt-Winters additive,
  Theta (seasonally adjusted)
Global ML tier (sklearn, shared lag/calendar/attribute features, recursive):
  Ridge, Random Forest, HistGradientBoosting, MLP
Plus an ensemble of the best statistical + best ML model.
"""

import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, minimize
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

HORIZON = 14
M = 7  # weekly seasonality

df = pd.read_csv("campaigns.csv", parse_dates=["date"])
cids = df.campaign_id.unique()
series = {cid: df[df.campaign_id == cid]["conversions"].to_numpy(float) for cid in cids}
train_series = {cid: y[:-HORIZON] for cid, y in series.items()}
test_series = {cid: y[-HORIZON:] for cid, y in series.items()}

# ------------------------------------------------------------------
# Statistical tier (per series)
# ------------------------------------------------------------------
def fc_naive(y, h):
    return np.repeat(y[-1], h)

def fc_snaive(y, h):
    return np.tile(y[-M:], int(np.ceil(h / M)))[:h]

def fc_drift(y, h):
    slope = (y[-1] - y[0]) / max(len(y) - 1, 1)
    return y[-1] + slope * np.arange(1, h + 1)

def ses_fit_forecast(y, h):
    def sse(alpha):
        level, err = y[0], 0.0
        for v in y[1:]:
            err += (v - level) ** 2
            level = alpha * v + (1 - alpha) * level
        return err
    alpha = minimize_scalar(sse, bounds=(0.01, 0.99), method="bounded").x
    level = y[0]
    for v in y[1:]:
        level = alpha * v + (1 - alpha) * level
    return np.repeat(level, h)

def holt_damped(y, h, phi=0.9):
    def sse(params):
        a, b = params
        if not (0 < a < 1 and 0 < b < 1):
            return 1e18
        level, trend, err = y[0], y[1] - y[0], 0.0
        for v in y[1:]:
            f = level + phi * trend
            err += (v - f) ** 2
            new_level = a * v + (1 - a) * f
            trend = b * (new_level - level) + (1 - b) * phi * trend
            level = new_level
        return err
    res = minimize(sse, x0=[0.3, 0.1], method="Nelder-Mead")
    a, b = np.clip(res.x, 0.01, 0.99)
    level, trend = y[0], y[1] - y[0]
    for v in y[1:]:
        f = level + phi * trend
        new_level = a * v + (1 - a) * f
        trend = b * (new_level - level) + (1 - b) * phi * trend
        level = new_level
    phis = np.cumsum(phi ** np.arange(1, h + 1))
    return level + phis * trend

def holt_winters_add(y, h):
    if len(y) < 3 * M:
        return ses_fit_forecast(y, h)
    def run(params, forecast_h=0):
        a, b, g = params
        level = y[:M].mean()
        trend = (y[M:2 * M].mean() - y[:M].mean()) / M
        season = list(y[:M] - level)
        err = 0.0
        for i in range(M, len(y)):
            s = season[i % M]
            f = level + trend + s
            err += (y[i] - f) ** 2
            new_level = a * (y[i] - s) + (1 - a) * (level + trend)
            trend = b * (new_level - level) + (1 - b) * trend
            season[i % M] = g * (y[i] - new_level) + (1 - g) * s
            level = new_level
        if forecast_h:
            idx = [(len(y) + k) % M for k in range(forecast_h)]
            return level + trend * np.arange(1, forecast_h + 1) + np.array([season[i] for i in idx])
        return err
    def sse(p):
        if np.any(p <= 0.005) or np.any(p >= 0.995):
            return 1e18
        return run(p)
    res = minimize(sse, x0=[0.3, 0.05, 0.2], method="Nelder-Mead")
    p = np.clip(res.x, 0.01, 0.99)
    return run(p, forecast_h=h)

def theta_seasonal(y, h):
    # multiplicative weekly adjustment, then classic two-theta-line method
    if len(y) >= 2 * M:
        idx = np.arange(len(y)) % M
        smeans = np.array([y[idx == k].mean() for k in range(M)])
        smeans = np.where(smeans <= 0, 1e-6, smeans)
        sfac = smeans / smeans.mean()
        ya = y / sfac[idx]
    else:
        sfac, ya = np.ones(M), y.copy()
    t = np.arange(len(ya))
    slope, intercept = np.polyfit(t, ya, 1)
    theta0 = intercept + slope * (len(ya) + np.arange(h))          # trend line
    theta2 = 2 * ya - (intercept + slope * t)                       # theta=2 line
    theta2_fc = ses_fit_forecast(theta2, h)
    fc = 0.5 * (theta0 + theta2_fc)
    fidx = (len(y) + np.arange(h)) % M
    return fc * sfac[fidx]

STAT_MODELS = {
    "Naive": fc_naive,
    "Seasonal naive": fc_snaive,
    "Drift": fc_drift,
    "SES": ses_fit_forecast,
    "Holt damped": holt_damped,
    "Holt-Winters add.": holt_winters_add,
    "Theta (seas. adj.)": theta_seasonal,
}

# ------------------------------------------------------------------
# Global ML tier (shared features, recursive multi-step)
# ------------------------------------------------------------------
def build_features(g):
    g = g.copy()
    for lag in [1, 2, 3, 7, 14]:
        g[f"lag_{lag}"] = g["conversions"].shift(lag)
    g["roll7_mean"] = g["conversions"].shift(1).rolling(7).mean()
    g["roll7_std"] = g["conversions"].shift(1).rolling(7).std()
    g["roll28_mean"] = g["conversions"].shift(1).rolling(28, min_periods=7).mean()
    g["days_live"] = np.arange(len(g))
    return g

feat = pd.concat([build_features(g) for _, g in df.groupby("campaign_id")],
                 ignore_index=True)
feat["dow"] = feat["date"].dt.dayofweek
feat["is_weekend"] = (feat["dow"] >= 5).astype(int)
cat_maps = {c: {v: i for i, v in enumerate(sorted(df[c].unique()))}
            for c in ["channel", "creative", "audience"]}
for c, m in cat_maps.items():
    feat[c + "_code"] = feat[c].map(m)

FEATURES = ["lag_1", "lag_2", "lag_3", "lag_7", "lag_14",
            "roll7_mean", "roll7_std", "roll28_mean",
            "days_live", "dow", "is_weekend", "budget",
            "channel_code", "creative_code", "audience_code"]

feat["rank_from_end"] = feat.groupby("campaign_id").cumcount(ascending=False)
train_tab = feat[(feat["rank_from_end"] >= HORIZON) & feat["lag_14"].notna()]
Xtr, ytr = train_tab[FEATURES].to_numpy(), train_tab["conversions"].to_numpy()

scaler = StandardScaler().fit(Xtr)

ML_MODELS = {
    "Ridge (global)": ("scaled", Ridge(alpha=1.0)),
    "Random Forest (global)": ("raw", RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0)),
    "GBDT (global)": ("raw", HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.05, random_state=0)),
    "MLP (global)": ("scaled", MLPRegressor(
        hidden_layer_sizes=(64, 32), max_iter=400, random_state=0)),
}

statics = {cid: df[df.campaign_id == cid].iloc[0] for cid in cids}

def recursive_forecast(model, kind):
    out = {}
    for cid in cids:
        y_hist = list(train_series[cid])
        g = feat[feat.campaign_id == cid]
        test_g = g[g["rank_from_end"] < HORIZON]
        st = statics[cid]
        p = []
        for _, row in test_g.iterrows():
            h = np.array(y_hist)
            x = np.array([[h[-1], h[-2], h[-3], h[-7], h[-14],
                           h[-7:].mean(), h[-7:].std(ddof=1), h[-28:].mean(),
                           row["days_live"], row["dow"], row["is_weekend"],
                           st["budget"], cat_maps["channel"][st["channel"]],
                           cat_maps["creative"][st["creative"]],
                           cat_maps["audience"][st["audience"]]]])
            if kind == "scaled":
                x = scaler.transform(x)
            yhat = max(float(model.predict(x)[0]), 0.0)
            p.append(yhat)
            y_hist.append(yhat)
        out[cid] = np.array(p)
    return out

# ------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------
def mase(cid, fc):
    ytr_, yte = train_series[cid], test_series[cid]
    scale = np.mean(np.abs(ytr_[M:] - ytr_[:-M]))
    return np.nan if scale == 0 else np.mean(np.abs(yte - fc)) / scale

def wape(cid, fc):
    yte = test_series[cid]
    return np.sum(np.abs(yte - fc)) / max(np.sum(np.abs(yte)), 1e-9)

results, forecasts = {}, {}

for name, fn in STAT_MODELS.items():
    t0 = time.time()
    fcs = {cid: np.maximum(fn(train_series[cid], HORIZON), 0) for cid in cids}
    forecasts[name] = fcs
    results[name] = dict(
        mase_mean=np.nanmean([mase(c, fcs[c]) for c in cids]),
        mase_med=np.nanmedian([mase(c, fcs[c]) for c in cids]),
        wape=np.mean([wape(c, fcs[c]) for c in cids]),
        secs=time.time() - t0)
    print(f"done: {name} ({results[name]['secs']:.1f}s)")

for name, (kind, model) in ML_MODELS.items():
    t0 = time.time()
    model.fit(scaler.transform(Xtr) if kind == "scaled" else Xtr, ytr)
    fcs = recursive_forecast(model, kind)
    forecasts[name] = fcs
    results[name] = dict(
        mase_mean=np.nanmean([mase(c, fcs[c]) for c in cids]),
        mase_med=np.nanmedian([mase(c, fcs[c]) for c in cids]),
        wape=np.mean([wape(c, fcs[c]) for c in cids]),
        secs=time.time() - t0)
    print(f"done: {name} ({results[name]['secs']:.1f}s)")

# ensemble: mean of best stat and best ML by mean MASE
best_stat = min(STAT_MODELS, key=lambda n: results[n]["mase_mean"])
best_ml = min(ML_MODELS, key=lambda n: results[n]["mase_mean"])
ens = {c: 0.5 * (forecasts[best_stat][c] + forecasts[best_ml][c]) for c in cids}
forecasts["Ensemble (best stat + best ML)"] = ens
results["Ensemble (best stat + best ML)"] = dict(
    mase_mean=np.nanmean([mase(c, ens[c]) for c in cids]),
    mase_med=np.nanmedian([mase(c, ens[c]) for c in cids]),
    wape=np.mean([wape(c, ens[c]) for c in cids]),
    secs=results[best_stat]["secs"] + results[best_ml]["secs"])

# win rate vs seasonal naive + head-to-head with winner
sn = forecasts["Seasonal naive"]
tbl = []
for name, r in results.items():
    fcs = forecasts[name]
    win = np.mean([mase(c, fcs[c]) < mase(c, sn[c]) for c in cids])
    tbl.append((name, r["mase_mean"], r["mase_med"], r["wape"], win, r["secs"]))

tbl.sort(key=lambda x: x[1])
out = pd.DataFrame(tbl, columns=["model", "MASE_mean", "MASE_median",
                                 "WAPE", "win_vs_snaive", "fit+forecast_secs"])
pd.set_option("display.width", 140)
print("\n=== FINAL LEADERBOARD (150 campaigns, 14-day horizon) ===")
print(out.round(3).to_string(index=False))
out.to_csv("results/leaderboard.csv", index=False)

# ---- diagnostics for the article ----
winner = tbl[0][0]
print(f"\nWinner: {winner}")
print(f"Best statistical model: {best_stat} | Best ML model: {best_ml}")

# breakdown: campaigns with viral spikes in test window vs not; short vs long
lengths = {c: len(series[c]) for c in cids}
short = [c for c in cids if lengths[c] < 100]
long_ = [c for c in cids if lengths[c] >= 100]
for name in [winner, best_stat if best_stat != winner else best_ml, "GBDT (global)"]:
    fcs = forecasts[name]
    ms = np.nanmean([mase(c, fcs[c]) for c in short])
    ml_ = np.nanmean([mase(c, fcs[c]) for c in long_])
    print(f"{name}: MASE short(<100d)={ms:.3f}  long(>=100d)={ml_:.3f}")

# per-channel breakdown for winner
ch_of = {c: statics[c]["channel"] for c in cids}
print(f"\n{winner} MASE by channel:")
for ch in ["search", "social", "video", "display"]:
    sub = [c for c in cids if ch_of[c] == ch]
    print(f"  {ch:8s}: {np.nanmean([mase(c, forecasts[winner][c]) for c in sub]):.3f}")
