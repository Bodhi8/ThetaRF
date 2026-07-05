"""
thetarf.py — a two-line forecaster combining the Theta method with a
global Random Forest.

Not novel science: forecast combination is 50+ years old. This is a
deliberately boring, hard-to-beat default made convenient. The two
components are structurally opposite — Theta is per-series and
trend/seasonality driven; the Random Forest is global and
cross-sectional — so their errors tend to cancel.

Dependencies: numpy, pandas, scipy, scikit-learn. Nothing else.
Single file by design: copy it into your project.

Usage:
    from thetarf import ThetaRF
    model = ThetaRF(season_length=7)
    model.fit(df)              # columns: unique_id, ds, y (+ optional statics)
    fc = model.predict(h=14)   # columns: unique_id, ds, theta, rf, forecast

License: MIT
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import RandomForestRegressor

__all__ = ["ThetaRF"]


# ----------------------------------------------------------------------
# Theta component (per series)
# ----------------------------------------------------------------------
def _ses_forecast(y: np.ndarray, h: int) -> np.ndarray:
    """Simple exponential smoothing with SSE-optimized alpha."""
    if len(y) < 2:
        return np.repeat(y[-1] if len(y) else 0.0, h)

    def sse(alpha: float) -> float:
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


def _theta_forecast(y: np.ndarray, h: int, m: int) -> np.ndarray:
    """Classic two-theta-line method with multiplicative seasonal
    adjustment (season length m). Assimakopoulos & Nikolopoulos (2000)."""
    y = np.asarray(y, dtype=float)
    if len(y) < 3:
        return np.repeat(y.mean() if len(y) else 0.0, h)

    # multiplicative seasonal adjustment
    if m > 1 and len(y) >= 2 * m:
        idx = np.arange(len(y)) % m
        smeans = np.array([y[idx == k].mean() for k in range(m)])
        smeans = np.where(smeans <= 0, 1e-9, smeans)
        sfac = smeans / smeans.mean()
        ya = y / sfac[idx]
    else:
        sfac, ya = np.ones(max(m, 1)), y.copy()

    t = np.arange(len(ya))
    slope, intercept = np.polyfit(t, ya, 1)
    theta0 = intercept + slope * (len(ya) + np.arange(h))   # long-run trend
    theta2 = 2.0 * ya - (intercept + slope * t)             # amplified curvature
    fc = 0.5 * (theta0 + _ses_forecast(theta2, h))

    fidx = (len(y) + np.arange(h)) % max(m, 1)
    return np.maximum(fc * sfac[fidx], 0.0)


# ----------------------------------------------------------------------
# Random Forest component (global, recursive multi-step)
# ----------------------------------------------------------------------
_LAGS = (1, 2, 3, 7, 14)


def _make_rows(y: np.ndarray, start: int, dows: np.ndarray,
               statics: np.ndarray) -> np.ndarray:
    """Feature rows for positions start..len(y)-1 of one series."""
    rows = []
    for i in range(start, len(y)):
        hist = y[:i]
        rows.append(np.concatenate([
            [hist[-lag] for lag in _LAGS],
            [hist[-7:].mean(), hist[-7:].std(ddof=1) if len(hist) >= 2 else 0.0,
             hist[-28:].mean(), i, dows[i], 1.0 if dows[i] >= 5 else 0.0],
            statics,
        ]))
    return np.array(rows)


class ThetaRF:
    """Equal-weight ensemble of per-series Theta and a global Random Forest.

    Parameters
    ----------
    season_length : int, default 7
        Seasonal period (7 for daily data with weekly seasonality).
    weight : float, default 0.5
        Weight on the Theta forecast; (1 - weight) goes to the forest.
    rf_params : dict, optional
        Passed to sklearn's RandomForestRegressor. Sensible defaults set.
    """

    def __init__(self, season_length: int = 7, weight: float = 0.5,
                 rf_params: dict | None = None):
        self.m = season_length
        self.weight = weight
        self.rf_params = {"n_estimators": 200, "min_samples_leaf": 5,
                          "n_jobs": -1, "random_state": 0,
                          **(rf_params or {})}
        self._fitted = False

    # ------------------------------------------------------------------
    def fit(self, df: pd.DataFrame, id_col: str = "unique_id",
            date_col: str = "ds", target_col: str = "y",
            static_cols: list[str] | None = None) -> "ThetaRF":
        """df: long format, one row per (series, date). Dates must be
        contiguous daily within each series. static_cols are per-series
        constants (numeric or categorical) used by the forest only."""
        df = df.sort_values([id_col, date_col]).copy()
        df[date_col] = pd.to_datetime(df[date_col])
        self._cols = (id_col, date_col, target_col)
        self._static_cols = static_cols or []

        # encode categorical statics to integer codes
        self._cat_maps = {}
        for c in self._static_cols:
            if not pd.api.types.is_numeric_dtype(df[c]):
                cats = {v: i for i, v in enumerate(sorted(df[c].unique()))}
                self._cat_maps[c] = cats

        self._series, self._dows, self._statics, self._last_date = {}, {}, {}, {}
        X_parts, y_parts = [], []
        min_hist = max(_LAGS) + 1

        for uid, g in df.groupby(id_col, sort=False):
            y = g[target_col].to_numpy(dtype=float)
            dows = g[date_col].dt.dayofweek.to_numpy()
            statics = np.array([
                self._cat_maps[c][g[c].iloc[0]] if c in self._cat_maps
                else float(g[c].iloc[0])
                for c in self._static_cols
            ], dtype=float)
            self._series[uid] = y
            self._dows[uid] = dows
            self._statics[uid] = statics
            self._last_date[uid] = g[date_col].iloc[-1]
            if len(y) > min_hist:
                X_parts.append(_make_rows(y, min_hist, dows, statics))
                y_parts.append(y[min_hist:])

        if not X_parts:
            raise ValueError(f"No series longer than {min_hist} observations.")
        self._rf = RandomForestRegressor(**self.rf_params)
        self._rf.fit(np.vstack(X_parts), np.concatenate(y_parts))
        self._fitted = True
        return self

    # ------------------------------------------------------------------
    def predict(self, h: int) -> pd.DataFrame:
        """Forecast h steps ahead for every series seen in fit().
        Returns columns: unique_id, ds, theta, rf, forecast."""
        if not self._fitted:
            raise RuntimeError("Call fit() before predict().")
        id_col, date_col, _ = self._cols
        out = []
        for uid, y in self._series.items():
            theta = _theta_forecast(y, h, self.m)

            hist = list(y)
            dows = list(self._dows[uid])
            statics = self._statics[uid]
            rf = []
            for k in range(h):
                dow = (dows[-1] + 1) % 7
                hv = np.array(hist)
                x = np.concatenate([
                    [hv[-lag] for lag in _LAGS],
                    [hv[-7:].mean(), hv[-7:].std(ddof=1), hv[-28:].mean(),
                     len(hist), dow, 1.0 if dow >= 5 else 0.0],
                    statics,
                ]).reshape(1, -1)
                pred = max(float(self._rf.predict(x)[0]), 0.0)
                rf.append(pred)
                hist.append(pred)       # recursive: prediction feeds lags
                dows.append(dow)
            rf = np.array(rf)

            dates = pd.date_range(self._last_date[uid] + pd.Timedelta(days=1),
                                  periods=h, freq="D")
            out.append(pd.DataFrame({
                id_col: uid, date_col: dates,
                "theta": theta, "rf": rf,
                "forecast": self.weight * theta + (1 - self.weight) * rf,
            }))
        return pd.concat(out, ignore_index=True)
