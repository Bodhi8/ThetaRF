"""
Day 6 experiment: synthetic digital-media campaign data + tabular baseline.
Generates ~150 campaigns of daily conversions with realistic structure:
attribute-driven base levels, lifecycle ramp/decay, weekly seasonality,
occasional viral spikes. Then evaluates:
  - seasonal naive baseline
  - global gradient-boosted trees with lag/calendar/attribute features
Forecast task: last 14 days of each campaign, given all prior history.
Metric: MASE (scaled against in-sample seasonal naive, m=7).
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# ---------------------------------------------------------------
# 1. Generate campaigns
# ---------------------------------------------------------------
CHANNELS = ["search", "social", "video", "display"]
CREATIVES = ["static", "carousel", "ugc_video", "produced_video"]
AUDIENCES = ["prospecting", "retargeting", "lookalike"]

# channel/creative multipliers (interaction effects trees should find)
CH_MULT = {"search": 1.6, "social": 1.2, "video": 1.0, "display": 0.6}
CR_MULT = {"static": 0.8, "carousel": 1.0, "ugc_video": 1.5, "produced_video": 1.2}
AUD_MULT = {"prospecting": 0.7, "retargeting": 1.8, "lookalike": 1.0}
# weekly shape differs by channel (search dips weekends, social peaks)
WEEKLY = {
    "search":  np.array([1.10, 1.12, 1.10, 1.08, 1.00, 0.75, 0.70]),
    "social":  np.array([0.95, 0.92, 0.95, 1.00, 1.10, 1.20, 1.18]),
    "video":   np.array([0.98, 0.96, 0.98, 1.02, 1.08, 1.12, 1.06]),
    "display": np.array([1.02, 1.03, 1.02, 1.00, 0.98, 0.95, 0.97]),
}

N_CAMPAIGNS = 150
HORIZON = 14
rows = []
for cid in range(N_CAMPAIGNS):
    channel = rng.choice(CHANNELS)
    creative = rng.choice(CREATIVES)
    audience = rng.choice(AUDIENCES)
    budget = float(np.round(rng.uniform(50, 500), 0))          # daily budget
    length = int(rng.integers(60, 180))                         # campaign days
    start = pd.Timestamp("2025-06-01") + pd.Timedelta(days=int(rng.integers(0, 200)))
    dates = pd.date_range(start, periods=length, freq="D")

    base = 0.12 * budget * CH_MULT[channel] * CR_MULT[creative] * AUD_MULT[audience]

    t = np.arange(length)
    ramp = 1 - np.exp(-t / rng.uniform(3, 10))                  # launch ramp-up
    fatigue = np.exp(-t / rng.uniform(90, 400))                 # creative fatigue decay
    weekly = WEEKLY[channel][dates.dayofweek]
    mu = base * ramp * fatigue * weekly

    # occasional viral / promo spike with 3-day decay
    if rng.random() < 0.30:
        s = int(rng.integers(10, max(11, length - 10)))
        spike = np.zeros(length)
        for k, amp in enumerate([rng.uniform(2, 5), 1.8, 1.3]):
            if s + k < length:
                spike[s + k] = amp
        mu = mu * (1 + spike)

    y = rng.poisson(np.maximum(mu, 0.1)).astype(float)          # count noise

    for d, val, m in zip(dates, y, mu):
        rows.append((cid, channel, creative, audience, budget, d, val))

df = pd.DataFrame(rows, columns=["campaign_id", "channel", "creative", "audience",
                                 "budget", "date", "conversions"])
df = df.sort_values(["campaign_id", "date"]).reset_index(drop=True)
df.to_csv("campaigns.csv", index=False)
print(f"dataset: {df.campaign_id.nunique()} campaigns, {len(df)} rows, "
      f"{df.date.min().date()} to {df.date.max().date()}")


print("wrote campaigns.csv")
