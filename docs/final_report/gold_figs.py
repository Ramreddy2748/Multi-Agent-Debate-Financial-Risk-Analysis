"""Redraw the Gold and AAPL-macro figures from the current (2026-11-30) data.

    .venv/bin/python docs/final_report/gold_figs.py

Writes team_figs/sectors.png, composite.png, dimensions.png and aapl_macro.png.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "team_figs"
BLUE, INK, GRID = "#4A78A8", "#1F2A44", "#D9DEE6"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

g = pd.read_csv(ROOT / "data/gold/gold_risk_scores_ALL.csv")
asof = g["as_of_date"].iloc[0]
n = len(g)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


# Companies per sector
s = g["sector"].value_counts().sort_values()
fig, ax = plt.subplots(figsize=(7.5, 4.0))
ax.barh(s.index, s.values, color=BLUE)
for i, v in enumerate(s.values):
    ax.text(v + 0.8, i, str(v), va="center", fontsize=8.5)
ax.set_xlabel("Number of companies")
ax.set_title(f"Companies per sector in the {n}-company Gold table (as of {asof})", fontsize=10.5)
save(fig, "sectors.png")

# Composite distribution, coloured by label band
lab_col = {"LOW": "#7FA7CF", "MODERATE": BLUE, "HIGH": "#1F3B63"}
fig, ax = plt.subplots(figsize=(7.0, 3.6))
bins = [x / 4 for x in range(int(g.composite_risk.min() * 4), int(g.composite_risk.max() * 4) + 2)]
for lab in ["LOW", "MODERATE", "HIGH"]:
    sub = g.loc[g.risk_label == lab, "composite_risk"]
    ax.hist(sub, bins=bins, color=lab_col[lab], edgecolor="white", linewidth=1.5,
            label=f"{lab.title()} ({len(sub)})")
m = g.composite_risk.mean()
ax.axvline(m, color=INK, ls="--", lw=1.2)
ax.text(m + 0.05, ax.get_ylim()[1] * 0.92, f"mean {m:.2f}", fontsize=8.5, color=INK)
ax.set_xlabel("Gold composite risk score (1–10)")
ax.set_ylabel("Companies")
ax.legend(frameon=False, fontsize=8.5)
ax.set_title(f"Distribution of the Gold composite score ({n} companies, as of {asof})", fontsize=10.5)
save(fig, "composite.png")

# Spread of the four dimensions
cols = [("fundamental_risk", "Fundamental"), ("volatility_risk", "Volatility"),
        ("sentiment_risk", "Sentiment"), ("macro_risk", "Macro")]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.boxplot([g[c] for c, _ in cols], tick_labels=[l for _, l in cols], widths=0.45, patch_artist=True,
           boxprops=dict(facecolor="#E1E8F0", edgecolor=INK), medianprops=dict(color=INK, lw=1.5),
           flierprops=dict(marker="o", markersize=4, markerfacecolor="none", markeredgecolor=INK))
ax.set_ylabel("Dimension score (1–10)")
ax.set_ylim(0.5, 10.5)
ax.set_title(f"Spread of the four Gold dimension scores ({n} companies, as of {asof})", fontsize=10.5)
save(fig, "dimensions.png")

# AAPL price against rates and CPI, March 2025 to the as-of date
px = []
for f in sorted((ROOT / "data/bronze").glob("yahoo_AAPL_*.csv")):
    d = pd.read_csv(f)[["date", "Close"]].rename(columns={"Close": "close"})
    px.append(d)
px.append(pd.read_csv(ROOT / "data/silver/silver_prices_AAPL.csv")[["date", "close"]])
px = pd.concat(px)
px["date"] = pd.to_datetime(px["date"].astype(str).str[:10])
px = px.drop_duplicates("date", keep="last").sort_values("date")
mac = pd.read_csv(ROOT / "data/silver/silver_macro.csv", parse_dates=["date"]).sort_values("date")
start = mac["date"].min()
px = px[(px.date >= start) & (px.date <= pd.Timestamp(asof))]

fig, axes = plt.subplots(3, 1, figsize=(7.5, 6.6), sharex=True)
axes[0].plot(px.date, px.close, color="#0F8C7E", lw=1.6)
axes[0].set_ylabel("Price (USD)")
axes[0].set_title("AAPL closing price", fontsize=10)
axes[1].plot(mac.date, mac.fed_funds_rate, color="#C0392B", lw=1.6, label="Fed funds")
axes[1].plot(mac.date, mac.treasury_10y, color="#E08E0B", lw=1.6, label="10-year Treasury")
axes[1].set_ylabel("Rate (%)")
axes[1].set_title("Interest rates", fontsize=10)
axes[1].legend(frameon=False, fontsize=8.5, loc="lower left")
axes[2].plot(mac.date, mac.cpi, color="#7B4FBF", lw=1.6)
axes[2].set_ylabel("CPI index")
axes[2].set_title("Consumer Price Index", fontsize=10)
for a in axes:
    a.grid(axis="y", color=GRID, lw=0.8)
fig.suptitle(f"AAPL against the macro environment, {start:%b %Y} to {pd.Timestamp(asof):%d %b %Y}",
             fontsize=11, fontweight="bold", color=INK)
save(fig, "aapl_macro.png")
print("wrote sectors, composite, dimensions, aapl_macro;", len(px), "price rows,", len(mac), "macro rows")
