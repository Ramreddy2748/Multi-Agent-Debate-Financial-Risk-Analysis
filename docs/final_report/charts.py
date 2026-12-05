import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, os, datetime as dt
OUT = os.path.join(os.path.dirname(__file__), "fig")
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#999999",
    "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "legend.frameon": False})

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png", dpi=200); plt.close(fig)

def hbar(ax, labels, vals, color, title, fmt="{:.3f}", xlim=None, highlight=None):
    y = np.arange(len(labels))[::-1]
    cols = [C[1] if (highlight is not None and i == highlight) else color for i in range(len(labels))]
    ax.barh(y, vals, color=cols, height=0.6, edgecolor="white", linewidth=2)
    ax.set_yticks(y, labels); ax.set_title(title, loc="left", color=TXT, fontsize=10.5)
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, vals):
        ax.text(v + (xlim[1] if xlim else 1) * 0.01, yi, fmt.format(v), va="center", color=TXT, fontsize=9)
    if xlim: ax.set_xlim(*xlim)

# 1 market models (75 test companies)
m = ["Always MODERATE", "Rule baseline", "Past 60-day volatility", "Qwen2.5-1.5B QLoRA", "Phi-4-mini QLoRA", "Mistral-7B QLoRA (served)"]
rho = [0, 0.841, 0.900, 0.889, 0.887, 0.924]; f1 = [0.162, 0.710, 0.734, 0.729, 0.760, 0.561]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
hbar(ax[0], m, rho, C[0], "Spearman ρ with realized 60-day volatility", xlim=(0, 1.08), highlight=5)
ax[0].texts[0].set_text("n/a (constant)")
hbar(ax[1], m, f1, C[0], "Macro F1 (30/40/30 labels)", xlim=(0, 1.08), highlight=5)
save(fig, "f_market_models")

# 2 agents on common outcome
ag = ["Market (Mistral-7B)", "Macro (Phi-4-mini)", "Fundamental (first FinBERT)", "Sentiment (FinBERT)"]
te = [0.82, 0.44, 0.07, -0.14]; va = [0.78, 0.25, 0.04, 0.06]
fig, ax = plt.subplots(figsize=(8, 3.4)); x = np.arange(len(ag)); w = 0.36
ax.bar(x - w/2, va, w, color=C[0], label="Validation (320 company-dates)", edgecolor="white", linewidth=2)
ax.bar(x + w/2, te, w, color=C[1], label="Test (75 companies, 2026-07-09)", edgecolor="white", linewidth=2)
for xi, a, b in zip(x, va, te):
    ax.text(xi - w/2, a + (0.02 if a >= 0 else -0.06), f"{a:.2f}", ha="center", fontsize=9, color=TXT)
    ax.text(xi + w/2, b + (0.02 if b >= 0 else -0.06), f"{b:.2f}", ha="center", fontsize=9, color=TXT)
ax.axhline(0, color="#999999", lw=1); ax.set_xticks(x, ag); ax.set_ylabel("Spearman ρ"); ax.set_ylim(-0.25, 1.0)
ax.grid(axis="x", visible=False); ax.legend(loc="upper right")
save(fig, "f_agents_common")

# 3 critic rules
r = ["Hand weights + 3.5/6.0 (before)", "Hand weights + 30/40/30", "Bates–Granger + 30/40/30 (now)"]
fig, ax = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
hbar(ax[0], r, [0.727, 0.727, 0.770], C[0], "Test Spearman ρ (300 rows)", xlim=(0, 0.95), highlight=2)
hbar(ax[1], r, [0.443, 0.589, 0.617], C[0], "Test macro F1", xlim=(0, 0.95), highlight=2)
save(fig, "f_critic_rules")

# 4 weights
agents = ["Fundamental", "Market", "Sentiment", "Macro"]
hand = [0.35, 0.25, 0.15, 0.25]; bg = [0.2256, 0.4491, 0.1736, 0.1517]; v2 = [0.0002, 0.9932, 0.0052, 0.0014]
fig, ax = plt.subplots(figsize=(8, 3.3)); x = np.arange(4); w = 0.26
for k, (vals, lab, c) in enumerate([(hand, "Hand weights (until 2026-12-04)", C[2]), (bg, "Bates–Granger (current critic)", C[0]), (v2, "Self-improving v2 (learned)", C[1])]):
    ax.bar(x + (k-1)*w, vals, w, color=c, label=lab, edgecolor="white", linewidth=2)
    for xi, v in zip(x, vals): ax.text(xi + (k-1)*w, v + 0.015, f"{v:.2f}", ha="center", fontsize=8.5, color=TXT)
ax.set_xticks(x, agents); ax.set_ylabel("Weight"); ax.set_ylim(0, 1.1); ax.grid(axis="x", visible=False); ax.legend(loc="upper right")
save(fig, "f_weights")

# 5 current vs v1 vs v2
fig, ax = plt.subplots(1, 2, figsize=(10, 3.0))
lab = ["Hand-weight critic", "Self-improving v1", "Self-improving v2"]
for a, (vals, t) in zip(ax, [([0.648, 0.783, 0.779], "Validation (320): Spearman ρ"), ([0.721, 0.767, 0.828], "Test (75): Spearman ρ")]):
    hbar(a, lab, vals, C[0], t, xlim=(0, 1.0), highlight=2)
save(fig, "f_selfimproving")

# 6 walk-forward
d = ["Apr 23", "May 7", "May 21", "Jun 4", "Jun 18", "Jul 9"]
cur = [0.642, 0.697, 0.689, 0.692, 0.667, 0.632]; allh = [0.803, 0.831, 0.831, 0.854, 0.828, 0.760]; m1 = [0.803, 0.831, 0.831, 0.853, 0.830, 0.751]
fig, ax = plt.subplots(figsize=(8, 3.3))
ax.plot(d, allh, color=C[0], lw=2, marker="o", ms=7, mec="white", mew=2, label="Self-improving, all history")
ax.plot(d, m1, color=C[2], lw=2, marker="o", ms=7, mec="white", mew=2, ls="--", label="Self-improving, last 1 month")
ax.plot(d, cur, color=C[1], lw=2, marker="o", ms=7, mec="white", mew=2, label="Hand-weight critic")
ax.set_ylim(0.55, 0.9); ax.set_ylabel("Spearman ρ (unseen companies)"); ax.set_xlabel("Test date, 2026")
ax.grid(axis="x", visible=False); ax.legend(loc="lower left", ncol=3, fontsize=8.5)
save(fig, "f_walkforward")

# 7 fundamental
st = ["First FinBERT\n(rule labels)", "Retrain 1\n(outcome labels)", "Retrain 2\n(refreshed SEC data)"]
rt = [-0.030, 0.392, 0.473]; ft = [0.358, 0.479, 0.495]
fig, ax = plt.subplots(figsize=(8, 3.3)); x = np.arange(3); w = 0.36
ax.bar(x - w/2, rt, w, color=C[0], label="Test Spearman ρ", edgecolor="white", linewidth=2)
ax.bar(x + w/2, ft, w, color=C[1], label="Test macro F1 (30/40/30)", edgecolor="white", linewidth=2)
for xi, a, b in zip(x, rt, ft):
    ax.text(xi - w/2, a + (0.015 if a >= 0 else -0.05), f"{a:.3f}", ha="center", fontsize=9, color=TXT)
    ax.text(xi + w/2, b + 0.015, f"{b:.3f}", ha="center", fontsize=9, color=TXT)
ax.axhline(0, color="#999999", lw=1); ax.set_xticks(x, st); ax.set_ylim(-0.1, 0.62); ax.grid(axis="x", visible=False); ax.legend(loc="upper left")
save(fig, "f_fundamental")

# 8 label shares before/after (test)
rows = [("Sentiment, old", (6, 85, 10)), ("Sentiment, 30/40/30", (34, 41, 25)), ("Macro, old", (37, 63, 0)), ("Macro, 30/40/30", (28, 36, 37)),
        ("Fundamental, old", (0, 80, 20)), ("Fundamental, 30/40/30", (33, 37, 30)), ("Realized truth", (30, 40, 30))]
fig, ax = plt.subplots(figsize=(8, 3.6)); y = np.arange(len(rows))[::-1]
left = np.zeros(len(rows))
for k, (lab, c) in enumerate([("LOW", "#0aac23"), ("MODERATE", "#f2a600"), ("HIGH", "#ec4647")]):
    vals = np.array([r[1][k] for r in rows]); ax.barh(y, vals, left=left, color=c, height=0.6, label=lab, edgecolor="white", linewidth=2)
    for yi, l, v in zip(y, left, vals):
        if v >= 6: ax.text(l + v/2, yi, f"{v}%", ha="center", va="center", fontsize=8.5, color="white" if lab != "MODERATE" else TXT)
    left += vals
ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0, 101); ax.set_xlabel("Share of test labels (%)"); ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
save(fig, "f_label_shares")

# 9 Gantt
tasks = [("Proposal, scope and literature survey", "2026-02-01", "2026-03-10", 0),
 ("Data collection and ingestion (Bronze)", "2026-03-08", "2026-04-12", 0),
 ("Cleaning, EDA, Gold scoring, split", "2026-03-29", "2026-04-14", 0),
 ("Agent prototypes (market, fundamental, macro, critic)", "2026-04-19", "2026-05-18", 0),
 ("Workbook 1 and Demo 1", "2026-05-03", "2026-05-21", 0),
 ("Linear and GitHub workflow, CI", "2026-08-22", "2026-09-30", 1),
 ("FastAPI service and Risk Console", "2026-09-21", "2026-10-05", 1),
 ("Macro v2 point-in-time pipeline and LoRA models", "2026-09-20", "2026-10-27", 1),
 ("Evidence priority, RAG, 519-company Gold rebuild", "2026-10-12", "2026-10-27", 1),
 ("Self-healing, debate revision, evaluation package", "2026-10-27", "2026-11-12", 1),
 ("Forward market targets; Mistral/Qwen/Phi on HF Jobs", "2026-11-14", "2026-12-03", 1),
 ("Self-improving critic, walk-forward evaluation", "2026-11-20", "2026-12-04", 1),
 ("Bates–Granger critic, 30/40/30 labels, FinBERT retrain", "2026-12-01", "2026-12-05", 1),
 ("Data refresh to 2026-11-30, website fixes, final report", "2026-12-02", "2026-12-12", 1)]
fig, ax = plt.subplots(figsize=(10, 5.4)); D = lambda s: dt.date.fromisoformat(s)
for i, (n, s, e, sem) in enumerate(tasks):
    yy = len(tasks) - 1 - i
    ax.barh(yy, (D(e) - D(s)).days, left=matplotlib.dates.date2num(D(s)), color=C[0] if sem == 0 else C[1], height=0.6)
ax.set_yticks(range(len(tasks)), [t[0] for t in tasks][::-1], fontsize=8.5)
ax.xaxis_date(); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y")); plt.setp(ax.get_xticklabels(), fontsize=8)
ax.grid(axis="y", visible=False)
for dd, lab, ha in [("2026-05-15", "Demo 1", "center"), ("2026-11-12", "PR #12 merged ", "right"), ("2026-12-04", " v2 promoted", "left")]:
    ax.axvline(matplotlib.dates.date2num(D(dd)), color="#ec4647", ls="--", lw=1)
    ax.text(matplotlib.dates.date2num(D(dd)), len(tasks) - 0.3, lab, color="#ec4647", fontsize=8, ha=ha)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C[0], label="DATA 298A (Spring 2026)"), Patch(color=C[1], label="DATA 298B (Fall 2026)")], loc="lower left", fontsize=8.5)
save(fig, "f_gantt")
print("done")
