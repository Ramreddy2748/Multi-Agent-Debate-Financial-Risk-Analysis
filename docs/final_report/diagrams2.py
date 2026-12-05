import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os
OUT = os.path.join(os.path.dirname(__file__), "fig")
def rbox(ax, x, y, w, h, fc, ec, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
def arrow(ax, a, b, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color="#888888", lw=1, ls=ls))

# WBS
cols = [("1. Project\nManagement", ["1.1 Proposal & scope", "1.2 Linear issues & sprints", "1.3 GitHub PR workflow", "1.4 Workbooks 1–2", "1.5 Status meetings", "1.6 HF budget control"]),
        ("2. Data\nEngineering", ["2.1 Ingestion (Bronze)", "2.2 Cleaning (Silver)", "2.3 Gold risk scoring", "2.4 70/15/15 holdout split", "2.5 Macro v2 PIT panel", "2.6 Airflow DAGs", "2.7 News collection (4 sources)", "2.8 PIT refresh to 2026-11-30"]),
        ("3. Model\nDevelopment", ["3.1 Fundamental FinBERT", "3.2 Market QLoRA (3 LLMs)", "3.3 Sentiment FinBERT", "3.4 Macro (Ridge, GBM, LoRA)", "3.5 Critic & debate", "3.6 Bates–Granger critic", "3.7 Self-improving critic", "3.8 Outcome retraining"]),
        ("4. System\nDevelopment", ["4.1 FastAPI service", "4.2 Risk Console UI", "4.3 RAG grounding", "4.4 Self-healing mode", "4.5 Monitoring & CI", "4.6 HF Inference Endpoint", "4.7 Website fixes"]),
        ("5. Evaluation &\nDelivery", ["5.1 Model evaluation", "5.2 Common-outcome tests", "5.3 Walk-forward + DM test", "5.4 System testing", "5.5 Poster & demo", "5.6 Final report"])]
fig, ax = plt.subplots(figsize=(11, 6)); ax.set_xlim(0, 110); ax.set_ylim(0, 62); ax.axis("off")
rbox(ax, 28, 54, 54, 6, "#0e3d7e", "#0e3d7e"); ax.text(55, 57, "0. Debate-Based Multi-Agent Financial Risk System", ha="center", va="center", color="white", fontsize=11, weight="bold")
ax.plot([11, 99], [51, 51], color="#888888", lw=1); ax.plot([55, 55], [51, 54], color="#888888", lw=1)
for i, (t, items) in enumerate(cols):
    x = 1 + i * 22; ax.plot([x + 10, x + 10], [49, 51], color="#888888", lw=1)
    rbox(ax, x, 44, 20, 5, "#2370cd", "#2370cd"); ax.text(x + 10, 46.5, t, ha="center", va="center", color="white", fontsize=9, weight="bold")
    for j, it in enumerate(items):
        y = 38.5 - j * 5; rbox(ax, x + 0.5, y, 19, 4.2, "#e7f0fc" if "2.7" in it or any(k in it for k in ["1.6","2.8","3.2","3.6","3.7","3.8","4.6","4.7","5.2","5.3"]) and False else "#eef1f5", "#eef1f5")
        new = any(it.startswith(k) for k in ["1.6","2.7","2.8","3.6","3.7","3.8","4.6","4.7","5.2","5.3"])
        if new: rbox(ax, x + 0.5, y, 19, 4.2, "#fdeee5", "#f47230", 1)
        ax.text(x + 10, y + 2.1, it, ha="center", va="center", fontsize=8.2, color="#191919")
rbox(ax, 1, 0.3, 3, 1.8, "#fdeee5", "#f47230", 1); ax.text(5, 1.2, "added in Nov–Dec 2026", va="center", fontsize=8, color="#666666")
fig.tight_layout(); fig.savefig(f"{OUT}/f_wbs.png", dpi=220); plt.close(fig)

# Data process
fig, ax = plt.subplots(figsize=(10.5, 7)); ax.set_xlim(0, 100); ax.set_ylim(0, 70); ax.axis("off")
def card(x, y, w, h, t, b, hl=False):
    rbox(ax, x, y, w, h, "#e7f0fc" if hl else "white", "#257de0" if hl else "#c8ccd2", 1.6 if hl else 1)
    ax.text(x + 1.5, y + h - 1.6, t, fontsize=10, weight="bold", va="top", color="#191919")
    ax.text(x + 1.5, y + h - 4.4, b, fontsize=8.3, va="top", color="#555555", linespacing=1.3)
rbox(ax, 0.5, 55, 99, 14, "#f8f9fa", "#dde0e4"); ax.text(2, 67.5, "Medallion pipeline (Airflow DAGs), one as-of date: 2026-11-30", fontsize=9, color="#555555", va="top", weight="bold")
for i, (t, b) in enumerate([("Bronze", "raw pulls, release dates"), ("Silver", "cleaned features, USD m"), ("Gold", "scores, splits, ledgers"), ("macro v2", "point-in-time panel")]):
    card(2 + i * 24.5, 56.5, 22.5, 8, t, b)
    if i < 3: arrow(ax, (24.6 + i * 24.5, 60.5), (26.4 + i * 24.5, 60.5))
rbox(ax, 0.5, 1, 48, 52, "#f8f9fa", "#dde0e4"); ax.text(2, 51.5, "Model development (Colab, HF Jobs, laptop MPS)", fontsize=9, color="#555555", va="top", weight="bold")
rbox(ax, 51, 1, 48.5, 52, "#f8f9fa", "#dde0e4"); ax.text(52.5, 51.5, "Live analysis (FastAPI + HF Inference Endpoint)", fontsize=9, color="#555555", va="top", weight="bold")
L = [("Split once, freeze", "companies 70/15/15 (fingerprint 94f2aef1…),\nmacro by time; frozen source table"),
     ("Build point-in-time targets", "forward 60-day volatility + drawdown,\n30/40/30 labels; outcome ledger (2,512 rows)"),
     ("Train models", "FinBERT (outcome labels), Mistral/Qwen/Phi\nQLoRA, Phi-4-mini macro LoRA, GBM, Ridge"),
     ("Evaluate on unseen companies", "Spearman, macro F1, rank MAE, bootstrap CIs,\nwalk-forward + Diebold–Mariano")]
R = [("Run four specialist agents", "Fundamental, Market (Mistral), Sentiment,\nMacro; labels by 30/40/30 rank"),
     ("Current critic", "Bates–Granger 0.23 / 0.45 / 0.17 / 0.15,\nscore = 1 + 9 × percentile"),
     ("Self-improving critic + debate", "v2 policy side by side; LangGraph collect,\ncritique, revise, synthesize"),
     ("Serve and record", "JSON + PDF verdict, Policy A–H, MLflow/\nJSONL lineage, Risk Console")]
for k, (t, b) in enumerate(L):
    y = 39 - k * 12.3; card(2, y, 45, 10, t, b, hl=(k == 2))
    if k < 3: arrow(ax, (24.5, y - 0.1), (24.5, y - 2.2))
for k, (t, b) in enumerate(R):
    y = 39 - k * 12.3; card(52.5, y, 45.5, 10, t, b)
    if k < 3: arrow(ax, (75, y - 0.1), (75, y - 2.2))
arrow(ax, (47.2, 19.5), (52.3, 44), ls="--")
arrow(ax, (37, 56.3), (24.5, 53.2)); arrow(ax, (62, 56.3), (75, 53.2))
fig.tight_layout(); fig.savefig(f"{OUT}/f_data_process.png", dpi=220); plt.close(fig)
