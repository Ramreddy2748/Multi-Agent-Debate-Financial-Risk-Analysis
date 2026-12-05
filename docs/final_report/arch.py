import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os
OUT = os.path.join(os.path.dirname(__file__), "fig")
fig, ax = plt.subplots(figsize=(11, 7.6)); ax.set_xlim(0, 110); ax.set_ylim(0, 76); ax.axis("off")
def box(x, y, w, h, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w/2, y + h - 1.6, title, ha="center", va="top", fontsize=8.6, weight="bold", color="#191919")
    ax.text(x + w/2, y + h - 4.4, body, ha="center", va="top", fontsize=7.3, color="#333333", linespacing=1.25)
def band(y, h, label):
    ax.add_patch(FancyBboxPatch((0.5, y), 109, h, boxstyle="round,pad=0,rounding_size=1", fc="#f6f7f9", ec="#d0d4da", lw=0.8))
    ax.text(1.5, y + h - 1.2, label, fontsize=8, color="#666666", va="top", style="italic")
def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, color="#666666", lw=1))
B, BE = "#e7f0fc", "#257de0"; O, OE = "#fdeee5", "#f47230"; G, GE = "#e3f6f1", "#00b894"; V, VE = "#eeeafc", "#6a4ce2"
band(62, 13.5, "1  Data sources and Medallion pipeline (Airflow DAGs; GCS / BigQuery / S3; as-of 2026-11-30)")
for i, (t, b) in enumerate([("Yahoo Finance", "daily OHLCV,\nbeta; 519\ncompanies"), ("SEC EDGAR", "companyfacts\nXBRL, earliest-\nfiled values"),
                            ("FRED + ETFs", "29 series with\nrelease dates;\n11 sector ETFs"), ("News", "Finnhub, NewsAPI,\nGDELT, Google RSS;\n256,749 headlines")]):
    box(2 + i * 13.5, 63, 12.5, 9.5, t, b, B, BE)
for i, (t, b) in enumerate([("Bronze", "raw pulls"), ("Silver", "clean, USD m,\nfeatures"), ("Gold", "risk table, splits,\nfine-tune sets")]):
    box(57 + i * 17.5, 63, 15.5, 9.5, t, b, B, BE)
arrow(55.2, 67.7, 56.6, 67.7); arrow(72.8, 67.7, 74.2, 67.7); arrow(90.3, 67.7, 91.7, 67.7)
band(40, 20.5, "2  Specialist agents (each returns score 1-10, 30/40/30 label, confidence, claim type, evidence)")
ag = [("Fundamental", "FinBERT retrained on\nrealized 60-day outcomes\n(ratios_v2 text)\nfallback: ratio rules"),
      ("Market + Volatility", "Mistral-7B QLoRA, merged,\nHF Inference Endpoint\nprompt market_pit_v1\nfallback: 60-day vol pct"),
      ("Sentiment", "ProsusAI/FinBERT on\ncompany headlines,\nheadline-first scoring\nfallback: VADER / no-news"),
      ("Macro-Economic", "Phi-4-mini LoRA forecast\nof sector ETF 60-day vol\n(macro v2)\nfallback: FRED rules")]
for i, (t, b) in enumerate(ag):
    box(2 + i * 27, 46.5, 25, 10.8, t, b, O, OE)
box(2, 41, 52, 4.2, "Grounding: financial-terms RAG (52 rules) + Chroma", "", V, VE)
box(56, 41, 52, 4.2, "Self-healing: bounded retries, named fallbacks, review flags", "", V, VE)
band(15, 23.5, "3  Reconciliation")
box(2, 17, 33, 17.5, "Debate state machine (LangGraph)", "collect -> critique -> revise\n(<= 2 rounds, 25% toward peer\nmedian) -> synthesize\ncontradictions recorded,\nconfidence capped at 0.55", G, GE)
box(38, 17, 33, 17.5, "Current critic", "Bates-Granger weights\nF 0.23 · M 0.45 · S 0.17 · Mac 0.15\nscore = 1 + 9 x percentile\n30/40/30 labels\noptional Claude critic, held\nwithin ±1.0 of the rule", G, GE)
box(74, 17, 34, 17.5, "Self-improving critic (v2 active)", "outcome ledger (2,512 rows)\nisotonic calibration + simplex\nweights, ridge by grouped CV\ngate: Spearman CI > 0, F1 drop <= 0.02\npromotion needs human approval", G, GE)
band(0.5, 13, "4  Service and presentation")
for i, (t, b) in enumerate([("FastAPI (23 routes)", "verdict, debate, chat,\ncompare, self-improving"), ("Risk Console", "price chart, verdict card,\nagents, Why this score?"),
                            ("Artifacts", "JSON + PDF verdicts,\nPolicy A-H trail"), ("Monitoring", "MLflow or JSONL lineage,\n97 unit tests in CI")]):
    box(2 + i * 27, 1.8, 25, 9, t, b, B, BE)
for x in (14.5, 41.5, 68.5, 95.5): arrow(x, 62.6, x, 60.6)
for x in (18.5, 54.5, 91): arrow(x, 40.4, x, 38.6)
for x in (18.5, 54.5, 91): arrow(x, 16.6, x, 13.6)
fig.tight_layout(); fig.savefig(f"{OUT}/f_architecture.png", dpi=220)
