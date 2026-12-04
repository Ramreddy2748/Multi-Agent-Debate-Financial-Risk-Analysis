# Data298A — Project
## Debate-Based Multi-Agent Reasoning for Financial Risk Modeling
Team 3 -  DATA 298A — MSDA Project I 

**Team Members**
- Harshitha Boinepally
- Kalyan Mamidi
- Venkata Ramireddy Seelam
- Venkata Siddarth Gullipalli

---

## Project Overview

This project builds a multi-agent AI system that performs structured investment
risk assessment for publicly traded companies. Specialised AI agents each analyse
one dimension of financial risk — fundamentals, market volatility, news sentiment,
and macroeconomic conditions — then debate their findings before producing a
final explainable risk classification.

---

## Repository Structure
```text
Data298A--Masters-Project/
├── ingest.py                  # Data collection — Yahoo Finance, SEC EDGAR, FRED, NewsAPI
├── clean.py                   # Data cleaning — Bronze to Silver layer
├── eda.py                     # Risk scoring and visualisations — Silver to Gold layer
├── split.py                   # Train/val/test stratified split
├── pipeline_large_scale.py    # Full S&P 500 + NASDAQ-100 pipeline runner
├── tickers.py                 # Live ticker list fetcher (Wikipedia)
├── config.py                  # Central configuration — paths, thresholds, API keys
├── demo_pipeline.ipynb        # End-to-end pipeline demo notebook
├── requirements.txt           # Python dependencies
├── data/
│   ├── bronze/                # Raw data as collected (CSV)
│   ├── silver/                # Cleaned and feature-engineered data (CSV)
│   ├── silver_parquet/        # Cleaned and feature-engineered data (Parquet)
│   ├── gold/                  # Risk scores, splits, verdict JSON outputs
│   ├── verdicts/              # Auditable PDF/JSON risk verdict scorecards
│   └── reports/               # Generated visualisation charts (PNG)
└── GCP_SETUP.md               # Google Cloud setup instructions
```

---


## Requirements

- Python 3.10 or higher
- API keys for FRED and NewsAPI (Yahoo Finance and SEC EDGAR require no key)

---

## Setup

### Step 1 — Clone the repository
```bash
git clone https://github.com/Ramreddy2748/Data298A--Masters-Project.git
cd Data298A-Project
```

### Step 2 — Create and activate a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

```bash
venv\Scripts\activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
pip install scikit-learn jupyter ipykernel nbformat
```

### Step 4 — Set API keys

Create a `.env` file in the project root:
FRED_API_KEY=your_fred_api_key_here
NEWS_API_KEY=your_newsapi_key_here


Yahoo Finance and SEC EDGAR require no API key.

---

## Running the Pipeline

Run each step in order. Each step depends on the output of the previous one.

### Step 1 — Data ingestion (Bronze layer)

Collects raw data from all four sources and saves to `data/bronze/`.
```bash
python3 ingest.py
```

Expected output:
- `data/bronze/yahoo_TICKER_*.csv` — stock price history per ticker
- `data/bronze/edgar_TICKER_annual_financials.csv` — SEC annual filings
- `data/bronze/fred_macro_*.csv` — macroeconomic indicators
- `data/bronze/newsapi_headlines_raw.csv` — news headlines

FRED macro coverage includes fed funds, CPI, 10Y Treasury, unemployment, GDP
growth, 10Y-2Y yield spread, VIX, and WTI oil.

To run for specific tickers:
```bash
python3 ingest.py AAPL MSFT TSLA NVDA JPM
```

### Step 2 — Data cleaning (Silver layer)

Cleans and transforms Bronze data. Saves to `data/silver/`.
```bash
python3 clean.py
```

Expected output:
- `data/silver/silver_prices_TICKER.csv` — cleaned price data with engineered features
- `data/silver/silver_edgar_TICKER.csv` — cleaned financial statements
- `data/silver/silver_macro.csv` — cleaned macroeconomic data
- `data/silver/silver_news_sentiment.csv` — VADER fallback sentiment scores
- `data/silver_parquet/*.parquet` — parquet copies for analytics and BigQuery-ready workflows

### Step 3 — EDA and risk scoring (Gold layer)

Computes multi-dimensional risk scores and generates visualisation charts.
Saves to `data/gold/` and `data/reports/`.
```bash
python3 eda.py
```

Expected output:
- `data/gold/gold_risk_scores.csv` — risk scores per ticker (composite 1-10)
- `data/gold/gold_insights.csv` — auto-generated risk insights
- `data/reports/01_price_trends.png` through `data/reports/07_sentiment_trend.png`

### Step 4 — Train/val/test split

Splits the Gold dataset into train (70%), validation (15%), and test (15%) sets
using stratified sampling to preserve class balance.
```bash
python3 split.py
```

Expected output:
- `data/gold/split_train.csv` — 86 companies
- `data/gold/split_val.csv` — 18 companies
- `data/gold/split_test.csv` — 19 companies
- `data/reports/08_class_balance.png` — class balance chart
- `data/reports/09_sector_distribution.png` — sector distribution chart

### Step 5 — Agent critic verdict and PDF scorecard

Runs the fundamental, market/sentiment, macro, and critic layers for one ticker,
then saves an auditable JSON verdict and PDF scorecard with Policy A-H evidence.
```bash
python3 agents/verdict_report.py AAPL --company "Apple Inc." --sector "Information Technology"
```

Expected output:
- `data/verdicts/AAPL_risk_verdict.json` — full agent/critic response
- `data/verdicts/AAPL_risk_verdict.pdf` — PDF scorecard and Policy A-H evidence trail

To log lineage and monitoring metadata to MLflow when available, or to
`data/gold/monitoring_runs.jsonl` otherwise:
```bash
python3 agents/verdict_report.py AAPL \
  --company "Apple Inc." \
  --sector "Information Technology" \
  --log-monitoring
```

Optional Claude critic/orchestrator:

```env
CRITIC_LLM_ENABLED=1
CRITIC_PROVIDER=anthropic
ANTHROPIC_API_KEY=your_anthropic_key_here
CLAUDE_MODEL=claude-sonnet-5-5
```

With those settings, the critic asks Claude to compare the specialist agent
outputs, check contradictions, and return a strict JSON final verdict. If Claude
is not configured or fails, the project falls back to the weighted rule critic.

### Step 6 — Explicit debate state machine

Runs the same specialist agents through an enforced protocol:
collect evidence, critique contradictions, revise positions, then synthesize a
final verdict. Uses LangGraph when installed and a local state-machine fallback
otherwise.
```bash
python3 agents/debate_state_machine.py AAPL \
  --company "Apple Inc." \
  --sector "Information Technology" \
  --out data/verdicts/AAPL_debate_verdict.json \
  --log-monitoring
```

The debate output includes contradiction records, revision notes, human-review
flags, confidence, and the same Policy A-H evidence trail.

---

## Running the Large-Scale Pipeline (S&P 500 + NASDAQ-100)

To run the full pipeline across all sectors:
```bash
python3 pipeline_large_scale.py
```

To run specific sectors only:
```bash
python3 pipeline_large_scale.py --sectors "Information Technology" "Health Care"
```

To test with 10 companies per sector:
```bash
python3 pipeline_large_scale.py --test
```

To resume an interrupted run:
```bash
python3 pipeline_large_scale.py --resume
```

To upload outputs to Google Cloud Storage:
```bash
python3 pipeline_large_scale.py --gcs
```

---

## Running the Demo Notebook

Opens an end-to-end walkthrough of the pipeline with inline outputs and charts.
```bash
jupyter notebook demo_pipeline.ipynb
```

Or open `demo_pipeline.ipynb` directly in VS Code with the Jupyter extension installed.

---

## Running the Stock Risk App

The project now includes a production-style FastAPI layer plus a browser
dashboard. The API reads the Gold/Silver data artifacts, serves saved JSON/PDF
verdicts, generates new critic/debate verdicts on demand, and exposes monitoring
lineage records to the frontend.

Install the API server dependencies:
```bash
pip install -r requirements.txt
```

Run the app:
```bash
uvicorn src.api.server:app --reload --host 127.0.0.1 --port 8766
```

To enable the local fine-tuned Market/Volatility LoRA adapter, first place the
adapter files under `models/market_sentiment_lora/`, then install the optional
ML inference packages and start the API with the LoRA flag:

```bash
pip install torch transformers peft accelerate safetensors
MARKET_LORA_ENABLED=1 uvicorn src.api.server:app --reload --host 127.0.0.1 --port 8766
```

If the adapter is missing, dependencies are unavailable, or local inference is
too slow, the market agent automatically falls back to the deterministic
price and volatility rule path. News is scored separately by the Sentiment Agent.

The previous `market_sentiment_lora` adapter was trained with the old combined
schema. Regenerate the JSONL and retrain the adapter before treating its output
as a market-only model:

```bash
python3 agents/market/build_finetune_data.py
python3 agents/finetune_lora.py \
  --train-jsonl data/gold/market_sentiment_finetune_data.jsonl \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --output-dir models/market_volatility_lora
```

To train and enable the Fundamental Agent FinBERT classifier:

```bash
pip install torch transformers datasets scikit-learn accelerate safetensors
python3 agents/fundamental_finbert.py train \
  --train-jsonl data/gold/fundamental_finetune_data.jsonl \
  --output-dir models/fundamental_agent_finbert

FUNDAMENTAL_FINBERT_ENABLED=1 uvicorn src.api.server:app --reload --host 127.0.0.1 --port 8766
```

If `models/fundamental_agent_finbert/` is missing or inference fails, the
Fundamental Agent automatically falls back to the deterministic SEC-financials
logic.

To test the Market/Volatility LoRA adapter directly from VS Code or a terminal:

```bash
curl -X POST http://127.0.0.1:8766/api/agents/market-lora/predict \
  -H "Content-Type: application/json" \
  -d '{
    "ticker": "AAPL",
    "annualized_volatility": 0.28,
    "beta": 1.12,
    "max_drawdown": -0.17,
    "price_vs_52w_high_pct": -12.5,
    "ytd_return_pct": 8.2,
    "rolling_vol_30d": 0.28,
    "rolling_vol_60d": 0.24
  }'
```

The live market agent is Mistral 7B Instruct v0.3 with a QLoRA adapter, merged and
served from a Hugging Face Inference Endpoint (setup: `docs/HUGGINGFACE_RUNBOOK.md`).
Point the app at it in `.env`:

```env
MARKET_LORA_REMOTE_URL=https://<your-endpoint>.endpoints.huggingface.cloud
HF_TOKEN=<token with access to the endpoint>
MARKET_LORA_SCORE_SCHEME=v1
```

If the endpoint is asleep or unreachable, the market card falls back to the
past 60-day volatility percentile and says so.

## Evaluation and the self-improving critic

How the models were evaluated, where each risk score comes from, how LOW /
MODERATE / HIGH are assigned, and what the self-improving critic learned (with
the current critic vs v1 vs v2 comparison) are in section 27 of
`docs/END_TO_END_SYSTEM_DOCUMENTATION.md`.

Compatibility launcher:

```bash
python3 frontend/server.py 8766
```

Then open:
```text
http://127.0.0.1:8766
```

The app includes ticker search, risk filters, investment Q&A, direct verdict
generation, debate review, company comparison, price traces, agent scorecards,
Policy A-H evidence, contradiction/revision status, monitoring records, and
links to generated JSON/PDF artifacts.

Useful API endpoints:
- `GET /api/health` — app/data readiness
- `GET /api/companies` — Gold risk universe
- `GET /api/verdicts/AAPL` — saved verdict plus fallback risk answer
- `GET /api/companies/AAPL/feature-priority` — ranked evidence and freshness status
- `POST /api/verdict` — generate a critic or debate verdict
- `GET /api/monitoring?ticker=AAPL` — lineage records

---

## Configuration

All pipeline settings are in `config.py`:

| Setting | Default | Description |
|---|---|---|
| DEFAULT_TICKERS | AAPL, MSFT, TSLA, NVDA, JPM | Tickers for single-run mode |
| ZSCORE_THRESHOLD | 3.0 | Outlier capping threshold on daily returns |
| MAX_NAN_PCT_ROW | 0.20 | Drop rows with more than 20% missing values |
| FFILL_LIMIT | 2 | Forward-fill up to N consecutive NaN values |
| RISK_SCORE_LOW | 3.5 | Composite score threshold for LOW risk label |
| RISK_SCORE_HIGH | 6.0 | Composite score threshold for HIGH risk label |

---

## Data Pipeline Architecture
```text
Raw APIs
   |
   v
Bronze layer (data/bronze/)     -- raw data, no changes
   |
   v
Silver layer (data/silver/)     -- cleaned, normalised, feature-engineered
   |
   v
Gold layer (data/gold/)         -- risk scores, analytics-ready
   |
   v
Train / Val / Test splits       -- stratified by risk label
   |
   v
Model training and evaluation   -- FinBERT, Qwen / Phi-4-mini / Mistral LoRA compared; Mistral 7B in the app
```  

---

## Sentiment Agent

The dedicated Sentiment Agent reads NewsAPI headline rows from
`data/bronze/newsapi_headlines_raw.csv` and uses `ProsusAI/finbert` for
financial sentiment inference when headlines are available. It returns a
structured agent output with sentiment risk score, label, confidence, article
count, FinBERT positive/neutral/negative counts, top positive/negative headline
evidence, and fallback status.

Run it directly:
```bash
python3 agents/sentiment/finbert.py AAPL --company "Apple Inc." --pretty
```

Fallback behavior:
- `FINBERT_SENTIMENT_INFERENCE` when ticker-specific NewsAPI headlines are present and FinBERT loads.
- `VADER_BASELINE_FALLBACK` when FinBERT is unavailable but Silver sentiment exists.
- `NO_NEWS_FALLBACK` when no ticker-specific news coverage exists.

The critic/orchestrator consumes this output as a separate specialist agent
alongside Fundamental, Market/Volatility, Macro, and Critic outputs.

## Risk Score Dimensions

Each company receives four risk scores on a 1-10 scale:

| Dimension | Method | Data Source |
|---|---|---|
| Fundamental risk | P/E ratio + beta + max drawdown (weighted) | Yahoo Finance, SEC EDGAR |
| Volatility risk | Annualised standard deviation of daily returns | Yahoo Finance |
| Sentiment risk | FinBERT headline sentiment, with VADER fallback | NewsAPI |
| Macro risk | Fed Funds Rate severity + CPI z-score | FRED |
| Composite risk | 30% fundamental + 30% volatility + 20% sentiment + 20% macro | All sources |

Risk labels: HIGH (above 6.0) · MODERATE (3.5 to 6.0) · LOW (below 3.5)

---

## Current Dataset

- Companies: 519 in the current Gold master table
- Sectors: 11 GICS sectors
- Collection date: generated from the latest local pipeline run
- Gold master file: `data/gold/gold_risk_scores_ALL.csv`
- Model training files: `data/gold/fundamental_finetune_data.jsonl` and `data/gold/market_sentiment_finetune_data.jsonl`
- Train set: 86 companies
- Validation set: 18 companies
- Test set: 19 companies

## Feature Priority and Freshness

The feature-priority layer ranks evidence for Fundamental, Market, Sentiment,
and Macro agents using configured risk impact, feature importance, data quality,
and source freshness. It does not alter the specialist risk score; it identifies
which columns should receive attention first and makes stale evidence visible.

Run it after refreshing Silver/Gold data:

```bash
python3 agents/evaluation/feature_priority.py
```

Generated artifacts:

- `data/gold/feature_priority_scores.csv` — one auditable row per agent/ticker/feature.
- `data/gold/feature_priority_summary.csv` — top three features per agent and ticker.
- `data/gold/feature_freshness.csv` — freshness and missing-value status.
- `data/gold/feature_priority_report.md` — highest-priority evidence report.

---
