# Financial Risk Multi-Agent System

## End-to-End Technical Documentation

Project: Debate-Based Multi-Agent Reasoning for Financial Risk Modeling  
Repository: Data298A--Masters-Project  
Scope: current implementation from company-universe discovery and API extraction through preprocessing, feature engineering, model inference, debate, monitoring, reports, and the browser application.

This document describes what the repository actually does today. Optional model paths and every fallback path are called out explicitly.

---

## 1. System Purpose

The application answers questions such as:

- What is the financial status of Apple?
- Can I invest in Microsoft?
- Compare Apple and Amazon.

It produces research-oriented risk guidance, not guaranteed investment advice. Independent components analyze:

1. Fundamental risk: cash, debt, equity, revenue, profitability, and operating margin.
2. Market risk: price behavior, volatility, beta, drawdown, trend, and distance from the 52-week high.
3. News sentiment risk: recent financial headlines classified as positive, neutral, or negative.
4. Macro-economic risk: rates, inflation, employment, GDP, yield curve, VIX, and oil.
5. Critic/orchestrator reasoning: comparison, contradiction detection, synthesis, and human-review flags.
6. Self-improving critic: weights learned from what really happened to past predictions, gated and human-approved (section 27).

Section 27 answers the common questions: how the models were evaluated, where each risk score comes from, how LOW / MODERATE / HIGH are assigned, and what the self-improving critic does and whether it improved. Section 28 works every formula through on a real Apple run.

The final output contains a 1-10 score, LOW/MODERATE/HIGH label, confidence, evidence, risk drivers, offsets, provenance, freshness, and fallback disclosures.

---

## 2. End-to-End Architecture

~~~text
Company universe
      |
      v
Yahoo Finance + SEC EDGAR + FRED + NewsAPI
      |
      v
Bronze: immutable/raw source files
      |
      v
Silver: cleaned, standardized, feature-engineered files
      |
      v
Gold: analytics-ready features, scores, labels, insights, reports
      |
      +--> Fundamental Agent
      +--> Market + Volatility Agent
      +--> Sentiment Agent
      +--> Macro-Economic Agent
                     |
                     v
       Debate state machine: collect -> critique -> revise -> synthesize
                     |
                     v
       Critic: Claude when configured, weighted fallback otherwise
                     |
      +--------------+------------------+
      |              |                  |
   JSON verdict   PDF scorecard     monitoring lineage
      |
      v
FastAPI -> browser Risk Console
~~~

The project follows a medallion architecture. Raw data is kept separate from cleaned data and model-ready analytics so a result can be traced back to what was received and how it was transformed.

---

## 3. Technology Stack

| Area | Technology | Main location |
|---|---|---|
| Language | Python 3.10+ | backend, ingestion, agents, analytics |
| Data processing | pandas, NumPy, SciPy | data_preprocessing |
| HTTP | requests, urllib, retry adapters | ingestion and remote inference |
| Market data | yfinance / Yahoo Finance | data_preprocessing/ingest.py |
| Regulatory data | SEC EDGAR company facts API | data_preprocessing/ingest.py |
| Macro data | FRED API | data_preprocessing/ingest.py |
| News | NewsAPI and optional GDELT history | data_preprocessing |
| Sentiment baseline | VADER | data_preprocessing/clean.py |
| Fundamental model | fine-tuned ProsusAI/FinBERT | agents/fundamental/finbert.py |
| News model | ProsusAI/finbert | agents/sentiment/finbert.py |
| Market model | Qwen LoRA, local or remote Colab | agents/market and critic_agent.py |
| Macro model | Phi-4-mini LoRA Macro v2 | agents/macro/macro_v2 |
| Critic | Claude/Anthropic or OpenAI-compatible endpoint | agents/orchestrator/critic_agent.py |
| Workflow | LangGraph when installed; local equivalent otherwise | agents/orchestrator/debate_state_machine.py |
| Retrieval | curated JSONL rules and optional Chroma | data/rag and agents/shared |
| API | FastAPI and Uvicorn | src/api/server.py |
| Frontend | HTML, CSS, JavaScript, Chart.js | frontend |
| Monitoring | MLflow or local JSONL | agents/orchestrator/monitoring.py |
| Reports | matplotlib and PDF backend | data_preprocessing and verdict_report.py |
| Tests | Python unittest | tests |
| Cloud | Google Cloud Storage and optional BigQuery | config.py and pipeline_large_scale.py |

---

## 4. Configuration and Secrets

config.py defines:

- default example tickers;
- a one-year default date range;
- local Bronze, Silver, Parquet, Gold, reports, and verdict paths;
- GCS bucket and BigQuery table names;
- cleaning thresholds;
- risk-label thresholds;
- eight FRED series.

Secrets are loaded from environment variables or the project-root .env file. They must never be committed.

~~~text
FRED_API_KEY=...
NEWS_API_KEY=...
ANTHROPIC_API_KEY=...
CLAUDE_MODEL=...
CRITIC_LLM_ENABLED=1
MARKET_LORA_ENABLED=1
MARKET_LORA_REMOTE_URL=...
FUNDAMENTAL_FINBERT_ENABLED=1
FUNDAMENTAL_FINBERT_MODEL_DIR=models/fundamental_agent_finbert
SENTIMENT_FINBERT_MODEL=ProsusAI/finbert
~~~

The code checks environment variables first and can read .env as a fallback. Placeholder values such as YOUR_FRED_API_KEY_HERE are treated as missing.

Shared risk-label convention:

~~~text
score <= 3.5         LOW
3.5 < score <= 6.0   MODERATE
score > 6.0          HIGH
~~~

Scores are clamped to 1.0 through 10.0.

---

## 5. Company Universe

Main files:

- data_preprocessing/tickers.py
- root compatibility wrapper tickers.py
- data/gold/ticker_universe.csv

The universe builder:

1. Fetches the current S&P 500 table from Wikipedia.
2. Fetches the current NASDAQ-100 table from Wikipedia.
3. Normalizes symbols, including Yahoo-compatible hyphens.
4. Combines both lists.
5. Deduplicates by ticker.
6. Marks overlap as index BOTH.
7. Groups companies by sector.
8. Splits sectors into rate-limit-friendly batches.

Fallback order:

1. Live S&P 500 and NASDAQ-100 tables.
2. Hardcoded NASDAQ fallback list if its table cannot be parsed.
3. Cached data/gold/ticker_universe.csv if live fetching fails.
4. An empty result if no source or cache is available.

The exact company count changes as index membership changes. The cached universe is therefore an artifact of the run date, not a permanent list.

---

## 6. Bronze Layer: Data Extraction

Main files:

- data_preprocessing/ingest.py
- ingest.py compatibility wrapper
- data_preprocessing/pipeline_large_scale.py
- data_preprocessing/newsapi_only.py
- data_preprocessing/historical_news_backfill.py

A shared requests.Session uses connection pooling and retries for HTTP 429 and common 5xx errors. Each ticker and source is processed independently.

### 6.1 Yahoo Finance

For each ticker, the extractor:

1. requests daily OHLCV history for the configured date range;
2. removes timezone information from the date index;
3. adds the ticker;
4. reads current stock.info metadata;
5. attaches P/E, EPS, market cap, revenue, debt-to-equity, beta, 52-week high/low, sector, industry, and company name;
6. saves a ticker-specific CSV.

Output:

~~~text
data/bronze/yahoo_<TICKER>_<start>_to_<end>.csv
~~~

The stock.info values are current snapshots broadcast onto historical rows. They are not historical values for each trading date.

### 6.2 SEC EDGAR

For each ticker, the extractor:

1. downloads the SEC CIK map;
2. maps ticker to CIK;
3. requests SEC company facts;
4. selects annual facts across configured accounting concepts;
5. retains dates, form, filing metadata, units, and values;
6. saves raw long-form and annual financial files.

Outputs:

~~~text
data/bronze/edgar_<TICKER>_raw_long.csv
data/bronze/edgar_<TICKER>_annual_financials.csv
~~~

SEC requests use a delay to respect rate limits. Missing CIKs, timeouts, and malformed facts are logged per ticker.

### 6.3 FRED

The configured series are:

| Field | Series |
|---|---|
| fed_funds_rate | FEDFUNDS |
| cpi | CPIAUCSL |
| treasury_10y | GS10 |
| unemployment | UNRATE |
| gdp_growth | A191RL1Q225SBEA |
| yield_curve_10y2y | T10Y2Y |
| vix | VIXCLS |
| wti_oil | DCOILWTICO |

The API key is loaded from the environment or .env. Missing credentials skip FRED rather than stopping all other sources. A dated macro CSV is written to Bronze.

### 6.4 NewsAPI

NewsAPI retrieves recent headlines using ticker, company name, and financial-language terms such as earnings or revenue. Raw rows retain ticker, company, title, description, source, URL, and published timestamp.

Output:

~~~text
data/bronze/newsapi_headlines_raw.csv
~~~

The source handles invalid keys, free-tier date restrictions, and HTTP 429 quota responses. newsapi_only.py resumes from the existing raw file, skips completed tickers, saves partial results, and stops cleanly on quota exhaustion.

NewsAPI history is limited on free plans. historical_news_backfill.py can use GDELT to add older normalized headlines.

### 6.5 Optional cloud outputs

When Google credentials and packages are available:

- Bronze, Silver, and Gold files can be uploaded to GCS.
- Gold risk scores can be loaded into BigQuery.
- Local files remain available if cloud upload fails.

---

## 7. Silver Layer: Cleaning and Feature Engineering

Main files:

- data_preprocessing/clean.py
- clean.py compatibility wrapper
- data/silver
- data/silver_parquet

Bronze is never cleaned in place. Silver is a separate output layer.

### 7.1 Price cleaning

For every Yahoo price file, the cleaner:

1. standardizes names and dates;
2. forward-fills short gaps up to the configured limit;
3. drops rows with excessive missing numeric values;
4. calculates daily returns;
5. calculates rolling 30-day and 60-day volatility;
6. calculates moving averages and trend gaps;
7. calculates running-peak drawdown;
8. preserves beta, 52-week values, valuation, and company metadata;
9. caps extreme return outliers using the z-score threshold;
10. writes CSV and Parquet.

Typical outputs:

~~~text
data/silver/silver_prices_<TICKER>.csv
data/silver_parquet/silver_prices_<TICKER>.parquet
~~~

### 7.2 SEC cleaning

SEC annual records are standardized into fields used by the fundamental agent and retrieval index. Runtime helpers defensively normalize values that may be raw dollars or USD millions.

~~~text
data/silver/silver_edgar_<TICKER>.csv
data/silver_parquet/silver_edgar_<TICKER>.parquet
~~~

### 7.3 Macro cleaning

Macro observations are parsed, sorted, and aligned into:

~~~text
data/silver/silver_macro.csv
~~~

The macro agent reads the latest valid observations and derives CPI year-over-year change, yield-curve state, VIX context, and other features.

### 7.4 News cleaning

News cleaning:

1. removes blank titles;
2. deduplicates by URL;
3. parses mixed ISO8601 and timezone strings with UTC-aware conversion;
4. calculates VADER compound sentiment;
5. aggregates by ticker and date;
6. writes mean sentiment, standard deviation, and article count;
7. saves CSV and Parquet.

Outputs:

~~~text
data/silver/silver_news_sentiment.csv
data/silver_parquet/silver_news_sentiment.parquet
~~~

VADER is a preprocessing baseline. The runtime Sentiment Agent prefers FinBERT.

---

## 8. Gold Analytics and Risk Scoring

Main files:

- data_preprocessing/eda.py
- data_preprocessing/build_gold_from_silver.py
- data/gold/gold_risk_scores.csv
- data/gold/gold_risk_scores_ALL.csv
- data/gold/gold_insights.csv
- data/gold/gold_risk_full_*.csv

Gold is generated either by the full EDA stage or by rebuilding from existing Silver files. build_gold_from_silver.py does not call Yahoo, SEC, FRED, or NewsAPI; it recomputes analytics from data already present.

### 8.1 Market features

Gold contains features such as:

- latest close;
- return mean and standard deviation;
- annualized and rolling volatility;
- beta;
- maximum drawdown;
- distance from 52-week high;
- SMA/trend gaps;
- YTD return;
- price-row count;
- sector and company metadata.

### 8.2 Fundamental risk

The fundamental calculation derives:

- debt-to-cash;
- debt-to-equity;
- profit margin;
- operating margin.

The deterministic score uses four equally weighted pressure groups:

~~~text
debt-to-cash pressure       25%
debt-to-equity pressure     25%
profit-margin pressure      25%
operating-margin pressure   25%
~~~

Evidence rules explain leverage, cash coverage, profitability, and operating cushion.

### 8.3 Market risk

The deterministic market score uses:

~~~text
annualized volatility        up to 3 points
beta                         up to 2 points
maximum drawdown             up to 2 points
distance from 52-week high   up to 1 point
negative YTD return          up to 1 point
base                         1 point
~~~

Components are capped and combined into a 1-10 score. News is not scored here; it is handled by the dedicated Sentiment Agent.

### 8.4 Macro risk

The local macro score adds pressure for:

- high federal funds rate;
- CPI year-over-year inflation;
- high unemployment;
- negative GDP growth;
- high 10-year Treasury yield;
- inverted yield curve;
- elevated VIX;
- elevated oil.

Sector adjustments add rate pressure for Real Estate and Utilities, add growth/discount-rate pressure for Information Technology and Consumer Discretionary, and provide a defensive offset for Consumer Staples and Health Care.

### 8.5 Gold outputs

Gold stores features, component scores, composite score, label, dates, freshness fields, and generated explanations. EDA also produces price, volatility, returns, correlation, risk, macro, and sentiment reports in data/reports.

---

## 9. Feature Priority and Freshness

File: agents/evaluation/feature_priority.py

This layer ranks existing evidence fields for each ticker and agent. It combines financial importance, agent-specific rules, observed values, risk direction, and source age.

Outputs:

~~~text
data/gold/feature_priority_scores.csv
data/gold/feature_priority_summary.csv
data/gold/feature_freshness.csv
data/gold/feature_priority_report.md
~~~

Each row records the feature, source, source date, age, priority score, high-priority flag, and freshness status. The API exposes these records through:

~~~text
GET /api/companies/{ticker}/feature-priority
~~~

This layer ranks existing data; it does not invent a new financial measurement.

---

## 10. RAG and Retrieval

The project has a transparent curated RAG layer and an optional vector retrieval layer.

### 10.1 Curated financial-term RAG

Files:

~~~text
data/rag/financial_terms.jsonl
data/rag/agent_retrieval_config.json
data/rag/README.md
agents/shared/financial_rag.py
~~~

The JSONL contains definitions, formulas, thresholds, risk rules, agent scope, and evidence fields.

Retrieval logic:

1. tokenize query and term metadata;
2. match agent scope;
3. include configured required terms;
4. add points for required-term match, agent match, priority, and token overlap;
5. sort by score;
6. return the top terms;
7. format definitions and thresholds as prompt context.

critic_agent.py attaches the selected context to specialist outputs. It records source, status, term IDs, and text. RAG grounds explanations and feature priority; it does not directly replace a model score.

### 10.2 Optional Chroma index

agents/shared/retrieval.py can build:

~~~text
data/gold/vector_store/
~~~

Chunks are created from SEC filing rows, the latest price snapshot, recent price trend, and Silver news rows. Chroma retrieves the top-k ticker-specific evidence chunks by embedding similarity. Silver remains the source of truth and the vector store is rebuildable.

---

## 11. Specialist Agents

All specialists return structured output with agent, ticker, score, label, confidence, claim type, evidence, positive signals, and negative signals.

### 11.1 Fundamental Agent

Files: agents/orchestrator/critic_agent.py and agents/fundamental/finbert.py

Input: latest data/silver/silver_edgar_<TICKER>.csv row.

Primary model: locally saved fine-tuned ProsusAI/FinBERT sequence classifier when enabled.

Fallback: deterministic leverage/profitability calculation.

FinBERT input text contains company, filing period, cash, long-term debt, net income, operating income, revenue, and equity. The classifier predicts LOW, MODERATE, or HIGH. Confidence is converted to a score in the predicted label band. The output also includes raw class probabilities and independently calculated financial signals.

Enable it with:

~~~text
FUNDAMENTAL_FINBERT_ENABLED=1
~~~

Missing model files, missing dependencies, or inference errors return the deterministic result. Missing SEC data returns a moderate low-confidence fallback.

### 11.2 Market + Volatility Agent

Files: agents/orchestrator/critic_agent.py, agents/market/prompt.py, agents/market/remote_client.py, agents/market/live_scoring.py, agents/market/labels.py.

Input: point-in-time Silver Yahoo prices (only rows on or before the as-of date).

Primary model: Mistral 7B Instruct v0.3 fine-tuned with QLoRA, merged and served from a Hugging Face Inference Endpoint (MARKET_LORA_REMOTE_URL, authenticated with HF_TOKEN). The endpoint scales to zero after 10 idle minutes; the first call after that waits for it to wake.

Fallback: the past 60-day volatility percentile (the best non-LLM baseline in data/reports/market_model_comparison.md).

The prompt (agents/market/prompt.py, version market_pit_v1) is identical in training, evaluation and the app. It contains annualized volatility, beta, maximum drawdown, price versus 52-week high, SMA-50 gap, YTD return and rolling volatility. The model answers {"market_risk_score", "market_risk_label"}. If the answer is cut off by the token budget, the parser still reads those two fields from the text.

How the card score is built (agents/market/live_scoring.py):

1. The model's 1-10 score is converted back to a percentile with the exact inverse of the scale it was trained on (MARKET_LORA_SCORE_SCHEME=v1).
2. The company's past 60-day volatility is ranked among the training companies on the same date (the baseline percentile).
3. If the two percentiles differ by more than 0.30 (a whole LOW or HIGH band), they are blended and confidence is lowered.
4. Label by Fama-French 30/40/30 on the percentile; score = 1 + 9 x percentile.

claim_type is LORA_MODEL_INFERENCE when Mistral answered and MARKET_VOLATILITY_PERCENTILE when the fallback was used. The Market Agent does not consume headline text.

### 11.3 Sentiment Agent

File: agents/sentiment/finbert.py

Input: raw NewsAPI rows and Silver VADER aggregates.

Primary model: ProsusAI/finbert.

Fallbacks: VADER, then no-news fallback.

Headline selection uses exact ticker matching, company-name matching from Silver metadata, and a financial-language relevance gate. FinBERT predicts positive, neutral, or negative for each selected headline.

~~~text
sentiment_value = +1 positive
                   0 neutral
                  -1 negative

risk_score = 5 - 3 * average_sentiment
             + 2 * negative_headline_fraction
~~~

The output includes article count, sentiment mix, average sentiment, confidence, and top positive and negative headlines.

If FinBERT cannot load but VADER rows exist, VADER is used. If no raw or Silver news exists, the result is NO_NEWS_FALLBACK with low confidence and an explicit coverage warning.

### 11.4 Macro-Economic Agent

Files: agents/macro/agent.py and agents/macro/macro_v2.

Input: Silver FRED data plus company sector.

Primary path: Macro v2 sector forecast when its snapshot is available.

Other path: legacy DeepSeek reasoning when configured.

Fallback: local FRED rules.

Macro v2 maps a company sector to a sector ETF, uses macro indicators and sector sensitivities, and forecasts future annualized volatility. It is a sector systematic-risk signal, not a complete company-specific stock picker.

If the model or snapshot is unavailable, local rules use FRED indicators and sector sensitivity. Missing macro data returns a low-confidence fallback instead of stopping the verdict.

### 11.5 Critic / Orchestrator

File: agents/orchestrator/critic_agent.py

Primary model: Claude/Anthropic or an OpenAI-compatible endpoint when enabled.

Fallback: weighted critic.

Default weights:

~~~text
Fundamental Agent             0.35
Market + Volatility Agent    0.25
Sentiment Agent               0.15
Macro-Economic Agent          0.25
~~~

The weighted critic calculates a weighted mean, derives the final label, collects negative and positive signals, and marks disagreement when labels differ. Confidence is lowered for disagreement.

Claude is called only when the critic feature is enabled and a supported key/provider is configured. The prompt requests strict JSON with final score, label, confidence, disagreement, review flag, scorecard, drivers, offsets, and decision. Failed or invalid Claude output falls back to the weighted critic and preserves the error.

Final label: LOW at score 3.5 or below, MODERATE up to 6.0, HIGH above 6.0.

A learned alternative to these fixed weights, the self-improving critic, is described in section 27. The app shows both side by side.

---

## 12. Debate State Machine

File: agents/orchestrator/debate_state_machine.py

Workflow:

~~~text
collect_agent_positions
        -> critique_contradictions
        -> revise_positions when needed
        -> critique_contradictions again
        -> synthesize_verdict
~~~

Collection runs Fundamental, Market, Sentiment, and Macro for one ticker.

Contradictions are recorded when:

- labels differ;
- score spread is at least two points;
- confidence is low;
- a fallback claim type was used.

LOW versus HIGH disagreement is high severity.

For revision, each output's support strength uses evidence count and confidence. Weakly supported scores move 25% toward the peer median. The original score is stored as pre_revision_score and a revision note records the calculation.

High-severity contradictions cap final confidence at 0.55 and set requires_human_review=true.

LangGraph is used when installed. If missing, the same ordered protocol executes through the local fallback implementation.

---

## 13. Policy A-H Evidence

agents/orchestrator/policy_evidence.py creates:

| Policy | Check |
|---|---|
| A | Data provenance and captured specialist outputs |
| B | Data freshness and as-of dates |
| C | Fundamental evidence |
| D | Market volatility evidence |
| E | News sentiment evidence |
| F | Macro evidence |
| G | Agent disagreement review |
| H | Confidence and fallback disclosure |

Each check is PASS, WARN, or REVIEW with evidence text. The trail appears in JSON, PDF, and the frontend.

---

## 14. Natural-Language Chatbot

Route: POST /api/chat.

The API normalizes the ticker, resolves company and sector from Gold, and classifies the query into:

- fundamental;
- market;
- sentiment;
- macro;
- investment.

Specialist keywords are checked before broad investment words. This keeps “financial risk of Apple” focused on fundamentals even though it contains the word risk.

Focused questions run only the relevant specialist and return a focused summary. Investment questions run all four specialists and the critic. Each chat request is written to a local candidate JSONL file with query, intent, agents run, outputs, answer, and human-review status.

Route POST /api/chat/feedback stores a rating and correction for future evaluation and training-data curation.

---

## 15. Company Comparison

Routes:

~~~text
GET  /api/compare?tickers=AAPL,AMZN
POST /api/compare
~~~

A POST request can set run_debate=true. The API then:

1. normalizes and deduplicates both tickers;
2. resolves each company independently;
3. runs a separate debate for each ticker;
4. saves each debate artifact;
5. logs each run;
6. returns both final outputs for comparison.

The comparison is independent of the ticker previously selected in the browser.

---

## 16. FastAPI Backend

File: src/api/server.py

| Route | Purpose |
|---|---|
| GET / | redirect to frontend |
| GET /api/health | data and company-count health check |
| GET /api/models/training | training curves and model registry |
| POST /api/agents/market-lora/predict | direct market model test |
| POST /api/chat | natural-language answer |
| POST /api/chat/feedback | save human feedback |
| GET /api/companies | Gold-backed company list |
| GET /api/companies/{ticker} | company metadata |
| GET /api/companies/{ticker}/prices | chart price data |
| GET /api/companies/{ticker}/feature-priority | priority/freshness |
| GET /api/verdicts/{ticker} | saved verdict or Gold fallback |
| POST /api/verdict | critic/debate generation |
| GET /api/monitoring | monitoring records |
| GET /api/artifacts/{ticker}/pdf | PDF download |
| GET /docs | Swagger/OpenAPI documentation |

The API reads saved verdicts first. If no JSON or debate verdict exists, it returns a Gold-backed fallback and labels the active type as fallback. The local data directory is mounted for reports and saved artifacts.

---

## 17. Frontend Risk Console

Files:

- frontend/index.html
- frontend/app.js
- frontend/styles.css
- frontend/vendor/chart.umd.min.js

The dashboard provides:

- ticker/company search;
- All, High, Moderate, and Low filters;
- company cards;
- natural-language investment question;
- focused Ask action;
- full-agent verdict;
- debate review;
- agent scorecards;
- risk drivers and offsets;
- price/risk trace chart;
- final verdict and contradiction state;
- company comparison;
- Policy A-H evidence;
- feature priority and freshness;
- monitoring lineage;
- model-training curves;
- JSON/PDF artifact links.

The typed company is resolved before an action runs so a stale selected card cannot silently replace the user's ticker. Loading, disabled, and error states are shown in the UI.

---

## 18. Verdict and Analytics Artifacts

verdict_report.py writes:

~~~text
data/verdicts/<TICKER>_risk_verdict.json
data/verdicts/<TICKER>_risk_verdict.pdf
~~~

The JSON stores agent outputs, critic output, contradictions, confidence, evidence, and Policy A-H checks. The PDF contains a human-readable scorecard and policy evidence pages. A plain PDF writer is available when matplotlib is unavailable.

EDA creates numbered PNG reports in data/reports, including:

1. price trends;
2. volatility;
3. return distributions;
4. correlation matrix;
5. risk scores;
6. macro overlays;
7. sentiment trend.

Training and model-comparison helpers can add training-loss and model-metric charts.

---

## 19. Monitoring and Lineage

File: agents/orchestrator/monitoring.py

Each logged run records:

- timestamp;
- run type and ticker;
- final score and label;
- confidence;
- human-review flag;
- contradiction count;
- agent count;
- minimum and maximum specialist scores;
- Policy A-H statuses.

With MLflow installed, runs are logged under the financial-risk-multi-agent experiment with parameters, metrics, and artifacts. Without MLflow, records are appended to:

~~~text
data/gold/monitoring_runs.jsonl
~~~

This keeps local development auditable without requiring an MLflow server.

---

## 20. Training and Evaluation

### Fundamental FinBERT

agents/fundamental/finbert.py reads JSONL chat examples, converts SEC metrics into financial text, performs a grouped train/validation split, and trains a Hugging Face sequence classifier. Evaluation computes accuracy and macro F1. The best checkpoint is selected by validation macro F1 and saved with tokenizer and training_metrics.json.

### Market LoRA (Mistral 7B, with Qwen 1.5B and Phi-4-mini compared)

Three adapters were trained on the same point-in-time prompts (data/eval/market_forward/train.jsonl) and compared on the same held-out test companies; see section 27.1. Because the models are generative rather than native classifiers, training loss alone is not accuracy: evaluate_lora.py runs the test prompts, parses the generated JSON and computes accuracy, macro F1, percentile error and Spearman correlation.

The live app uses Mistral 7B through a Hugging Face Inference Endpoint (docs/HUGGINGFACE_RUNBOOK.md). If the endpoint is unavailable, the market card falls back to the past-volatility percentile.

### Macro v2

agents/macro/macro_v2 contains point-in-time panel creation, ETF sensitivities, labels, model configuration, inference code, metrics, and training logs. It forecasts sector-level forward volatility.

### Training dashboard

The API reads trainer state and metrics when available. For rule-based or API-only components, it explicitly reports that no local training loss curve exists.

---

## 21. Runtime Sequence: “Can I Invest in AAPL?”

1. Browser sends ticker and question to the API.
2. API normalizes AAPL and resolves company/sector from Gold.
3. Query is classified as investment intent.
4. API loads SEC Silver, Yahoo Silver, news, Silver sentiment, and macro inputs.
5. Fundamental FinBERT runs when enabled; otherwise fundamental rules run.
6. Market Mistral LoRA is called on the Hugging Face endpoint; the past-volatility percentile is used if it is unavailable.
7. Sentiment filters relevant headlines and runs ProsusAI/FinBERT.
8. VADER is used if FinBERT is unavailable; no-news fallback is used if coverage is absent.
9. Macro v2 runs when its snapshot exists; local FRED rules run otherwise.
10. Curated RAG retrieves prioritized financial definitions and thresholds.
11. Debate collects all four specialist outputs.
12. Contradictions are checked.
13. Weakly supported outputs receive one revision pass toward the peer median.
14. Claude synthesizes when configured; weighted critic synthesizes otherwise.
15. High-severity disagreement forces human review.
16. Policy A-H evidence is attached.
17. JSON is returned to the browser.
18. JSON/PDF and monitoring artifacts can be saved.
19. Frontend renders score, label, confidence, evidence, drivers, offsets, chart, and review state.

---

## 22. Reproducible Commands

~~~bash
cd /Users/varunreddyseelam/Documents/Data298A--Masters-Project
source .venv/bin/activate
python -m unittest discover -s tests -q
~~~

Small pipeline run:

~~~bash
python ingest.py AAPL MSFT NVDA
python clean.py
python eda.py
~~~

Gold rebuild without external APIs:

~~~bash
python data_preprocessing/build_gold_from_silver.py
python -m data_preprocessing.eda
~~~

One verdict:

~~~bash
python agents/verdict_report.py AAPL \
  --company "Apple Inc." \
  --sector "Information Technology" \
  --log-monitoring
~~~

Explicit debate:

~~~bash
python agents/debate_state_machine.py AAPL \
  --company "Apple Inc." \
  --sector "Information Technology" \
  --out data/verdicts/AAPL_debate_verdict.json \
  --log-monitoring
~~~

Start the application:

~~~bash
uvicorn src.api.server:app --host 127.0.0.1 --port 8766
~~~

Open:

~~~text
http://127.0.0.1:8766/frontend/index.html
http://127.0.0.1:8766/docs
~~~

News-only refresh:

~~~bash
python data_preprocessing/newsapi_only.py \
  --tickers AAPL MSFT \
  --days 3 \
  --page-size 10 \
  --sleep 5 \
  --clean
~~~

Optional Chroma index:

~~~bash
python agents/retrieval.py --build-all
python agents/retrieval.py AAPL --query "debt and leverage risk"
~~~

---

## 23. Failure and Fallback Matrix

| Failure | Result |
|---|---|
| Yahoo has no rows | skip ticker or return unavailable market output |
| SEC CIK/facts unavailable | low-confidence fundamental fallback |
| FRED key/data missing | local macro fallback or unavailable macro output |
| NewsAPI key invalid | other sources continue; news coverage warning |
| NewsAPI 429 | partial raw data saved and run stops cleanly |
| No relevant headlines | NO_NEWS_FALLBACK |
| Sentiment FinBERT unavailable | VADER baseline |
| Fundamental FinBERT unavailable | deterministic fundamental score |
| Market Hugging Face endpoint offline or asleep | past-volatility percentile score with reason |
| Mistral answer unreadable | past-volatility percentile score with reason |
| Macro v2 unavailable | local FRED rules |
| Claude unavailable | weighted critic |
| LangGraph unavailable | equivalent local state machine |
| MLflow unavailable | local JSONL monitoring |
| Matplotlib unavailable | plain PDF writer |
| Saved verdict absent | Gold-backed API fallback |

The claim_type and evidence fields disclose whether an output is model inference, derived estimate, rule estimate, or fallback.

---

## 24. Current Limitations

1. News coverage depends on provider quota and is thinner than price or SEC coverage.
2. Yahoo stock.info fundamentals on historical rows are current snapshots, not point-in-time history.
3. The market LoRA is generative JSON and requires a separate label evaluation (section 27.1). Mistral ranks companies best but its raw scores sit on the wrong scale, which is why the card blends it with the past-volatility percentile.
4. Macro v2 is a sector systematic-risk forecast, not a full company-specific model.
5. Curated RAG is a transparent definitions/rules layer, not a substitute for validated financial literature.
6. Scores are analytical signals, not personal financial advice.
7. Providers can revise or delay observations even when an as-of date exists.
8. Local model loading can be slow on CPU/MPS; the remote market endpoint takes 1-4 minutes to wake after scaling to zero.
9. The self-improving critic is judged on 60-day price risk, so it learns to trust almost only the market agent (section 27.5). It does not show that fundamental or sentiment analysis is useless for longer-horizon risk.

---

## 25. File Map

~~~text
config.py                                  configuration and paths
data_preprocessing/tickers.py              company universe
data_preprocessing/ingest.py               Yahoo, SEC, FRED, NewsAPI
data_preprocessing/clean.py                Bronze -> Silver
data_preprocessing/eda.py                  Silver -> Gold and charts
data_preprocessing/build_gold_from_silver.py Silver-only Gold rebuild
data_preprocessing/pipeline_large_scale.py sector batches and cloud load

agents/fundamental/finbert.py              Fundamental FinBERT train/inference
agents/fundamental/rule_based.py           Fundamental deterministic logic
agents/market/rule_based.py                Market deterministic logic
agents/market/prompt.py                    one market prompt for train/eval/app
agents/market/remote_client.py             Hugging Face endpoint client and parser
agents/market/live_scoring.py              market card percentile, blend, label
agents/market/labels.py                    Fama-French 30/40/30 label scheme
agents/market/finetune_lora.py             Market LoRA training
agents/market/train_mistral_7b.py          Mistral 7B QLoRA training
agents/market/evaluate_lora.py             Market LoRA evaluation

agents/evaluation/holdout.py               fixed train/val/test company split
agents/learning/ledger.py                  self-improving: past predictions + outcomes
agents/learning/market_mistral.py          self-improving: Mistral market column
agents/learning/policy.py                  self-improving: learn, gate, promote
agents/sentiment/finbert.py                News FinBERT agent
agents/macro/agent.py                      Macro runtime adapter
agents/macro/macro_v2/                     Macro v2 model and artifacts

agents/shared/financial_rag.py             curated financial retrieval
agents/shared/retrieval.py                 optional Chroma retrieval
agents/evaluation/feature_priority.py      priority and freshness

agents/orchestrator/critic_agent.py        agents, critic, Claude/fallback
agents/orchestrator/debate_state_machine.py explicit debate
agents/orchestrator/policy_evidence.py     Policy A-H
agents/orchestrator/monitoring.py          MLflow/local lineage
agents/orchestrator/verdict_report.py      JSON/PDF scorecards

src/api/server.py                          FastAPI backend
frontend/index.html                        dashboard markup
frontend/app.js                            frontend state and API calls
frontend/styles.css                        dashboard styling
tests/                                     contract and priority tests
~~~

---

## 26. How to Read a Result

1. Confirm ticker and as-of dates.
2. Read final score and label.
3. Check confidence and human-review state.
4. Inspect each specialist scorecard.
5. Read claim_type to distinguish model inference from fallback.
6. Trace evidence to Silver, Gold, or headline records.
7. Review RAG terms and thresholds.
8. Read Policy A-H statuses.
9. Use JSON, PDF, MLflow, or JSONL records to reproduce the run.

The central engineering principle is traceability: every result remains connected to its source data, transformation, model or rule, evidence, confidence, freshness, and fallback path.

---

## 27. Evaluation, Risk Scores, Labels and the Self-Improving Critic

This section answers the questions most often asked about the results.

### 27.1 How were the models evaluated?

**One fixed split for everything.** Companies are split once into train / validation / test (70 / 15 / 15, seed 42, stratified by sector and market label; data/eval/holdout_split.csv, fingerprint 94f2aef15b1a15c1). A company is in exactly one split, so no model is ever tested on a company it was trained on. Models train only on train, tune only on validation, and are reported only on test.

**Point in time.** Every input is built from data dated on or before the as-of date: prices, news published_at, SEC filed dates, and macro forecasts. Nothing from the future leaks into an input.

**Ground truth comes from what really happened.** Market risk is judged by the company's realized volatility over the next 60 trading days. The market test set is held out by company and by time.

**Metrics**

| Metric | What it tells you |
|---|---|
| Accuracy | share of LOW / MODERATE / HIGH labels that match the truth |
| Macro F1 | accuracy that counts each label equally, so a model cannot score well by always saying MODERATE |
| Spearman ρ | how well the model orders companies from safest to riskiest (1.0 is perfect) |
| Percentile MAE | average distance, in percentile points, between predicted and real risk rank |
| Valid output | share of generative answers that could be parsed |

95% intervals are computed by bootstrap: companies are resampled 1,000 times.

**Market models, 75 test companies** (data/reports/market_model_comparison.md):

| Model | Accuracy | Macro F1 | Spearman ρ | Percentile MAE |
|---|---:|---:|---:|---:|
| Always MODERATE (floor) | 0.320 | 0.162 | — | 27.0 |
| Rule baseline | 0.707 | 0.710 | 0.841 | 12.8 |
| Past 60-day volatility | 0.733 | 0.734 | 0.900 | 10.1 |
| Qwen 1.5B QLoRA | 0.733 | 0.729 | 0.889 | 13.0 |
| Phi-4-mini QLoRA | 0.760 | 0.760 | 0.887 | 13.5 |
| **Mistral 7B QLoRA (used in app)** | 0.595 | 0.561 | **0.924** | 14.9 |

Mistral ranks companies best but its raw scores sit on the wrong scale, so its labels on their own are worse. The app therefore converts its score to a percentile and blends it with past volatility when the two disagree by a whole band (section 11.2).

**Other agents**

| Agent | Model | How it was evaluated | Result |
|---|---|---|---|
| Fundamental | fine-tuned FinBERT (models/fundamental_agent_finbert) | grouped train/validation split of SEC-metric texts | accuracy 0.573, macro F1 0.405 (validation) |
| Macro | Phi-4-mini LoRA, sector forecast (agents/macro/macro_v2) | held out by time: train to 2018, validate to 2021, test 2022-2024, plus rows after the cutoff | test Spearman 0.78, macro F1 0.60; after-cutoff Spearman 0.43 |
| Sentiment | ProsusAI/finbert, pretrained, not fine-tuned | no labeled headline test set exists | measured only indirectly, through the ledger in 27.5 |
| Critic | weighted formula + Claude debate | against real 60-day outcomes in the ledger | section 27.6 |

### 27.2 Where does each risk score come from?

Every agent returns a score from 1 (lowest risk) to 10 (highest risk).

| Agent | How the 1-10 score is produced |
|---|---|
| Market | Mistral's score → percentile (inverse of its training scale), blended with the past-volatility percentile if they differ by more than 0.30; score = 1 + 9 x percentile |
| Fundamental | FinBERT predicts LOW / MODERATE / HIGH with a confidence; the score is placed inside that label's band: LOW 2.0-3.5, MODERATE 4.25-6.0, HIGH 6.25-8.75 |
| Sentiment | each relevant headline is +1 positive, 0 neutral, -1 negative; score = 5 - 3 x average sentiment + 2 x share of negative headlines |
| Macro | Phi-4-mini forecasts the sector ETF's volatility over the next 60 trading days; that forecast is turned into the macro score |
| Critic (current) | Bates–Granger weighted average (Fundamental 0.23, Market 0.45, Sentiment 0.17, Macro 0.15), ranked against training companies and labelled 30/40/30; the Claude critic may move it by at most 1.0 point (section 27.14). Until 2026-12-04: hand weights 0.35 / 0.25 / 0.15 / 0.25 with 3.5 / 6.0 cut-offs |
| Self-improving critic | each agent's score is calibrated to a real-risk percentile, then combined with learned weights (27.4); score = 1 + 9 x percentile |

### 27.3 How are LOW, MODERATE and HIGH assigned?

There are two rules in the system.

**Rule A: percentile rule (Fama-French 30/40/30).** Used by the market agent, the current critic (since 2026-12-04) and the self-improving critic. Companies are ranked against the training companies on the same date:

| Label | Percentile | Score |
|---|---|---|
| LOW | bottom 30% | up to 3.7 |
| MODERATE | middle 40% | 3.7 to 7.3 |
| HIGH | top 30% | above 7.3 |

This follows Fama & French (1993). Quantiles are used because forward volatility has no natural three clusters, so fixed volatility cut-offs would be arbitrary.

**Rule B: fixed score cut-offs.** Used by the sentiment and macro agents' fallback paths only (and, until 2026-12-04, by the current critic and every agent label; see 27.15):

| Label | Score |
|---|---|
| LOW | 3.5 or below |
| MODERATE | above 3.5 up to 6.0 |
| HIGH | above 6.0 |

Fundamental FinBERT predicts the label directly, as a classifier. The macro model's labels come from terciles of the training period's forward volatility (agents/macro/macro_v2/label_thresholds.json).

The ground-truth label used for evaluation is always Rule A, applied to what really happened.

### 27.4 What does the self-improving critic do?

The current critic combines the four agents with one fixed weight per agent: chosen by hand until 2026-12-04, now set by each agent's past accuracy (Bates–Granger, section 27.14). The self-improving critic learns the weights from evidence instead: it looks back at what each agent said in the past and what actually happened to each stock afterwards.

**Step 1: the ledger** (agents/learning/ledger.py → data/learning/ledger.csv). Each row is one company on one past date, 2,512 rows in total. A row holds:
- the four agents' scores as they would have been on that date, using point-in-time data only;
- what happened over the next 60 trading days: realized volatility and maximum drawdown.

The truth is the percentile of (volatility percentile + drawdown percentile) / 2, labelled with Rule A.

| Dates | Use |
|---|---|
| 2026-01-15, 2026-02-13, 2026-03-16, 2026-04-09 | learning |
| 2026-07-09 | final test only, never used for learning |

**Step 2: learn** (agents/learning/policy.py) on training companies only:
1. Calibration: for each agent, a monotone (isotonic) curve maps its 1-10 score to real-risk percentile. A higher score can never mean lower risk, and an agent with no signal becomes a flat line.
2. Weights: non-negative weights that sum to 1 are chosen to best predict the real outcome. Shrinkage toward the current weights is picked by 5-fold cross-validation grouped by company.
3. Label: Rule A on the combined prediction.
4. Review flag: the 20% of cases where the policy was least often right during training are flagged for human review. Cases where fewer than 3 agents scored are flagged too.

**Step 3: gate** (validation companies only). The candidate passes only if:
- the 95% bootstrap interval of its Spearman gain over the current critic is above 0, and
- its macro F1 does not drop by more than 0.02.

**Step 4: human approval.** Passing the gate only makes a policy a *candidate*. A person must run `promote` to make it active. Every promoted version is saved in data/learning/policies/history/, and `rollback` restores the previous one.

**Market input: v1 and v2.**
- v1 learned from the past-volatility percentile in the market column.
- The app's market card is Mistral, so for v2 the market column was rebuilt from the Mistral endpoint (agents/learning/market_mistral.py, 2,512 calls cached in data/learning/mistral_market_cache.jsonl; 26 rows had no usable answer). v2 is computed exactly as the card computes it.

Each policy records which market input it was learned on, and the app feeds it the same input.

### 27.5 Why does the learned critic trust the market agent almost entirely?

**Each agent evaluated alone, against the same truth.** Every agent is scored on the same company-dates, against the same real outcome (60-day volatility + drawdown percentile, labelled 30/40/30), with the same metrics. That makes the four agents directly comparable. Formulas are in 28.9.

**Summary: final test, 75 companies.** These are the test companies of the fixed split (15% of the universe), scored on 2026-07-09 with data up to that date only. Each is compared with what really happened over the next 60 trading days. None of them was used for training or learning.

| Agent | Model (LLM) | Ranking (Spearman ρ, higher is better) | Rank error (pts, lower is better) | Label accuracy |
|---|---|---:|---:|---:|
| Market | Mistral 7B Instruct v0.3 + QLoRA (Hugging Face endpoint) | **0.82** | **13.6** | **0.67** |
| Macro | Phi-4-mini-instruct + LoRA (sector volatility forecast) | 0.44 | 23.4 | 0.51 |
| Fundamental | FinBERT fine-tuned on SEC financials | 0.07 | 31.5 | 0.36 |
| Sentiment | ProsusAI/FinBERT (pretrained, on news headlines) | −0.14 | 36.0 | 0.28 |

Label accuracy here is rank-label accuracy: each agent is labelled by its own ranking (bottom 30% LOW, top 30% HIGH), so differences in the agents' own cut-offs do not affect the comparison. The full tables below add validation, the agents' own-label accuracy, macro F1 and coverage.

| Metric | What it measures | Fair across agents because |
|---|---|---|
| Spearman ρ | ranks companies safest → riskiest correctly | uses only the order of scores, so each agent's scale does not matter |
| Rank MAE (pts) | average gap between the agent's rank and the true rank | same reason |
| Rank-label accuracy | label each agent by its own rank (bottom 30% LOW, top 30% HIGH), then compare with the true label | removes the effect of each agent's own cut-offs |
| Own-label accuracy / macro F1 | the agent's own LOW / MODERATE / HIGH vs the truth | shows what the agent's card would get right |
| Coverage | share of rows where the agent produced a score | — |

Validation (320 company-dates on the learning dates):

| Agent | Model (LLM) | Spearman ρ | Rank MAE | Rank-label acc. | Own-label acc. | Macro F1 | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| Market | Mistral 7B Instruct v0.3 + QLoRA (Hugging Face endpoint) | **0.78** | **14.7** | 0.64 | 0.66 | 0.65 | 99% |
| Macro | Phi-4-mini-instruct + LoRA (sector volatility forecast) | 0.25 | 27.6 | 0.43 | 0.39 | 0.31 | 100% |
| Sentiment | ProsusAI/FinBERT (pretrained, on news headlines) | 0.06 | 32.8 | 0.34 | 0.36 | 0.29 | 100% |
| Fundamental | FinBERT fine-tuned on SEC financials (models/fundamental_agent_finbert) | 0.04 | 31.7 | 0.38 | 0.33 | 0.24 | 100% |

Final test (75 companies at 2026-07-09, never used for learning):

| Agent | Model (LLM) | Spearman ρ | Rank MAE | Rank-label acc. | Own-label acc. | Macro F1 | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| Market | Mistral 7B Instruct v0.3 + QLoRA (Hugging Face endpoint) | **0.82** | **13.6** | **0.67** | 0.57 | 0.56 | 96% |
| Macro | Phi-4-mini-instruct + LoRA (sector volatility forecast) | 0.44 | 23.4 | 0.51 | 0.39 | 0.35 | 100% |
| Sentiment | ProsusAI/FinBERT (pretrained, on news headlines) | -0.14 | 36.0 | 0.28 | 0.40 | 0.21 | 100% |
| Fundamental | FinBERT fine-tuned on SEC financials (models/fundamental_agent_finbert) | 0.07 | 31.5 | 0.36 | 0.44 | 0.28 | 100% |

Every score is a model output: fundamental 2,486 / 2,512 FinBERT (26 fallbacks), sentiment 2,510 FinBERT (2 with no news), macro 2,512 Phi-4-mini.

The learner keeps what predicts the outcome. The outcome is 60-day price risk, and recent volatility is a strong predictor of near-term volatility (Andersen et al. 2003). So both v1 and v2 put about 99% of the weight on market.

This is a finding about the target, not proof that the other agents are useless:
- **Fundamental** (debt, margins) concerns risks that play out over quarters or years.
- **Sentiment** reacts to news events.
- **Macro** is a sector-level signal that moves many stocks together, so it separates companies poorly within one date.

A longer-horizon target, for example a 6-12 month drawdown, would be a fairer test for these agents.

### 27.6 Did it improve? Current critic vs v1 vs v2

All numbers compare against real outcomes. Validation has 320 company-dates and the final test has 75 companies at 2026-07-09.

| | Current critic | v1 self-improving | v2 self-improving |
|---|---|---|---|
| How agents are combined | fixed: Fund 35%, Market 25%, Sent 15%, Macro 25% | learned | learned |
| Learned weights | — | Market 99%, others ≈0-1% | Market 99%, others ≈0-1% |
| Market score it reads | agent card (Mistral) | past-volatility percentile | agent card (Mistral) |
| Needs Mistral at run time | yes, through the market card | no, prices only | yes; falls back to the volatility percentile |
| Ranking (Spearman), validation | 0.65 | 0.78 | 0.78 |
| Label accuracy, validation | 48% | 65% | 67% |
| Macro F1, validation | 0.41 | 0.66 | 0.67 |
| Ranking (Spearman), final test | 0.72 | 0.77 | 0.83 |
| Label accuracy, final test | 51% | 61% | 59% |
| Macro F1, final test | 0.38 | 0.63 | 0.58 |
| Gate | — | passed | passed |
| Status | used for the main verdict | retired (kept in history; `rollback` restores it) | **active**, approved 2026-12-04 |

**Reading the table**
- **Both learned policies clearly beat the fixed weights.** For v2 on validation, the Spearman gain is +0.13 with a 95% interval of [0.06, 0.20], and macro F1 rises by 0.26.
- **v1 and v2 are statistically equal.** With 75 test companies, a few points of difference is within noise. v2's advantage is that it learned from the same Mistral score the app displays.
- **Decision (2026-12-04): v2 was promoted to active.** The reasons: the walk-forward evidence in 27.9, and the fact that v2 reads the same Mistral score shown on the market agent card, so the app no longer needs a "learned on a different signal" note.
- **The gain holds over time.** In a walk-forward test over 6 later dates, learning only from the past each time, self-improving beat the fixed weights on every date: +0.15 Spearman, Diebold–Mariano p < 0.001. See section 27.9.

**Notes**
- The "current critic" column is the fixed-weight formula only. The Claude debate was not re-run on 2,512 rows because of cost.
- On v1's ledger, where the market column is the volatility percentile, the current critic scores 0.68 / 48% on validation.

### 27.7 How and when does the self-improving critic run?

**Live, every analysis.** The app scores the company with the four agents as usual. The `/api/self-improving/*` endpoints then apply the active policy to the same agent outputs. This is instant and needs no extra model calls beyond the agents themselves. The browser shows the current critic and the self-improving result side by side, with the learned weights, the market input used, and any review flag.

**Learning, on demand.** Learning is a batch job run by a person, not something that changes while the app is running. A new date becomes usable only after 60 trading days have passed, because the outcome must be known.

~~~bash
python3 -m agents.learning.ledger build                     # add past dates and outcomes (resumable)
python3 -m agents.learning.market_mistral fetch             # v2 only: ask Mistral for each row (cached)
python3 -m agents.learning.market_mistral build             # v2 only: writes ledger_mistral.csv
python3 -m agents.learning.policy learn --ledger data/learning/ledger_mistral.csv
python3 -m agents.learning.policy status
python3 -m agents.learning.policy promote --yes             # human decision
python3 -m agents.learning.policy rollback --yes            # undo
~~~

`learn` writes data/learning/policies/candidate.json and candidate_report.md. Nothing changes in the app until a person promotes the candidate.

### 27.8 All evaluation results in one place

There are two kinds of evaluation:

- **A. Model evaluation.** Each agent's model is tested on its own task and its own held-out data, during model development.
- **B. Common-outcome evaluation.** All agents and critics are tested on the same companies against the same real outcome: 60-day volatility + drawdown, labelled 30/40/30. Only B compares agents directly with each other.

**Table A: each agent's model on its own test**

| Agent | Model (LLM) | Task it was tested on | Test data | n | Accuracy | Macro F1 | Spearman ρ | Other |
|---|---|---|---|---:|---:|---:|---:|---|
| Market | **Mistral 7B Instruct v0.3 + QLoRA** (used in app) | rank companies by next-60-day realized volatility; label 30/40/30 | 75 test companies, unseen company and period | 74 | 0.595 | 0.561 | **0.924** | percentile MAE 14.9 pts; valid output 98.7% |
| Market | Phi-4-mini QLoRA (compared) | same | same | 75 | **0.760** | **0.760** | 0.887 | percentile MAE 13.5 pts |
| Market | Qwen 2.5 1.5B QLoRA (compared) | same | same | 75 | 0.733 | 0.729 | 0.889 | percentile MAE 13.0 pts |
| Market | none: past 60-day volatility (baseline) | same | same | 75 | 0.733 | 0.734 | 0.900 | percentile MAE **10.1** pts |
| Fundamental | **FinBERT fine-tuned** on SEC financials | classify fundamental risk LOW / MODERATE / HIGH | validation split, grouped by company | 103 | 0.573 | 0.405 | — | eval loss 0.968 |
| Macro | **Phi-4-mini-instruct + LoRA** | forecast sector ETF next-60-day volatility; label by training terciles | test years 2022-2024 | 396 | 0.596 | 0.595 | 0.780 | volatility MAE 3.37 pp; within-sector ρ 0.72 |
| Macro | same | same | after the data cutoff (newest rows) | 198 | 0.338 | 0.311 | 0.432 | volatility MAE 5.52 pp |
| Sentiment | **ProsusAI/FinBERT** (pretrained) | headline positive / neutral / negative | no labelled headline set exists | — | — | — | — | evaluated only in Table B |

Sources:
- data/reports/market_model_comparison.md
- models/fundamental_agent_finbert/training_metrics.json
- agents/macro/macro_v2/metrics.json

Table A rows are not comparable across agents, because each agent has a different task and different test data.

Why some cells are "—":
- **Fundamental Spearman.** FinBERT is a classifier and its truth is a label (LOW / MODERATE / HIGH), not a continuous risk value, so there is nothing to rank against. Its ranking ability on real outcomes is in Table B.
- **Sentiment, all metrics.** ProsusAI/FinBERT was used as published, not fine-tuned by us, and the project has no hand-labelled financial headlines to test it on. Its usefulness for risk is measured only in Table B.
**Table B: all four agents on the same real outcome**

Final test: 75 companies at 2026-07-09. Validation: 320 company-dates.

| Agent | Model (LLM) | Spearman ρ (test) | Spearman ρ (val) | Rank error, pts (test) | Rank-label accuracy (test) | Own-label accuracy (test) | Macro F1 (test) |
|---|---|---:|---:|---:|---:|---:|---:|
| Market | Mistral 7B Instruct v0.3 + QLoRA | **0.82** | **0.78** | **13.6** | **0.67** | **0.57** | **0.56** |
| Macro | Phi-4-mini-instruct + LoRA | 0.44 | 0.25 | 23.4 | 0.51 | 0.39 | 0.35 |
| Fundamental | FinBERT fine-tuned | 0.07 | 0.04 | 31.5 | 0.36 | 0.44 | 0.28 |
| Sentiment | ProsusAI/FinBERT | −0.14 | 0.06 | 36.0 | 0.28 | 0.40 | 0.21 |

**Table C: current critic vs self-improving critic (v1, v2)**

Same rows, same truth. The current critic uses the Mistral market card, as in the app. Intervals are 95% bootstrap intervals of the difference from the current critic, resampling companies.

| Metric | Split | Current critic (fixed weights) | Self-improving v1 | Self-improving v2 | v2 − current, 95% interval |
|---|---|---:|---:|---:|---|
| Spearman ρ (higher is better) | validation (320) | 0.648 | **0.783** | 0.779 | +0.131 [+0.064, +0.205] |
| | test (75) | 0.721 | 0.767 | **0.828** | +0.107 [−0.006, +0.234] |
| Rank error, pts (lower is better) | validation | 19.23 | **14.55** | 14.88 | −4.35 [−6.50, −2.18] |
| | test | 15.58 | 15.10 | **13.27** | −2.31 [−5.69, +1.25] |
| Label accuracy | validation | 0.475 | 0.653 | **0.666** | +0.191 |
| | test | 0.507 | **0.613** | 0.587 | +0.080 |
| Macro F1 | validation | 0.410 | 0.658 | **0.671** | +0.261 [+0.186, +0.334] |
| | test | 0.381 | **0.628** | 0.580 | +0.198 [+0.062, +0.320] |
| Cases sent to human review | validation | almost all (any label disagreement) | 24% | 20% | — |
| | test | almost all | 19% | 21% | — |
| Label accuracy: flagged vs not flagged | validation | — | 0.50 vs 0.70 | 0.59 vs 0.68 | — |
| | test | — | 0.43 vs 0.66 | 0.50 vs 0.61 | — |
| Gate (validation) | | — | passed | passed | — |
| Weights | | 35 / 25 / 15 / 25 | market 99% | market 99% | — |
| Market input | | Mistral card | volatility percentile | Mistral card | — |

**How to read Table C**

- **Both learned critics beat the fixed-weight critic on validation.** Every interval there excludes 0.
- **On the 75-company test, v2 improves macro F1 clearly**, with an interval of [+0.06, +0.32]. Its ranking gain (+0.11) is large, but the interval just touches 0 because 75 companies is a small test.
- **v1 vs v2:** v1 is slightly better on test labels and v2 on test ranking. The differences are within noise.
- **Review flags work as intended.** Flagged cases really are less accurate than unflagged ones, and only about 20% of cases go to a human, instead of almost all.
- **About the current-critic column.** It is the fixed-weight formula. The Claude debate step was not re-run on these rows because of cost. On v1's ledger, where the market input is the volatility percentile, the current critic scores validation ρ 0.676 and accuracy 0.484, and test ρ 0.767 and accuracy 0.587.

### 27.9 Stronger test: walk-forward over time

Tables A to C test on one future date (2026-07-09). One date can be lucky. To check that the gain holds over time, we re-ran the learning as it would have run in real life: on each test date it could use only what was known on that date.

**Setup (rolling-origin evaluation, Tashman 2000)**

- **Ledger.** 13 as-of dates, two weeks apart, from 2026-01-15 to 2026-07-09. That is 6,531 company-date rows: about 502 companies per date. The market column holds the live Mistral card score, with 55 rows missing an answer (new spin-offs with too little price history).
- **What "known" means.** A ledger date counts as known on test date *t* only if its 60-trading-day outcome window closed on or before *t*. The first test date with any known history is therefore 2026-04-23, which leaves **6 test dates**: Apr 23, May 7, May 21, Jun 4, Jun 18 and Jul 9.
- **No leakage.** On each test date the critic learns from **training companies** on known dates only, and is scored on the **validation + test companies** on that date: companies it never learned from, in a period it never saw. The company split is the same 70/15/15 split (fingerprint `94f2aef15b1a15c1`).
- **Learning procedure.** The same as section 27.4: isotonic calibration, simplex weights, and a ridge chosen by company-grouped cross-validation, refit from scratch on every test date.

**Variants**

| Variant | Learns from |
|---|---|
| Current critic | nothing: fixed weights 35 / 25 / 15 / 25 |
| All history | every known date |
| Last 3 / 2 / 1 months | known dates within 3, 2 or 1 months of the newest known date |

A short window adapts faster when the market changes, but has less data. Which works better is an empirical question (Pesaran & Timmermann 2007; concept drift, Gama et al. 2014).

**Significance test.** We compare per-date metrics with the Diebold–Mariano test (Diebold & Mariano 1995), using the Harvey–Leybourne–Newbold small-sample correction (1997). The variance is Newey–West with 5 lags, because neighbouring test dates have overlapping 60-day outcome windows. See section 28.9 for the formula.

**Table D: walk-forward results, Mistral market card (mean over 6 test dates)**

| Variant | Spearman ρ | Rank error (pts) | Label accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| Current critic (fixed weights) | 0.670 | 18.39 | 0.469 | 0.381 |
| Self-improving, all history | **0.818** | **13.59** | 0.623 | 0.616 |
| Self-improving, last 3 months | 0.818 | 13.59 | 0.623 | 0.616 |
| Self-improving, last 2 months | 0.817 | 13.63 | 0.634 | 0.629 |
| Self-improving, last 1 month | 0.816 | 13.72 | **0.644** | **0.640** |

**Table E: Diebold–Mariano tests, Mistral ledger** (mean per-date gain, oriented so that positive is better; p-value in brackets)

| Comparison | Spearman ρ | Rank error | Label accuracy | Macro F1 |
|---|---|---|---|---|
| All history vs current | +0.148 (p < 0.001) | +4.81 (p < 0.001) | +0.154 (p < 0.001) | +0.235 (p < 0.001) |
| Last 2 months vs current | +0.147 (p < 0.001) | +4.76 (p < 0.001) | +0.165 (p < 0.001) | +0.249 (p < 0.001) |
| Last 1 month vs current | +0.146 (p < 0.001) | +4.68 (p < 0.001) | +0.175 (p < 0.001) | +0.260 (p < 0.001) |
| Last 2 months vs all history | −0.001 (p = 0.26) | −0.04 (p = 0.26) | +0.011 (p = 0.26) | +0.013 (p = 0.26) |
| Last 1 month vs all history | −0.002 (p = 0.24) | −0.13 (p = 0.10) | +0.020 (p = 0.12) | +0.024 (p = 0.12) |

"Last 3 months" is left out of Table E because it used exactly the same dates as "all history" on every test date, so the difference is 0.

**Table F: Spearman ρ on each test date, Mistral ledger**

| Test date | Known learning dates | Current | All history | Last 2 months | Last 1 month |
|---|---|---:|---:|---:|---:|
| 2026-04-23 | Jan 15 (1) | 0.642 | 0.803 | 0.803 | 0.803 |
| 2026-05-07 | Jan 15 → Jan 29 (2) | 0.697 | 0.831 | 0.831 | 0.831 |
| 2026-05-21 | Jan 15 → Feb 13 (3) | 0.689 | 0.831 | 0.831 | 0.831 |
| 2026-06-04 | Jan 15 → Feb 26 (4) | 0.692 | 0.854 | 0.854 | 0.853 |
| 2026-06-18 | Jan 15 → Mar 16 (5) | 0.667 | 0.828 | 0.828 | 0.830 |
| 2026-07-09 | Jan 15 → Apr 9 (7) | 0.632 | 0.760 | 0.756 | 0.751 |

**Robustness: same test with the volatility-rule market input** (no LLM in the market column)

| Variant | Spearman ρ | Rank error (pts) | Label accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| Current critic | 0.723 | 16.57 | 0.516 | 0.440 |
| Self-improving, all history | **0.825** | 13.30 | **0.699** | **0.705** |
| Self-improving, last 1 month | 0.824 | 13.36 | 0.694 | 0.700 |

Here too, self-improving beats current on every metric (p < 0.001), and the window length makes no significant difference (p ≥ 0.09).

**What this shows**

1. **The gain holds over time.** The self-improving critic beat the fixed-weight critic on **all 6 test dates**: about +0.15 in Spearman ρ, 4.8 points less rank error, and +0.15 to +0.18 in label accuracy. It was learned only from the past and scored only on unseen companies.
2. **Recent-only learning did not clearly help.** "Last 1 month" got labels slightly more often right (+2 points), but its ranking was slightly worse, and neither difference is significant. With only about 3 months of known history, "last 3 months" equals "all history". **Decision: keep learning from all history**, and recheck once more history exists.
3. **The result does not depend on Mistral.** With the free volatility-rule market input the picture is the same.

**Limitations**

- **Only 6 test dates, and they overlap** (60-day outcomes, two weeks apart). The very small p-values mean "consistent on every date", not an exact error rate. The Newey–West variance partly corrects for the overlap.
- **The learned weights still put almost all the weight on the market agent** (section 27.5). This test shows that the learned critic generalises over time. It does not show that fundamental or sentiment add predictive value.
- **Every test date falls in Apr–Jul 2026**, one market regime. A stressed period could behave differently (regime switching: Hamilton 1989).
- **Rerun as time passes.** Each two weeks of new prices adds a test date. Mistral calls are needed only for the new dates.

**Reproduce**

~~~bash
python3 -m agents.learning.ledger build --walk-forward --ledger data/learning/ledger_walkforward.csv --dates 2026-01-15 2026-01-29 ... 2026-07-09
python3 -m agents.learning.market_mistral fetch --dates 2026-01-29 2026-02-26 ... --max-minutes 45
python3 -m agents.learning.market_mistral build --ledger data/learning/ledger_walkforward.csv --out data/learning/ledger_walkforward_mistral.csv
python3 -m agents.learning.walk_forward --ledger data/learning/ledger_walkforward_mistral.csv --name mistral
python3 -m agents.learning.walk_forward --ledger data/learning/ledger_walkforward.csv --name rule
~~~

Full reports: data/reports/walk_forward_mistral.md and data/reports/walk_forward_rule.md (JSON alongside).

**References for this section**

- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting*, 16(4), 437–450.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Pesaran, M. H., & Timmermann, A. (2007). Selection of estimation window in the presence of breaks. *Journal of Econometrics*, 137(1), 134–161.
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), 44.
- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica*, 57(2), 357–384.

### 27.10 Why only the market agent counts, and why that is a valid result

**Short answer.** The self-improving critic learned to put about 99% of its weight on the Market + Volatility agent. This is a **finding**, not a bug. Our outcome is the next 60 trading days of price volatility and drawdown, and past price behaviour is the strongest known predictor of future price risk. For this outcome, the other three agents added no information that the market agent did not already carry.

**How to say it in one paragraph:**

> We let the critic learn how much to trust each agent, using real 60-day outcomes. It put about 99% of the weight on the market agent. Our target is future volatility and drawdown, and volatility is persistent: past price behaviour predicts future price risk better than fundamentals, news or macro data. Forecast-combination theory says a forecast that adds no information beyond another should get zero weight, and that is what we observe. The result holds on companies the model never saw (Table C) and on 6 later test dates (Table D, Diebold–Mariano p < 0.001). The other agents remain useful for explanation and for flagging cases for human review, and they may matter for longer-term targets such as credit risk, which is future work.

**What the literature says**

| Idea | Source | What it means for this project |
|---|---|---|
| Volatility is persistent | Engle (1982); Bollerslev (1986) | Today's volatility predicts tomorrow's. A price-based agent is expected to win on a volatility-and-drawdown target. |
| Combining forecasts | Bates & Granger (1969); Timmermann (2006) | Combination weights should follow each forecast's accuracy and its unique information. Weights near 0 for weak forecasts are a standard outcome. |
| Forecast encompassing | Chong & Hendry (1986); Harvey, Leybourne & Newbold (1998) | If forecast A already contains all the useful information in forecast B, B gets zero weight in the combination. Here the market forecast encompasses the other three. |
| Sentiment acts on short horizons | Tetlock (2007) | Media pessimism predicts returns over days and then reverses. It is not expected to predict 60-day volatility. |
| Accounting data acts on long horizons | Altman (1968) | Financial ratios predict distress and default over a year or more. That is a different target from 60-day price risk. |

**Our own evidence** (sections 27.5, 27.8 and 27.9): on the 75 test companies, each agent on its own

| Agent | Spearman ρ with real 60-day risk |
|---|---:|
| Market (Mistral 7B) | 0.82 |
| Macro | 0.44 |
| Fundamental | 0.07 |
| Sentiment | −0.14 |

Only the market agent ranks risk well. Macro is the second best, but it scores whole sectors, so it adds little once the market agent is known.

**What the other agents still do in the system**

1. **Explanation.** They say *why* a company is risky (debt, news, sector conditions). The final verdict and the debate use them.
2. **Human-review triggers.** Disagreement between agents, stale data and data-quality warnings send a case to a person.
3. **Other targets.** Fundamentals are expected to matter for long-horizon credit or default risk. This is future work: build a ledger with that outcome and re-learn the weights.

**Honest limits.** All test dates fall in Jan–Oct 2026, a single market period. A stressed market could change which agents matter (Hamilton 1989). The learning job can be re-run as new outcomes arrive (section 27.7), and a human must approve any new weights.

**References for this section**

- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4), 987–1007.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Bates, J. M., & Granger, C. W. J. (1969). The combination of forecasts. *Operational Research Quarterly*, 20(4), 451–468.
- Timmermann, A. (2006). Forecast combinations. In *Handbook of Economic Forecasting*, Vol. 1, 135–196. Elsevier.
- Chong, Y. Y., & Hendry, D. F. (1986). Econometric evaluation of linear macro-economic models. *Review of Economic Studies*, 53(4), 671–690.
- Harvey, D. I., Leybourne, S. J., & Newbold, P. (1998). Tests for forecast encompassing. *Journal of Business & Economic Statistics*, 16(2), 254–259.
- Tetlock, P. C. (2007). Giving content to investor sentiment: the role of media in the stock market. *Journal of Finance*, 62(3), 1139–1168.
- Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy. *Journal of Finance*, 23(4), 589–609.

### 27.11 How to read the website

**Page layout** (redesigned 2026-12-04 in the style of a trading app):

| Where | What it shows |
|---|---|
| **Top bar** | Search box (company, ticker or sector), links to the page sections, and JSON / PDF downloads of the saved verdict. |
| **Stock header** (left) | Company name, ticker and sector, the last closing price, and the price change over the selected range: green with ▲ if it rose, red with ▼ if it fell. |
| **Price chart** | Daily closing prices. The line is green when the price rose over the range and red when it fell; the dotted line marks the starting price. Range buttons: 1M, 3M, 6M, 1Y, All. Hovering shows the price and the % change from the start of the range. |
| **Risk summary** | One sentence verdict, plus "What raises the risk" and "What lowers the risk". |
| **Key stats** | Risk score, yearly volatility (how much the price swings), biggest drop from a high, and confidence. |
| **Ask about this stock** | Free-text question, for example "Can I invest in Apple?". |
| **Risk verdict card** (right, stays on screen while scrolling) | Risk gauge from 1 (low) to 10 (high), confidence, whether a human should review, and the old rule → learned rule score. Buttons: **Why this score?** (the old rule vs learned rule panel below), **Track record** (this company's past predictions against what happened), **Run debate review**, and **Run full analysis** (shown only when the company has no saved analysis yet). |
| **Companies** (right) | All companies with their risk score, filterable by High / Moderate / Low. The coloured bar shows the label. |
| **Below the risk sections** | Final verdict, what each agent says, evidence freshness, a two-company comparison, then "Research & audit": models behind each agent, policy checks, contradictions, monitoring and portfolio reports. |

System error messages, such as the Mistral endpoint being asleep, are shown in plain words: "The Mistral market model was offline for this run, so the market score used the price-volatility rule instead."

**The "Why this score?" panel** (old rule vs learned rule) was rewritten in plain language on 2026-12-04. From top to bottom:

| Part of the panel | What it shows |
|---|---|
| **Summary box** | The four agents scored the company. The old rule (current critic: one fixed weight per agent, set by its past accuracy, Bates–Granger) and the learned rule (self-improving critic: weights learned from real outcomes) combine the **same four scores** into one number each. One sentence explains why they differ: which agent the learned rule trusts, and why. |
| **Risk bar** | A 0–100% bar split into LOW (bottom 30%), MODERATE (middle 40%) and HIGH (top 30%). The marker shows where the learned rule places the company among all companies. Example: AAPL at 47% sits inside MODERATE. |
| **Two cards** | Old rule vs learned rule: score, label, and whether a human is asked to check, with the reasons. The old rule asks for review whenever agents disagree, which is almost always. The learned rule asks only for score ranges where it was often wrong in the past (about 20% of cases). |
| **Agent table** | For each agent: its score (1–10); "in the past, riskier than X% of companies", which is what that score has historically meant; and how much it counts under each rule. |
| **"Is the learned rule better?"** | One sentence with the test result on companies the rule never learned from, plus the walk-forward result. The detailed tables (Spearman ρ, rank error, macro F1, 95% ranges) are under **Show the detailed evidence**, with each metric explained. |

**Company history ("Track record" button).** This shows today's run plus past dates, each with what actually happened over the next 60 trading days. "Today" has no outcome yet: it needs 60 more trading days of prices. Each past row says how that date was used:

- **used for learning:** the rule learned from this row, so it is not a fair test;
- **held-out date (not used for learning):** the company was a training company, but this date was not used to learn;
- **validation (safety check):** used only for the approval gate;
- **test company (never used):** the fairest check.

**Which saved run the page shows.** The page shows the newest saved analysis, whether it is a debate run or a critic run. After the self-improving comparison runs a fresh analysis, the page reloads once, so the hero card, the agent scorecards and the panel all show the same run.

### 27.12 Where the old rule's weights come from

> **Update 2026-12-04:** the hand weights described here have been replaced by Bates–Granger weights and 30/40/30 labels. See section 27.14. This section is kept because the v1 and v2 results (27.6, 27.9) were measured against the hand weights.

The current critic (the "old rule") combines the four agent scores with fixed weights, set in `agents/orchestrator/critic_agent.py` (`_weighted_critic`):

| Agent | Weight |
|---|---|
| Fundamental | 0.35 |
| Market + Volatility | 0.25 |
| Macro-Economic | 0.25 |
| Sentiment | 0.15 |

**These numbers are a design choice, not taken from a paper or fitted to data.** They were set by judgment when the app was first built:
- company finances got the largest share;
- market and macro got equal shares;
- headline sentiment got the smallest share, because it is the noisiest input.

The project treats them as a **baseline** that the self-improving critic has to beat.

**Why a hand-set baseline is reasonable.** Fixed-weight combinations are the standard starting point in the forecast-combination literature. They are hard to beat in practice:
- Clemen (1989) reviews more than 200 studies and finds that simple fixed combinations often do as well as complex ones.
- Smith & Wallis (2009) explain this "forecast combination puzzle": weights estimated from data carry estimation error, which can cancel their gain.

So the fair question is whether weights learned from real outcomes beat the hand weights **on data they never saw**.

**What the project did about it.** The self-improving critic estimates the weights from realized 60-day outcomes, which is the approach of Bates & Granger (1969) and Granger & Ramanathan (1984). On held-out test companies, and on every date of the walk-forward test (section 27.9), the learned weights beat the hand weights. The puzzle did not apply here, because one input, the market agent, is far more informative than the others (section 27.10).

**How to say it to the professor.** "The current critic uses fixed weights chosen by judgment, as a simple baseline. Fixed-weight combinations are a standard baseline because they are often hard to beat (Clemen 1989; Smith & Wallis 2009). The self-improving critic replaces these hand weights with weights estimated from real outcomes (Bates & Granger 1969; Granger & Ramanathan 1984). Our walk-forward test shows the learned weights beat the hand weights on every test date."

**References**
- Bates, J. M. & Granger, C. W. J. (1969). The combination of forecasts. *Operational Research Quarterly*, 20(4), 451–468.
- Clemen, R. T. (1989). Combining forecasts: A review and annotated bibliography. *International Journal of Forecasting*, 5(4), 559–583.
- Granger, C. W. J. & Ramanathan, R. (1984). Improved methods of combining forecasts. *Journal of Forecasting*, 3(2), 197–204.
- Smith, J. & Wallis, K. F. (2009). A simple explanation of the forecast combination puzzle. *Oxford Bulletin of Economics and Statistics*, 71(3), 331–355.

### 27.13 Sentiment fix: read the headline before rating it

**The problem.** FinBERT rated each headline as a whole, so every company named in a headline got the same label. Example:

> "Jensen Huang Returns to NVIDIA. Why Apple, Broadcom, and Anthropic Could Be Under Pressure"

The upbeat first sentence made this headline count as **POSITIVE** for Apple, although the part about Apple says it could be under pressure.

**The fix** (`agents/sentiment/finbert.py`, `_focus_on_target`). Before rating, the agent reads the headline and its summary:
1. Split the text into sentences.
2. Keep only the sentences that mention this company, by its ticker or its name.
3. If some sentences mention the company and others do not, FinBERT rates **only the sentences about the company**. Otherwise it rates the whole text, as before.

The agent splits only at sentence breaks, not at colons or dashes. A colon usually joins one story ("Chip Stocks Rip Higher: Dan Ives Says…"), and FinBERT misreads a cut-off fragment: "Chip Stocks Rip Higher" alone came out NEGATIVE.

**Results on real AAPL headlines (FinBERT, 2026-12-04):**

| Headline | Before | After: what was rated → label |
|---|---|---|
| "Jensen Huang Returns to NVIDIA. Why Apple… Could Be Under Pressure" | POSITIVE (whole headline) | "Why Apple, Broadcom, and Anthropic Could Be Under Pressure" → **NEUTRAL** |
| "NVDA, INTC, MU, AMD Chip Stocks Rip Higher…" | POSITIVE, driven by the chip rally | "Ives said Apple… could emerge as winners" → **POSITIVE**, now for the right reason |
| "Tracking David Tepper's Appaloosa Portfolio – Q3 2026" | whole article | "…while Apple was exited" → **NEGATIVE** |

**On the website.** When a headline was narrowed, the sentiment card adds *(rated only the part about this company: "…")*, so a reader can see what was rated.

**Limit.** This is a sentence-level filter, not full entity-level sentiment analysis. A single sentence that names two companies with opposite news still gets one label. Sentiment also counts for almost nothing in the learned rule (test ρ = −0.14, section 27.10), so this fix makes the evidence more honest more than it moves the final score.

### 27.14 New old rule: Bates–Granger weights and 30/40/30 labels (2026-12-04)

**What changed.** The current critic (the "old rule" on the website) no longer uses hand-picked numbers.

| | Before | Now | Source |
|---|---|---|---|
| Weights | Fundamental 0.35, Market 0.25, Sentiment 0.15, Macro 0.25, chosen by judgment | Fundamental **0.23**, Market **0.45**, Sentiment **0.17**, Macro **0.15**, fitted on training companies (refitted 2026-12-05 after the Fundamental retrain on refreshed SEC data, 27.18) | Bates & Granger (1969); Stock & Watson (2004) |
| Labels | score ≤ 3.5 LOW, ≤ 6.0 MODERATE, else HIGH, chosen by judgment | rank among training companies: bottom 30% LOW, middle 40% MODERATE, top 30% HIGH | Fama & French (1993), same as the ground truth and the market agent |
| Score | the weighted average itself | 1 + 9 × percentile of the weighted average | same scale as the market agent and the self-improving critic |
| Claude critic | could choose its own weights (JevEval, PR #15) | gets the weights in its prompt; code keeps it within ±1.0 of the rule and re-labels it | section 27.12 and PR #15 findings |

**How the weights are found (Bates–Granger).** An agent that was more accurate in the past gets more weight. Accuracy is measured as the mean squared error between the agent's score (on the 0–1 percentile scale) and the realized 60-day risk percentile, on **training companies only**. The weight is 1 / error, scaled so the weights sum to 1. The market agent has the smallest error (0.036), so it gets the most weight. The retrained Fundamental agent (0.072) comes next, and Sentiment and Macro (0.09–0.11) get the least. The full calculation is in 28.6.

**Why 30/40/30 labels.**
- They are the 30th / 70th percentile breakpoints of Fama & French (1993).
- The ground truth that every model is graded on already uses them (27.3).
- The old 3.5 / 6.0 cut-offs gave almost no LOW labels: 2% on test companies, against 30% in reality.

**Results** (ledger_mistral_fundv2.csv: the active policy's ledger with Fundamental re-scored by the retrained model, 27.18; held-out rows on the learning dates):

| Rule | Split | n | Spearman ρ | Macro-F1 | LOW / MOD / HIGH share |
|---|---|---:|---:|---:|---|
| Hand weights + 3.5 / 6.0 (before) | validation | 320 | 0.721 | 0.431 | 1% / 64% / 35% |
| Hand weights + 30/40/30 | validation | 320 | 0.721 | 0.653 | 23% / 43% / 35% |
| **Bates–Granger + 30/40/30 (now)** | validation | 320 | **0.762** | **0.660** | 24% / 42% / 34% |
| Hand weights + 3.5 / 6.0 (before) | test | 300 | 0.727 | 0.443 | 3% / 64% / 34% |
| Hand weights + 30/40/30 | test | 300 | 0.727 | 0.589 | 27% / 40% / 33% |
| **Bates–Granger + 30/40/30 (now)** | test | 300 | **0.770** | **0.617** | 25% / 38% / 38% |
| Truth | | | | | 30% / 40% / 30% |

**What this shows.**
1. **Labels:** switching to 30/40/30 alone raises macro-F1 from about 0.44 to about 0.62. Most of the old critic's label errors came from the cut-offs, not the weights.
2. **Weights:** Bates–Granger raises Spearman ρ from about 0.72 to 0.76–0.77 on both splits. Macro-F1 rises a little further on validation (0.653 → 0.660) and test (0.589 → 0.617); with 300–320 rows these F1 gains are within sampling noise, so we claim the ranking gain.
3. **The self-improving critic** still ranks best, because it learns calibrations and near-full market weight (27.6, 27.9). Bates–Granger is the simple, fully explainable baseline: four numbers, one formula.

**What this changes elsewhere.**
- The website's "Old rule" card, the agent table ("Old rule: how much it counts") and the "Track record" history now use the new rule for every date.
- The v1 / v2 results in 27.6 and 27.9 were measured against the **hand** rule, because that was the current critic when they were approved. The website labels those tables "Hand rule (at approval)".
- The self-improving critic's learning still shrinks toward the hand weights (its ridge prior), so v1 and v2 stay exactly reproducible.
- Sentiment, macro and fundamental labels moved to 30/40/30 as well (27.15).

**How to say it to the professor.** "The current critic combines the four agents with Bates–Granger weights: each agent is weighted by the inverse of its past error on training companies (Bates & Granger 1969). The combined score is ranked against training companies and labelled with Fama–French 30/40/30 breakpoints (Fama & French 1993), the same rule as our ground truth. No number in the rule is hand-picked. On test companies it improves Spearman ρ from 0.73 to 0.77, and macro-F1 from 0.44 to 0.62."

**Reproduce**

~~~bash
python3 -m agents.learning.bates_granger fit       # writes agents/orchestrator/critic_weights.json
python3 -m agents.learning.bates_granger compare   # the results table above
~~~

**References**
- Bates, J. M. & Granger, C. W. J. (1969). The combination of forecasts. *Operational Research Quarterly*, 20(4), 451–468.
- Fama, E. F. & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics*, 33(1), 3–56.
- Stock, J. H. & Watson, M. W. (2004). Combination forecasts of output growth in a seven-country data set. *Journal of Forecasting*, 23(6), 405–430.
- Clemen, R. T. (1989). Combining forecasts: A review and annotated bibliography. *International Journal of Forecasting*, 5(4), 559–583.
- Genre, V., Kenny, G., Meyler, A. & Timmermann, A. (2013). Combining expert forecasts: Can anything beat the simple average? *International Journal of Forecasting*, 29(1), 108–121.

### 27.15 Agent labels: 30/40/30 for Fundamental, Sentiment and Macro (2026-12-04)

**What changed.** The market agent already labelled itself 30/40/30 (27.3, Rule A). The other three agents used their own rules:
- Sentiment and Macro: the fixed 3.5 / 6.0 cut-offs (Rule B).
- Fundamental: the class predicted by the FinBERT classifier.

Now every agent's label is its score's **rank among the training companies' scores for that same agent**: bottom 30% LOW, middle 40% MODERATE, top 30% HIGH (Fama & French 1993).
- **Scores are not changed**, so the critic's Bates–Granger weights (27.14) stay valid.
- The agent's original label is kept as `model_label`, so nothing is hidden.
- Code: `critic_rule.relabel_agent_output`, applied in one place right after the four agents run (`run_specialist_agents`), after a debate revision, and in single-agent chat answers. References come from `critic_weights.json` (`agent_reference`), built from training rows only.
- **Fallback outputs** (rule estimates, no-news placeholders) keep their own label, because their scores are not on the model's scale.

**Results** (macro-F1 of each agent's label against the real 30/40/30 outcome label; held-out rows):

| Agent | Split | Old label: F1 | LOW / MOD / HIGH share | 30/40/30 label: F1 | LOW / MOD / HIGH share |
|---|---|---:|---|---:|---|
| Sentiment | validation | 0.286 | 7% / 79% / 14% | **0.331** | 35% / 34% / 31% |
| Sentiment | test | 0.291 | 6% / 85% / 10% | **0.396** | 34% / 41% / 25% |
| Macro | validation | 0.313 | 38% / 62% / 0% | **0.426** | 28% / 36% / 36% |
| Macro | test | 0.286 | 37% / 63% / 0% | **0.375** | 28% / 36% / 37% |
| Fundamental | validation | 0.244 | 0% / 72% / 28% | **0.368** | 33% / 37% / 30% |
| Fundamental | test | 0.278 | 0% / 80% / 20% | **0.373** | 33% / 37% / 30% |

The old rules piled labels into MODERATE. Macro **never** said HIGH and Fundamental **never** said LOW. Ranking spreads the labels like the truth (30 / 40 / 30) and raises F1 for every agent on both splits.

**AAPL** (saved run):

| Agent | Score | Old label | New label | Percentile among training rows |
|---|---:|---|---|---:|
| Fundamental | 5.10 | MODERATE | MODERATE | 0.55 |
| Sentiment | 5.60 | MODERATE | **HIGH** | 0.78 |
| Macro | 7.40 | HIGH | HIGH | 1.00 |

**Limits.**
- Labels are only as good as the scores; F1 near 0.4 is still weak. Ranking fixes the cut-offs, not the agent.
- The sentiment reference was built before the headline fix (27.13). Rebuilding the ledger with the new sentiment scores will refresh it (`python3 -m agents.learning.bates_granger fit`).
- Macro scores take only 16 distinct values (one forecast per sector and date), so its percentiles move in steps.

### 27.16 Why the first Fundamental agent was nearly random: diagnosis (fixed in 27.17)

**Symptom.** Fundamental scores have Spearman ρ of about 0 with the real outcome (train 0.015, validation 0.045, test −0.030), its old labels never say LOW, and companies it calls HIGH were on average slightly *less* risky (mean outcome percentile 0.48 vs 0.51 for MODERATE).

**Finding 1: the model reads different text in the app than in training (train/serve skew).** Same company (Mondelez), same code (`create_fundamental_text`):

| Field | Training text | Live app text |
|---|---|---|
| Long-term debt | 15,875 million USD | **15,875,000,000** million USD |
| Revenue | unknown | **6,913,000,000** million USD |
| Equity | unknown | 27,275 million USD |
| Period end, form | unknown, "SEC filing" | 2019-12-31, 10-K |

- Training rows were rebuilt from the rule agent's feature names (`long_term_debt_usd_m`, `equity_usd_m`, no revenue), so the text builder found no revenue or equity and wrote "unknown".
- The live app passes the raw EDGAR row: 223 of 416 latest filings store long-term debt in **dollars, not millions**, and 264 of 513 do the same for revenue.
- So the model sees numbers a million times too large, and fields it never saw in training. BERT-style models are also known to read numbers poorly (Wallace et al. 2019), so even correct numbers in text are a weak input.

**Finding 2: it was trained to copy a rule, not to predict risk.** The training labels came from the rule-based fundamental score (`build_finetune_data.py`), not from what happened to the stock:
- 513 examples, one per company: 59 LOW, 265 MODERATE, 189 HIGH.
- Even at copying the rule, its validation macro-F1 was 0.405 (`models/fundamental_agent_finbert/training_metrics.json`).

**Finding 3: some financial data is stale.** For 94 of 513 companies (18%), the newest filing in Silver is from 2024 or earlier; some date from 2009–2019 (Mondelez: 2019). A 60-day risk forecast should not lean on a filing that is years old.

**The financial data does carry signal.** Tested directly on the same company-dates, with units fixed (Spearman ρ with the real outcome):

| Feature | Train | Validation | Test | Meaning |
|---|---:|---:|---:|---|
| Size (log total assets) | −0.28 | −0.14 | −0.38 | bigger companies are less volatile |
| Cash / assets | +0.35 | +0.39 | +0.33 | cash-rich (often young, growth) firms are more volatile |
| Net loss (yes / no) | +0.17 | +0.13 | +0.06 | loss-making firms are riskier |
| Liabilities / assets | −0.16 | −0.06 | −0.24 | |
| **Simple fitted model** of these 8 ratios (ridge on ranks, fitted on train) | 0.43 | **0.37** | **0.45** | |
| First Fundamental FinBERT (before 27.17) | 0.02 | 0.05 | −0.03 | |

These are the same kinds of accounting variables that predict distress and volatility in the literature: size, profitability, leverage and cash (Campbell, Hilscher & Szilagyi 2008). The data is fine; the model's input and training target are the problem.

**Options to fix it** (the team chose option 2 on 2026-12-05; see 27.17):
1. **Replace FinBERT with a small fitted ratio model**: Campbell-style ratios, fitted on training companies against the real 60-day outcome, units fixed. It is explainable, and test ρ is about 0.45 in the check above.
2. **Retrain FinBERT** with the units fixed, the same text at training and serving time, and real-outcome labels.
3. **Minimum fix**: correct units and field names in `create_fundamental_text`, so the live text matches training. This removes the skew, but the model would still be copying the rule.

In all cases, flag filings older than about 18 months as stale.

**References**
- Campbell, J. Y., Hilscher, J. & Szilagyi, J. (2008). In search of distress risk. *Journal of Finance*, 63(6), 2899–2939.
- Wallace, E., Wang, Y., Li, S., Singh, S. & Gardner, M. (2019). Do NLP models know numbers? Probing numeracy in embeddings. *EMNLP 2019*, 5307–5315.
- Fama, E. F. & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics*, 33(1), 3–56.

### 27.17 Fundamental FinBERT retrained on real outcomes (2026-12-05; retrained again in 27.18)

**What changed.** We fixed all three problems from 27.16 and retrained the same model, ProsusAI/finbert.

| | Before | Now |
|---|---|---|
| Units | debt and revenue in raw dollars, read as "millions" | every money field converted to USD millions (`normalize_sec_row`) |
| Text | different in training and in the app | one function, `create_fundamental_text_v2`, used for both |
| What the text says | raw amounts | size, revenue, profit or loss, margins, return on assets, cash / debt / liabilities as % of assets, debt to equity, and **how old the filing is** |
| Training label | label of the rule-based formula | **what actually happened**: the company's realized 60-day risk label (30/40/30), from the learning ledger |
| Training rows | 513, one per company | 1,376 company-dates (347 train companies × 4 dates), each using only the filing public on that date |
| Score | from the predicted class and its confidence | 1 + 9 × expected percentile = 1 + 9 × (0.15 P(LOW) + 0.50 P(MOD) + 0.85 P(HIGH)) |
| Stale filings | not shown | evidence line when the filing is more than 1.5 years old |

**How it was trained.**
- Train companies were used for fitting, validation companies to pick the best epoch (by Spearman ρ, chosen before training), and test companies once at the end.
- It ran for 4 epochs (lr 2e-5, batch 8, max 128 tokens) on a laptop GPU (Apple MPS), at no cost.
- Validation ρ by epoch was 0.358, **0.365**, 0.319, 0.317. Epoch 2 was kept, and the validation loss (1.038) was also lowest there.

**Results** (same company-dates for both models; test companies untouched until this table):

| Metric | Old FinBERT, val | **New, val** | Old FinBERT, test | **New, test** |
|---|---:|---:|---:|---:|
| Spearman ρ with real outcome | 0.045 | **0.365** | −0.030 | **0.394** |
| Macro-F1 (30/40/30 labels) | 0.368 | **0.488** | 0.358 | **0.488** |
| Accuracy | 0.372 | **0.481** | 0.370 | **0.483** |
| MSE on percentile scale (lower is better) | 0.095 | **0.069** | 0.091 | **0.065** |
| Realized risk, called-HIGH minus called-LOW | +1.5 pts | **+33 pts** | −1.3 pts | **+30 pts** |
| Log loss (guessing = 1.099) | n/a | 1.038 | n/a | **0.995** |

The model now separates risky from safe companies. Those it calls HIGH ended up about 30 percentile points riskier than those it calls LOW; the old model showed no gap. Test ρ of 0.39 is close to the simple ratio model in 27.16 (0.45), so the fine-tuned FinBERT is now a reasonable model of the same signal.

**Effect on the critic** (Bates–Granger refitted on the re-scored ledger, `ledger_mistral_fundv2.csv`):

| | Before | Now |
|---|---|---|
| Fundamental error (MSE) on training companies | 0.100 | **0.059** |
| Fundamental weight | 0.17 | **0.26** |
| Old rule, test Spearman ρ | 0.748 | **0.769** |
| Old rule, test macro-F1 | 0.582 | **0.649** |
| Old rule, validation macro-F1 | 0.649 | **0.659** |

These were the figures for this first retrain. After the SEC data fix in 27.18 the model was retrained again; sections 27.14 and 28.6 show the current weights (0.23 / 0.45 / 0.17 / 0.15).

**Self-improving critic.**
- **v2 stays active.** It gives Fundamental almost no weight (0.0002), so its verdicts do not change.
- On the re-scored ledger it is still slightly ahead of the improved old rule: validation ρ 0.777 vs 0.767, test ρ 0.829 vs 0.799.
- **The v3 candidate failed the gate.** Its validation ρ gain over the improved old rule is +0.002, 95% CI [−0.028, 0.032], which includes zero, so it cannot be promoted.
- This is a fair outcome. With a better Fundamental agent, the simple rule has caught up with a learned one.

**Where things live.**
- Model: `models/fundamental_finbert_outcome/`. The old model is kept in `models/fundamental_agent_finbert/`. To switch back, edit one line in `.env`: `FUNDAMENTAL_FINBERT_MODEL_DIR`.
- `fundamental_meta.json` in the model folder records the text format, label source and validation ρ per epoch. Inference reads it to pick the matching text builder.
- The website's comparison panels read `ledger_mistral_fundv2.csv`, which is identical to `ledger_mistral.csv` except that the Fundamental columns are re-scored.

**Limits.**
- ρ ≈ 0.39 is moderate. Fundamentals change slowly, so they explain only part of 60-day risk; market data explains more (ρ ≈ 0.8).
- 18% of filings are still stale. The model now sees their age and the app warns about it, but the data itself needs a fresh EDGAR pull.
- One training seed. A repeat with other seeds would show how much ρ varies from run to run.

**Reproduce**

~~~bash
python3 -m agents.fundamental.outcome_training build          # 1,988 point-in-time examples
python3 -m agents.fundamental.outcome_training train --batch-size 8
python3 -m agents.fundamental.outcome_training evaluate       # the results table above
python3 -m agents.fundamental.outcome_training score-ledger   # ledger_mistral_fundv2.csv
python3 -m agents.learning.bates_granger fit                  # refit weights on it
~~~

**How to say it to the professor.** "The first Fundamental model read numbers in the wrong units in production and was trained to imitate a rule. We fixed the units, used one text format for training and serving, and retrained FinBERT on what actually happened to each company's risk over the next 60 days. Its rank correlation with real outcomes on unseen test companies went from −0.03 to 0.39, and the combined critic's test F1 rose from 0.58 to 0.65."

### 27.18 All data refreshed to one as-of date: 2026-11-30 (2026-12-05)

**Why.** The agents were reading data of different ages:
- prices to 2026-10-30, and for some companies only to March 2026;
- the macro forecast from 2026-09-30;
- news to 2026-11-30;
- SEC annual reports from 2009 to 2026, with 94 companies older than 2024.

Every agent now uses data up to **2026-11-30**.

| Data | Before | Now | How |
|---|---|---|---|
| Prices | to 2026-10-30 (some to 2026-03) | **2026-11-30** for 511 of 519 companies | Yahoo re-download, same start date per company (no history lost), team cleaning code |
| SEC annual reports | 94 companies with a latest report from 2024 or earlier | **3** older than 15 months (CLX, EA, FERG) | SEC companyfacts re-download, filings filed on or before 2026-11-30 only |
| Macro inputs (FRED + sector ETFs) | to 2026-10-03 | **2026-11-30** | `run_macro_v2.py --end 2026-11-30` |
| Macro forecast | 2026-09-30 | **2026-10-30 and 2026-11-30** added | Phi-4-mini LoRA on one HF GPU (L4), same `MacroAgent` code |
| News | to 2026-11-30 | unchanged | already on the as-of date |
| Gold summary table | as-of = day it was built | **2026-11-30** (the data date) | `build_gold_from_silver.py` |

Code: `data_preprocessing/refresh_as_of.py` (`prices`, `edgar`, `report`). Everything is backed up in `data/_backup_before_2026-11-30_refresh/`.

**Finding: most "stale" SEC data was a cleaning bug, not missing filings.**
- The old cleaning step (`handle_missing`) dropped any year in which more than 20% of the fields were empty.
- Companies change XBRL tags over time. Mondelez stopped using `LongTermDebt` after 2019 and `CashAndCashEquivalentsAtCarryingValue` after 2012. So every newer Mondelez year was dropped, and the app used its 2019 report, even though SEC had reports to 2025.

The new SEC step:
1. Tries fallback tags, e.g. `LongTermDebtNoncurrent` and cash including restricted cash.
2. Uses only full-year (350–380 day) revenue and income, not quarterly figures reported inside a 10-K.
3. Keeps each year's **original** filing date and values, so a back-test never sees a later restatement.
4. Keeps a year even when some fields are missing; the model reads them as "unknown".

**Macro forecast check.** We re-ran one stored forecast (XLY, 2026-09-30) as a control. It came out 19.0% HIGH against the stored 18.4% MODERATE. The model is the same; three inputs for that date had since been revised by their publishers:
- consumer sentiment 51.7 → 48.1;
- NFCI −0.553 → −0.519;
- STLFSI4 −0.701 → −0.700.

Stored forecasts for earlier months were kept as they were.

**Fundamental retrained on the corrected SEC data** (same recipe as 27.17; the epoch picked by validation ρ):

| | First retrain (27.17) | **Now** |
|---|---:|---:|
| Validation ρ | 0.362 | **0.398** |
| Validation macro-F1 | 0.440 | **0.512** |
| Test ρ | 0.392 | **0.473** |
| Test macro-F1 | 0.479 | **0.495** |
| Test HIGH − LOW realized-risk gap | +26 pts | **+30 pts** |
| Training examples with a report > 15 months old | ~360 | **82** |

Both models are scored on the same refreshed examples. The new model's probability errors are slightly larger (test MSE 0.069 vs 0.067, log loss 1.02 vs 1.05), so the gain is in ranking and labels. The previous model is kept in `models/fundamental_finbert_outcome_v1_prefix/`.

**Effect on the critic.**
- Bates–Granger refitted: Fundamental 0.23, Market 0.45, Sentiment 0.17, Macro 0.15.
- Test ρ 0.770, test macro-F1 0.617; validation ρ 0.762, validation F1 0.660 (table in 27.14).
- v2 stays active: validation ρ 0.776 vs 0.773 for the rule, test ρ 0.827 vs 0.806. The difference is not significant.

**Website fixes verified with the refreshed artifacts.**
- **Macro card label.** The badge shows the 30/40/30 label (6.40 ranks at the 99th percentile, so HIGH), but the text still quoted the model's own label ("Model predicted macro risk label MODERATE"). `critic_rule.relabel_agent_output` now rewrites evidence lines that quote the old label: "…label HIGH (rank among training companies at the 99% percentile; the model's own label was MODERATE)…". The same applies to Fundamental and Sentiment.
- **Garbled headlines.** 3,668 of 256,749 NewsAPI headlines arrived as UTF-8 text decoded as Latin-1 ("Appaloosaâ€™s"). `agents/sentiment/finbert.fix_mojibake` reverses this when headlines are loaded; the data file is unchanged and correct text such as "Nestlé" is left alone.
- **NVDA 2026-11-20 checked, kept.** The −14% / +31% move is real: the chip sector fell the same day (AMD −14%, AVGO −13%, MU −15%, INTC −8%; AAPL and MSFT about −2%) and rebounded on 11-23. NVDA's open/high/low/close are consistent, volume doubled, and a fresh Yahoo download matches. Its HIGH verdict (9.32) is correct.
- **Mistral Market model back online.** AAPL, NVDA, JPM, XOM and MSFT were run on the website; every Market card came from the Mistral LoRA on the HF endpoint (AAPL 4.38 MODERATE, final 5.18 MODERATE; it was 3.59 LOW on the fallback).
- **Market card beta.** Yahoo reports no beta for six companies (SNDK, CTVA, FDXF, FISV, HONA, Q), so the card showed a 1.00 placeholder while the Mistral model was given the beta computed from returns (SNDK: 2.88). The card keeps Yahoo's beta when it exists (AAPL 1.07) and shows the computed beta only when Yahoo has none; scores are unchanged. A headline scored on its own is marked "(rated the headline only)"; "(rated only the part about this company: …)" is kept for sentences picked out of a longer text.
- **Headline read before its description.** "Prediction: Meta Could Be One of the Biggest AI Winners" was rated NEGATIVE because the description's background sentence ("Meta shed 17% in a month…", NEGATIVE 0.97) was scored with the headline (POSITIVE 0.78 alone). When the headline names the company it is now scored alone, and the description's sentences about the company are used only if the headline is neutral. Headlines that do not name the company keep the earlier rule (Appaloosa → "Apple was exited"). META sentiment: 4.0 MODERATE.
- **SNDK final 10.0 is by design.** Its weighted average (8.20) is above every training company's (maximum 8.08), so its percentile is 1.0 and the score is 1 + 9 × 1.0 = 10.0. Scores above the training range are capped.
- **Tests.** Added `test_relabel_updates_evidence_that_quotes_the_old_label`, `test_news_mojibake_is_repaired` and `test_headline_naming_the_company_is_scored_before_its_description`; **97 passed**, one non-failing deprecation warning. The only browser console error is a missing `favicon.ico`.

**Guards that keep earlier results valid.**
- **Train / val / test split.** It is drawn from the Gold table, and Gold changes when data is refreshed. Rebuilding it from the new Gold table would have moved **171 companies** between splits. The split's source table is now frozen at `data/eval/holdout_source_gold.csv`, and rebuilds use it. The persisted split is unchanged.
- **Market prompt check.** Yahoo re-adjusts past closes for dividends, so the market model's frozen evaluation prompts are now checked against the price files they were built from (`data/eval/market_forward/silver_snapshot/`).

**Known issues.**
- **Mistral market model needs the paid HF endpoint.** New prices create prompts that are not in the cache; when the endpoint is paused, the Market card falls back to the volatility rule.
- **Macro scores are bunched.** 6.40 already ranks at the 99th percentile among training companies, so most sectors currently show HIGH.
- **FinBERT misreads contrarian headlines.** "Meta: The AI Spending Fear Is Overdone" is bullish but is rated NEGATIVE.
- **Passing mentions.** A headline about another company can be picked up when its description names this company ("CoreWeave … loan backed by Meta-contracted Nvidia chips" appears for META).
- **No November prices** for 8 companies (AES, AVB, CTRA, EA, KVUE, PSKY, TECH, WBD), probably acquired or delisted. They keep their old price files. ASML reports to SEC under IFRS, so its SEC data was not refreshed.

**Reproduce**

~~~bash
python3 -m data_preprocessing.refresh_as_of prices --as-of 2026-11-30
python3 -m data_preprocessing.refresh_as_of edgar  --as-of 2026-11-30
python3 -m data_preprocessing.refresh_as_of report --as-of 2026-11-30
(cd agents/macro && python3 run_macro_v2.py --end 2026-11-30 --out ../../data)
python3 data_preprocessing/build_gold_from_silver.py
python3 -m agents.fundamental.outcome_training build --ledger data/learning/ledger_mistral.csv
python3 -m agents.fundamental.outcome_training train --batch-size 8 --ledger data/learning/ledger_mistral.csv
python3 -m agents.fundamental.outcome_training score-ledger --ledger data/learning/ledger_mistral.csv --out data/learning/ledger_mistral_fundv2.csv
python3 -m agents.learning.bates_granger fit --ledger data/learning/ledger_mistral_fundv2.csv
~~~

---

## 28. The Math, with Worked Proofs

Every formula below is checked against a real run: **Apple (AAPL), saved verdict data/verdicts/AAPL_risk_verdict.json, 2026-12-02**. Each final number matches what the app produced.

All scores are on a 1-10 scale (1 = lowest risk). Percentiles are between 0 and 1.

### 28.1 Score ↔ percentile and the 30/40/30 label

~~~text
percentile of x among n reference values = ((number below x) + (number below or equal to x)) / 2 / n
score       = 1 + 9 × percentile
percentile  = (score − 1) / 9
label       = LOW if percentile ≤ 0.30, MODERATE if ≤ 0.70, else HIGH
~~~

In score units the cut-offs are 1 + 9 × 0.30 = **3.7** and 1 + 9 × 0.70 = **7.3**.

### 28.2 Market agent (Mistral card)

AAPL inputs: Mistral raw score 4.1; AAPL's past 60-day volatility ranked at percentile 0.3032 among training companies.

**Step 1: convert Mistral's score back to a percentile.** The adapter was trained on the v1 scale, which maps percentile 1/3 → 3.5 and 2/3 → 6.0. Its exact inverse is:

~~~text
s ≤ 3.5        : p = (s − 1) / 2.5 / 3
3.5 < s ≤ 6.0  : p = 1/3 + (s − 3.5) / 2.5 / 3
s > 6.0        : p = 2/3 + (s − 6.0) / 4.0 / 3
~~~

AAPL: 3.5 < 4.1 ≤ 6.0, so p = 0.3333 + (4.1 − 3.5) / 2.5 / 3 = 0.3333 + 0.0800 = **0.4133**. App: model_percentile 0.4133 ✓

**Step 2: guard against a wrong answer.** If |model − baseline| > 0.30, use the average of the two and lower confidence to 0.55. Otherwise keep the model.

AAPL: |0.4133 − 0.3032| = 0.110 ≤ 0.30, so keep 0.4133 (calibration_applied = false) ✓

**Step 3: score and label.** score = 1 + 9 × 0.4133 = **4.72**. Label: 0.30 < 0.4133 ≤ 0.70, so **MODERATE**. App: 4.72 MODERATE ✓

### 28.3 Fundamental agent (FinBERT)

FinBERT outputs a label and a confidence c. The score is placed inside that label's band:

~~~text
LOW       : score = max(1, 3.5 − 1.5 c)
MODERATE  : score = 4.25 + 1.75 c
HIGH      : score = min(10, 6.25 + 2.5 c)
~~~

AAPL: MODERATE with c = 0.4864, so 4.25 + 1.75 × 0.4864 = 4.25 + 0.851 = **5.10**. App: 5.1 MODERATE ✓

### 28.4 Sentiment agent (FinBERT on headlines)

Each relevant headline counts +1 if positive, 0 if neutral, −1 if negative.

~~~text
average sentiment  = (positive − negative) / headlines
negative share     = negative / headlines
score              = 5 − 3 × average sentiment + 2 × negative share
label              = LOW if score ≤ 3.5, MODERATE if ≤ 6.0, else HIGH
~~~

AAPL: 40 headlines, 17 positive, 13 neutral, 10 negative.
- average = (17 − 10) / 40 = 0.175
- negative share = 10 / 40 = 0.25
- score = 5 − 0.525 + 0.5 = **4.975 → 4.97**, so **MODERATE**

App: 4.97 MODERATE ✓

**After the headline fix (section 27.13, run 2026-12-04).** Each headline is first narrowed to the sentences about AAPL. Result: 40 headlines, 12 positive, 16 neutral, 12 negative.
- average = (12 − 12) / 40 = 0
- negative share = 12 / 40 = 0.30
- score = 5 − 0 + 0.6 = **5.60**, so **MODERATE**

App: 5.6 ✓

### 28.5 Macro agent (Phi-4-mini)

The model forecasts the sector ETF's annualized volatility over the next 60 trading days and returns a score and label directly. If the label is missing, it is derived from the score with the 3.5 / 6.0 rule.

AAPL: sector ETF XLK, forecast volatility 20.8%, score **7.4**, label **HIGH** (7.4 > 6.0) ✓

### 28.6 Current critic: Bates–Granger weights and 30/40/30 labels

Since 2026-12-04 (section 27.14); weights refitted on 2026-12-05 after the Fundamental retrain on refreshed SEC data (27.18). Code: `agents/orchestrator/critic_rule.py`; fitted numbers: `agents/orchestrator/critic_weights.json`.

**Step 1: weights (fitted once, on training companies only).** Each agent's score is put on the percentile scale, and its error is compared with what really happened:

~~~text
error_i  = (score_i − 1) / 9 − realized percentile        (training rows only)
MSE_i    = mean(error_i²)
weight_i = (1 / MSE_i) / Σ_j (1 / MSE_j)                   (Bates & Granger 1969)
~~~

| Agent | Training rows | MSE | 1 / MSE | Weight |
|---|---:|---:|---:|---:|
| Fundamental | 1,388 | 0.07207 | 13.88 | **0.2256** |
| Market | 1,375 | 0.03621 | 27.62 | **0.4491** |
| Sentiment | 1,388 | 0.09368 | 10.67 | **0.1736** |
| Macro | 1,388 | 0.10721 | 9.33 | **0.1517** |
| **Sum** | | | 61.49 | **1.0000** |

**Step 2: weighted average.** Agents without a score are dropped and the remaining weights renormalized:

~~~text
weighted average = Σ (weight_i × score_i) / Σ weight_i     (sum over agents that produced a score)
~~~

**Step 3: score and label.** The weighted average is ranked against the weighted averages of the 1,388 training rows (mid-rank percentile, as in 28.1):

~~~text
score = 1 + 9 × percentile
label = LOW if percentile ≤ 0.30, MODERATE if ≤ 0.70, else HIGH   (score cut-offs 3.7 / 7.3)
~~~

In weighted-average units the 30th and 70th percentiles of the training rows are 4.76 and 6.31.

**Worked example** (AAPL's four agent scores from the 2026-12-05 run before the data refresh: Fundamental 5.52, Market 4.72, Sentiment 5.60, Macro 7.40; used here only to show the arithmetic with the current weights):

| Agent | Weight | Score | Weight × score |
|---|---:|---:|---:|
| Fundamental | 0.2256 | 5.52 | 1.2453 |
| Market | 0.4491 | 4.72 | 2.1198 |
| Sentiment | 0.1736 | 5.60 | 0.9722 |
| Macro | 0.1517 | 7.40 | 1.1226 |
| **Sum** | **1.0000** | | **5.4598** |

Weighted average 5.460 lies between 4.76 and 6.31. Its percentile among training rows is 0.4705, so score = 1 + 9 × 0.4705 = **5.23**, label **MODERATE** (`critic_rule.predict` gives weighted_average 5.460, percentile 0.4705, score 5.23 MODERATE ✓).

**If sentiment were missing:** (1.2453 + 2.1198 + 1.1226) / (0.2256 + 0.4491 + 0.1517) = 4.4876 / 0.8264 = 5.430, which is then ranked the same way (percentile 0.4625, score 5.16 MODERATE).

**Claude critic.** When the Claude critic is on, it receives these weights, the formula and the rule's score. Code keeps its answer within ±1.0 point of the rule's score and re-labels it with 3.7 / 7.3 (`_anchor_llm_score`).

**Before 2026-12-04** the formula was Σ(weight × score) with hand weights 0.35 / 0.25 / 0.15 / 0.25 and labels at 3.5 / 6.0. For AAPL (sentiment 4.97 then): 1.785 + 1.180 + 0.7455 + 1.850 = 5.56 MODERATE.

### 28.7 Self-improving critic: applying a policy

~~~text
1. calibrated_i = C_i(score_i)        C_i = the agent's learned isotonic curve (lookup + linear interpolation)
2. raw          = Σ w_i × calibrated_i / Σ w_i      (agents with a score)
3. quantile     = rank of raw among the training predictions (stored as 101 quantile knots)
4. score        = 1 + 9 × quantile ;  label = 30/40/30 on quantile
~~~

Step 3 is needed because an average squeezes predictions toward the middle. Ranking them restores the 30/40/30 spread that the labels assume.

**AAPL with v1 (active until 2026-12-04, now retired).** The market input is the volatility percentile: 1 + 9 × 0.3032 = 3.729.

| Agent | Score | Calibrated C_i(score) | Weight w_i | w_i × C_i |
|---|---:|---:|---:|---:|
| Fundamental | 5.10 | 0.4911 | 0.0060 | 0.00295 |
| Market | 3.729 | 0.3473 | 0.9926 | 0.34473 |
| Sentiment | 4.97 | 0.4842 | 0.0005 | 0.00024 |
| Macro | 7.40 | 0.5762 | 0.0008 | 0.00046 |
| **Sum** | | | **0.9999** | **0.34838** |

- raw = 0.34838 / 0.9999 = **0.3484**
- quantile = 0.3094
- score = 1 + 9 × 0.3094 = **3.78**
- label: 0.3094 > 0.30, so **MODERATE**

**AAPL with v2 (active since 2026-12-04).** The market input is the Mistral card score, 4.72.

| Agent | Score | Calibrated | Weight | w × C |
|---|---:|---:|---:|---:|
| Fundamental | 5.10 | 0.4911 | 0.0002 | 0.00010 |
| Market | 4.72 | 0.4217 | 0.9932 | 0.41883 |
| Sentiment | 4.97 | 0.4842 | 0.0052 | 0.00252 |
| Macro | 7.40 | 0.5762 | 0.0014 | 0.00081 |
| **Sum** | | | **1.0000** | **0.42226** |

- raw = **0.4223**
- quantile = 0.4684
- score = 1 + 9 × 0.4684 = **5.22**, so **MODERATE**

Review: the quantile falls in a bin whose training hit rate is 64%. That bin is not among the 4 least reliable, so no review is required.

The calibrated value of an agent with no signal stays close to 0.5 for any score. Fundamental is 0.49 and sentiment 0.48 here, which is why their weights go to about 0.

### 28.8 Self-improving critic: learning a policy

**Truth for each company on each date**, ranked against the other companies on the same date:

~~~text
vol_pct   = percentile of realized annualized volatility over the next 60 trading days
dd_pct    = percentile of maximum drawdown over the next 60 trading days
target    = percentile of (vol_pct + dd_pct) / 2
label     = 30/40/30 on target
~~~

**Calibration (isotonic regression).** For each agent, find the non-decreasing function C that minimizes Σ (target − C(score))² over training rows. Higher score can never mean lower risk.

**Weights.** Minimize:

~~~text
mean over rows of ( Σ w_i C_i / Σ w_i − target )²  +  λ × Σ (w_i − w0_i)²
subject to w_i ≥ 0 and Σ w_i = 1
~~~

- w0 = current weights (0.35, 0.25, 0.15, 0.25).
- λ is picked from {0, 0.003, 0.03, 0.3} by 5-fold cross-validation, where all of a company's rows stay in the same fold. For v2, λ = 0 was chosen.
- The solver is SLSQP (scipy).

**Review flag.** Training predictions are cut into 20 equal quantile bins. Each bin's hit rate is (hits + 1) / (n + 2), Laplace-smoothed. The 4 bins with the lowest hit rate are flagged.

### 28.9 Evaluation metrics

~~~text
accuracy        = correct labels / rows
F1 (one label)  = 2·TP / (2·TP + FP + FN)
macro F1        = average of F1 over LOW, MODERATE, HIGH
Spearman ρ      = Pearson correlation of the ranks of score and target; computed within each date, then averaged
rank MAE (pts)  = 100 × mean | rank-percentile of score − target |   (within each date)
~~~

**Bootstrap 95% interval of a difference** (learned − current). Resample companies with replacement 1,000 times (seed 42), keeping all of a company's dates together. Recompute both metrics on each sample. The interval runs from the 2.5th to the 97.5th percentile of the 1,000 differences.

**Gate.** Pass if the lower end of the Spearman-gain interval is above 0 and macro F1 falls by at most 0.02.

For v2 on validation: Spearman gain 0.131 with interval [0.064, 0.205], so it passes. Macro F1 rose by 0.261, so it passes.

**Diebold–Mariano test with HLN correction** (used in section 27.9). For each test date *t* = 1…n, let d_t be the metric of variant A minus the metric of variant B, signed so that positive means A is better.

~~~text
d̄         = (1/n) Σ d_t
γ_k       = (1/n) Σ_{t=k+1..n} (d_t − d̄)(d_{t−k} − d̄)              autocovariance at lag k
σ²_NW     = γ_0 + 2 Σ_{k=1..L} (1 − k/(L+1)) γ_k                  Newey–West, L = 5 lags
DM        = d̄ / sqrt(σ²_NW / n)
DM_HLN    = DM × sqrt( (n + 1 − 2h + h(h−1)/n) / n ),  h = 1
p-value   = 2 × (1 − F_t(|DM_HLN|; df = n − 1))                     Student t, two-sided
~~~

The number of lags is L = round(60 / 10) − 1 = 5: outcome windows are 60 trading days long, and test dates are about 10 trading days apart, so neighbouring dates share data. With only n = 6 dates, the lag sum is capped at n − 1 = 5.

**Worked example** (all history vs current, Spearman ρ, Mistral ledger). The per-date gains from Table F are 0.160, 0.134, 0.142, 0.163, 0.161 and 0.128. Their mean is d̄ = 0.148. The gains vary very little between dates, so σ²_NW is small, DM_HLN is large, and p < 0.001.

