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

Section 27 answers the common questions: how the models were evaluated, where each risk score comes from, how LOW / MODERATE / HIGH are assigned, and what the self-improving critic does and whether it improved.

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
| Critic (current) | weighted average: Fundamental 0.35, Market 0.25, Sentiment 0.15, Macro 0.25, then the Claude debate may revise it |
| Self-improving critic | each agent's score is calibrated to a real-risk percentile, then combined with learned weights (27.4); score = 1 + 9 x percentile |

### 27.3 How are LOW, MODERATE and HIGH assigned?

There are two rules in the system.

**Rule A: percentile rule (Fama-French 30/40/30).** Used by the market agent and the self-improving critic. Companies are ranked against the training companies on the same date:

| Label | Percentile | Score |
|---|---|---|
| LOW | bottom 30% | up to 3.7 |
| MODERATE | middle 40% | 3.7 to 7.3 |
| HIGH | top 30% | above 7.3 |

This follows Fama & French (1993). Quantiles are used because forward volatility has no natural three clusters, so fixed volatility cut-offs would be arbitrary.

**Rule B: fixed score cut-offs.** Used by the current critic, sentiment and macro:

| Label | Score |
|---|---|
| LOW | 3.5 or below |
| MODERATE | above 3.5 up to 6.0 |
| HIGH | above 6.0 |

Fundamental FinBERT predicts the label directly, as a classifier. The macro model's labels come from terciles of the training period's forward volatility (agents/macro/macro_v2/label_thresholds.json).

The ground-truth label used for evaluation is always Rule A, applied to what really happened.

### 27.4 What does the self-improving critic do?

The current critic combines the four agents with fixed weights that were chosen by hand. The self-improving critic learns the weights from evidence instead: it looks back at what each agent said in the past and what actually happened to each stock afterwards.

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

Correlation of each agent's score with the real outcome, per date, on the learning dates (v1 ledger, market = volatility percentile):

| Agent | Spearman with outcome |
|---|---:|
| Market | 0.77 |
| Macro | 0.26 |
| Sentiment | 0.07 |
| Fundamental | 0.01 |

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
| Status | used for the main verdict | active | candidate, awaiting approval |

**Reading the table**
- **Both learned policies clearly beat the fixed weights.** For v2 on validation, the Spearman gain is +0.13 with a 95% interval of [0.06, 0.20], and macro F1 rises by 0.26.
- **v1 and v2 are statistically equal.** With 75 test companies, a few points of difference is within noise. v2's advantage is that it learned from the same Mistral score the app displays.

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

