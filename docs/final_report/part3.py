"""Chapter 5 (Data Analytics and Intelligent System) and Chapter 6 (System Evaluation and Visualization)."""


def chapter5(r):
    r.h1("Chapter 5 Data Analytics and Intelligent System")
    r.h2("5.1 System Requirements Analysis")
    r.p("The system boundary runs from public-data ingestion to a delivered, auditable verdict for 519 S&P 500 and "
        "NASDAQ-100 companies, plus the offline learning loop that evaluates and improves the critic. Trading, portfolio "
        "execution and personal financial advice are outside the boundary, and the dashboard labels every answer as "
        "research guidance. Table 37 lists the actors and Table 38 the use cases.")
    r.table("System Actors", ["Actor", "Type", "Role"], [
        ["Analyst", "Primary", "Searches companies, reads and generates verdicts, runs debates, asks questions, compares peers, opens \"Why this score?\" and \"Track record\""],
        ["Reviewer (instructor, risk officer)", "Primary", "Audits Policy A to H evidence, contradictions, review flags and monitoring lineage"],
        ["Model owner", "Primary", "Builds the outcome ledger, learns a candidate policy, reviews the gate report, promotes or rolls back"],
        ["Data engineer", "Primary", "Runs and monitors the Airflow pipeline, the macro v2 build and the as-of refresh"],
        ["ML engineer", "Primary", "Trains and evaluates FinBERT and LoRA models on Colab, Hugging Face Jobs or a laptop GPU; manages the inference endpoint"],
        ["Yahoo Finance, SEC EDGAR, FRED/ALFRED, news providers", "External system", "Supply prices, filings, macro series and headlines"],
        ["Hugging Face Inference Endpoint", "External system", "Serves the Mistral-7B market model"],
        ["Anthropic Claude API", "External system, optional", "Serves the optional LLM critic"],
    ], widths=[1.9, 1.2, 3.3], size=9)
    r.table("Use Cases", ["ID", "Use case", "Actor", "Interface"], [
        ["UC1", "Browse and filter the 519-company universe by label and sector", "Analyst", "GET /api/companies"],
        ["UC2", "View a company: price chart, risk summary, verdict card, key stats", "Analyst", "GET /api/verdicts/{ticker}, /prices"],
        ["UC3", "Run a full four-agent analysis saved as JSON and PDF", "Analyst", "POST /api/verdict (critic)"],
        ["UC4", "Run a debate review of agent contradictions", "Analyst", "POST /api/verdict (debate)"],
        ["UC5", "Ask a natural-language investment-risk question", "Analyst", "POST /api/chat"],
        ["UC6", "Compare a company with a peer", "Analyst", "GET/POST /api/compare"],
        ["UC7", "Audit evidence priority, freshness and lineage", "Reviewer", "/feature-priority, /api/monitoring"],
        ["UC8", "See why the score is what it is: current critic vs learned rule", "Analyst, reviewer", "POST /api/self-improving/compare"],
        ["UC9", "See a company's track record against realized outcomes", "Analyst, reviewer", "GET /api/self-improving/company/{ticker}"],
        ["UC10", "Learn, gate, promote or roll back a critic policy", "Model owner", "agents.learning.policy CLI; /api/self-improving/status, /promote"],
        ["UC11", "Refresh the data pipeline to an as-of date", "Data engineer", "Airflow DAGs; refresh_as_of.py"],
        ["UC12", "Train and compare models", "ML engineer", "HF Jobs, Colab notebooks, /api/models/training"],
    ], widths=[0.6, 3.0, 1.2, 1.6], size=9)
    r.h3("Data Analytics and Machine Learning Functions")
    r.bullets([
        "**Feature engineering:** returns, rolling and annualized volatility, beta, drawdown, 52-week and SMA gaps, "
        "point-in-time SEC ratios, headline polarity, 29 macro variables and rolling sector sensitivities.",
        "**Ranking and classification:** a 1 to 10 score and a 30/40/30 label for each agent and for the verdict.",
        "**Forecasting:** company volatility ranking (market) and 60-day sector volatility (macro).",
        "**Combination:** Bates–Granger weights for the current critic; isotonic calibration and learned weights for the "
        "self-improving critic; optional Claude critic anchored to the rule.",
        "**Reasoning:** LangGraph debate and retrieval of term definitions.",
        "**Evidence ranking and monitoring:** feature priority and freshness; run lineage in MLflow or JSONL.",
    ])
    r.p("Non-functional requirements are traceability of every claim to a data source, a named fallback for every agent "
        "(Policy H), reproducibility from documented commands, API keys only in environment variables, a fixed cloud "
        "budget, and response times within 1 second for interactive reads and 5 seconds for a full verdict when models "
        "are warm (tested in Section 6.3).")

    r.h2("5.2 System Design")
    r.p("The system has four layers: data, agents, reconciliation, and service and presentation (Figure 23). Table 39 "
        "maps the layers to code.")
    r.figure("fig/f_architecture.png", "System Architecture", width=6.4)
    r.table("Architecture Layers and Components", ["Layer", "Components (code)", "Responsibility"], [
        ["Data", "data_preprocessing/ (ingest, clean, eda, split, refresh_as_of, news collectors); agents/macro/macro_v2/", "Collect, clean, score and split; build the point-in-time macro panel; refresh to an as-of date"],
        ["Evaluation and learning", "agents/evaluation/ (holdout, build_forward_targets, feature_priority); agents/learning/ (ledger, market_mistral, policy, walk_forward, bates_granger); agents/fundamental/outcome_training.py", "Frozen split, forward targets, outcome ledgers, critic weights and policies"],
        ["Agents (AI)", "agents/fundamental/, agents/market/ (prompt, labels, live_scoring, remote_client), agents/sentiment/, agents/macro/, agents/shared/financial_rag.py", "Produce scored, evidenced claims"],
        ["Reconciliation (AI)", "agents/orchestrator/ critic_agent.py, critic_rule.py, critic_weights.json, debate_state_machine.py, policy_evidence.py, verdict_report.py, monitoring.py", "Combine claims, debate, attach Policy A to H, write JSON and PDF, log lineage"],
        ["Service", "src/api/server.py (FastAPI, 23 routes)", "Serve data, run agents, chat, compare, self-improving endpoints"],
        ["Presentation", "frontend/index.html, app.js, styles.css, Chart.js", "Risk Console"],
    ], widths=[1.2, 3.1, 2.1], size=9)
    r.h3("Execution Modes and Self-Healing")
    r.p("The SYSTEM_MODE environment variable selects baseline or self_healing mode. In self_healing mode a specialist "
        "is retried when one of the signals in Table 40 is detected; if the retry also fails, the agent returns a "
        "conservative structured fallback and the verdict is flagged requires_human_review: true. Confidence is never "
        "raised to pass a threshold. Retries are bounded; a retry can recover from a timeout or malformed JSON but cannot "
        "create missing data, which still ends in a named fallback disclosed under Policy H.")
    r.table("Self-Healing Triggers", ["Failure signal", "Trigger", "Action"], [
        ["Invalid or incomplete JSON", "Output fails the claim schema", "Retry once"],
        ["Timeout or model/API failure", "Request times out or errors (for example the endpoint is waking up)", "Retry twice"],
        ["Internal parse error", "Agent reports a parse-error signal", "Retry once"],
        ["Low confidence", "Confidence below SELF_HEALING_MIN_CONFIDENCE (0.50)", "Retry once"],
        ["Missing or fallback evidence", "Evidence absent or claim type is a fallback", "Retry once"],
    ], widths=[1.8, 3.2, 1.4])
    r.table("Failure and Fallback Matrix", ["Failure", "Result"], [
        ["Market Hugging Face endpoint asleep or offline", "Past-volatility percentile score, with the reason shown in plain words"],
        ["Mistral answer unreadable", "Parser reads the two fields from partial text; otherwise past-volatility percentile"],
        ["Fundamental FinBERT unavailable", "Deterministic ratio score"],
        ["SEC data missing", "Low-confidence fundamental fallback"],
        ["Sentiment FinBERT unavailable / no relevant headlines", "VADER baseline / NO_NEWS_FALLBACK"],
        ["Macro v2 forecast unavailable", "Local FRED rules"],
        ["Claude unavailable or invalid output", "Bates–Granger rule critic"],
        ["LangGraph or MLflow not installed", "Equivalent local state machine; JSONL monitoring"],
        ["Saved verdict absent", "Gold-backed API fallback, labeled as such"],
    ], widths=[2.8, 3.6])
    r.h3("Retrieval Grounding")
    r.p("Retrieval has two layers. Ticker-specific retrieval returns company evidence from Silver and Gold, filtered by "
        "ticker so one company's evidence is never assigned to another. A curated financial-terms base "
        "(data/rag/financial_terms.jsonl, 52 entries) supplies definitions, formulas, thresholds, priority rules and "
        "required evidence fields for leverage, cash coverage, margins, volatility, beta, drawdown, sentiment, article "
        "count, confidence and agent disagreement. The agent cards list the rules retrieved for each run, for example "
        "\"Negative net income, Cash-to-debt coverage, Debt-to-EBITDA\" for the Fundamental agent and \"10-year Treasury "
        "yield, Consumer Price Index, High yield credit spread, Federal funds rate\" for the Macro agent.")
    r.h3("Platform and Cloud Integration")
    r.bullets([
        "**Google Cloud:** one Cloud Storage bucket per Medallion layer and BigQuery analytics tables.",
        "**AWS:** the macro v2 build runs on EC2 and copies output to S3; the Redshift warehouse DAG is paused.",
        "**Apache Airflow 2.8.1:** pipeline DAGs plus the macro_v2_pipeline DAG.",
        "**Hugging Face:** Jobs train and evaluate the market adapters and upload them to private repositories; the merged "
        "Mistral model is served by a protected Inference Endpoint (one A10G, Text Generation Inference) that scales to "
        "zero after about 15 idle minutes; a one-off L4 job produced the latest macro forecasts.",
        "**Google Colab and Google Drive:** macro LoRA training; adapters and metrics stored on Drive.",
        "**GitHub and Linear:** pull requests with CI tests linked to Linear issues.",
    ])
    r.h3("Data Management Design")
    r.table("Data Stores", ["Store", "Format", "Contents", "Size"], [
        ["Bronze", "CSV, Parquet", "Raw EDGAR facts, Yahoo OHLCV, FRED pulls with publication dates, news", "EDGAR ≈ 200k facts; news 256,749 rows"],
        ["Silver", "CSV, Parquet", "Wide point-in-time EDGAR in USD millions; engineered price features; business-day macro panel", "519 price files; 515 EDGAR files"],
        ["Gold", "CSV, Parquet, JSONL", "Risk scores, splits, fine-tuning data, feature priority, macro evaluation set", "519 companies; 2,454 sector-months"],
        ["Eval", "CSV, JSONL", "Frozen split and source table; forward market prompts; price snapshot for prompt parity", "1,579 prompts"],
        ["Learning", "CSV, JSONL, JSON", "Outcome ledgers, Mistral cache, policies (active, candidate, history), gate reports", "2,512 and 6,531 rows; policies v1–v3"],
        ["Verdicts", "JSON, PDF", "Per-ticker critic and debate verdicts", "One per analyzed ticker"],
        ["Monitoring", "MLflow or JSONL", "Run type, timestamp, score, confidence, contradictions, policy statuses", "One per run"],
    ], widths=[0.9, 1.1, 3.0, 1.4], size=9)
    r.p("The Gold risk table is the company list's system of record; the verdict JSON is the record of each analysis; "
        "and data/learning/policies/active.json is the record of which learned policy is live.")
    r.h3("User Interface: the Risk Console")
    r.p("The Risk Console was redesigned on 4 December 2026 in the style of a trading app (Figure 24). The top bar holds "
        "search and JSON/PDF downloads. The left side shows the company, last close and the change over the selected "
        "range, a price chart (green when the price rose, red when it fell; ranges 1M to All), a one-sentence risk "
        "summary with \"What raises the risk\" and \"What lowers the risk\", key stats and a question box. The right side "
        "holds the risk verdict card (gauge from 1 to 10, confidence, review status, old rule → learned rule) with "
        "buttons for \"Why this score?\", \"Track record\" and \"Run debate review\", and the company list filtered by "
        "High, Moderate and Low. Below are the agent cards (Figure 25), the \"Why this score?\" panel (Figure 26), the "
        "track record (Figure 27), and research and audit panels: models behind each agent, Policy A to H, "
        "contradictions, freshness, comparison and monitoring. System errors are written in plain words, for example "
        "\"The Mistral market model was offline for this run, so the market score used the price-volatility rule "
        "instead.\"")
    r.figure("shots/top_AAPL.png", "Risk Console Overview for AAPL (As-of 2026-11-30)", width=6.4)
    r.figure("shots/agentsSection.png", "Agent Cards for AAPL with Model, Evidence and Retrieved Rules", width=5.6)

    r.h2("5.3 Intelligent Solution")
    r.p("The solution is a combination approach: each specialist solves one problem, the critic combines them with "
        "cited weights, the debate checks for contradictions, and the self-improving critic shows what weights learned "
        "from outcomes would say (Table 43).")
    r.table("Solution per Targeted Problem", ["Problem", "Developed models", "Applied at run time", "Combination"], [
        ["P1 Fundamental", "M1 rules, M2 FinBERT (rule-trained, then outcome-trained)", "M2 outcome-trained; M1 if the model is unavailable", "Weight 0.23"],
        ["P2 Market", "M3 rules and volatility percentile, M4a Qwen, M4b Phi, M4c Mistral", "M4c on the HF endpoint, calibrated; M3 percentile if unavailable", "Weight 0.45"],
        ["P3 Sentiment", "M5 FinBERT, M6 VADER", "M5, then M6, then the no-news fallback", "Weight 0.17"],
        ["P4 Macro", "M7 Ridge, M8 GBM, M9 Qwen/Phi LoRA", "M9 Phi-4-mini forecast for the company's sector; FRED rules if unavailable", "Weight 0.15"],
        ["P5 Reconciliation", "M10 critic, M11 debate", "Both, on demand", "Final verdict with Policy A to H"],
        ["P6 Self-improvement", "M12 policies v1, v2, v3", "Active policy v2 applied beside the critic", "Shown as the learned rule; human promotion"],
    ], widths=[1.2, 2.0, 2.2, 1.0], size=9)
    r.h3("Agent Claims")
    r.p("Every agent returns the same JSON claim: agent name, score from 1 to 10, label, confidence, claim type (for "
        "example FINBERT_MODEL_INFERENCE, LORA_MODEL_INFERENCE, MACRO_V2_LORA_FORECAST, or a named fallback such as "
        "MARKET_VOLATILITY_PERCENTILE), evidence, and positive and negative signals. Model labels are converted to "
        "30/40/30 rank labels with the agent's own label kept as model_label. When Yahoo reports no beta for a company "
        "(six companies, including SNDK), the market card shows the beta computed from returns, the same value the model "
        "was given (SNDK 2.88), instead of a 1.00 placeholder.")
    r.h3("Critic and Debate Algorithm")
    r.p("The critic computes the Bates–Granger weighted average of the available agent scores, ranks it among the "
        "training rows' weighted averages, and reports score = 1 + 9 × percentile with a 30/40/30 label (Section 4.5). "
        "Scores above the training range are capped: SNDK's weighted average of 8.20 is above every training row "
        "(maximum 8.08), so its score is 10.0. The optional Claude critic writes the narrative verdict; it receives the "
        "weights and the rule's score, and code clamps its score to within ±1.0 of the rule and relabels it. The debate "
        "graph runs four states:")
    r.numbered([
        "**Collect** the four agent claims.",
        "**Critique:** record a contradiction for label disagreement (HIGH severity when one agent says LOW and another "
        "HIGH), a score spread of 2.0 or more, confidence below 0.50, or a fallback claim.",
        "**Revise** (at most two rounds): an agent whose support, min(1, evidence items / 3) × confidence, is below 0.55 "
        "moves its score 25% toward the median of the other agents (score = 0.75 × score + 0.25 × median).",
        "**Synthesize** the final verdict and a debate summary.",
    ])
    r.p("Guardrails then apply: disagreement, a score gap of 2 or more, missing news, any fallback claim or evidence "
        "older than 90 days set requires_human_review and cap confidence at 0.55. The learned rule asks for review only "
        "when its quantile falls in one of its least reliable bins (about 20% of cases).")
    r.figure("shots/whyscore.png", "\"Why this score?\" Panel: Current Critic and Learned Rule for AAPL", width=5.6)
    r.figure("shots/trackrecord.png", "\"Track Record\" Panel: AAPL Verdicts at Past Dates Against Realized Outcomes", width=5.8)
    r.h3("Policy A to H Evidence Trail")
    r.table("Policy A to H Checks Attached to Every Verdict", ["Policy", "Check", "Example (AAPL, as-of 2026-11-30)"], [
        ["A", "Data provenance: verdict uses persisted Silver and Gold tables and captured specialist outputs", "Pass"],
        ["B", "Data freshness: as-of dates and evidence age", "Pass; prices, SEC, macro and news all to 2026-11-30"],
        ["C", "Fundamental evidence", "FinBERT on ratios from the latest annual report: long-term debt elevated relative to cash"],
        ["D", "Market volatility evidence", "Mistral placed AAPL at the 38th percentile (4.38); annualized volatility 25.11%; beta 1.07; drawdown −13.80%"],
        ["E", "News sentiment evidence", "40 headlines: 16 positive, 13 neutral, 11 negative; rated text shown"],
        ["F", "Macro environment evidence", "Phi-4-mini forecast for XLK: 18.00% annualized volatility, HIGH by rank"],
        ["G", "Agent disagreement review", "Agents disagree on labels; spread 2.37 points → review"],
        ["H", "Confidence and fallback disclosure", "No fallbacks; confidence capped at 0.55 because of disagreement"],
    ], widths=[0.6, 2.5, 3.3], size=9)
    r.h3("Outputs and APIs")
    r.p("A verdict contains the final score, label, confidence, recommendation, disagreement and human-review flags, "
        "drivers, offsets, the agent outputs and the Policy A to H trail; a debate verdict adds the contradictions and "
        "revision rounds. Artifacts are written as <TICKER>_risk_verdict.json, <TICKER>_risk_verdict.pdf and "
        "<TICKER>_debate_verdict.json, and every run is logged. LLM services are switched on by environment variables "
        "(CRITIC_LLM_ENABLED, MARKET_LORA_ENABLED, MARKET_LORA_REMOTE_URL, FUNDAMENTAL_FINBERT_ENABLED), each with a "
        "deterministic fallback. Table 45 lists the 23 routes and Figure 28 shows the generated documentation.")
    r.table("FastAPI Service Routes", ["Method", "Route", "Purpose"], [
        ["GET", "/", "Risk Console page"],
        ["GET", "/api/health, /api/runtime", "Health check; which models and modes are active"],
        ["GET", "/api/models/training", "Training curves and model registry"],
        ["POST", "/api/agents/market-lora/predict", "Direct market model test"],
        ["POST", "/api/chat, /api/chat/feedback", "Natural-language answer; save rating and correction"],
        ["GET", "/api/companies, /api/companies/{ticker}", "Company list; company detail"],
        ["GET", "/api/companies/{ticker}/prices, /feature-priority", "Price history; evidence priority and freshness"],
        ["GET, POST", "/api/compare", "Peer comparison (optionally with a debate per company)"],
        ["GET", "/api/verdicts/{ticker}", "Saved verdict or Gold fallback"],
        ["POST", "/api/verdict", "Run a critic or debate analysis"],
        ["GET", "/api/self-improving/status, /overview, /scores", "Active policy, held-out results, learned scores"],
        ["GET", "/api/self-improving/company/{ticker}", "Track record at past dates"],
        ["POST", "/api/self-improving/compare, /promote", "Current vs learned rule for one company; promote a candidate"],
        ["GET", "/api/monitoring, /api/artifacts/{ticker}/pdf", "Run lineage; verdict PDF"],
    ], widths=[0.8, 2.8, 2.8], size=9)
    r.figure("shots/swagger.png", "Automatically Generated API Documentation (Swagger UI)", width=6.0)

    r.h2("5.4 System Supporting Environment")
    r.table("Supporting Environment", ["Category", "Technologies", "Role"], [
        ["Language and runtime", "Python 3.12 (pinned in CI)", "All pipeline, agent and API code"],
        ["Data processing", "pandas, NumPy, SciPy, PyArrow", "Cleaning, features, Parquet I/O"],
        ["Data access", "yfinance, fredapi, SEC EDGAR API, Finnhub, NewsAPI, GDELT, Google News RSS, requests", "Ingestion"],
        ["Machine learning", "scikit-learn (Ridge, HistGradientBoosting, isotonic regression, metrics), SciPy (SLSQP)", "Classical models, calibration, critic learning, evaluation"],
        ["Deep learning", "PyTorch (CUDA, Apple MPS), transformers, datasets, PEFT, bitsandbytes", "FinBERT fine-tuning, LoRA and QLoRA"],
        ["Model hosting", "Hugging Face Hub (private), Jobs, Inference Endpoints (Text Generation Inference)", "Adapters, training runs, Mistral serving"],
        ["NLP", "ProsusAI/finbert, vaderSentiment", "Filing and sentiment classification"],
        ["Agent orchestration", "LangGraph (local fallback); Anthropic Claude API (optional)", "Debate graph; optional LLM critic"],
        ["Retrieval", "ChromaDB, financial_terms.jsonl", "Company evidence and term definitions"],
        ["Experiment tracking", "MLflow (JSONL fallback)", "Run lineage and monitoring"],
        ["Pipeline orchestration", "Apache Airflow 2.8.1 in Docker", "Pipeline DAGs and the macro v2 DAG"],
        ["API and frontend", "FastAPI, Uvicorn, HTML, CSS, JavaScript, Chart.js", "Serving and the Risk Console"],
        ["Reporting", "Matplotlib, PDF scorecard generator, python-docx", "Charts, verdict PDFs, this report"],
        ["Testing", "pytest / unittest (97 tests), GitHub Actions, Playwright", "Unit tests, CI, browser checks"],
        ["Compute", "Google Colab (A100, T4), Hugging Face A10G and L4, Apple MPS, AWS EC2", "Training, serving, macro build"],
        ["Storage and warehouse", "Google Cloud Storage, BigQuery, AWS S3, Amazon Redshift (paused)", "Medallion layers and analytics tables"],
    ], widths=[1.4, 3.2, 1.8], size=9)
    r.p("**Configuration.** API keys and tokens (FRED_API_KEY, NEWS_API_KEY, FINNHUB key, ANTHROPIC_API_KEY, HF_TOKEN) "
        "come from environment variables or an untracked .env file loaded with python-dotenv, and are never printed or "
        "logged. Model switches and paths (FUNDAMENTAL_FINBERT_MODEL_DIR, MARKET_LORA_REMOTE_URL, "
        "MARKET_LORA_SCORE_SCHEME=v1, SENTIMENT_FINBERT_MODEL) are environment variables; pipeline settings are in config.py; "
        "fitted critic weights are in agents/orchestrator/critic_weights.json; the active policy is "
        "data/learning/policies/active.json.")
    r.p("**Running the system.** After installing the requirements and setting the keys, the pipeline runs through the "
        "Airflow DAGs or the scripts in data_preprocessing/; the refresh runs with python3 -m "
        "data_preprocessing.refresh_as_of prices|edgar|report --as-of 2026-11-30; and the service starts with uvicorn "
        "src.api.server:app --host 127.0.0.1 --port 8766, which serves the Risk Console at /frontend/index.html and the "
        "API documentation at /docs. Appendix C lists the commands that reproduce every result.")


def chapter6(r):
    r.h1("Chapter 6 System Evaluation and Visualization")
    r.h2("6.1 Analysis of Model Execution and Evaluation Results")
    r.p("Every model output was evaluated against labeled targets: the realized 60-day outcome for agents and critics, "
        "realized sector volatility for the macro model, and the parsed JSON for generative models.")
    r.h3("Methodology")
    r.bullets([
        "Precision = TP / (TP + FP) and recall = TP / (TP + FN) per class; F1 is their harmonic mean; macro F1 averages "
        "F1 over LOW, MODERATE and HIGH (Section 4.4).",
        "Accuracy = correct / total, reported beside the always-MODERATE floor (accuracy 0.32 to 0.38, macro F1 0.16 to "
        "0.18 on the 30/40/30 test sets).",
        "Confusion matrices with true classes as rows and predictions as columns.",
        "Loss: cross-entropy for FinBERT and next-token loss for the LLMs, per epoch; log loss and percentile MSE for "
        "the outcome-trained FinBERT.",
        "Spearman correlation between score and realized risk, within each date, with 95% bootstrap intervals; "
        "Diebold–Mariano tests over time.",
    ])
    r.h3("Confusion Matrix of the Current Critic")
    r.p("Table 47 gives the confusion matrix of the Bates–Granger critic on held-out company-dates, and Table 48 the "
        "per-class results. Most errors fall between adjacent classes; on test, only 4 of 300 rows were labeled LOW when "
        "the truth was HIGH or the reverse. MODERATE is the hardest class, as expected for the middle band of a "
        "continuous outcome.")
    r.table("Confusion Matrix of the Current Critic (Rows: Realized Label; Columns: Predicted)", ["Split", "Realized", "LOW", "MODERATE", "HIGH", "Total"], [
        ["Validation", "LOW", "**58**", "34", "6", "98"],
        ["", "MODERATE", "15", "**76**", "28", "119"],
        ["", "HIGH", "3", "24", "**76**", "103"],
        ["Test", "LOW", "**51**", "28", "3", "82"],
        ["", "MODERATE", "22", "**60**", "38", "120"],
        ["", "HIGH", "1", "25", "**72**", "98"],
    ], note="ledger_mistral_fundv2.csv, learning dates; Bates–Granger weights and 30/40/30 labels as deployed.", widths=[1.0, 1.1, 0.9, 1.1, 0.9, 0.9])
    r.table("Per-Class Results of the Current Critic", ["Split", "Class", "Precision", "Recall", "F1", "Support"], [
        ["Validation", "LOW", "0.763", "0.592", "0.667", "98"],
        ["", "MODERATE", "0.567", "0.639", "0.601", "119"],
        ["", "HIGH", "0.691", "0.738", "0.714", "103"],
        ["", "Macro average (accuracy 0.656)", "0.674", "0.656", "**0.660**", "320"],
        ["Test", "LOW", "0.689", "0.622", "0.654", "82"],
        ["", "MODERATE", "0.531", "0.500", "0.515", "120"],
        ["", "HIGH", "0.637", "0.735", "0.682", "98"],
        ["", "Macro average (accuracy 0.610)", "0.619", "0.619", "**0.617**", "300"],
    ], widths=[1.0, 2.0, 0.9, 0.8, 0.8, 0.9])
    r.h3("Why the Market Agent Carries the Signal")
    r.p("The self-improving critic put about 99% of its weight on the market agent, and Bates–Granger gives it the "
        "largest weight (0.45). This is a finding about the target, not a bug. The outcome is the next 60 trading days of "
        "price volatility and drawdown, and volatility is persistent (Engle, 1982; Bollerslev, 1986; Andersen et al., "
        "2003). Forecast-combination theory says a forecast that adds no information beyond another should get zero "
        "weight (Chong & Hendry, 1986; Harvey et al., 1998), which is what the learner found. Accounting data predicts "
        "distress over a year or more (Altman, 1968), and media tone acts over days (Tetlock, 2007), so neither is expected "
        "to predict 60-day volatility. Macro is a sector-level signal that moves many stocks together, so it separates "
        "companies poorly within one date. The other agents still explain why a company is risky, trigger human review, "
        "and may matter for longer-horizon targets such as credit risk.")
    r.h3("History: Agreement with the Gold Composite (November 2026)")
    r.p("The evaluation reported at the November integration (commit 85f8cf5) graded verdicts against the team's own "
        "Gold composite label. All 519 runs completed, but agreement was low (macro F1 0.322 against a majority baseline "
        "of 0.274, accuracy 0.669 against 0.699) because missing Silver files, sparse news and the macro fallback pushed "
        "three of four agents to neutral scores: 401 Fundamental, 396 Market, 510 Sentiment and 519 Macro fallbacks. "
        "Those causes are now fixed: every agent runs on its model for every company with data, and the evaluation "
        "uses realized outcomes instead of the composite. Five debates at that time (AAPL, ARES, JPM, COIN, XOM) each "
        "found 4 to 6 contradictions and ran one revision round without changing a final label.")

    r.h2("6.2 Achievements and Constraints")
    r.table("Achievements by Targeted Problem", ["Problem", "Achievement", "Evidence"], [
        ["Data foundation", "Medallion pipeline for 519 companies; one point-in-time as-of date for every agent; SEC cleaning bug fixed; four-source news", "511 of 519 price files at 2026-11-30; stale SEC 94 → 3 companies; 256,749 headlines"],
        ["P1 Fundamental", "Diagnosed a near-random model; fixed units, train/serve skew and labels; retrained on outcomes", "Test ρ −0.03 → 0.473; macro F1 0.495; HIGH − LOW gap +30 pts"],
        ["P2 Market", "Three QLoRA models compared on point-in-time prompts; best served from a Hugging Face endpoint with exact calibration", "Mistral test ρ 0.924; common-outcome ρ 0.82"],
        ["P3 Sentiment", "Full coverage; company-focused, headline-first scoring; text repair", "519 of 519 companies; 3,668 headlines repaired"],
        ["P4 Macro", "Leakage-checked point-in-time forecasts; LoRA from no skill to best ranking; now live", "Test ρ 0.780; zero-shot ≈ 0.1"],
        ["P5 Reconciliation", "Cited critic rule; 30/40/30 labels everywhere; debate and Policy A to H on every verdict", "Test ρ 0.727 → 0.770; macro F1 0.443 → 0.617"],
        ["P6 Self-improvement", "Outcome ledger, learned policies, gate, human promotion, rollback, walk-forward test", "+0.148 ρ on all 6 dates, p < 0.001; v3 correctly blocked"],
        ["Product", "Redesigned Risk Console with \"Why this score?\" and \"Track record\"; 23 routes", "All tested endpoints return 200; unknown ticker returns 404"],
        ["Engineering", "CI on every push; 97 tests; budget kept", "97 passed, 1 deprecation warning"],
    ], widths=[1.2, 2.9, 2.3], size=9)
    r.table("Constraints Encountered", ["Constraint", "Impact", "Mitigation or next step"], [
        ["Paid GPU endpoint for the market model", "When paused, the market card falls back to the volatility rule; new prices create prompts not in the cache", "Scale-to-zero; plain-language fallback notice; cache of 2,512+ calls"],
        ["Short history of realized outcomes", "Only 6 walk-forward dates, all in April to July 2026, one market regime; overlapping windows", "Newey–West variance; rerun every two weeks as outcomes arrive"],
        ["60-day target favors price data", "Fundamental, sentiment and macro get little weight", "Add a longer-horizon target (6 to 12-month drawdown or credit events)"],
        ["Macro scores bunched", "6.40 already ranks at the 99th percentile; most sectors show HIGH", "Rebuild the reference after more forecasts; sector-relative labels"],
        ["FinBERT misreads contrarian headlines", "\"Meta: The AI Spending Fear Is Overdone\" rated NEGATIVE", "Entity-level, finance-tuned sentiment model"],
        ["Passing mentions", "A headline about another company can be picked up through its description", "Stricter entity matching"],
        ["Data gaps", "8 companies without November prices; ASML reports under IFRS", "Universe refresh; IFRS tag mapping"],
        ["Stale sentiment reference", "Ledger sentiment scores predate the headline fix", "Rebuild the ledger and refit"],
        ["Provider revisions", "Macro inputs are revised after release (XLY example)", "Stored forecasts kept; ALFRED vintages where available"],
        ["Single training seeds", "Run-to-run variation of up to 0.04 ρ", "Repeat with several seeds"],
        ["LLM level bias", "Macro LLMs predict 15.1% to 16.3% mean volatility against 19.0% actual", "Calibrate levels"],
    ], widths=[1.6, 2.5, 2.3], size=9)

    r.h2("6.3 System Quality Evaluation of Model Functions and Performance")
    r.p("Response times were measured on 4 December 2026 against a local Uvicorn server on an Apple-silicon laptop, "
        "first and second request (Table 51). All reads except the full company list answer in well under the 1-second "
        "target. The company list now takes 1.2 to 1.4 seconds because it merges the learned scores for all 519 "
        "companies; it was 0.21 seconds in November, so this target is no longer met and is listed as a fix.")
    r.table("Response-Time Targets and Measurements", ["Operation", "Target", "Measured (first / second)", "Met"], [
        ["GET /api/health", "< 1 s", "0.021 / 0.005 s", "Yes"],
        ["GET /api/companies (519 rows, with learned scores)", "< 1 s", "1.40 / 1.21 s", "No"],
        ["GET /api/verdicts/AAPL", "< 1 s", "0.008 / 0.007 s", "Yes"],
        ["GET /api/companies/AAPL/prices", "< 1 s", "0.004 / 0.004 s", "Yes"],
        ["GET /api/companies/AAPL/feature-priority", "< 1 s", "0.047 / 0.040 s", "Yes"],
        ["GET /api/monitoring (AAPL)", "< 1 s", "0.003 / 0.002 s", "Yes"],
        ["GET /api/self-improving/status", "< 1 s", "0.007 / 0.003 s", "Yes"],
        ["GET /api/self-improving/company/AAPL", "< 1 s", "0.028 / 0.065 s", "Yes"],
        ["POST /api/verdict, rule agents only (November)", "< 5 s", "1.75 s", "Yes"],
        ["POST /api/verdict with Mistral endpoint warm", "< 5 s", "Not formally timed; endpoint wake-up after scale-to-zero takes 1 to 4 minutes", "Partly"],
        ["Macro LLM inference", "< 1 s", "Phi-4-mini 0.33 s per answer", "Yes"],
        ["Market LoRA training (A10G)", "< 90 min", "Mistral 52 min, Phi 33 min, Qwen 25 min", "Yes"],
    ], widths=[2.6, 0.7, 2.4, 0.7], size=9)
    r.table("Correctness of Model Functions", ["Check", "Result"], [
        ["Unit tests (CI on push and pull request)", "97 of 97 pass: agent contracts, critic rule, relabeling, headline focus, text repair, market labels and prompt parity, ledger, policy, walk-forward, feature priority"],
        ["Critic rule", "Weights sum to 1; the agent with the smallest error gets the largest weight; score = 1 + 9 × percentile; Claude answer anchored within ±1.0 (tested)"],
        ["Split integrity", "Every evaluation checks fingerprint 94f2aef15b1a15c1; split source frozen"],
        ["Prompt parity", "Frozen market prompts checked against the price snapshot they were built from"],
        ["Batch robustness", "2,512 + 6,531 ledger rows scored; 26 and 55 rows without a Mistral answer, handled by fallback"],
        ["Input validation", "Unknown ticker returns HTTP 404 and writes no artifact"],
        ["LLM output validity", "Market LLMs 98.7% to 100% parseable; macro LLMs 100%"],
        ["Fallback disclosure", "Each fallback named in its claim type and under Policy H"],
        ["Model correctness", "Market ρ 0.924; Fundamental ρ 0.473; Macro ρ 0.780; critic ρ 0.770"],
    ], widths=[2.0, 4.4], size=9)
    r.table("Evaluation Against Requirements", ["Requirement", "Target", "Result", "Status"], [
        ["FR1–FR2 Data pipeline", "All sources ingested, layered, one as-of date", "Refreshed to 2026-11-30; point-in-time SEC and macro", "Met"],
        ["FR3 Specialist scoring", "Four agents score every company", "All on model paths; fallbacks disclosed", "Met"],
        ["FR4–FR5 Reconciliation and debate", "One verdict with contradictions recorded", "Bates–Granger critic; LangGraph debate", "Met"],
        ["FR6 Evidence trail", "Policy A to H and JSON/PDF artifacts", "Attached to every verdict", "Met"],
        ["FR7–FR8 Interface and monitoring", "Browse, filter, compare, ask; lineage", "Redesigned Risk Console; MLflow or JSONL", "Met"],
        ["FR9 Self-improvement", "Gate and human approval", "v2 approved; v3 blocked by the gate", "Met"],
        ["Market ranking", "Test ρ above rule baseline 0.841", "0.924", "Met"],
        ["Fundamental risk", "Positive test ρ; F1 above 0.33", "ρ 0.473; F1 0.495", "Met"],
        ["Volatility forecasting", "Pooled ρ ≥ 0.65 on test", "0.780 on 2022–24; 0.432 after cutoff", "Met on test, not after cutoff"],
        ["Critic", "Beat the hand rule on unseen companies", "ρ 0.770 vs 0.727; F1 0.617 vs 0.443", "Met"],
        ["Explainable claims", "100% schema-valid outputs", "Contract tests pass", "Met"],
        ["Latency", "Reads < 1 s; verdict < 5 s", "All reads but the company list; cold endpoint is slow", "Partly met"],
        ["Budget", "Hugging Face ≤ $10", "Kept under the cap", "Met"],
    ], widths=[1.7, 1.7, 2.1, 0.9], size=9)

    r.h2("6.4 System Visualization")
    r.p("Visualizations serve three levels (project data, analysis results and machine learning outcomes), and each "
        "answers a specific question (Table 54). Risk labels use one color scale everywhere (green LOW, amber MODERATE, "
        "red HIGH); fallback claims are labeled so that a default score is never mistaken for evidence; and model "
        "comparisons highlight the deployed model.")
    r.table("Visualization Plan", ["Level", "Visualization", "Method", "Question it answers"], [
        ["Project data", "Price trends, volatility, return distributions; correlation matrix", "Line, histogram, heatmap", "How do the stocks behave, and which move together?"],
        ["Project data", "Sector distribution, class balance, raw-to-prepared statistics", "Bar, grouped bar, table", "Is the universe balanced; how much data survives each layer?"],
        ["Project data", "FRED time series, macro overlay on a stock", "Multi-line", "How do rates, VIX and oil relate to a company?"],
        ["Analysis", "Ratio correlations with realized risk; label shares", "Table, stacked bar", "Does the data carry signal; are labels balanced?"],
        ["ML outcomes", "Market model comparison; Fundamental before and after; macro Spearman", "Horizontal and grouped bar", "Which model ranks risk best on unseen companies?"],
        ["ML outcomes", "Critic rules, weights, self-improving policies, walk-forward per date", "Bar, line", "Does the combination improve, and does it hold over time?"],
        ["ML outcomes (live)", "Risk Console: price chart, gauge, agent cards, \"Why this score?\" risk bar, track record, Policy A to H", "Interactive web UI (Chart.js)", "What is this company's verdict, why, and was it right before?"],
    ], widths=[1.1, 2.4, 1.3, 1.6], size=9)
    r.p("The \"Why this score?\" panel (Figure 26) is the main machine-learning visualization for a user: a 0 to 100% "
        "bar split into LOW (bottom 30%), MODERATE (middle 40%) and HIGH (top 30%) with a marker for the company (AAPL at "
        "37%), two cards comparing the current critic and the learned rule, and a table of each agent's score, what that "
        "score has meant historically, and how much it counts under each rule. The track record (Figure 27) shows the "
        "same company at past dates with a check or cross against what actually happened, and labels each past date as "
        "used for learning, held out, validation or test so that a reader can tell a fair check from an unfair one. "
        "Figure 29 shows the risk summary with the rated headline text.")
    r.figure("shots/riskSection.png", "Risk Summary with Drivers, Offsets and the Rated Headline Text (AAPL)", width=6.0)
