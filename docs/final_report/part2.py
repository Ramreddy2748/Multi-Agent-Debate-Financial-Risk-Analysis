"""Chapter 3 (Data Engineering) and Chapter 4 (Model Development)."""


def chapter3(r):
    r.h1("Chapter 3 Data Engineering")
    r.h2("3.1 Data Process")
    r.p("The data process moves public data through three Medallion layers and then branches: the Gold layer and the "
        "evaluation stores feed model development, and the same Silver and Gold files feed the live agents behind the "
        "API (Figure 4). Bronze stores raw pulls exactly as received. Silver stores cleaned, typed and "
        "feature-engineered tables. Gold stores the analytics products: one risk row per company, the splits, the "
        "fine-tuning datasets, the feature priority table and the macro evaluation set. Two stores were added in DATA "
        "298B: data/eval holds the frozen company split and the point-in-time forward targets, and data/learning holds "
        "the outcome ledgers and the self-improving critic's policies.")
    r.figure("fig/f_data_process.png", "Data Process: One Point-in-Time Pipeline Feeds Model Development and Live Analysis",
             note="The dashed arrow marks trained checkpoints and adapters that the live agents load; each agent has a named fallback when its model is unavailable.", width=6.2)
    r.p("Airflow DAGs run the process in order: ingest_dag (Bronze), clean_dag (Silver), eda_dag (Gold scoring and "
        "charts), split_dag (splits), quality_dag (checks) and warehouse_dag (load to Amazon Redshift, currently "
        "paused). The macro v2 pipeline has its own DAG, macro_v2_pipeline, and a command-line entry point "
        "(run_macro_v2.py) that runs on EC2 and can upload its output to S3. The December refresh added a command-line "
        "tool, data_preprocessing/refresh_as_of.py, with three steps (prices, edgar, report) that bring every source to "
        "one as-of date. Figure 5 shows the DAGs in the Airflow 2.8.1 interface.")
    r.figure("team_figs/airflow.png", "Apache Airflow 2.8.1 DAGs for the Pipeline", width=6.2)

    r.h2("3.2 Data Collection")
    r.p("The company universe is the union of the S&P 500 and NASDAQ-100 constituents, 519 tickers after removing "
        "duplicates, fetched by data_preprocessing/tickers.py and grouped into sector batches. Table 11 lists the "
        "sources after the refresh to 30 November 2026.")
    r.table("Data Sources", ["Source", "Access", "Content", "Format", "Coverage at as-of 2026-11-30"], [
        ["Yahoo Finance", "yfinance", "Daily OHLCV; beta, P/E, market cap, 52-week high and low, sector", "CSV", "519 tickers; 511 refreshed to 2026-11-30 (8 acquired or delisted keep older files)"],
        ["SEC EDGAR", "XBRL companyfacts API", "Annual 10-K facts: revenue, net and operating income, assets, liabilities, equity, cash, long-term debt, EPS, shares; filed date of each value", "CSV (long and wide)", "515 companies; only 3 with a latest annual report older than 15 months (CLX, EA, FERG)"],
        ["FRED / ALFRED", "fredapi", "29 macroeconomic series with observation and first-release dates", "CSV, Parquet", "January 2006 to 30 November 2026"],
        ["SPDR sector ETFs and SPY", "yfinance", "Adjusted closes for 11 sector ETFs and the market", "Parquet", "2006 to 30 November 2026"],
        ["News", "Finnhub, NewsAPI, GDELT, Google News RSS", "Headlines and descriptions with publish time and provider", "CSV", "256,749 headlines, 1 December 2025 to 30 November 2026; every company has at least 10 relevant headlines"],
        ["Curated knowledge base", "In repository", "Financial-term definitions, formulas, thresholds, priority rules", "JSONL", "52 entries"],
    ], widths=[1.0, 1.0, 1.9, 0.7, 1.8], size=9)
    r.p("**Prices.** For each ticker the ingestion script downloads daily OHLCV history and attaches scalar "
        "fundamentals from the Yahoo info record. The December refresh re-downloaded each company from the same start "
        "date, so no history was lost, and ran the team's cleaning code unchanged. **Filings.** The EDGAR companyfacts "
        "endpoint returns every XBRL fact a company has filed, including the date each value was filed; the refresh "
        "keeps only facts filed on or before the as-of date. **Macro.** The macro v2 pipeline pulls 29 FRED series "
        "together with their ALFRED vintages, so each value carries the date it was first published. **News.** The "
        "free NewsAPI tier returns only recent articles, so the team added a resumable collector for Finnhub company "
        "news (256,417 headlines), GDELT (223), Google News RSS (40) and earlier NewsAPI pulls (69). Coverage went from "
        "9 companies in the November snapshot to all 519.")

    r.h2("3.3 Data Pre-processing")
    r.p("Pre-processing turns Bronze files into Silver tables. The same steps apply to every source with "
        "source-specific settings defined in config.py.")
    r.numbered([
        "**Missing values.** Forward-fill at most two consecutive gaps (FFILL_LIMIT = 2), which covers weekends and "
        "holidays without inventing data for a stock that stopped trading.",
        "**Price outliers.** Cap daily returns at three standard deviations from the mean (winsorizing) instead of "
        "dropping them, so a real crash day stays in the series but cannot dominate statistics. Large real moves are "
        "checked, not removed: NVDA's −14% and +31% moves around 20 November 2026 were confirmed against the sector "
        "and a fresh download and kept.",
        "**Fundamental outliers.** Cap P/E, EPS, beta and debt-to-equity at the 1.5 times interquartile range fences.",
        "**Format standardization.** Convert column names to snake_case, convert indexes to timezone-naive dates, and "
        "scale monetary columns to USD millions.",
        "**SEC reshaping (rewritten in December).** Pivot the long format to one row per company and fiscal year. "
        "The old step dropped any year in which more than 20% of fields were empty. Because companies change XBRL tags "
        "over time (Mondelez stopped using LongTermDebt after 2019), every newer Mondelez year was dropped and the app "
        "read its 2019 report. The new step tries fallback tags (for example LongTermDebtNoncurrent and cash including "
        "restricted cash), keeps only full-year flows (periods of 350 to 380 days, not quarterly figures inside a 10-K), "
        "keeps each year's original filed value so that a back-test never sees a later restatement, and keeps a year "
        "even when some fields are missing. Companies with a latest report older than 2024 fell from 94 to 3.",
        "**SEC units.** normalize_sec_row converts every money field to USD millions; 223 of 416 latest filings stored "
        "long-term debt in dollars and 264 of 513 stored revenue in dollars.",
        "**News.** Remove blank titles, de-duplicate by URL, parse mixed date formats to UTC, require an exact ticker or "
        "company-name match and a financial-language relevance check, and repair text that was decoded with the wrong "
        "character set: 3,668 of 256,749 headlines contained sequences such as \"Appaloosaâ€™s\", which fix_mojibake "
        "reverses while leaving correct text such as \"Nestlé\" unchanged.",
        "**Macro point-in-time rules.** Use a value only from its first release date; use the next business day for "
        "daily market series; when ALFRED has no usable vintage, apply a conservative lag (8 days weekly, 50 days "
        "monthly, 125 days quarterly) and tag the row fallback_lag; blank stale values instead of carrying them forward "
        "indefinitely (10, 21, 80 and 200 days by frequency).",
        "**Point-in-time market features.** In the forward evaluation prompts, beta is recomputed against an "
        "equal-weighted universe over the 60-day lookback, and the distance from the 52-week high is recomputed from the "
        "running maximum up to the as-of date, because the Silver values are end-of-period snapshots.",
    ])

    r.h2("3.4 Data Transformation")
    r.p("Transformation creates the features each agent uses, the Gold risk scores and the text that the language "
        "models read. Table 12 lists the engineered features.")
    r.table("Engineered Features", ["Group", "Feature", "Definition"], [
        ["Price", "daily_return, log_return", "Percentage change and log change of close"],
        ["Price", "rolling_vol_30d, rolling_vol_60d", "Rolling standard deviation of daily returns times √252"],
        ["Price", "sma_20, sma_50, SMA-50 gap", "20- and 50-day moving averages; distance of price from SMA-50"],
        ["Price", "price_vs_52w_high_pct, max drawdown, YTD return, beta", "Distance from 52-week high; largest peak-to-trough fall; year-to-date return; beta"],
        ["Market prompt (market_pit_v1)", "annualized volatility, beta, drawdown, 52-week gap, SMA-50 gap, YTD return, rolling volatility", "Same prompt text in training, evaluation and the app"],
        ["Fundamental text (ratios_v2)", "log total assets, revenue, profit or loss, margins, return on assets, cash / debt / liabilities as % of assets, debt-to-equity, filing age", "One function, create_fundamental_text_v2, used for training and serving"],
        ["Sentiment", "FinBERT polarity per headline; VADER compound", "+1 positive, 0 neutral, −1 negative; VADER ≥ 0.05 positive, ≤ −0.05 negative"],
        ["Macro", "29 FRED series levels and changes", "Rates, inflation, labor, activity, credit spreads, VIX, oil, dollar"],
        ["Macro", "Six sector sensitivities", "Rolling 252-day betas to the market, 10-year yield, oil, dollar, VIX and credit spread, net of SPY"],
        ["Targets", "forward 60-day realized volatility; maximum drawdown", "Computed only from prices after the as-of date; ranked among companies on the same date"],
    ], widths=[1.3, 2.4, 2.7], size=9)
    r.p("**Gold risk scoring.** The eda_dag computes four dimension scores on a 1 to 10 scale with a min-max mapping, "
        "score = 1 + 9 (x − min) / (max − min), inverted where a higher value means lower risk: volatility risk "
        "(scaled annualized volatility); fundamental risk (0.4 × scaled P/E + 0.3 × scaled beta + 0.3 × scaled absolute "
        "maximum drawdown); sentiment risk (inverted scaled average VADER sentiment, or 5.0 when a ticker has no "
        "headlines); and macro risk (mean of a Fed funds score and a CPI deviation score). The Gold composite is "
        "0.30 fundamental + 0.30 volatility + 0.20 sentiment + 0.20 macro. The composite drives the company list and "
        "was the label source in DATA 298A; since DATA 298B, models are graded against realized outcomes instead "
        "(Section 3.5).")

    r.h2("3.5 Data Preparation")
    r.h3("Company Split")
    r.p("All model evaluation uses one fixed company split: 70% train, 15% validation and 15% test, seed 42, stratified "
        "by sector and market-risk label (data/eval/holdout_split.csv, fingerprint 94f2aef15b1a15c1). A company is in "
        "exactly one split, so no model is ever tested on a company it was trained on; models train only on train, "
        "tune only on validation, and are reported once on test. Every evaluation file records the fingerprint and "
        "refuses to run if it differs. Because the split is drawn from the Gold table, which changes when data is "
        "refreshed, rebuilding it after the December refresh would have moved 171 companies between splits; the split's "
        "source table is therefore frozen (data/eval/holdout_source_gold.csv). With enough price history, the split "
        "gives 347 training, 80 validation and 75 test companies.")
    r.p("The DATA 298A label split of the Gold composite (LOW 3.5 or below, MODERATE to 6.0, HIGH above 6.0) is kept "
        "for reference in Table 13. It produced a skewed 20/70/10 class mix, one reason the project moved to "
        "percentile labels.")
    r.table("DATA 298A Stratified Company Split on Gold Composite Labels (519 Companies)", ["Split", "Companies", "HIGH", "MODERATE", "LOW"], [
        ["Train (70%)", "363", "37 (10%)", "254 (70%)", "72 (20%)"],
        ["Validation (15%)", "78", "8 (10%)", "55 (71%)", "15 (19%)"],
        ["Test (15%)", "78", "8 (10%)", "54 (69%)", "16 (21%)"],
        ["Total", "519", "53 (10%)", "363 (70%)", "103 (20%)"],
    ])
    r.h3("Ground Truth: Realized 60-Day Risk")
    r.p("For each company on each as-of date, the truth is computed only from prices after that date:")
    r.eq("vol_pct = percentile of realized annualized volatility over the next 60 trading days")
    r.eq("dd_pct = percentile of maximum drawdown over the next 60 trading days")
    r.eq("target = percentile of (vol_pct + dd_pct) / 2;   label = LOW if target ≤ 0.30, MODERATE if ≤ 0.70, else HIGH")
    r.p("Percentiles are taken among companies on the same date, and the 30/70 breakpoints follow Fama and French "
        "(1993). Quantiles are used because forward volatility has no natural three clusters, so fixed cut-offs would "
        "be arbitrary. The market models use the volatility part alone as their target.")
    r.h3("Forward Market Prompts")
    r.p("agents/evaluation/build_forward_targets.py builds one prompt per company and as-of date from the 60 trading "
        "days before that date, with the label from the next 60 trading days (Table 14). Three as-of dates fall in the "
        "training period and one, 9 July 2026, is a later test period, so the test set is held out by company and by "
        "time. A second test set (test_same_period) uses the test companies on the training dates.")
    r.table("Forward Market Evaluation Set (prompt version market_pit_v1)", ["Set", "Companies and dates", "Prompts", "LOW / MODERATE / HIGH"], [
        ["Train", "Train companies at 2025-12-30, 2026-02-12, 2026-03-27", "1,039", "312 / 416 / 311"],
        ["Validation", "Validation companies, same dates", "240", "67 / 98 / 75"],
        ["Test", "75 test companies at 2026-07-09 (forward window to 2026-10-02)", "75", "24 / 24 / 27"],
        ["Test, same period", "Test companies at the training dates", "225", "61 / 86 / 78"],
    ], note="Breakpoints are the 30th and 70th percentiles of forward volatility among 345 to 347 training companies on each date, for example 24.34% and 34.56% annualized on 2026-07-09.", widths=[1.2, 2.7, 0.8, 1.7])
    r.h3("Outcome Ledgers")
    r.p("The self-improving critic and the agent comparisons need, for many past dates, what each agent would have "
        "said with the data available then and what actually happened next. agents/learning/ledger.py builds this "
        "ledger (Table 15). The market column was rebuilt from the live Mistral endpoint (2,512 cached calls; 26 rows had "
        "no usable answer), and the Fundamental columns were later re-scored by the retrained model "
        "(ledger_mistral_fundv2.csv).")
    r.table("Outcome Ledgers", ["Ledger", "As-of dates", "Rows", "Use"], [
        ["ledger.csv / ledger_mistral.csv", "2026-01-15, 02-13, 03-16, 04-09 (learning); 2026-07-09 (final test only)", "2,512", "Learn and gate the self-improving critic; compare agents; fit Bates–Granger weights"],
        ["ledger_mistral_fundv2.csv", "Same", "2,512", "Same, with the retrained Fundamental agent"],
        ["ledger_walkforward(_mistral).csv", "13 dates two weeks apart, 2026-01-15 to 2026-07-09", "6,531", "Walk-forward evaluation over time (55 rows without a Mistral answer)"],
    ], widths=[1.8, 2.4, 0.6, 1.6])
    r.h3("Fundamental Training Set")
    r.p("agents/fundamental/outcome_training.py builds 1,988 point-in-time examples: for each company and learning "
        "date it takes the newest annual report filed on or before that date, writes it as ratios_v2 text, and labels it "
        "with the company's realized 60-day risk label. Training uses the 1,376 rows of 347 training companies over "
        "four dates; validation companies pick the epoch; test companies are scored once. The first FinBERT training "
        "set (fundamental_finetune_data.jsonl, 1,179 training and 244 validation filings labeled by the rule score) is "
        "retired.")
    r.h3("Macro Evaluation Set")
    r.p("The macro target is the annualized realized volatility of each sector ETF over the next 60 trading days. The "
        "set has 2,454 sector-months (11 sectors, January 2006 to September 2026) split by time (Table 16). Label "
        "thresholds are the training-period terciles: LOW at 13.0% or below and HIGH above 18.5%. Prompts contain the "
        "feature values but no dates, so a model cannot recall what happened next.")
    r.table("Macro Evaluation Set Time Splits", ["Split", "Period", "Sector-months", "Use"], [
        ["Train", "2006 to 2018", "1,434", "Fit models"],
        ["Validation", "2019 to 2021", "393", "Select epochs and settings"],
        ["Test", "2022 to 2024", "396", "Scored once"],
        ["Post-cutoff", "2025 to 2026", "198", "Regime-shift check"],
    ])

    r.h2("3.6 Data Statistics")
    r.p("Table 17 traces row counts from raw to prepared data. Bronze EDGAR holds about 200,000 facts that collapse to "
        "about 9,000 company-year rows in Silver; the price files lose rows mainly to the rolling windows that need 30 "
        "to 60 days of history.")
    r.table("Raw-to-Prepared Statistics", ["Layer", "Dataset", "Files", "Rows", "Processing"], [
        ["Bronze", "EDGAR, raw long format", "515", "199,913 (November run)", "None"],
        ["Bronze", "Yahoo Finance prices", "628", "157,276 (November run)", "None"],
        ["Bronze", "News headlines", "1", "256,749", "Provider and publish time kept"],
        ["Silver", "EDGAR, cleaned", "515", "8,997 (November run)", "Pivoted wide, USD millions, point-in-time since December"],
        ["Silver", "Prices, engineered", "519", "129,917 (November run)", "Returns, volatility, SMA, drawdown"],
        ["Gold", "Risk scores", "1", "519", "Four dimensions plus composite"],
        ["Gold", "Macro v2 evaluation set", "1", "2,454", "Sector by month-end, features and labels"],
        ["Eval", "Forward market prompts", "4", "1,579", "Point-in-time prompts with 30/40/30 labels"],
        ["Learning", "Outcome ledgers", "3", "2,512 / 2,512 / 6,531", "Agent scores and realized outcomes"],
    ], widths=[0.8, 1.7, 0.6, 1.5, 1.8])
    r.p("In the Gold table as of 30 November 2026, the composite score of the 519 companies has a mean of 3.75 and "
        "ranges from 2.44 to 6.59 (216 Low, 299 Moderate, 4 High), and annualized volatility averages 34.1% (range "
        "14.3% to 115.8%). Technology, Industrials and Financial Services are the largest sectors (Figure 6). Figure 7 "
        "shows the composite distribution and Figure 8 the spread of each dimension. The Gold macro dimension is a "
        "single market-wide value (5.85) on this date, which is why company-level macro differences come from the "
        "sector-level Macro agent rather than from Gold. Figure 9 shows the class balance of the DATA 298A split.")
    r.figure("team_figs/sectors.png", "Companies per Sector in the Gold Table (As of 2026-11-30)", width=5.6)
    r.figure("team_figs/composite.png", "Distribution of the Gold Composite Risk Score (As of 2026-11-30)", width=5.2)
    r.figure("team_figs/dimensions.png", "Spread of the Four Gold Dimension Scores (As of 2026-11-30)", width=5.2)
    r.figure("team_figs/class_balance.png", "Class Balance Across the DATA 298A Stratified Splits", width=5.2)
    r.p("**Freshness after the refresh.** Before December the agents read data of different ages: prices to 30 "
        "October (some only to March 2026), the macro forecast from 30 September, news to 30 November, and SEC reports "
        "from 2009 to 2026 with 94 companies older than 2024. After the refresh every agent reads data up to 30 "
        "November 2026: prices for 511 of 519 companies, SEC reports with only 3 companies older than 15 months, macro "
        "inputs and forecasts for 30 October and 30 November, and the Gold summary dated 30 November. Eight companies "
        "(AES, AVB, CTRA, EA, KVUE, PSKY, TECH, WBD) returned no November prices and keep their older files; ASML reports "
        "to the SEC under IFRS, so its SEC data was not refreshed.")

    r.h2("3.7 Data Analytics Results")
    r.p("Exploratory analysis on the first 123-company run shaped several design decisions. The return correlation "
        "matrix (Figure 10) shows strong within-sector correlation, which supports sector-level macro forecasting. The "
        "AAPL macro overlay (Figure 11, redrawn through 30 November 2026) and the FRED training-period series "
        "(Figure 12, 2018 to 2024) show that rate and inflation regimes shift "
        "over years rather than days, which is why the macro agent forecasts a 60-day horizon and why a time-based "
        "split is required.")
    r.figure("team_figs/correlation.png", "Daily Return Correlation Matrix (123-Company Run)", width=5.4)
    r.figure("team_figs/aapl_macro.png", "AAPL Price Against Interest Rates and CPI (March 2025 to 30 November 2026)", width=5.8)
    r.figure("team_figs/fred.png", "FRED Macroeconomic Indicators in the Macro Training Period (2018 to 2024)", width=5.8)
    r.p("Analytics on the point-in-time data in DATA 298B added three findings that drove modeling decisions. First, "
        "volatility is persistent: the past 60-day volatility percentile alone ranks the 75 test companies' next 60 "
        "days with Spearman ρ = 0.900, a very strong baseline that any market model has to beat. Second, financial "
        "statements do carry signal for 60-day risk when they are read correctly (Table 18), so the near-zero result "
        "of the first Fundamental model was a modeling problem, not a data problem. Third, fixed score cut-offs put "
        "almost every agent label into MODERATE (Section 4.5), while the realized outcomes are 30/40/30 by "
        "construction.")
    r.table("Spearman Correlation of Single Financial Ratios with Realized 60-Day Risk", ["Feature", "Train", "Validation", "Test", "Reading"], [
        ["Size (log total assets)", "−0.28", "−0.14", "−0.38", "Bigger companies are less volatile"],
        ["Cash / assets", "+0.35", "+0.39", "+0.33", "Cash-rich (often young, growth) firms are more volatile"],
        ["Net loss (yes / no)", "+0.17", "+0.13", "+0.06", "Loss-making firms are riskier"],
        ["Liabilities / assets", "−0.16", "−0.06", "−0.24", ""],
        ["Ridge on ranks of 8 ratios (fitted on train)", "0.43", "0.37", "0.45", "Simple model of the same signal"],
        ["First Fundamental FinBERT", "0.02", "0.05", "−0.03", "Before the fix in Section 4.5"],
    ], note="Same company-dates as the outcome ledger, with units fixed. These are the accounting variables found to predict distress and volatility by Campbell et al. (2008).", widths=[2.0, 0.6, 0.8, 0.6, 2.4])


def chapter4(r):
    r.h1("Chapter 4 Model Development")
    r.h2("4.1 Model Proposals")
    r.p("The system targets six problems. Four are risk dimensions that each specialist agent scores from 1 to 10; the "
        "fifth is reconciliation of the four claims into one verifiable verdict; and the sixth is improving that "
        "reconciliation from evidence without silently changing the live system:")
    r.numbered([
        "**P1 Fundamental risk:** does the company's financial condition point to higher risk? (SEC EDGAR filings)",
        "**P2 Market risk:** how volatile will the stock be over the next 60 trading days? (Yahoo Finance prices)",
        "**P3 Sentiment risk:** is the news about the company turning against it? (headlines)",
        "**P4 Macro risk:** how volatile will the company's sector be over the next 60 trading days? (FRED/ALFRED and sector ETFs)",
        "**P5 Reconciliation:** produce one claim that exposes, rather than smooths over, disagreements among P1 to P4.",
        "**P6 Self-improvement:** learn how much to trust each agent from realized outcomes, with a statistical gate and human approval.",
    ])
    r.p("Table 19 lists the models. Every problem has a transparent baseline and at least one learned model, so each "
        "learned model has something to beat.")
    r.table("Proposed and Deployed Models", ["ID", "Model", "Problem", "Architecture and settings", "Status"], [
        ["M1", "Fundamental ratio rules", "P1", "Weighted thresholds on cash-to-debt, debt-to-equity, margins, income trend", "Fallback"],
        ["M2", "FinBERT, outcome-trained", "P1", "ProsusAI/finbert (BERT-base, 110M) with a 3-class head on ratios_v2 text; 4 epochs, learning rate 2e-5, batch 8, 128 tokens; epoch chosen by validation ρ; score = 1 + 9 × (0.15 P(LOW) + 0.50 P(MOD) + 0.85 P(HIGH))", "Deployed"],
        ["M3", "Past 60-day volatility percentile (and DATA 298A point rules)", "P2", "Rank of past realized volatility among training companies on the same date; score = 1 + 9 × percentile", "Fallback and baseline"],
        ["M4a", "Qwen2.5-1.5B-Instruct + QLoRA", "P2", "4-bit NF4 base; LoRA rank 16, alpha 32, dropout 0.05 on all linear layers; 3 epochs, learning rate 1e-4, batch 1 × accumulation 8, 512 tokens", "Compared"],
        ["M4b", "Phi-4-mini-instruct + QLoRA", "P2", "Same trainer and settings as M4a", "Compared"],
        ["M4c", "Mistral-7B-Instruct-v0.3 + QLoRA", "P2", "Same trainer and settings; adapter merged into the base model and served by Text Generation Inference on a Hugging Face endpoint", "Deployed"],
        ["M5", "FinBERT sentiment", "P3", "ProsusAI/finbert per headline, headline-first and company-focused; risk = 5 − 3 × mean sentiment + 2 × negative share", "Deployed"],
        ["M6", "VADER", "P3", "Lexicon compound score per ticker and day", "Fallback"],
        ["M7", "Ridge regression", "P4", "L2-regularized regression on 74 features (29 FRED series, sector sensitivities)", "Baseline"],
        ["M8", "Gradient boosting", "P4", "Histogram GBM, depth 2, learning rate 0.06, 150 iterations, min leaf 40", "Baseline"],
        ["M9", "Qwen2.5-1.5B / Phi-4-mini + LoRA (macro)", "P4", "LoRA rank 16, alpha 32, 2 epochs, learning rate 2e-4, bf16 on A100; date-free prompt to JSON", "Phi-4-mini deployed"],
        ["M10", "Critic", "P5", "Bates–Granger inverse-MSE weights; percentile of the weighted average among training rows; 30/40/30 labels; optional Claude critic held within ±1.0 of the rule", "Deployed"],
        ["M11", "Debate state machine", "P5", "LangGraph: collect, critique, revise (up to 2 rounds), synthesize; local fallback", "Deployed"],
        ["M12", "Self-improving critic", "P6", "Isotonic calibration per agent; non-negative weights summing to 1 fitted by SLSQP with ridge shrinkage chosen by company-grouped 5-fold CV; quantile mapping; review flags", "Policy v2 active"],
    ], widths=[0.45, 1.35, 0.55, 3.0, 1.05], size=8.5)
    r.h3("Innovations Over Existing Approaches")
    r.bullets([
        "**Every agent is graded against what happened.** All agents and critics are scored on the same unseen "
        "companies against realized 60-day volatility and drawdown, which made it possible to compare them and exposed "
        "a near-random agent that rule-based labels had hidden.",
        "**A cited combination rule.** The critic's weights come from each agent's past error (Bates & Granger, 1969) "
        "and its labels from Fama–French breakpoints, the same rule as the ground truth; no number in the rule is hand-picked.",
        "**Learning with a human in the loop.** The self-improving critic proposes new weights from an outcome ledger, "
        "but a policy changes the app only after a bootstrap gate and a person's promote command; every version can be "
        "rolled back.",
        "**Contradiction-aware verdicts.** The debate graph detects label disagreement, score spreads of 2.0 or more, "
        "low confidence and fallback claims, and records them instead of averaging them away.",
        "**Point-in-time everything.** Prices, earliest-filed SEC values, first-release macro data and news are all cut "
        "at the as-of date, so evaluations cannot see the future.",
        "**Policy A to H evidence trail, grounded retrieval and self-healing execution** carry over from DATA 298A.",
    ])

    r.h2("4.2 Model Supports")
    r.p("All models share one Python 3.12 code base and one Medallion data pipeline. Table 20 lists the platform, "
        "libraries and run-time execution of each model.")
    r.table("Model Development and Execution Support", ["Model", "Training platform", "Libraries", "Execution at run time"], [
        ["M1 ratio rules", "Local Python", "pandas, NumPy", "critic_agent.py fallback"],
        ["M2 Fundamental FinBERT", "Laptop GPU (Apple MPS), about 5 minutes per epoch, no cost", "PyTorch, transformers, scikit-learn", "agents/fundamental/finbert.py loads models/fundamental_finbert_outcome; reads fundamental_meta.json to pick the text builder"],
        ["M3 volatility percentile", "None", "pandas", "agents/market/live_scoring.py"],
        ["M4a–c market QLoRA", "Hugging Face Jobs, A10G 24 GB: Mistral 52 min, Phi 33 min, Qwen 25 min", "transformers, PEFT, bitsandbytes, TGI", "Mistral merged and served by a protected HF endpoint (MARKET_LORA_REMOTE_URL, HF_TOKEN); scale-to-zero"],
        ["M5, M6 sentiment", "Pre-trained", "transformers, vaderSentiment", "agents/sentiment/finbert.py with VADER and no-news fallbacks"],
        ["M7, M8 ridge and GBM", "Local and Colab", "scikit-learn, fredapi, yfinance, PyArrow", "agents/macro/macro_v2 baselines"],
        ["M9 macro LoRA", "Colab A100, bf16 (Phi: 9.9 min); monthly forecasts on an HF Jobs L4 GPU", "transformers, PEFT", "Forecast files per sector and month (latest_forecast_per_sector.json); 0.33 s per answer"],
        ["M10, M11 critic and debate", "Bates–Granger fit on the ledger (seconds)", "LangGraph (optional), Anthropic API (optional), MLflow", "agents/orchestrator/critic_rule.py with critic_weights.json; on demand through /api/verdict"],
        ["M12 self-improving critic", "Ledger build plus learn (minutes)", "NumPy, SciPy (SLSQP), scikit-learn (isotonic)", "agents/learning/policy.py; active.json applied live by /api/self-improving/*"],
    ], widths=[1.3, 1.7, 1.4, 2.0], size=9)
    r.p("Unit tests run in GitHub Actions on every push and pull request; 97 tests pass. The macro v2 quality check "
        "fails the build if any value is used before its release date, and every evaluation checks the split fingerprint.")

    r.h2("4.3 Model Comparison and Justification")
    r.table("Model Comparison and Justification", ["Model", "Strengths", "Limitations", "Justification"], [
        ["M2 Fundamental FinBERT (outcome-trained)", "Reads a filing as text; same text at training and serving; shows filing age; test ρ 0.473", "Fundamentals explain only part of 60-day risk; one training seed", "Retrained after diagnosis; close to a simple ratio model (ρ 0.45) while keeping a language-model voice"],
        ["M3 past-volatility percentile", "Free, instant, test ρ 0.900", "Cannot explain itself; ignores regime context", "Fallback when the endpoint is asleep; strongest non-LLM baseline"],
        ["M4c Mistral-7B QLoRA", "Best ranking of unseen companies (test ρ 0.924); writes structured JSON", "Raw scores on the wrong scale (macro F1 0.561); needs a GPU endpoint (about $1/hour while awake)", "Chosen for ranking; its score is turned into a percentile and blended with M3 when they disagree by more than 0.30"],
        ["M4a Qwen, M4b Phi (market)", "Better raw labels (Phi macro F1 0.760); smaller", "Ranked slightly worse (ρ 0.889, 0.887)", "Kept as compared alternatives"],
        ["M5 FinBERT sentiment", "Finance-aware; now covers every company; shows the rated text", "Misreads contrarian headlines; weak for 60-day risk (test ρ −0.14)", "Main sentiment model; explains news context and triggers review"],
        ["M7, M8 ridge and GBM", "Stable, interpretable; GBM handles missing values", "Under-fit or over-fit (GBM ρ 0.918 train vs 0.522 validation)", "Classical macro baselines"],
        ["M9 Phi-4-mini macro LoRA", "Best held-out ranking; 100% valid JSON", "Under-predicts volatility level; weaker after 2024 (ρ 0.432); one forecast per sector", "Deployed macro voice"],
        ["M10 Bates–Granger critic", "Four numbers and one formula; cited; beats the hand rule", "Fixed until refitted; cannot calibrate non-linear agents", "Current (old-rule) critic and explainable baseline"],
        ["M12 self-improving critic", "Learns calibration and weights; best ranking; gated and reversible", "Puts about 99% of weight on market; needs 60 trading days before a date is usable", "Shown beside the critic; promotion requires human approval"],
        ["M11 debate", "Records contradictions and revisions", "Rarely changes the final label", "Core contribution: auditable reconciliation"],
    ], widths=[1.4, 1.7, 1.6, 1.7], size=8.5)
    r.p("**Why a multi-agent system instead of one classifier?** One model over all features cannot show which evidence "
        "drove the decision or where the evidence conflicts. The agents say why a company is risky (debt, news, sector), "
        "and their disagreement is itself a review signal.")
    r.p("**Why Mistral despite its lower label F1?** Ranking is what the critic needs: labels are assigned by percentile "
        "after combination. Mistral's ranking was best on unseen companies, and its scale problem has an exact fix: "
        "the adapter was trained on a scale that maps percentile 1/3 to 3.5 and 2/3 to 6.0, so its score can be "
        "inverted to a percentile (Section 4.5).")
    r.p("**Why supervision for the macro and fundamental agents?** Prompting alone produced no skill: zero-shot Qwen and "
        "Phi reached macro Spearman correlations near zero. Labels from a rule produced a model that copied the rule "
        "(Fundamental test ρ −0.03 against outcomes). Supervision on realized outcomes fixed both.")

    r.h2("4.4 Model Evaluation Methods")
    r.p("There are two kinds of evaluation. **A. Model evaluation**: each agent's model is tested on its own task and "
        "its own held-out data. **B. Common-outcome evaluation**: all agents and critics are tested on the same "
        "companies against the same realized outcome, so they can be compared directly. Table 22 lists the metrics.")
    r.table("Evaluation Metrics", ["Metric", "Definition", "What it tells you"], [
        ["Spearman ρ", "Pearson correlation of the ranks of score and target, computed within each date and averaged", "How well companies are ordered from safest to riskiest (1.0 is perfect); unaffected by each agent's scale"],
        ["Macro F1", "Mean over LOW, MODERATE, HIGH of 2·TP / (2·TP + FP + FN)", "Label quality with each class counted equally, so always saying MODERATE scores badly (0.162)"],
        ["Accuracy", "Correct labels / rows", "Share of labels that match the truth"],
        ["Rank MAE (pts)", "100 × mean |rank percentile of score − target| within each date", "Average distance between predicted and real risk rank"],
        ["Rank-label accuracy", "Label each agent by its own rank (bottom 30% LOW, top 30% HIGH), compare with truth", "Removes each agent's own cut-offs from the comparison"],
        ["Valid output", "Share of generative answers that could be parsed", "Reliability of LLM JSON"],
        ["Volatility MAE (pp)", "Mean absolute error of forecast volatility in percentage points", "Level accuracy of macro forecasts"],
        ["Log loss, MSE on percentile scale", "Cross-entropy of class probabilities; squared error of (score − 1)/9 against the realized percentile", "Probability quality; the MSE is also the Bates–Granger input"],
        ["95% bootstrap interval", "Resample companies 1,000 times (seed 42), keeping a company's dates together; 2.5th–97.5th percentile", "Uncertainty of a metric or of a difference between two models"],
        ["Diebold–Mariano test (HLN, Newey–West)", "Test of mean per-date difference with lag-5 Newey–West variance and small-sample correction", "Whether one critic is significantly better over time"],
        ["Latency, success rate, test pass rate", "Seconds per request; completed runs; passing tests", "Production readiness"],
    ], widths=[1.4, 2.7, 2.3], size=9)
    r.p("The Diebold–Mariano statistic for per-date differences d_t (t = 1 … n, positive meaning variant A is better) is:")
    r.eq("DM = d̄ / √(σ²_NW / n),   σ²_NW = γ₀ + 2 Σ_{k=1..L} (1 − k/(L+1)) γ_k,   L = 5")
    r.eq("DM_HLN = DM × √((n + 1 − 2h + h(h − 1)/n) / n),  h = 1;   p = 2 (1 − F_t(|DM_HLN|; n − 1))")
    r.p("L = 5 because outcome windows are 60 trading days long and test dates are about 10 trading days apart, so "
        "neighboring dates share data.")
    r.h3("Evaluation Protocol")
    r.numbered([
        "Company split: fixed 70/15/15 split with fingerprint 94f2aef15b1a15c1; test companies are scored once.",
        "Market models: same prompts (market_pit_v1), same trainer and same 48-token answer budget for all three LLMs; "
        "the test set is held out by company and by time.",
        "Fundamental model: train companies fit, validation companies choose the epoch by Spearman ρ (chosen before "
        "training), test companies scored once.",
        "Macro models: time split of 2,454 sector-months; settings chosen on validation; the test period scored once; "
        "the post-cutoff period checks regime shift.",
        "Critics: weights fitted on training companies only; compared on validation and test company-dates; the "
        "self-improving gate uses validation only.",
        "Over time: walk-forward evaluation on 6 dates with the Diebold–Mariano test (Section 4.5).",
        "Leakage controls: point-in-time inputs, no dates in LLM prompts, label thresholds from training data only, "
        "gold_* fields banned from market inputs, frozen split source.",
        "Baselines: always MODERATE, past volatility and rule baselines (market); simple ratio model (fundamental); "
        "VIX, sector average and zero-shot LLMs (macro); hand-set weights (critic).",
    ])

    r.h2("4.5 Model Validation and Evaluation Results")
    r.p("Table 23 summarizes the result for each targeted problem against its baseline. The subsections give the "
        "details and the history of each model.")
    r.table("Model-Level Results Against Baselines (Unseen Test Data)", ["Problem and model", "Test data", "Result", "Baseline", "Verdict"], [
        ["P2 Mistral-7B QLoRA", "75 test companies, 2026-07-09", "ρ 0.924; macro F1 0.561; rank MAE 14.9", "Past volatility ρ 0.900; rule ρ 0.841", "Best ranking; labels need calibration"],
        ["P1 Fundamental FinBERT (outcome-trained, refreshed data)", "Test companies, learning dates", "ρ 0.473; macro F1 0.495; HIGH − LOW gap +30 pts", "First FinBERT ρ −0.03; ratio model ρ 0.45", "Beats both"],
        ["P4 Phi-4-mini macro LoRA (deployed)", "396 sector-months, 2022–2024", "ρ 0.780; within-sector ρ 0.724; macro F1 0.595; MAE 3.37 pp", "VIX only ρ 0.595; zero-shot ≈ 0.1", "Beats both; weaker after cutoff (ρ 0.432)"],
        ["P3 Sentiment FinBERT", "75 test companies (common outcome)", "ρ −0.14", "—", "No 60-day signal; used for explanation"],
        ["P5 Bates–Granger critic", "300 test company-dates", "ρ 0.770; macro F1 0.617", "Hand rule ρ 0.727; F1 0.443", "Beats the hand rule"],
        ["P6 Self-improving v2", "6 walk-forward dates", "ρ 0.818 mean", "Hand rule 0.670", "+0.148, p < 0.001"],
    ], widths=[1.6, 1.3, 1.5, 1.2, 0.9], size=8.5)

    # ---------------------------------------------------------------- P2
    r.h3("P2: Market Models (M3, M4a–c)")
    r.p("The three QLoRA models were trained on Hugging Face Jobs with identical settings on the 1,039 training prompts "
        "and evaluated with the serving prompt (Table 24, Figure 13). Training losses were 0.366 (Mistral), 0.407 "
        "(Qwen) and 0.491 (Phi), with validation losses of 0.372, 0.373 and 0.447. Mistral ranks unseen companies best "
        "(ρ = 0.924, 95% interval 0.868 to 0.952) but its labels are worse, because its raw scores sit on the wrong "
        "scale. On the same-period test set (225 prompts) Mistral is best on every metric (accuracy 0.671, macro F1 "
        "0.675, ρ 0.882).")
    r.table("Market Models on 75 Unseen Test Companies (Fama–French 30/40/30 Labels)", ["Model", "n", "Valid output", "Accuracy", "Macro F1", "Percentile MAE (pts)", "Spearman ρ"], [
        ["Always MODERATE (floor)", "75", "—", "0.320", "0.162", "27.0", "—"],
        ["Rule baseline (DATA 298A point rules)", "75", "—", "0.707", "0.710", "12.8", "0.841"],
        ["Past 60-day volatility", "75", "—", "0.733", "0.734", "**10.1**", "0.900"],
        ["Qwen2.5-1.5B QLoRA", "75", "1.000", "0.733", "0.729", "13.0", "0.889"],
        ["Phi-4-mini QLoRA", "75", "1.000", "**0.760**", "**0.760**", "13.5", "0.887"],
        ["**Mistral-7B QLoRA (served)**", "74", "0.987", "0.595", "0.561", "14.9", "**0.924**"],
    ], note="95% bootstrap intervals are in data/reports/market_model_comparison.md; for example Mistral ρ [0.868, 0.952] and past volatility ρ [0.838, 0.936]. Best value per column in bold.", widths=[2.0, 0.4, 0.7, 0.7, 0.7, 1.0, 0.8], size=9)
    r.figure("fig/f_market_models.png", "Market Models on 75 Unseen Test Companies",
             note="Orange marks the best model in each panel. The constant MODERATE baseline has no rank correlation.")
    r.p("**From model score to the market card.** The app turns Mistral's score s into a percentile with the exact "
        "inverse of its training scale, guards against a wrong answer, and labels the result 30/40/30:")
    r.eq("p = (s − 1)/2.5/3 if s ≤ 3.5;   p = 1/3 + (s − 3.5)/2.5/3 if s ≤ 6.0;   p = 2/3 + (s − 6.0)/4.0/3 otherwise")
    r.eq("if |p − p_baseline| > 0.30: p = (p + p_baseline)/2 and confidence = 0.55;   score = 1 + 9p")
    r.p("For AAPL on 2 December, Mistral answered 4.1, giving p = 0.3333 + 0.6/2.5/3 = 0.4133; the past-volatility "
        "percentile was 0.3032, within 0.30, so the card shows 1 + 9 × 0.4133 = 4.72 MODERATE. If the endpoint is asleep "
        "or the answer cannot be parsed, the card uses the past-volatility percentile and says so in plain words.")
    r.p("**Leakage found and removed.** An earlier Mistral run in DATA 298A reported a perfect score, but its inputs "
        "contained the gold_* fields from which the label was computed. That result was discarded, the data builder was "
        "fixed, the evaluator now rejects any dataset with those fields, and the forward point-in-time prompts above "
        "replaced the old dataset. The first run's configuration (519 samples, final training loss 0.3286, validation "
        "loss 0.2838, about 14 minutes) is kept in data/reports/market_mistral_7b_training_report.md for the record.")

    # ---------------------------------------------------------------- P1
    r.h3("P1: Fundamental Agent (M2)")
    r.p("**First model (DATA 298A to November).** FinBERT was fine-tuned on 1,179 filings labeled by the rule-based "
        "fundamental score and reached 0.873 accuracy and 0.860 macro F1 on 244 filings from unseen companies (LOW "
        "0.859, MODERATE 0.770, HIGH 0.951 F1). That score measured how well it copied the rule. Against realized "
        "outcomes it was nearly random: Spearman ρ 0.015 (train), 0.045 (validation) and −0.030 (test); it never said "
        "LOW, and companies it called HIGH were slightly less risky than those it called MODERATE.")
    r.p("**Diagnosis.** Three problems were found (Table 25). The model read different text in the app than in "
        "training: training rows had been rebuilt from rule feature names, so revenue and equity showed as \"unknown\", "
        "while the live app passed raw EDGAR rows in which debt and revenue were often stored in dollars and printed as "
        "\"millions\" (Mondelez long-term debt appeared as 15,875,000,000 million USD). The labels came from a rule, not "
        "from outcomes. And 18% of companies' newest filings were from 2024 or earlier because of the SEC cleaning bug in "
        "Section 3.3. BERT-style models also read numbers poorly (Wallace et al., 2019).")
    r.table("Train/Serve Skew in the First Fundamental Model (Mondelez)", ["Field", "Training text", "Live app text"], [
        ["Long-term debt", "15,875 million USD", "15,875,000,000 million USD"],
        ["Revenue", "unknown", "6,913,000,000 million USD"],
        ["Equity", "unknown", "27,275 million USD"],
        ["Period end, form", "unknown, \"SEC filing\"", "2019-12-31, 10-K"],
    ])
    r.p("**Fix and retraining.** Every money field is converted to USD millions; one function, create_fundamental_text_v2, "
        "writes the text for training and serving; the text states ratios and the filing's age instead of raw amounts; "
        "and the label is the company's realized 60-day risk label. The model ran 4 epochs on Apple MPS; validation ρ by "
        "epoch was 0.358, 0.365, 0.319 and 0.317, so epoch 2 was kept. After the SEC data was corrected (Section 3.3) the "
        "model was retrained with the same recipe (Table 26, Figure 14).")
    r.table("Fundamental FinBERT Before and After Retraining on Outcomes", ["Metric", "First FinBERT, val", "Retrain 1, val", "Retrain 2 (current), val", "First FinBERT, test", "Retrain 1, test", "Retrain 2 (current), test"], [
        ["Spearman ρ with realized risk", "0.045", "0.365", "**0.398**", "−0.030", "0.394", "**0.473**"],
        ["Macro F1 (30/40/30)", "0.368", "0.488", "**0.512**", "0.358", "0.488", "**0.495**"],
        ["Accuracy", "0.372", "0.481", "—", "0.370", "0.483", "—"],
        ["MSE on percentile scale", "0.095", "0.069", "—", "0.091", "0.065", "0.069"],
        ["Realized risk, called-HIGH minus called-LOW", "+1.5 pts", "+33 pts", "—", "−1.3 pts", "+30 pts", "+30 pts"],
    ], note="Retrain 1 used the SEC data before the December fix; Retrain 2 the corrected point-in-time SEC data (training examples with a report older than 15 months fell from about 360 to 82). Retrain 2's probability errors are slightly larger (test MSE 0.069 vs 0.067; log loss 1.05 vs 1.02), so its gain is in ranking and labels. Dashes: not recomputed for that run.", widths=[1.7, 0.75, 0.75, 0.85, 0.75, 0.75, 0.85], size=8.5)
    r.figure("fig/f_fundamental.png", "Fundamental Agent on Test Companies, Before and After Outcome Retraining", width=5.6)
    r.p("The score is the expected percentile of the predicted class mix, 1 + 9 × (0.15 P(LOW) + 0.50 P(MOD) + "
        "0.85 P(HIGH)), and an evidence line warns when the filing is more than 1.5 years old. The previous models are "
        "kept (models/fundamental_agent_finbert and models/fundamental_finbert_outcome_v1_prefix), and one .env line "
        "switches between them.")

    # ---------------------------------------------------------------- P3
    r.h3("P3: Sentiment Agent (M5, M6)")
    r.p("ProsusAI/finbert is used as published; the project has no hand-labeled financial headlines, so its usefulness "
        "is measured on the common outcome. Three fixes in DATA 298B changed what it rates:")
    r.bullets([
        "**Coverage.** All 519 companies now have relevant headlines (Section 3.2); in November 510 companies used the neutral no-news fallback.",
        "**Rate the part about the company.** FinBERT rated each headline as a whole, so every company named in it got "
        "the same label. The agent now splits the headline and description into sentences and rates only the sentences "
        "that name the company (by ticker or name), splitting at sentence breaks rather than colons.",
        "**Headline first.** When the headline itself names the company it is scored alone; the description's sentences "
        "are used only if the headline is neutral. \"Prediction: Meta Could Be One of the Biggest AI Winners\" was rated "
        "NEGATIVE because a background sentence in its description (\"Meta shed 17% in a month…\") was scored with it; "
        "the headline alone is POSITIVE (0.78).",
    ])
    r.table("Examples of Headline-Focused Sentiment (AAPL, FinBERT)", ["Headline", "Before", "After: what was rated → label"], [
        ["\"Jensen Huang Returns to NVIDIA. Why Apple, Broadcom, and Anthropic Could Be Under Pressure\"", "POSITIVE (whole headline)", "\"Why Apple, Broadcom, and Anthropic Could Be Under Pressure\" → NEUTRAL"],
        ["\"NVDA, INTC, MU, AMD Chip Stocks Rip Higher…\"", "POSITIVE, driven by the chip rally", "\"Ives said Apple… could emerge as winners\" → POSITIVE, now for the right reason"],
        ["\"Tracking David Tepper's Appaloosa Portfolio – Q3 2026\"", "Whole article", "\"…while Apple was exited\" → NEGATIVE"],
    ], widths=[2.6, 1.4, 2.4], size=9)
    r.p("The website shows what was rated: \"(rated the headline only)\" or \"(rated only the part about this company: "
        "…)\". With all fixes, the sentiment agent still does not predict 60-day price risk (test ρ −0.14, validation "
        "0.06), consistent with Tetlock (2007): media tone moves prices for days, then reverses.")

    # ---------------------------------------------------------------- P4
    r.h3("P4: Macro Agent (M7 to M9)")
    r.p("The macro models were trained on 2006 to 2018, tuned on 2019 to 2021, scored once on 2022 to 2024 and checked "
        "on 2025 to 2026. Table 28 gives the model-selection comparison from Workbook 2 and the deployed Phi-4-mini "
        "adapter; Figures 15 and 16 show the test ranking and the gain from fine-tuning.")
    r.table("Macro Model Results, Test 2022 to 2024 and Post-Cutoff 2025 to 2026", ["Model", "Test ρ pooled", "Test ρ within sector", "Test macro F1", "Test MAE (pp)", "2025–26 ρ", "2025–26 macro F1"], [
        ["**Phi-4-mini + LoRA (deployed adapter)**", "**0.780**", "**0.724**", "**0.595**", "**3.37**", "0.432", "0.311"],
        ["Qwen2.5-1.5B + LoRA", "0.775", "0.756", "0.564", "4.03", "0.401", "0.361"],
        ["Phi-4-mini + LoRA (Workbook 2 run)", "0.761", "0.691", "0.564", "3.63", "0.517", "0.293"],
        ["Gradient boosting", "0.759", "0.628", "0.574", "3.92", "0.262", "0.438"],
        ["Ridge", "0.739", "0.675", "0.451", "n/a", "0.228", "0.471"],
        ["Baseline: VIX only", "0.595", "0.723", "0.400", "n/a", "0.175", "0.250"],
        ["Baseline: sector average", "0.341", "n/a", "0.451", "n/a", "0.248", "0.405"],
        ["Zero-shot Qwen2.5-1.5B", "−0.054", "−0.078", "0.188", "5.59", "0.245", "0.280"],
        ["Zero-shot Phi-4-mini", "0.091", "−0.009", "0.206", "5.65", "0.238", "0.220"],
    ], note="pp = percentage points of annualized volatility. Spearman values vary by up to 0.04 from run to run. The deployed adapter (agents/macro/macro_v2/metrics.json) trained in 9.9 minutes and answers in 0.33 s; on the 594 pooled held-out rows its ρ is 0.657.", widths=[1.9, 0.7, 0.8, 0.7, 0.7, 0.7, 0.8], size=8.5)
    r.figure("team_figs/macro_spearman.png", "Macro Model Spearman Correlation on the 2022 to 2024 Test Period (Workbook 2 Run)", width=5.6)
    r.figure("team_figs/macro_before_after.png", "Spearman Correlation Before and After LoRA Fine-Tuning (594 Held-Out Rows)", width=5.6)
    r.p("The LLMs rank sectors well but under-predict the level of volatility (mean prediction 15.1% to 16.3% against "
        "19.0% actual). In DATA 298A the live macro agent called DeepSeek-reasoner or returned a fixed fallback of 5.85; "
        "the Phi-4-mini forecast is now live, with forecasts for 30 October and 30 November 2026 produced on one Hugging "
        "Face L4 GPU (about $0.10). A control re-run of one stored forecast (XLY, 30 September) came out 19.0% HIGH "
        "against the stored 18.4% MODERATE because three inputs had since been revised by their publishers (consumer "
        "sentiment 51.7 → 48.1; NFCI −0.553 → −0.519; STLFSI4 −0.701 → −0.700); stored forecasts were kept as they were.")

    # ---------------------------------------------------------------- P5
    r.h3("P5: Critic (M10) and Agent Labels")
    r.p("Until 4 December the critic used hand-set weights (Fundamental 0.35, Market 0.25, Sentiment 0.15, Macro 0.25) "
        "and fixed cut-offs (LOW ≤ 3.5, MODERATE ≤ 6.0, HIGH above). Neither came from data or a paper; the cut-offs gave "
        "almost no LOW labels (2% on test companies, against 30% in reality). The new rule fits each agent's weight from "
        "its mean squared error against the realized percentile on training companies only (Table 29):")
    r.eq("error_i = (score_i − 1)/9 − realized percentile;   weight_i = (1/MSE_i) / Σ_j (1/MSE_j)")
    r.eq("weighted average = Σ w_i·score_i / Σ w_i (agents with a score);   score = 1 + 9 × percentile among 1,388 training rows")
    r.table("Bates–Granger Weights (Fitted on the Retrained-Fundamental Ledger)", ["Agent", "Training rows", "MSE", "1 / MSE", "Weight"], [
        ["Fundamental", "1,388", "0.07207", "13.88", "**0.2256**"],
        ["Market", "1,375", "0.03621", "27.62", "**0.4491**"],
        ["Sentiment", "1,388", "0.09368", "10.67", "**0.1736**"],
        ["Macro", "1,388", "0.10721", "9.33", "**0.1517**"],
        ["Sum", "", "", "61.49", "1.0000"],
    ], note="In weighted-average units the 30th and 70th percentiles of the training rows are 4.76 and 6.31; in score units the cut-offs are 3.7 and 7.3. A missing agent is dropped and the remaining weights renormalized.", widths=[1.4, 1.1, 1.0, 1.0, 1.0])
    r.table("Critic Rules on Held-Out Company-Dates", ["Rule", "Split", "n", "Spearman ρ", "Macro F1", "LOW / MOD / HIGH share"], [
        ["Hand weights + 3.5 / 6.0 (before)", "Validation", "320", "0.721", "0.431", "1% / 64% / 35%"],
        ["Hand weights + 30/40/30", "Validation", "320", "0.721", "0.653", "23% / 43% / 35%"],
        ["**Bates–Granger + 30/40/30 (now)**", "Validation", "320", "**0.762**", "**0.660**", "24% / 42% / 34%"],
        ["Hand weights + 3.5 / 6.0 (before)", "Test", "300", "0.727", "0.443", "3% / 64% / 34%"],
        ["Hand weights + 30/40/30", "Test", "300", "0.727", "0.589", "27% / 40% / 33%"],
        ["**Bates–Granger + 30/40/30 (now)**", "Test", "300", "**0.770**", "**0.617**", "25% / 38% / 38%"],
        ["Truth", "", "", "", "", "30% / 40% / 30%"],
    ], widths=[2.1, 0.8, 0.5, 0.8, 0.8, 1.4], size=9)
    r.figure("fig/f_critic_rules.png", "Critic Rules on 300 Test Company-Dates", width=6.2)
    r.p("Switching to 30/40/30 labels alone raises test macro F1 from 0.443 to 0.589, so most of the old critic's label "
        "errors came from the cut-offs; Bates–Granger weights raise Spearman ρ from about 0.72 to 0.76–0.77 on both "
        "splits. With 300 to 320 rows the further F1 gains are within sampling noise, so we claim the ranking gain. "
        "Table 30 and Figure 17 compare the rules, and Figure 18 compares the weights. The optional Claude critic now receives these weights and the rule's score in "
        "its prompt, and code keeps its answer within ±1.0 point of the rule and relabels it.")
    r.figure("fig/f_weights.png", "Agent Weights Under the Three Combination Rules", width=5.8)
    r.p("**Agent labels.** The same idea was applied to the Fundamental, Sentiment and Macro agents: each label is now "
        "the score's rank among training companies' scores for that agent (bottom 30% LOW, top 30% HIGH). Scores are "
        "unchanged, the agent's own label is kept as model_label, and evidence lines that quote the old label are "
        "rewritten (for example \"label HIGH (rank among training companies at the 99% percentile; the model's own label "
        "was MODERATE)\"). Rule fallbacks keep their own labels. Table 31 and Figure 19 show the effect.")
    r.table("Agent Labels Before and After 30/40/30 Ranking (Macro F1 Against the Realized Label)", ["Agent", "Split", "Old label F1", "Old LOW / MOD / HIGH", "30/40/30 F1", "New LOW / MOD / HIGH"], [
        ["Sentiment", "Validation", "0.286", "7% / 79% / 14%", "**0.331**", "35% / 34% / 31%"],
        ["Sentiment", "Test", "0.291", "6% / 85% / 10%", "**0.396**", "34% / 41% / 25%"],
        ["Macro", "Validation", "0.313", "38% / 62% / 0%", "**0.426**", "28% / 36% / 36%"],
        ["Macro", "Test", "0.286", "37% / 63% / 0%", "**0.375**", "28% / 36% / 37%"],
        ["Fundamental", "Validation", "0.244", "0% / 72% / 28%", "**0.368**", "33% / 37% / 30%"],
        ["Fundamental", "Test", "0.278", "0% / 80% / 20%", "**0.373**", "33% / 37% / 30%"],
    ], note="Measured with the first Fundamental model; the macro agent never said HIGH and the first Fundamental model never said LOW under the old rules.", widths=[1.1, 0.9, 0.9, 1.3, 0.9, 1.3], size=9)
    r.figure("fig/f_label_shares.png", "Share of Test Labels Under the Old Rules and the 30/40/30 Rank Rule", width=5.8)

    # ---------------------------------------------------------------- P6
    r.h3("P6: Self-Improving Critic (M12)")
    r.p("The self-improving critic learns from the outcome ledger in four steps. **Learn** (training companies only): "
        "for each agent, isotonic regression maps its 1 to 10 score to the realized percentile, so a higher score can "
        "never mean lower risk and an agent with no signal becomes a flat line; non-negative weights summing to 1 "
        "minimize the squared error plus λ times the distance from the prior weights, with λ from {0, 0.003, 0.03, 0.3} "
        "chosen by company-grouped 5-fold cross-validation (λ = 0 for v2); the combined value is mapped to a quantile of "
        "the training predictions, scored 1 + 9 × quantile and labeled 30/40/30. **Flag**: training predictions are cut "
        "into 20 quantile bins, each bin's hit rate is Laplace-smoothed, and the 4 least reliable bins (about 20% of "
        "cases) are flagged for human review. **Gate** (validation companies): the 95% bootstrap interval of the "
        "Spearman gain over the current critic must be above 0, and macro F1 must not fall by more than 0.02. **Approve**: "
        "a passing policy is only a candidate until a person runs promote; every version is kept and rollback restores "
        "the previous one.")
    r.p("**Each agent on the same outcome.** Table 32 scores every agent on the same company-dates. Only the market "
        "agent ranks 60-day risk well (Figure 20).")
    r.table("All Agents on the Same Realized Outcome", ["Agent and model", "ρ test", "ρ validation", "Rank MAE test", "Rank-label acc. test", "Own-label acc. test", "Macro F1 test", "Coverage"], [
        ["Market: Mistral-7B QLoRA (HF endpoint)", "**0.82**", "**0.78**", "**13.6**", "**0.67**", "0.57", "**0.56**", "96%"],
        ["Macro: Phi-4-mini LoRA", "0.44", "0.25", "23.4", "0.51", "0.39", "0.35", "100%"],
        ["Fundamental: first FinBERT", "0.07", "0.04", "31.5", "0.36", "0.44", "0.28", "100%"],
        ["Sentiment: ProsusAI/FinBERT", "−0.14", "0.06", "36.0", "0.28", "0.40", "0.21", "100%"],
    ], note="Test: 75 companies at 2026-07-09; validation: 320 company-dates. Measured before the Fundamental retraining, which raised Fundamental to ρ 0.473 on test company-dates (Table 26).", widths=[1.9, 0.5, 0.7, 0.7, 0.7, 0.7, 0.6, 0.6], size=8.5)
    r.figure("fig/f_agents_common.png", "Each Agent's Rank Correlation with Realized 60-Day Risk", width=5.8)
    r.p("**Did it improve?** Table 33 compares the hand-set critic that was live when the policies were approved with "
        "two learned policies: v1 learned from the past-volatility percentile in the market column, v2 from the Mistral "
        "card score that the app displays. Both passed the gate. v2 was promoted on 4 December 2026 because it reads the "
        "same Mistral score shown on the market card and because of the walk-forward result below; v1 is retired but "
        "kept in history.")
    r.table("Hand-Set Critic vs Self-Improving Policies v1 and v2", ["Metric", "Split", "Hand-set critic", "v1", "v2", "v2 − hand, 95% interval"], [
        ["Spearman ρ", "Validation (320)", "0.648", "**0.783**", "0.779", "+0.131 [+0.064, +0.205]"],
        ["", "Test (75)", "0.721", "0.767", "**0.828**", "+0.107 [−0.006, +0.234]"],
        ["Rank error (pts)", "Validation", "19.23", "**14.55**", "14.88", "−4.35 [−6.50, −2.18]"],
        ["", "Test", "15.58", "15.10", "**13.27**", "−2.31 [−5.69, +1.25]"],
        ["Label accuracy", "Validation", "0.475", "0.653", "**0.666**", "+0.191"],
        ["", "Test", "0.507", "**0.613**", "0.587", "+0.080"],
        ["Macro F1", "Validation", "0.410", "0.658", "**0.671**", "+0.261 [+0.186, +0.334]"],
        ["", "Test", "0.381", "**0.628**", "0.580", "+0.198 [+0.062, +0.320]"],
        ["Cases sent to review", "Validation / test", "almost all", "24% / 19%", "20% / 21%", "—"],
        ["Accuracy flagged vs not flagged", "Test", "—", "0.43 vs 0.66", "0.50 vs 0.61", "—"],
        ["Weights", "", "35 / 25 / 15 / 25", "market 99%", "market 99%", "—"],
    ], note="The hand-set column is the weighted formula only; the Claude debate was not re-run on these rows because of cost.", widths=[1.4, 1.1, 1.0, 0.8, 0.8, 1.4], size=9)
    r.figure("fig/f_selfimproving.png", "Spearman ρ of the Hand-Set Critic and the Two Learned Policies", width=6.2)
    r.p("**Walk-forward test over time.** One test date can be lucky, so learning was re-run as it would have run in "
        "real life (Tashman, 2000). The walk-forward ledger has 13 as-of dates two weeks apart (6,531 rows). A date "
        "counts as known on test date t only if its 60-day outcome window closed by t, which leaves 6 test dates (23 "
        "April to 9 July 2026). On each, the critic is refit from scratch on training companies using known dates only, "
        "and scored on validation and test companies (Tables 34 and 35, Figure 22).")
    r.table("Walk-Forward Results, Mean over 6 Test Dates (Mistral Market Input)", ["Variant", "Spearman ρ", "Rank error (pts)", "Label accuracy", "Macro F1"], [
        ["Hand-set critic", "0.670", "18.39", "0.469", "0.381"],
        ["Self-improving, all history", "**0.818**", "**13.59**", "0.623", "0.616"],
        ["Self-improving, last 3 months", "0.818", "13.59", "0.623", "0.616"],
        ["Self-improving, last 2 months", "0.817", "13.63", "0.634", "0.629"],
        ["Self-improving, last 1 month", "0.816", "13.72", "**0.644**", "**0.640**"],
    ], widths=[2.4, 1.0, 1.1, 1.0, 0.9])
    r.table("Diebold–Mariano Tests on the Walk-Forward Results", ["Comparison", "Spearman ρ", "Rank error", "Label accuracy", "Macro F1"], [
        ["All history vs hand-set", "+0.148 (p < 0.001)", "+4.81 (p < 0.001)", "+0.154 (p < 0.001)", "+0.235 (p < 0.001)"],
        ["Last 2 months vs hand-set", "+0.147 (p < 0.001)", "+4.76 (p < 0.001)", "+0.165 (p < 0.001)", "+0.249 (p < 0.001)"],
        ["Last 1 month vs hand-set", "+0.146 (p < 0.001)", "+4.68 (p < 0.001)", "+0.175 (p < 0.001)", "+0.260 (p < 0.001)"],
        ["Last 2 months vs all history", "−0.001 (p = 0.26)", "−0.04 (p = 0.26)", "+0.011 (p = 0.26)", "+0.013 (p = 0.26)"],
        ["Last 1 month vs all history", "−0.002 (p = 0.24)", "−0.13 (p = 0.10)", "+0.020 (p = 0.12)", "+0.024 (p = 0.12)"],
    ], note="Mean per-date gain, signed so that positive is better. \"Last 3 months\" used the same dates as \"all history\" on every test date. With the free volatility-percentile market input the result is the same (all history ρ 0.825 vs 0.723, p < 0.001).", widths=[1.9, 1.1, 1.1, 1.1, 1.2], size=9)
    r.figure("fig/f_walkforward.png", "Spearman ρ on Each Walk-Forward Test Date", width=5.8)
    r.p("The self-improving critic beat the hand-set critic on all 6 dates. Learning only from recent months did not "
        "clearly help, so the policy learns from all history and will be rechecked as more history accumulates.")
    r.p("**After the Fundamental retraining.** On the re-scored ledger, v2 is still slightly ahead of the improved "
        "Bates–Granger rule (validation ρ 0.776 vs 0.773; test ρ 0.827 vs 0.806), but the difference is not "
        "significant. A v3 candidate learned on that ledger failed the gate (gain +0.002, 95% interval [−0.028, 0.032]) "
        "and was not promoted. This is the gate working as designed: with a better Fundamental agent, the simple cited "
        "rule has caught up with the learned one.")

    r.h3("Sample End-to-End Verdicts")
    r.p("Table 36 shows verdicts from the refreshed system (as-of 30 November 2026) with every agent on its model path.")
    r.table("Sample End-to-End Verdicts (As-of 2026-11-30)", ["Company", "Fundamental", "Market (Mistral)", "Sentiment", "Macro", "Current critic", "Self-improving v2"], [
        ["AAPL", "6.75 MODERATE", "4.38 MODERATE", "5.92 MODERATE", "6.40 HIGH", "5.29 MODERATE (review: agents disagree, spread 2.37)", "4.30 MODERATE (no review)"],
        ["NVDA", "—", "—", "—", "—", "9.32 HIGH", "—"],
        ["SNDK", "—", "—", "—", "—", "10.0 HIGH (weighted average 8.20 above every training row, maximum 8.08)", "—"],
    ], note="AAPL check: 0.2256 × 6.75 + 0.4491 × 4.38 + 0.1736 × 5.92 + 0.1517 × 6.40 = 5.49, the 48th percentile of training rows, so 1 + 9 × 0.477 = 5.29 MODERATE. Dashes: per-agent scores not recorded for this table. NVDA's HIGH follows real moves of −14% and +31% around 20 November 2026.", widths=[0.7, 0.9, 0.9, 0.9, 0.8, 1.4, 0.9], size=8.5)
