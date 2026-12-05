"""Front matter, Chapter 1 (Introduction) and Chapter 2 (Data and Project Management Plan)."""

from docx.enum.text import WD_ALIGN_PARAGRAPH

AUTHORS = "Harshitha Boinepally, Venkata Siddarth Gullipalli, Kalyan Mamidi, Venkata Ramireddy Seelam"
TITLE = "Debate-Based Multi-Agent Reasoning for Financial Risk Modeling"


def front(r):
    d = r.doc
    for _ in range(4):
        d.add_paragraph()
    r.center(TITLE, bold=True, size=16)
    d.add_paragraph()
    for line in ["A Project Report", "Presented to", "The Faculty of the Department of Applied Data Science",
                 "San José State University", "", "In Partial Fulfillment", "Of the Requirements for the Degree",
                 "Master of Science in Data Analytics", "", "By"]:
        r.center(line, spacing=1.5)
    for name in ["Harshitha Boinepally", "Venkata Siddarth Gullipalli", "Kalyan Mamidi", "Venkata Ramireddy Seelam"]:
        r.center(name, spacing=1.5)
    d.add_paragraph()
    r.center("December 2026", spacing=1.5)

    r.page_break()
    for _ in range(14):
        d.add_paragraph()
    r.center("Copyright © 2026", spacing=1.5)
    r.center(AUTHORS, spacing=1.5)
    r.center("ALL RIGHTS RESERVED", spacing=1.5)

    r.page_break()
    for _ in range(12):
        d.add_paragraph()
    r.center("APPROVED FOR DEPARTMENT OF APPLIED DATA SCIENCE", bold=True)
    d.add_paragraph()
    r.center("____________________________________________________")
    r.center("[Advisor name], Project Advisor")
    d.add_paragraph()
    r.center("____________________________________________________")
    r.center("[Second advisor or reader name, if required]")

    # Abstract
    r.page_break()
    r.center("ABSTRACT", bold=True)
    r.center(TITLE, bold=True)
    r.center("By")
    r.center(AUTHORS)
    r.p("**Background.** Company risk depends on several kinds of evidence (financial statements, price behavior, "
        "news and the macroeconomic backdrop) that often disagree. Single-model risk scores blend these signals into "
        "one number, hide the disagreements and are rarely tested against what actually happened.")
    r.p("**Methods.** We built a debate-based multi-agent system for 519 S&P 500 and NASDAQ-100 companies. A Bronze, "
        "Silver and Gold pipeline orchestrated by Apache Airflow feeds four specialist agents, all refreshed to one "
        "point-in-time as-of date (30 November 2026): a Fundamental agent (FinBERT retrained on realized 60-day risk), "
        "a Market agent (Mistral-7B fine-tuned with QLoRA and served from a Hugging Face Inference Endpoint), a "
        "Sentiment agent (FinBERT on 256,749 company headlines) and a Macro agent (Phi-4-mini with LoRA forecasting "
        "sector volatility). A critic combines them with Bates–Granger inverse-error weights and Fama–French 30/40/30 "
        "labels; a LangGraph debate records contradictions; and a self-improving critic learns weights from an "
        "outcome ledger and is promoted only after a statistical gate and human approval. Every model is evaluated "
        "on companies it never saw, against realized 60-day volatility and drawdown.")
    r.p("**Results.** The Mistral market model ranked 75 unseen test companies with Spearman ρ = 0.924. Retraining "
        "FinBERT on outcomes raised the Fundamental agent's test ρ from −0.03 to 0.473. The Bates–Granger critic "
        "reached test ρ = 0.770 and macro F1 = 0.617, against 0.727 and 0.443 for the original hand-set rule. The "
        "self-improving critic beat the hand-set rule on all six dates of a walk-forward test (+0.15 Spearman ρ, "
        "Diebold–Mariano p < 0.001). The system answers read requests in under 0.07 s (except the 519-company list, "
        "about 1.3 s), and 97 automated tests pass.")
    r.p("**Conclusions.** Specialist agents with a critic and debate layer make risk disagreement visible and "
        "auditable, and outcome-based evaluation exposed and fixed a near-random agent that rule-based labels had hidden. "
        "For 60-day price risk the market agent carries almost all of the predictive signal; the other agents mainly add "
        "explanation and review triggers.")
    r.p("*Keywords:* multi-agent systems, large language models, financial risk, FinBERT, QLoRA, forecast "
        "combination, volatility forecasting, debate", indent=False)

    r.page_break()
    r.center("ACKNOWLEDGMENTS", bold=True)
    r.p("We thank our project advisor, [Advisor name], for guidance throughout DATA 298A and DATA 298B, and the faculty "
        "and staff of the Department of Applied Data Science at San José State University for their support. We also "
        "thank our classmates for their feedback during project demonstrations. [Team to add any further "
        "acknowledgments.]")

    r.page_break()
    r.center("TABLE OF CONTENTS", bold=True)
    toc_anchor = r.toc()
    r.page_break()
    r.center("LIST OF FIGURES", bold=True)
    fig_anchor = r.caption_list_placeholder("Figure")
    r.page_break()
    r.center("LIST OF TABLES", bold=True)
    tab_anchor = r.caption_list_placeholder("Table")
    return toc_anchor, fig_anchor, tab_anchor


def chapter1(r):
    r.h1("Chapter 1 Introduction")
    r.h2("1.1 Project Background and Executive Summary")
    r.h3("Background")
    r.p("Investors, credit analysts and risk officers rarely judge a company on one signal. A firm with a strong balance "
        "sheet can still trade like a high-risk stock, a stock with calm prices can sit in a sector that is about to be "
        "hit by rising rates, and a run of negative headlines can arrive before either shows up in the numbers. "
        "Commercial risk scores and most machine learning models compress these signals into a single number. That "
        "number is easy to rank, but it hides the cases that matter most to a reviewer: the cases where the evidence "
        "disagrees.")
    r.p("Large language models (LLMs) have made it practical to read filings, headlines and macroeconomic data as text "
        "and to explain a judgment in plain language (Wu et al., 2023; Yang et al., 2023). Research on multi-agent "
        "debate shows that several LLM agents that critique one another can reach more factual and better reasoned "
        "answers than a single model (Du et al., 2024; Liang et al., 2024), and frameworks such as TradingAgents apply "
        "role-specialized agents to financial decisions (Xiao et al., 2024). What is still missing for risk work is a "
        "system in which each agent's claim is grounded in verifiable data, disagreements are recorded instead of "
        "averaged away, every verdict carries an audit trail, and every model is tested against what actually happened "
        "to the stock afterwards.")
    r.h3("Project Goal and Approach")
    r.p("This project builds that system for 519 public companies in the S&P 500 and NASDAQ-100. Four specialist agents "
        "each score one risk dimension on a 1 to 10 scale:")
    r.bullets([
        "**Fundamental agent:** reads point-in-time SEC EDGAR annual reports through a FinBERT model that was retrained "
        "on realized 60-day risk outcomes.",
        "**Market and volatility agent:** reads Yahoo Finance price behavior through Mistral-7B-Instruct-v0.3, "
        "fine-tuned with 4-bit QLoRA and served from a Hugging Face Inference Endpoint.",
        "**Sentiment agent:** rates company headlines with ProsusAI/FinBERT.",
        "**Macro agent:** forecasts the sector's 60-day volatility from 29 point-in-time FRED/ALFRED series and sector "
        "exchange-traded fund (ETF) data with a Phi-4-mini LoRA model.",
    ])
    r.p("A critic combines the four claims. Since December 2026 its weights are no longer hand-picked: each agent is "
        "weighted by the inverse of its past error on training companies (Bates & Granger, 1969), and the combined score "
        "is ranked against training companies and labeled with the Fama and French (1993) 30/40/30 breakpoints: bottom "
        "30% LOW, middle 40% MODERATE, top 30% HIGH. A LangGraph debate protocol collects the claims, flags "
        "contradictions, lets weakly supported agents revise for up to two rounds, and synthesizes a verdict that carries "
        "confidence, human-review flags and eight evidence checks (Policy A to H). A self-improving critic learns "
        "combination weights from a ledger of past predictions and realized outcomes; a new policy must pass a "
        "statistical gate and be approved by a person before it becomes active.")
    r.p("The data foundation is a Bronze, Silver and Gold (Medallion) pipeline orchestrated by Apache Airflow 2.8.1, "
        "with storage on Google Cloud Storage, BigQuery and Amazon S3. All inputs were refreshed to one as-of date, "
        "30 November 2026, using only information public on that date. Models were trained on Google Colab GPUs, "
        "Hugging Face Jobs and a laptop GPU (Apple MPS); the system is served by a FastAPI service with 23 routes and a "
        "browser-based Risk Console.")
    r.h3("Executive Summary of Results")
    r.bullets([
        "**Evaluation against outcomes.** Every model is now tested on a fixed company split (70/15/15, seed 42, "
        "fingerprint 94f2aef15b1a15c1) against what really happened over the next 60 trading days: realized "
        "volatility and maximum drawdown, labeled 30/40/30. Earlier results that were graded against the team's own "
        "composite score are reported for history only (Section 4.5).",
        "**Market agent.** Of three QLoRA models trained on the same point-in-time prompts, Mistral-7B ranked the 75 "
        "test companies best (Spearman ρ = 0.924, against 0.900 for the past-volatility baseline). Its raw labels are on "
        "the wrong scale (macro F1 0.561), so the app converts its score to a percentile and blends it with past "
        "volatility when the two disagree by a whole band.",
        "**Fundamental agent.** Outcome-based testing showed that the first FinBERT model, which scored 0.860 macro F1 "
        "on rule-derived labels, was nearly random against real outcomes (test ρ = −0.03). The cause was unit errors "
        "between training and serving, rule-copying labels and stale filings. After the fix and retraining, test "
        "ρ = 0.473 and macro F1 = 0.495; companies it calls HIGH ended up 30 percentile points riskier than those it "
        "calls LOW.",
        "**Macro agent.** The deployed Phi-4-mini LoRA model reaches test ρ = 0.780 on 2022 to 2024 sector "
        "volatility (zero-shot: about 0.1) and 0.432 after its data cutoff. It is now the live macro agent; the "
        "earlier DeepSeek call and fixed fallback score of 5.85 are retired.",
        "**Sentiment agent.** Coverage rose from 9 companies to all 519 (256,749 headlines from four providers). "
        "Headline-focused scoring and text repair fixed mis-rated headlines, but on 60-day price risk sentiment adds "
        "little (test ρ = −0.14).",
        "**Critic.** Bates–Granger weights (Fundamental 0.23, Market 0.45, Sentiment 0.17, Macro 0.15) with 30/40/30 "
        "labels raise test ρ from 0.727 to 0.770 and macro F1 from 0.443 to 0.617 compared with the hand-set rule.",
        "**Self-improving critic.** The learned policy (v2, approved 4 December 2026) beat the hand-set critic on all "
        "six walk-forward test dates (+0.148 ρ, Diebold–Mariano p < 0.001). Against the new Bates–Granger rule it is "
        "only slightly ahead (test ρ 0.827 vs 0.806, not significant), and a v3 candidate was correctly blocked by the "
        "gate.",
        "**Engineering.** 97 automated tests pass; read endpoints answer in 2 to 65 ms; Hugging Face spending was "
        "kept under a $10 project cap.",
    ])
    r.p("The rest of this report follows the MSDA project structure. Chapter 2 covers the data and project management "
        "plan, Chapter 3 data engineering, Chapter 4 model development and evaluation, Chapter 5 the data analytics "
        "system, Chapter 6 system evaluation and visualization, and Chapter 7 conclusions. Appendices A to C hold system "
        "test results, the data store, and the source code, presentation and demonstration artifacts.")

    r.h2("1.2 Project Requirements")
    r.p("Requirements were set at the start of DATA 298A and refined in DATA 298B as the system grew from a 123-company "
        "prototype to the 519-company universe and as the evaluation moved from rule-derived labels to realized "
        "outcomes. They fall into functional requirements, AI-powered functions, data requirements and non-functional "
        "requirements.")
    r.table("Functional Requirements", ["ID", "Requirement", "Delivered by"], [
        ["FR1", "Ingest prices, annual filings, macroeconomic series and headlines for every company in the S&P 500 and NASDAQ-100 universe", "Airflow ingest_dag, macro v2 pipeline, news collectors, refresh_as_of.py"],
        ["FR2", "Clean, standardize and store data in Bronze, Silver and Gold layers with provenance and a single point-in-time as-of date", "clean_dag, eda_dag, Medallion store"],
        ["FR3", "Score each company on fundamental, market, sentiment and macro risk on a 1 to 10 scale with a LOW / MODERATE / HIGH label", "Four specialist agents"],
        ["FR4", "Reconcile the four claims into one verdict with score, label, confidence, drivers and offsets", "Critic agent (Bates–Granger rule, optional Claude critic)"],
        ["FR5", "Detect and record contradictions between agents and allow bounded revision before the final verdict", "LangGraph debate state machine"],
        ["FR6", "Attach an evidence trail (Policy A to H) and save each verdict as JSON and PDF", "Policy evidence module, verdict report"],
        ["FR7", "Let a user browse, filter, compare and question companies through a web interface", "FastAPI service and Risk Console"],
        ["FR8", "Log every run for monitoring and lineage", "MLflow with JSONL fallback"],
        ["FR9", "Learn critic weights from realized outcomes, but change the live rule only after a statistical gate and human approval", "Self-improving critic (ledger, policy, gate, promote, rollback)"],
    ], widths=[0.6, 3.4, 2.4])
    r.table("AI-Powered Function Requirements", ["Function", "Requirement", "Success criterion"], [
        ["Market risk ranking", "Rank companies by next-60-day realized volatility from point-in-time price features", "Test Spearman ρ above the rule baseline (0.841) on unseen companies"],
        ["Fundamental risk", "Classify fundamental risk from SEC text and separate risky from safe companies", "Positive test Spearman ρ with realized risk; macro F1 above 0.33 (chance)"],
        ["Volatility forecasting", "Forecast next-60-trading-day sector volatility from point-in-time macro data", "Pooled Spearman ρ of 0.65 or higher on the held-out test period"],
        ["Sentiment scoring", "Score headline polarity about the company with a finance-aware model and fallbacks", "Coverage for every company; rated text shown to the user"],
        ["Explainable claims", "Every agent returns JSON with score, label, confidence, claim type and evidence", "100% schema-valid outputs (unit tested)"],
        ["Reconciliation", "Combine agents with a cited rule; expose disagreement; never raise confidence without evidence", "Critic beats the hand-set rule on unseen companies; contradictions recorded"],
        ["Self-improvement", "Learn from outcomes without silently changing the live rule", "95% interval of the Spearman gain above 0, macro F1 drop ≤ 0.02, human approval"],
        ["Grounded answers", "Retrieve ticker-filtered evidence and curated financial definitions for prompts", "Rules present in prompts (unit tested)"],
    ], widths=[1.4, 2.7, 2.3])
    r.p("**Data requirements.** The system needs daily OHLCV prices and beta for each ticker; annual 10-K facts (cash, "
        "debt, revenue, income, assets, liabilities, equity) in one unit, with the date each value was first filed; "
        "macroeconomic series with their original release dates so that no value is used before it was public; sector "
        "ETF prices for 2006 to 2026; dated headlines for every company; and realized forward volatility and drawdown "
        "to grade every model. Section 3.2 lists the sources and their coverage.")
    r.p("**Non-functional requirements.** Every claim must be traceable to a data file; every agent must have a named "
        "fallback that is disclosed in the verdict; the pipeline and every evaluation must be reproducible from "
        "documented commands; API keys must be supplied only through environment variables and never logged; "
        "interactive reads must answer within 1 second and a full verdict within 5 seconds when models are warm; paid "
        "cloud spending must stay within a fixed budget; and the dashboard must label every answer as research guidance "
        "rather than personal financial advice.")

    r.h2("1.3 Project Deliverables")
    r.p("Table 3 lists the deliverables produced across the two semesters. Locations for items stored outside the "
        "repository are recorded in Appendix C.")
    r.table("Project Deliverables", ["Deliverable", "Description", "Status"], [
        ["Project proposal and Workbook 1", "Problem statement, data plan, Bronze/Silver/Gold pipeline, first agent prototypes (DATA 298A)", "Done"],
        ["Workbook 2", "Model development, data analytics system, evaluation and appendices (DATA 298B)", "Done"],
        ["Data pipeline", "Airflow DAGs, macro v2 point-in-time pipeline, 519-company Gold table, point-in-time refresh to 2026-11-30, four-source news collection", "Done"],
        ["Evaluation datasets", "Frozen 70/15/15 company split; forward market targets (1,579 prompts); outcome ledgers (2,512 and 6,531 rows); macro evaluation set (2,454 sector-months)", "Done"],
        ["Trained models", "Outcome-trained Fundamental FinBERT; Mistral-7B, Qwen2.5-1.5B and Phi-4-mini market QLoRA adapters; Phi-4-mini and Qwen2.5 macro LoRA adapters; ridge and gradient boosting macro models", "Done (weights on Google Drive and private Hugging Face repositories)"],
        ["Served model", "Merged Mistral-7B market model on a protected Hugging Face Inference Endpoint with scale-to-zero", "Done"],
        ["Multi-agent system", "Four agents, Bates–Granger critic, LangGraph debate, Policy A to H, self-healing mode, self-improving critic", "Done"],
        ["Web application", "FastAPI service (23 routes) and redesigned Risk Console", "Done (runs locally)"],
        ["Source code and documentation", "GitHub repository with 97 tests in CI, Linear-linked pull requests, end-to-end documentation (28 sections) and runbooks", "Done"],
        ["Presentations and demo", "Demo 1 presentation (18 slides), project poster, demonstration video", "Poster done; video [to be uploaded]"],
        ["Final project report", "This document", "Done"],
    ], widths=[1.5, 3.4, 1.5])

    r.h2("1.4 Technology and Solution Survey")
    r.p("Three families of solutions address company risk assessment today. Statistical scoring uses accounting ratios "
        "and market measures, from Altman's (1968) Z-score to volatility models in the ARCH and GARCH family (Engle, "
        "1982; Bollerslev, 1986). These are transparent and fast but use fixed functional forms and do not read text. "
        "Machine learning models such as gradient boosting (Friedman, 2001) and neural networks learn non-linear "
        "relationships from many predictors and have improved return and risk prediction (Gu et al., 2020), but they "
        "usually output one score without an explanation that a reviewer can audit. LLM-based systems read filings and "
        "news directly. Domain models such as BloombergGPT (Wu et al., 2023) and open alternatives such as FinGPT (Yang "
        "et al., 2023) show strong financial language skills, and multi-agent frameworks such as TradingAgents split "
        "analysis among specialist roles (Xiao et al., 2024). Their weakness for risk work is verifiability: an LLM can "
        "produce a fluent rating with no measurable ground truth behind it.")
    r.p("Our design combines the three. Each risk dimension has a transparent statistical baseline, a learned model "
        "that must beat it on held-out companies and real outcomes, and an LLM layer that writes evidence-based claims "
        "and debates disagreements. The combination step itself follows the forecast-combination literature (Bates & "
        "Granger, 1969; Timmermann, 2006) rather than hand-picked weights. Table 4 summarizes the technology choices.")
    r.table("Technology Choices and Alternatives Considered", ["Need", "Selected", "Alternatives considered", "Reason for selection"], [
        ["Pipeline orchestration", "Apache Airflow 2.8.1", "Cron scripts, Prefect, Dagster", "Mature scheduling and monitoring UI; team familiarity; runs in Docker on EC2"],
        ["Storage pattern", "Medallion (Bronze/Silver/Gold) on GCS, BigQuery and S3", "Single database; data lake without layers", "Separates raw, cleaned and modeled data; supports lineage (Armbrust et al., 2021)"],
        ["Filing and headline language model", "FinBERT (ProsusAI)", "General BERT, Loughran–McDonald dictionary", "Pre-trained on financial text (Araci, 2019; Huang et al., 2023)"],
        ["LLM fine-tuning", "LoRA and 4-bit QLoRA (PEFT)", "Full fine-tuning, prompting only", "Trains under 2% of parameters on one GPU (Hu et al., 2022; Dettmers et al., 2023); prompting alone gave no skill"],
        ["Small open LLMs", "Mistral-7B-Instruct-v0.3, Qwen2.5-1.5B-Instruct, Phi-4-mini-instruct", "Larger hosted models", "Fit one GPU, fast inference, weights under the team's control"],
        ["Model training and serving", "Google Colab, Hugging Face Jobs (A10G), Hugging Face Inference Endpoint (A10G, scale-to-zero)", "Always-on cloud VM, local CPU inference", "Pay per minute; 7B inference on CPU was too slow; protected endpoint needs a token"],
        ["Combining agents", "Bates–Granger inverse-MSE weights; isotonic calibration with simplex weights for the self-improving critic", "Hand-set weights, stacking with a neural network", "Cited, explainable, few parameters; fixed combinations are hard to beat (Clemen, 1989)"],
        ["Risk labels", "Fama–French 30/40/30 percentile breakpoints", "Fixed score cut-offs (3.5 / 6.0)", "Same rule as the ground truth; fixed cut-offs produced almost no LOW labels"],
        ["Agent orchestration", "LangGraph with a local state-machine fallback", "AutoGen, CrewAI, custom loop", "Explicit graph of states and loops; deterministic fallback when the library is absent"],
        ["Retrieval", "ChromaDB plus curated JSONL knowledge base", "No retrieval; web search", "Ticker-filtered evidence and fixed definitions, no outside content (Lewis et al., 2020)"],
        ["Serving and UI", "FastAPI, Uvicorn, HTML/JavaScript, Chart.js", "Streamlit, Flask", "Typed REST API with OpenAPI documentation; lightweight frontend"],
        ["Experiment tracking", "MLflow with JSONL fallback", "Weights & Biases", "Open source, local, no account required"],
    ], widths=[1.2, 1.7, 1.5, 2.0], size=9)

    r.h2("1.5 Literature Survey of Existing Research")
    r.h3("Financial Risk Signals")
    r.p("Accounting-based distress prediction began with Altman's (1968) discriminant model of financial ratios, which "
        "established leverage, liquidity and profitability as core fundamental risk signals. Campbell et al. (2008) "
        "showed that size, profitability, leverage and cash predict distress and volatility; these are the ratios our "
        "retrained Fundamental agent reads. Market risk research shows that volatility clusters and is partly "
        "predictable (Engle, 1982; Bollerslev, 1986; Andersen et al., 2003), and that stock market volatility moves with "
        "macroeconomic conditions (Schwert, 1989). Engle et al. (2013) linked long-run volatility to inflation and "
        "industrial production, and Christiansen et al. (2012) found that financial and macroeconomic variables help "
        "forecast volatility across asset classes. Ang et al. (2006) documented the cross-section of volatility across "
        "stocks. These findings justify our targets: realized company and sector volatility over the next 60 trading "
        "days.")
    r.h3("Text and Sentiment in Finance")
    r.p("Tetlock (2007) showed that pessimistic media content predicts downward pressure on prices that later reverses, "
        "and Loughran and McDonald (2011) showed that general-purpose sentiment dictionaries misclassify financial words "
        "such as \"liability\", motivating finance-specific tools. FinBERT adapted BERT (Devlin et al., 2019) to "
        "financial text and improved financial sentiment classification (Araci, 2019); Huang et al. (2023) found a "
        "FinBERT variant outperformed dictionary methods on analyst reports and filings. VADER remains a fast, "
        "rule-based baseline (Hutto & Gilbert, 2014). Wallace et al. (2019) showed that BERT-style models read numbers "
        "poorly, which became important when we diagnosed the first Fundamental model (Section 4.5).")
    r.h3("Large Language Models in Finance")
    r.p("BloombergGPT demonstrated the value of domain data (Wu et al., 2023), while FinGPT argued for open, "
        "lightweight adaptation of existing models (Yang et al., 2023). Lopez-Lira and Tang (2023) found that ChatGPT "
        "sentiment on headlines predicts next-day returns. Parameter-efficient fine-tuning makes adaptation affordable: "
        "LoRA freezes the base model and trains low-rank update matrices (Hu et al., 2022), and QLoRA trains adapters on "
        "a 4-bit quantized model (Dettmers et al., 2023). We fine-tune Mistral-7B (Jiang et al., 2023), Qwen2.5 (Qwen "
        "Team, 2024) and Phi-4-mini (Abouelenin et al., 2025) this way.")
    r.h3("Multi-Agent Debate and Grounded Reasoning")
    r.p("Irving et al. (2018) proposed debate between AI systems as a way for a human judge to evaluate claims they "
        "could not check alone. Du et al. (2024) showed that multiple LLM instances that propose and critique answers "
        "over several rounds improve factual accuracy, and Liang et al. (2024) showed that structured disagreement "
        "counteracts a single model's tendency to stay with its first answer. ChatEval used multi-agent debate to "
        "evaluate text (Chan et al., 2024). Retrieval-augmented generation grounds output in retrieved documents (Lewis "
        "et al., 2020), and ReAct interleaves reasoning with tool use (Yao et al., 2023). Our contribution applies debate "
        "to risk with each agent anchored to a measurable data source, contradictions disclosed instead of resolved by "
        "majority, and confidence capped when disagreement remains, consistent with evidence that model confidence is "
        "often poorly calibrated (Guo et al., 2017).")
    r.h3("Combining Forecasts")
    r.p("Bates and Granger (1969) showed that a combination of forecasts weighted by the inverse of their past errors "
        "can beat each forecast alone; Granger and Ramanathan (1984) extended this to regression-based weights, and "
        "Stock and Watson (2004) used inverse-MSE weights at scale. Clemen (1989) reviewed more than 200 studies and "
        "found that simple fixed combinations are often as good as complex ones, a \"forecast combination puzzle\" "
        "that Smith and Wallis (2009) explained by estimation error; Genre et al. (2013) asked whether anything beats "
        "the simple average. Timmermann (2006) surveys the field. Forecast encompassing (Chong & Hendry, 1986; Harvey "
        "et al., 1998) says that a forecast that adds nothing beyond another should get zero weight, which is exactly "
        "what our self-improving critic learned (Section 6.1). Monotone (isotonic) calibration maps a score onto a "
        "probability-like scale without assuming a functional form.")
    r.h3("Evaluation, Leakage and Change over Time")
    r.p("Financial forecasting results are easily inflated by look-ahead bias. Kaufman et al. (2012) describe how "
        "target information leaks into features, and Croushore and Stark (2001) showed that revised macroeconomic data "
        "differ from what was known at the time, which is why we use first-release ALFRED values and earliest-filed SEC "
        "values. We found and removed two leaks of this kind (Section 4.5). Rank correlation (Spearman, 1904) suits "
        "risk because ordering companies correctly matters more than the exact level, and Fama and French (1993) "
        "breakpoints give a label rule without arbitrary cut-offs. Rolling-origin (walk-forward) evaluation (Tashman, "
        "2000) tests a learner as it would have run in real time; the Diebold and Mariano (1995) test, with the "
        "Harvey et al. (1997) small-sample correction and a Newey and West (1987) variance, tells whether one "
        "forecaster is significantly better. Window choice under structural breaks (Pesaran & Timmermann, 2007), "
        "concept drift (Gama et al., 2014) and regime switching (Hamilton, 1989) motivate re-testing as time passes.")
    r.table("Summary of Key Literature and Its Use in This Project", ["Work", "Contribution", "Use in this project"], [
        ["Altman (1968); Campbell et al. (2008)", "Ratio-based distress prediction", "Fundamental text features (ratios_v2)"],
        ["Engle (1982); Bollerslev (1986); Andersen et al. (2003); Schwert (1989)", "Volatility persistence and its macro links", "Market features; why the market agent dominates; macro target"],
        ["Engle et al. (2013); Christiansen et al. (2012)", "Macro variables forecast volatility", "29-series macro feature set"],
        ["Loughran & McDonald (2011); Tetlock (2007)", "Finance-specific text signals", "Choice of FinBERT; short-horizon role of sentiment"],
        ["Araci (2019); Huang et al. (2023); Wallace et al. (2019)", "FinBERT for financial text; weak numeracy", "Fundamental and sentiment models; ratio-based text"],
        ["Hu et al. (2022); Dettmers et al. (2023)", "LoRA and QLoRA", "Market and macro LLM fine-tuning"],
        ["Du et al. (2024); Liang et al. (2024); Irving et al. (2018)", "Multi-agent debate", "Critique and revision loop"],
        ["Bates & Granger (1969); Stock & Watson (2004); Clemen (1989); Timmermann (2006)", "Forecast combination", "Bates–Granger critic; self-improving critic"],
        ["Fama & French (1993)", "30/70 percentile breakpoints", "All risk labels and the ground truth"],
        ["Tashman (2000); Diebold & Mariano (1995); Harvey et al. (1997); Newey & West (1987)", "Out-of-sample testing over time", "Walk-forward evaluation and significance test"],
        ["Kaufman et al. (2012); Croushore & Stark (2001)", "Leakage and real-time data", "Point-in-time panel, earliest-filed SEC values, leakage checks"],
        ["Lewis et al. (2020); Yao et al. (2023)", "Retrieval and tool-grounded reasoning", "Ticker-filtered RAG and financial-terms base"],
    ], widths=[2.2, 1.9, 2.3], size=9)


def chapter2(r):
    r.h1("Chapter 2 Data and Project Management Plan")
    r.h2("2.1 Data Management Plan")
    r.p("The data management plan covers how data is collected, stored, versioned, secured, checked and shared. All "
        "data used in the project is public: market prices, SEC filings, Federal Reserve Economic Data (FRED) series "
        "and news headlines. No personal or confidential data is processed.")
    r.h3("Collection and Storage")
    r.p("Data is collected by Python ingestion scripts scheduled by Airflow and written first to the local data/ "
        "directory, organized by Medallion layer. The same structure is mirrored to cloud storage: one Google Cloud "
        "Storage bucket per layer (gs://financial-risk-pipeline/bronze, /silver, /gold) with BigQuery analytics tables, "
        "and an Amazon S3 location for the macro v2 build, which runs on an EC2 instance. An Amazon Redshift warehouse "
        "DAG was built but is paused. Model adapters, evaluation outputs and merged models are stored in private "
        "Hugging Face Hub repositories and on Google Drive. Table 6 summarizes the plan.")
    r.table("Data Management Plan", ["Aspect", "Plan"], [
        ["Sources", "Yahoo Finance (yfinance), SEC EDGAR XBRL companyfacts API, FRED/ALFRED (fredapi), SPDR sector ETFs, news from Finnhub, NewsAPI, GDELT and Google News RSS, curated financial-terms file"],
        ["Formats", "CSV and Parquet for tables; JSONL for fine-tuning data, prompts, caches and the knowledge base; JSON and PDF for verdicts; JSON for policies"],
        ["Layers", "Bronze: raw pulls with publication dates. Silver: cleaned, typed, engineered features in USD millions. Gold: risk scores, splits, fine-tuning sets, macro evaluation set. data/eval and data/learning: frozen splits, forward targets, outcome ledgers and policies"],
        ["As-of discipline", "One as-of date for every agent (2026-11-30); each input is filtered to values public on or before that date"],
        ["Versioning", "Code, configuration, splits and policies in Git; large data and model weights excluded and regenerated or stored on Google Drive / Hugging Face; a pre-refresh backup kept in data/_backup_before_2026-11-30_refresh/"],
        ["Provenance", "Each macro value keeps its observation and release date; each SEC value keeps its original filed date; verdicts record the files used (Policy A) and their freshness (Policy B)"],
        ["Quality control", "Missing-value limits, outlier caps, schema checks in the quality DAG; macro v2 fails the build if any value is used before its release date; split fingerprint checked by every evaluation"],
        ["Security", "API keys and the Hugging Face token only in environment variables or an untracked .env loaded with python-dotenv; keys are never printed or logged; the inference endpoint is protected"],
        ["Cost control", "Hugging Face Jobs and endpoint billed per minute; endpoint scales to zero after about 15 idle minutes; project cap of $10"],
        ["Sharing and retention", "Repository and course folder hold code, Gold data and artifacts; raw data can be re-pulled from public APIs"],
    ], widths=[1.4, 5.0])
    r.h3("Data Quality Responsibilities")
    r.p("Quality is enforced at each layer. Bronze keeps raw values unchanged so that any later fix can be traced back. "
        "Silver applies forward-fill limits, missing-value thresholds and outlier caps (Section 3.3). Gold computes "
        "scores only from Silver files and records the as_of_date of each row, now the date of the newest price rather "
        "than the day the rebuild ran. The feature priority module tags every feature as FRESH, RECENT, STALE or "
        "EXPIRED so that a verdict built on old evidence is disclosed, and the Fundamental agent adds an evidence line "
        "whenever a filing is more than 1.5 years old.")
    r.h2("2.2 Project Development Methodology")
    r.p("The team followed the Cross-Industry Standard Process for Data Mining (CRISP-DM) for the analytical work and "
        "an Agile, issue-driven workflow for engineering. CRISP-DM fits because the project moved repeatedly between "
        "understanding the data, preparing it and modeling it. Two loops in DATA 298B are good examples: the leakage "
        "found in the first market fine-tuning data sent the work back to data preparation, and the outcome-based "
        "evaluation of the Fundamental agent sent it back from evaluation to data understanding, where a unit error and "
        "a SEC cleaning bug were found (Sections 3.3 and 4.5). Table 7 maps each phase to the project.")
    r.table("CRISP-DM Phases Applied to the Project", ["Phase", "Project activities", "Report section"], [
        ["Business understanding", "Define the four risk dimensions, the reconciliation problem, the audit requirements and the 60-day outcome target", "1.1, 1.2"],
        ["Data understanding", "Survey sources, profile coverage and freshness, exploratory analysis, diagnose stale SEC data", "3.2, 3.6, 3.7"],
        ["Data preparation", "Bronze to Silver cleaning, feature engineering, Gold scoring, frozen splits, point-in-time macro panel, forward targets and outcome ledgers", "3.3 to 3.5"],
        ["Modeling", "FinBERT, three market QLoRA models, macro LoRA, ridge and gradient boosting, Bates–Granger critic, self-improving critic, debate", "4.1 to 4.3"],
        ["Evaluation", "Spearman ρ, macro F1, rank MAE, bootstrap intervals, walk-forward with Diebold–Mariano, latency and consistency", "4.4, 4.5, 6.1, 6.3"],
        ["Deployment", "Hugging Face endpoint, FastAPI service, Risk Console, monitoring, CI, human-approved policy promotion", "5.2 to 5.4"],
    ], widths=[1.5, 3.8, 1.1])
    r.p("Engineering work in DATA 298B used Linear for issue tracking (issues prefixed 298-) and GitHub for code. Each "
        "piece of work followed the same path: a Linear issue, a branch named after the issue, a pull request that links "
        "back to the issue, a GitHub Actions run of the unit tests, peer review and a merge to main. Early pull requests "
        "bundled several issues; the team moved to smaller pull requests as the semester progressed. Policy promotion "
        "for the self-improving critic follows the same idea as code review: a candidate is produced automatically, but "
        "only a person can promote it.")
    r.h2("2.3 Project Organization Plan")
    r.p("The work breakdown structure (WBS) in Figure 1 divides the project into five areas: project management, data "
        "engineering, model development, system development, and evaluation and delivery. Work packages added in "
        "November and December 2026 are highlighted. Each work package became one or more Linear issues.")
    r.figure("fig/f_wbs.png", "Work Breakdown Structure", width=6.4)
    r.p("Table 8 shows the main responsibility of each team member, based on the repository history and the "
        "workbooks. Every member reviewed pull requests and contributed to the workbooks, poster and this report.")
    r.table("Team Roles and Responsibilities", ["Team member", "Main responsibilities"], [
        ["Boinepally, Harshitha", "Data pipeline foundation: stratified split, data statistics, report charts, Gold risk scores and split files, README; first macro agent version"],
        ["Gullipalli, Venkata Siddarth", "Initial repository and pipeline demonstration notebook with Parquet export; macro agent v2 (point-in-time FRED/ALFRED panel, sector sensitivities, ridge, gradient boosting and LoRA fine-tuning of Qwen2.5 and Phi-4-mini); work across all four agents"],
        ["Mamidi, Kalyan", "[Team to confirm Kalyan Mamidi's responsibilities]"],
        ["Seelam, Venkata Ramireddy", "Market and fundamental agents; forward market targets and Mistral/Qwen/Phi QLoRA training and Hugging Face serving; critic, Bates–Granger rule and debate; self-improving critic and walk-forward evaluation; Fundamental retraining on outcomes; point-in-time data refresh; FastAPI service and Risk Console; Linear and GitHub workflow, RAG, self-healing mode"],
    ], widths=[1.8, 4.6])
    r.h2("2.4 Project Resource Requirements and Plan")
    r.p("Table 9 lists the hardware, software, cloud and data resources. All software is open source or used through "
        "free tiers, all data sources are public, and the only paid compute was Colab units and Hugging Face jobs and "
        "endpoint minutes.")
    r.table("Resource Requirements", ["Category", "Resource", "Use and cost"], [
        ["Hardware (training)", "Google Colab GPUs (NVIDIA A100 40 GB, T4); Hugging Face Jobs (A10G 24 GB, L4); Apple-silicon laptop GPU (MPS)", "Macro LoRA (A100), first FinBERT (T4), market QLoRA (A10G, about $1/hour), macro forecast refresh (L4, about $0.10), Fundamental retraining (MPS, no cost)"],
        ["Hardware (serving)", "Hugging Face Inference Endpoint, 1× A10G, protected, scale-to-zero", "Mistral-7B market model; billed only while awake (about $1/hour)"],
        ["Hardware (development)", "Team laptops (macOS and Windows), AWS EC2 t3.medium", "Development, Airflow in Docker, macro v2 build"],
        ["Cloud storage", "Google Cloud Storage, BigQuery, AWS S3, Hugging Face Hub (private), Google Drive; Amazon Redshift (paused)", "Medallion layers, analytics tables, adapters and merged models"],
        ["Software", "Python 3.12, pandas, NumPy, SciPy, scikit-learn, PyTorch, transformers, PEFT, bitsandbytes, LangGraph, FastAPI, Airflow 2.8.1, MLflow, ChromaDB, Playwright (UI testing)", "Pipeline, models, agents, service, tests"],
        ["Data and APIs", "Yahoo Finance, SEC EDGAR, FRED/ALFRED, Finnhub, NewsAPI, GDELT, Google News RSS; optional Anthropic Claude API", "Raw data; optional LLM critic"],
        ["Collaboration", "GitHub, GitHub Actions, Linear, Google Drive", "Code, CI, issue tracking, model storage"],
        ["Budget", "Hugging Face spending capped at $10 for the project; Colab and API usage [team to add exact totals]", "Kept within cap by per-minute billing and scale-to-zero"],
    ], widths=[1.3, 2.6, 2.5], size=9)
    r.h2("2.5 Project Schedule")
    r.p("The project ran over two semesters: DATA 298A in spring 2026 and DATA 298B in fall 2026. The Gantt chart in "
        "Figure 2 shows the main activities. Dates from April 2026 onward follow the commit history of the repository; "
        "earlier planning dates are approximate.")
    r.figure("fig/f_gantt.png", "Project Gantt Chart, Spring and Fall 2026",
             note="Bars before the first commit on 4 April 2026 are approximate. Red dashed lines mark Demo 1, the merge "
                  "of pull request 12 and the promotion of self-improving policy v2.", width=6.4)
    r.p("The program evaluation and review technique (PERT) chart in Figure 3 shows dependencies and estimated "
        "durations in weeks through the November integration. The critical path runs through proposal, ingestion, "
        "cleaning and scoring, agent prototypes, Workbook 1, the workflow and CI setup, the macro v2 point-in-time "
        "pipeline, the RAG and 519-company rebuild, self-healing and evaluation, and the final documents. The work "
        "added after 12 November extended that path: forward market targets and model training had to finish before "
        "the outcome ledger could be scored with the Mistral model, the ledger had to exist before the self-improving "
        "critic and the Bates–Granger weights could be fitted, and the data refresh required the Fundamental model and "
        "the critic weights to be refitted, so these tasks ran in sequence with no slack.")
    r.figure("team_figs/pert.png", "PERT Chart with Critical Path (through the November Integration)", width=6.2)
    r.table("Key Milestones", ["Date", "Milestone"], [
        ["4 April 2026", "Repository created; data pipeline and split committed (6 April)"],
        ["8 April 2026", "Pipeline demonstration notebook executed with Parquet export"],
        ["11 to 12 May 2026", "Market, fundamental, macro and critic agent notebooks committed; Demo 1 and Workbook 1"],
        ["22 to 30 September 2026", "Linear and GitHub workflow finalized (issue 298-5)"],
        ["29 September to 5 October 2026", "API-backed stock risk app and Risk Console (298-7)"],
        ["6 October 2026", "Macro agent v2 with point-in-time pipeline and trained models; FinBERT sentiment CLI"],
        ["19 to 27 October 2026", "Evidence priority and freshness (298-10, 298-11); curated RAG; Gold rebuilt from complete Silver layer"],
        ["2 November 2026", "Bounded self-healing and agent revision loop; evaluation package"],
        ["12 November 2026", "Final integration merged to main (pull request 12)"],
        ["1 December 2026", "Forward market targets built; Mistral, Qwen and Phi market models compared on Hugging Face"],
        ["3 December 2026", "Mistral served from a Hugging Face endpoint; full news history for all 519 companies; self-improving critic; macro forecasts shipped"],
        ["4 December 2026", "Walk-forward evaluation; self-improving policy v2 approved; Bates–Granger critic; 30/40/30 agent labels; Fundamental FinBERT retrained on outcomes"],
        ["4 to 5 December 2026", "All data refreshed to 2026-11-30 with point-in-time SEC values; Fundamental retrained again; critic refitted; website fixes; 97 tests"],
        ["December 2026", "Workbook 2, poster and final report"],
    ], widths=[1.8, 4.6])
