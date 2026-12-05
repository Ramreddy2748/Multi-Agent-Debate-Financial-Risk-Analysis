"""Chapter 7 (Conclusion), References and Appendices A to C."""

from docx.shared import Inches


def chapter7(r):
    r.h1("Chapter 7 Conclusion")
    r.h2("7.1 Summary")
    r.p("This project built a debate-based multi-agent system that scores financial risk for 519 S&P 500 and "
        "NASDAQ-100 companies and returns an auditable verdict for each. A Medallion pipeline turns public prices, "
        "point-in-time SEC filings, first-release macroeconomic data and 256,749 headlines into features, all cut at one "
        "as-of date. Four specialist agents, each on its own model, return evidenced JSON claims: an outcome-trained "
        "FinBERT for fundamentals, a Mistral-7B QLoRA model served from a Hugging Face endpoint for market risk, FinBERT "
        "for headlines and a Phi-4-mini LoRA forecaster for sector volatility. A critic combines them with Bates–Granger "
        "weights and Fama–French 30/40/30 labels; a LangGraph debate records contradictions; Policy A to H, JSON and PDF "
        "artifacts and run lineage make every verdict auditable; and a self-improving critic learns from realized "
        "outcomes behind a statistical gate and human approval.")
    r.p("The main change in DATA 298B was to grade everything against what actually happened. That change exposed a "
        "Fundamental model that looked excellent on rule-derived labels (macro F1 0.860) but was nearly random on "
        "outcomes (test ρ −0.03); after fixing units, train/serve skew, labels and a SEC cleaning bug, it reached test "
        "ρ 0.473. It showed that Mistral-7B ranks unseen companies best (ρ 0.924) once its score is calibrated; that the "
        "hand-set critic could be replaced by a cited rule that is better on both ranking (0.727 → 0.770) and labels "
        "(0.443 → 0.617); and that learned weights beat hand-set weights on every date of a walk-forward test "
        "(+0.148 ρ, p < 0.001). It also showed what the system cannot claim: for 60-day price risk, almost all predictive "
        "signal comes from past price behavior.")
    r.h2("7.2 Benefits and Shortcomings")
    r.p("**Benefits.** The system makes disagreement visible instead of averaging it away, and every score is traceable "
        "to a named data file and model, with fallbacks disclosed. Every model is tested on unseen companies against "
        "realized outcomes with intervals, and changes to the combination rule are gated and reversible, which suits "
        "model risk management. Labels are balanced and consistent across agents, critic and ground truth. Small open "
        "models trained with LoRA in under an hour and served only while needed keep cost low (under a $10 Hugging Face "
        "cap) and data under the team's control. The website explains each score in plain language and shows the "
        "company's track record.")
    r.p("**Shortcomings.** The outcome history is short (realized outcomes for January to July 2026, one market regime). "
        "On the 60-day target the fundamental, sentiment and macro agents add little predictive value, so their role is "
        "explanation and review rather than accuracy. The market model needs a paid GPU endpoint, and the first call "
        "after it scales to zero is slow. Macro scores are bunched at the top of their reference range, FinBERT misreads "
        "contrarian headlines and passing mentions, and the debate still rarely changes a final label. The company list "
        "endpoint is above its latency target.")
    r.h2("7.3 Potential System and Model Applications")
    r.bullets([
        "**Credit and risk review:** a first-pass screen that tells an analyst which companies need attention and which "
        "evidence conflicts.",
        "**Portfolio risk monitoring:** company verdicts and sector volatility forecasts refreshed to an as-of date, with "
        "freshness tags and a track record against outcomes.",
        "**Model risk management and audit:** the Policy A to H trail, run lineage, frozen splits and the gated, "
        "human-approved policy history give reviewers a record of what data and models produced each decision.",
        "**Teaching and research:** a reproducible example of point-in-time data handling, leakage checks, forecast "
        "combination and walk-forward testing.",
        "**Other domains:** specialist agents, a cited combination rule and a gated learning loop apply wherever evidence "
        "comes from several sources that can disagree, such as supplier risk or insurance underwriting.",
    ])
    r.h2("7.4 Experience and Lessons Learned")
    r.bullets([
        "**Grade against outcomes, not against your own rules.** A 0.860 F1 on rule-derived labels hid a model with no "
        "real skill; only outcome-based testing found it.",
        "**The same text at training and serving.** A unit error that turned billions into \"millions\" was invisible in "
        "training metrics; one shared function for both paths removed it.",
        "**Freeze what defines a test.** Rebuilding the split after a data refresh would have moved 171 companies; "
        "freezing the split's source table kept every earlier result valid.",
        "**Data bugs can look like stale data.** Most \"old\" SEC filings were a cleaning rule that dropped years, not "
        "missing reports.",
        "**Define a testable target before choosing a model, and watch for leakage.** The macro and market models only "
        "became measurable with forward targets, and a perfect market score came from target fields left in the inputs.",
        "**Cite or learn every number.** Hand-set weights and cut-offs were hard to defend; Bates–Granger weights and "
        "Fama–French breakpoints are both explainable and better.",
        "**Let a gate say no.** The v3 policy looked reasonable but its gain was within noise; the gate stopped it.",
        "**Control cost by design.** Per-minute jobs, scale-to-zero endpoints and response caches kept GPU spending small.",
        "**Small pull requests and tests pay off.** The test suite grew from 8 to 97 tests and caught regressions in "
        "labels, prompts and text handling.",
    ])
    r.h2("7.5 Recommendations for Future Work")
    r.numbered([
        "Add a longer-horizon target (6 to 12-month drawdown, rating changes or default) and re-learn the weights, where "
        "fundamentals and macro are expected to matter.",
        "Re-run the walk-forward test every two weeks as outcomes arrive, including a stressed period, and promote a new "
        "policy only through the gate.",
        "Rebuild the outcome ledger with the fixed sentiment scoring and refit the Bates–Granger weights and agent label "
        "references.",
        "Retrain the market adapters directly on the 30/40/30 scale (score scheme v2) so Mistral's raw labels need no "
        "conversion, and repeat training with several seeds.",
        "Replace headline-level sentiment with entity-level, finance-tuned sentiment that handles contrarian headlines "
        "and passing mentions.",
        "Rebuild the macro reference distribution as forecasts accumulate, or label macro risk relative to each sector's "
        "own history, to remove bunching.",
        "Calibrate confidence on held-out outcomes (Brier score, reliability curves) and test whether the debate's "
        "revisions improve outcome accuracy.",
        "Cache learned scores so the company list answers within 1 second; deploy the service on AWS with authentication "
        "and scheduled refreshes.",
        "Map IFRS tags (for ASML) and refresh the universe for acquired or delisted companies.",
    ])
    r.h2("7.6 Contributions and Impacts on Society")
    r.p("The project contributes a working, open design for risk assessment in which machine judgments are explainable, "
        "tested against reality and changed only with human approval. By exposing disagreement and disclosing missing "
        "evidence, it supports human oversight rather than replacing it, which matters in finance where opaque models "
        "can harm investors, borrowers and employees. Its point-in-time, outcome-based evaluation shows how LLM-based "
        "systems can be tested honestly, including the uncomfortable result that a well-scoring model can be useless. "
        "Because it uses public data and small open models at low cost, it lowers the barrier to transparent risk "
        "analysis for smaller institutions, students and researchers in diverse local and global contexts.")
    r.p("The system also carries risks. Users could mistake a research tool for investment advice, so every answer is "
        "labeled as research guidance and trading is outside the system boundary. Models trained on one market regime "
        "may fail in another, so results are reported with that caveat and re-tested over time. LLM outputs can be "
        "confidently wrong, so confidence is capped and human review is required whenever evidence conflicts or is "
        "missing.")


REFERENCES = [
    "Abouelenin, A., Ashfaq, A., Atkinson, A., Awadalla, H., Bach, N., Bao, J., Benhaim, A., Cai, M., Chaudhary, V., Chen, C., et al. (2025). *Phi-4-Mini technical report: Compact yet powerful multimodal language models via mixture-of-LoRAs* (arXiv:2503.01743). arXiv. https://doi.org/10.48550/arXiv.2503.01743",
    "Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy. *The Journal of Finance, 23*(4), 589–609. https://doi.org/10.1111/j.1540-6261.1968.tb00843.x",
    "Andersen, T. G., Bollerslev, T., Diebold, F. X., & Labys, P. (2003). Modeling and forecasting realized volatility. *Econometrica, 71*(2), 579–625. https://doi.org/10.1111/1468-0262.00418",
    "Ang, A., Hodrick, R. J., Xing, Y., & Zhang, X. (2006). The cross-section of volatility and expected returns. *The Journal of Finance, 61*(1), 259–299. https://doi.org/10.1111/j.1540-6261.2006.00836.x",
    "Araci, D. (2019). *FinBERT: Financial sentiment analysis with pre-trained language models* (arXiv:1908.10063). arXiv. https://doi.org/10.48550/arXiv.1908.10063",
    "Armbrust, M., Ghodsi, A., Xin, R., & Zaharia, M. (2021). Lakehouse: A new generation of open platforms that unify data warehousing and advanced analytics. In *Proceedings of the 11th Conference on Innovative Data Systems Research (CIDR 2021)*.",
    "Bates, J. M., & Granger, C. W. J. (1969). The combination of forecasts. *Operational Research Quarterly, 20*(4), 451–468. https://doi.org/10.2307/3008764",
    "Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics, 31*(3), 307–327. https://doi.org/10.1016/0304-4076(86)90063-1",
    "Campbell, J. Y., Hilscher, J., & Szilagyi, J. (2008). In search of distress risk. *The Journal of Finance, 63*(6), 2899–2939. https://doi.org/10.1111/j.1540-6261.2008.01416.x",
    "Chan, C.-M., Chen, W., Su, Y., Yu, J., Xue, W., Zhang, S., Fu, J., & Liu, Z. (2024). ChatEval: Towards better LLM-based evaluators through multi-agent debate. In *Proceedings of the Twelfth International Conference on Learning Representations (ICLR 2024)*. https://doi.org/10.48550/arXiv.2308.07201",
    "Chong, Y. Y., & Hendry, D. F. (1986). Econometric evaluation of linear macro-economic models. *The Review of Economic Studies, 53*(4), 671–690. https://doi.org/10.2307/2297611",
    "Christiansen, C., Schmeling, M., & Schrimpf, A. (2012). A comprehensive look at financial volatility prediction by economic variables. *Journal of Applied Econometrics, 27*(6), 956–977. https://doi.org/10.1002/jae.2298",
    "Clemen, R. T. (1989). Combining forecasts: A review and annotated bibliography. *International Journal of Forecasting, 5*(4), 559–583. https://doi.org/10.1016/0169-2070(89)90012-5",
    "Croushore, D., & Stark, T. (2001). A real-time data set for macroeconomists. *Journal of Econometrics, 105*(1), 111–130. https://doi.org/10.1016/S0304-4076(01)00072-0",
    "Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of quantized LLMs. In *Advances in Neural Information Processing Systems 36 (NeurIPS 2023)*. https://doi.org/10.48550/arXiv.2305.14314",
    "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics* (pp. 4171–4186). https://doi.org/10.18653/v1/N19-1423",
    "Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics, 13*(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599",
    "Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., & Mordatch, I. (2024). Improving factuality and reasoning in language models through multiagent debate. In *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*. https://doi.org/10.48550/arXiv.2305.14325",
    "Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica, 50*(4), 987–1007. https://doi.org/10.2307/1912773",
    "Engle, R. F., Ghysels, E., & Sohn, B. (2013). Stock market volatility and macroeconomic fundamentals. *The Review of Economics and Statistics, 95*(3), 776–797. https://doi.org/10.1162/REST_a_00300",
    "Fama, E. F., & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics, 33*(1), 3–56. https://doi.org/10.1016/0304-405X(93)90023-5",
    "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451",
    "Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys, 46*(4), Article 44. https://doi.org/10.1145/2523813",
    "Genre, V., Kenny, G., Meyler, A., & Timmermann, A. (2013). Combining expert forecasts: Can anything beat the simple average? *International Journal of Forecasting, 29*(1), 108–121. https://doi.org/10.1016/j.ijforecast.2012.06.004",
    "Granger, C. W. J., & Ramanathan, R. (1984). Improved methods of combining forecasts. *Journal of Forecasting, 3*(2), 197–204. https://doi.org/10.1002/for.3980030207",
    "Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *The Review of Financial Studies, 33*(5), 2223–2273. https://doi.org/10.1093/rfs/hhaa009",
    "Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proceedings of the 34th International Conference on Machine Learning* (pp. 1321–1330). PMLR.",
    "Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica, 57*(2), 357–384. https://doi.org/10.2307/1912559",
    "Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting, 13*(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4",
    "Harvey, D. I., Leybourne, S. J., & Newbold, P. (1998). Tests for forecast encompassing. *Journal of Business & Economic Statistics, 16*(2), 254–259. https://doi.org/10.1080/07350015.1998.10524759",
    "Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. In *Proceedings of the Tenth International Conference on Learning Representations (ICLR 2022)*. https://doi.org/10.48550/arXiv.2106.09685",
    "Huang, A. H., Wang, H., & Yang, Y. (2023). FinBERT: A large language model for extracting information from financial text. *Contemporary Accounting Research, 40*(2), 806–841. https://doi.org/10.1111/1911-3846.12832",
    "Hutto, C., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. *Proceedings of the International AAAI Conference on Web and Social Media, 8*(1), 216–225. https://doi.org/10.1609/icwsm.v8i1.14550",
    "Irving, G., Christiano, P., & Amodei, D. (2018). *AI safety via debate* (arXiv:1805.00899). arXiv. https://doi.org/10.48550/arXiv.1805.00899",
    "Jiang, A. Q., Sablayrolles, A., Mensch, A., Bamford, C., Chaplot, D. S., de las Casas, D., Bressand, F., Lengyel, G., Lample, G., Saulnier, L., et al. (2023). *Mistral 7B* (arXiv:2310.06825). arXiv. https://doi.org/10.48550/arXiv.2310.06825",
    "Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), Article 15. https://doi.org/10.1145/2382577.2382579",
    "Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. In *Advances in Neural Information Processing Systems 33* (pp. 9459–9474).",
    "Liang, T., He, Z., Jiao, W., Wang, X., Wang, Y., Wang, R., Yang, Y., Shi, S., & Tu, Z. (2024). Encouraging divergent thinking in large language models through multi-agent debate. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*. https://doi.org/10.48550/arXiv.2305.19118",
    "Lopez-Lira, A., & Tang, Y. (2023). *Can ChatGPT forecast stock price movements? Return predictability and large language models* (arXiv:2304.07619). arXiv. https://doi.org/10.48550/arXiv.2304.07619",
    "Loughran, T., & McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks. *The Journal of Finance, 66*(1), 35–65. https://doi.org/10.1111/j.1540-6261.2010.01625.x",
    "Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica, 55*(3), 703–708. https://doi.org/10.2307/1913610",
    "Pesaran, M. H., & Timmermann, A. (2007). Selection of estimation window in the presence of breaks. *Journal of Econometrics, 137*(1), 134–161. https://doi.org/10.1016/j.jeconom.2006.03.010",
    "Qwen Team. (2024). *Qwen2.5 technical report* (arXiv:2412.15115). arXiv. https://doi.org/10.48550/arXiv.2412.15115",
    "Schwert, G. W. (1989). Why does stock market volatility change over time? *The Journal of Finance, 44*(5), 1115–1153. https://doi.org/10.1111/j.1540-6261.1989.tb02647.x",
    "Smith, J., & Wallis, K. F. (2009). A simple explanation of the forecast combination puzzle. *Oxford Bulletin of Economics and Statistics, 71*(3), 331–355. https://doi.org/10.1111/j.1468-0084.2008.00541.x",
    "Spearman, C. (1904). The proof and measurement of association between two things. *The American Journal of Psychology, 15*(1), 72–101. https://doi.org/10.2307/1412159",
    "Stock, J. H., & Watson, M. W. (2004). Combination forecasts of output growth in a seven-country data set. *Journal of Forecasting, 23*(6), 405–430. https://doi.org/10.1002/for.928",
    "Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of Forecasting, 16*(4), 437–450. https://doi.org/10.1016/S0169-2070(00)00065-0",
    "Tetlock, P. C. (2007). Giving content to investor sentiment: The role of media in the stock market. *The Journal of Finance, 62*(3), 1139–1168. https://doi.org/10.1111/j.1540-6261.2007.01232.x",
    "Timmermann, A. (2006). Forecast combinations. In G. Elliott, C. W. J. Granger, & A. Timmermann (Eds.), *Handbook of economic forecasting* (Vol. 1, pp. 135–196). Elsevier. https://doi.org/10.1016/S1574-0706(05)01004-9",
    "Wallace, E., Wang, Y., Li, S., Singh, S., & Gardner, M. (2019). Do NLP models know numbers? Probing numeracy in embeddings. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing* (pp. 5307–5315). https://doi.org/10.18653/v1/D19-1534",
    "Wu, S., Irsoy, O., Lu, S., Dabravolski, V., Dredze, M., Gehrmann, S., Kambadur, P., Rosenberg, D., & Mann, G. (2023). *BloombergGPT: A large language model for finance* (arXiv:2303.17564). arXiv. https://doi.org/10.48550/arXiv.2303.17564",
    "Xiao, Y., Sun, E., Luo, D., & Wang, W. (2024). *TradingAgents: Multi-agents LLM financial trading framework* (arXiv:2412.20138). arXiv. https://doi.org/10.48550/arXiv.2412.20138",
    "Yang, H., Liu, X.-Y., & Wang, C. D. (2023). *FinGPT: Open-source financial large language models* (arXiv:2306.06031). arXiv. https://doi.org/10.48550/arXiv.2306.06031",
    "Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). ReAct: Synergizing reasoning and acting in language models. In *Proceedings of the Eleventh International Conference on Learning Representations (ICLR 2023)*. https://doi.org/10.48550/arXiv.2210.03629",
]


def references(r):
    r.h1("References")
    for ref in REFERENCES:
        para = r.doc.add_paragraph()
        para.paragraph_format.left_indent = Inches(0.5)
        para.paragraph_format.first_line_indent = Inches(-0.5)
        r._runs(para, ref)


def appendix_a(r):
    r.h1("Appendix A – System Testing")
    r.p("All twelve use cases passed functional testing on 4 December 2026 against the refreshed data (as-of 30 November "
        "2026), using the browser and Playwright scripts. Table 55 summarizes quality-of-service results, Table 56 lists "
        "the use-case test cases as sequences of Risk Console screens, and Figures 30 and 31 show screens from the "
        "sequences (further screens are Figures 24 to 29).")
    r.table("Quality-of-Service Test Summary", ["QoS parameter", "Test", "Result"], [
        ["Performance", "Read endpoints; verdict generation (Section 6.3)", "0.002 to 0.065 s reads; company list 1.2 to 1.4 s"],
        ["Consistency", "Same companies run twice through the rule critic (November); Bates–Granger rule is deterministic", "Identical score and label on repeat runs"],
        ["Reliability", "Ledger scoring of 2,512 and 6,531 company-dates through all agents", "All rows scored; 26 and 55 market fallbacks"],
        ["Accuracy", "Market, Fundamental, Macro and critic on unseen data", "ρ 0.924, 0.473, 0.780, 0.770; critic macro F1 0.617"],
        ["Loss", "Market QLoRA train / validation loss; Fundamental log loss", "Mistral 0.366 / 0.372; Qwen 0.407 / 0.373; Phi 0.491 / 0.447; FinBERT 1.02 to 1.05 (chance 1.099)"],
        ["Unit tests", "python -m pytest", "97 passed, 1 deprecation warning"],
        ["Browser", "Console errors while browsing AAPL, NVDA, JPM, XOM, MSFT, META, SNDK", "Only a missing favicon.ico"],
    ], widths=[1.2, 2.6, 2.6], size=9)
    r.table("Use-Case Test Cases (GUI Screen Sequences)", ["ID", "Use case", "Screen sequence", "Expected result", "Result"], [
        ["UC1", "Browse universe", "Open Risk Console; company list loads; click High; type a sector in search", "519 companies; list filters by label and sector", "Pass"],
        ["UC2", "View company", "Click AAPL; header, price chart (1M to All), risk summary, verdict card appear", "Last close 2026-11-30; score, label, confidence, drivers and offsets shown", "Pass"],
        ["UC3", "Run full analysis", "Click Run full analysis; agent cards fill", "Four agent cards on model paths; JSON and PDF saved; monitoring record", "Pass (Mistral card for AAPL, NVDA, JPM, XOM, MSFT)"],
        ["UC4", "Debate review", "Click Run debate review", "Contradictions and revision rounds listed", "Pass"],
        ["UC5", "Ask a question", "Type \"Can I invest in Apple?\" and click Ask", "Risk-grounded answer labeled as research guidance", "Pass (formatting issue noted below)"],
        ["UC6", "Compare peers", "Open company comparison; choose a second ticker", "Both companies side by side", "Pass"],
        ["UC7", "Audit evidence", "Scroll to Research & audit", "Policy A to H with status; freshness tags; lineage", "Pass"],
        ["UC8", "Why this score?", "Click Why this score?", "Risk bar, current vs learned cards, agent table, evidence", "Pass (Figure 26)"],
        ["UC9", "Track record", "Click Track record", "Past dates with realized labels and how each date was used", "Pass (Figure 27)"],
        ["UC10", "Learn and promote", "Run policy learn, status, promote --yes, rollback --yes", "Candidate report; gate result; active policy changes only on promote", "Pass (v2 promoted; v3 blocked)"],
        ["UC11", "Refresh data", "Run refresh_as_of prices, edgar, report; rebuild Gold", "All agents read 2026-11-30 data", "Pass"],
        ["UC12", "Train and compare models", "Launch HF Jobs; download adapters; compare", "Metrics and adapters saved; comparison report", "Pass"],
        ["Negative", "Unknown ticker", "POST /api/verdict with ticker ZZZZ", "HTTP 404, no artifact", "Pass"],
    ], widths=[0.6, 1.1, 1.9, 1.8, 1.0], size=8.5)
    r.p("**Issues found during testing.** The fixes made during DATA 298B testing were: the Macro card text quoted the "
        "model's own label while the badge showed the 30/40/30 label (fixed by rewriting evidence lines); garbled "
        "headline characters (fixed); a 1.00 beta placeholder for companies without a Yahoo beta (fixed); a headline "
        "rated by its description (fixed with headline-first scoring); and wording for headline-only ratings (fixed). "
        "One open item: after asking a question, the summary line can show raw \"<strong>\" markup and the phrase "
        "\"gold fallback\" until the page reloads.")
    r.figure("shots/tickerList.png", "UC1: Company List with Risk Filter", width=3.2)
    r.figure("shots/chartSection.png", "UC2: Price Chart Section", width=5.6)
    r.p("**Reproducing the evaluation.** Each result in Chapters 4 and 6 is produced by a documented command "
        "(Appendix C), reads the frozen split, and writes a report under data/reports or data/learning/policies.")


def appendix_b(r):
    r.h1("Appendix B – Project Data Source and Management Store")
    r.p("The project uses public sources (Section 3.2) and stores them in the Medallion store under data/, mirrored to "
        "gs://financial-risk-pipeline/ and, for the macro v2 build, to S3 (Figure 32). The course folder holds the same "
        "structure. Model weights are not in Git; they are on Google Drive and in private Hugging Face repositories.")
    r.p("Designated course folder (data): [Google Drive link to be added by the team]", indent=False)
    r.table("Data Sources and Store Locations", ["Source or product", "Raw location (Bronze)", "Prepared location"], [
        ["Yahoo Finance prices", "data/bronze/yahoo_{TICKER}_*.csv", "data/silver/silver_prices_{TICKER}.csv; Gold risk table"],
        ["SEC EDGAR filings", "data/bronze/edgar_{TICKER}_raw_long.csv", "data/silver/silver_edgar_{TICKER}.csv (point-in-time)"],
        ["FRED / ALFRED", "bronze/macro_v2/fred/fred_all_series.parquet", "silver/macro_v2/panel.parquet; gold/macro_v2/eval_set.parquet"],
        ["Sector ETFs and SPY", "bronze/macro_v2/etf/sector_etf_close.parquet", "silver/macro_v2/sector_betas.parquet"],
        ["News headlines", "data/bronze/newsapi_headlines_raw.csv and provider files", "data/silver/silver_news_sentiment.csv; news coverage report"],
        ["Gold outputs", "—", "data/gold/gold_risk_scores_ALL.csv, ticker_universe.csv, feature_priority_scores.csv, market_sentiment_finetune_data.jsonl"],
        ["Evaluation store", "—", "data/eval/holdout_split.csv, holdout_source_gold.csv, market_forward/{train,val,test,test_same_period}.jsonl, silver_snapshot/"],
        ["Learning store", "—", "data/learning/ledger*.csv, mistral_market_cache.jsonl, policies/{active,candidate}.json, history/v1–v3"],
        ["Reports", "—", "data/reports/market_model_comparison.md, walk_forward_mistral.md, walk_forward_rule.md, news_coverage.md"],
        ["Macro forecasts", "—", "agents/macro/macro_v2/latest_forecast_per_sector.json, predictions_all.csv, metrics.json"],
        ["Knowledge base", "—", "data/rag/financial_terms.jsonl, agent_retrieval_config.json"],
        ["Model weights", "—", "models/fundamental_finbert_outcome/ (with fundamental_meta.json); market_{mistral7b,qwen15,phi4mini}_lora/; macro phi4_mini_macro_lora/ — on Google Drive and private Hugging Face repositories [links to be added]"],
    ], widths=[1.3, 2.2, 2.9], size=8.5)
    r.figure("team_figs/data_store.png", "Local Data Store Layout (Medallion Layers)", width=3.6)
    r.p("The macro v2 store also holds a manifest (pull time, versions and coverage per series), label thresholds, a data "
        "dictionary (source, units, transform and timing for every column) and a quality report (coverage, staleness, "
        "ranges and the look-ahead check). A complete backup of the data before the 30 November refresh is kept in "
        "data/_backup_before_2026-11-30_refresh/.")


def appendix_c(r):
    r.h1("Appendix C – Project Program Source Library, Presentation, and Demonstration")
    r.p("All program source is in the GitHub repository Ramreddy2748/Multi-Agent-Debate-Financial-Risk-Analysis "
        "(https://github.com/Ramreddy2748/Multi-Agent-Debate-Financial-Risk-Analysis), organized by layer (Table 58). "
        "Presentation and demonstration artifacts are stored in the designated course folder (Table 59).")
    r.table("Source Library Organization", ["Path", "Contents"], [
        ["config.py, tickers.py", "Central configuration and ticker universe"],
        ["data_preprocessing/", "Ingest, clean, EDA, split, build_gold_from_silver, refresh_as_of, news collectors and backfills"],
        ["agents/fundamental/", "FinBERT agent, outcome_training.py (build, train, evaluate, score-ledger), Colab notebook"],
        ["agents/market/", "prompt.py (market_pit_v1), labels.py, live_scoring.py, remote_client.py, train_mistral_7b.py, evaluate_lora.py, merge_adapter.py"],
        ["agents/sentiment/", "FinBERT and VADER agent, headline focus, text repair"],
        ["agents/macro/macro_v2/", "Point-in-time FRED pipeline, sector betas, labels, quality checks, inference, adapter, metrics"],
        ["agents/orchestrator/", "critic_agent.py, critic_rule.py, critic_weights.json, debate state machine, Policy A to H, verdict report, monitoring"],
        ["agents/evaluation/", "holdout.py, build_forward_targets.py, feature_priority.py"],
        ["agents/learning/", "ledger.py, market_mistral.py, policy.py, walk_forward.py, bates_granger.py"],
        ["agents/shared/", "Retrieval and financial RAG"],
        ["scripts/hf_jobs/", "launch_market_jobs.sh, run_market_job.sh"],
        ["src/api/server.py", "FastAPI service (23 routes)"],
        ["frontend/", "Risk Console (HTML, CSS, JavaScript, Chart.js)"],
        ["tests/, .github/workflows/", "97 tests and CI"],
        ["docs/", "END_TO_END_SYSTEM_DOCUMENTATION.md (28 sections), HUGGINGFACE_RUNBOOK.md, FINAL_DEMO_RUNBOOK.md, architecture, this report and its generator (docs/final_report/)"],
    ], widths=[1.9, 4.5], size=9)
    r.table("Presentation, Demonstration and Model Artifacts", ["Artifact", "Location", "Status"], [
        ["Source code", "GitHub repository above", "Done"],
        ["Trained models", "Fundamental FinBERT (outcome-trained, two versions and the original); market Mistral, Qwen and Phi adapters and the merged Mistral model; macro Phi-4-mini and Qwen adapters; macro_agent_model.joblib [Google Drive and Hugging Face links to be added]", "Stored"],
        ["Model results", "market_model_comparison.md/json, walk_forward_*.md/json, policy candidate reports, macro metrics.json [link to be added]", "Stored"],
        ["Workbooks 1 and 2", "Team 3 workbook documents", "Done"],
        ["Demo 1 presentation", "Team3_Workbook1_Presentation.pptx (18 slides)", "Done"],
        ["Project poster", "Team 3 poster (PowerPoint and PDF)", "Done"],
        ["Demonstration video", "Slides walkthrough and live Risk Console demo [link to be added]", "To upload"],
        ["Run instructions", "README, FINAL_DEMO_RUNBOOK.md, HUGGINGFACE_RUNBOOK.md, documentation section 22", "Done"],
    ], widths=[1.4, 4.0, 1.0], size=9)
    r.table("Commands That Reproduce the Main Results", ["Result", "Command"], [
        ["Tests", "python -m pytest -q"],
        ["Data refresh", "python3 -m data_preprocessing.refresh_as_of prices|edgar|report --as-of 2026-11-30; python3 data_preprocessing/build_gold_from_silver.py"],
        ["Macro forecasts", "cd agents/macro && python3 run_macro_v2.py --end 2026-11-30 --out ../../data"],
        ["Split and market targets", "python3 agents/evaluation/holdout.py build; python3 agents/evaluation/build_forward_targets.py"],
        ["Market models", "HF_USER=<user> MODELS=\"…\" bash scripts/hf_jobs/launch_market_jobs.sh"],
        ["Fundamental retraining", "python3 -m agents.fundamental.outcome_training build | train --batch-size 8 | evaluate | score-ledger"],
        ["Ledger and Mistral column", "python3 -m agents.learning.ledger build; python3 -m agents.learning.market_mistral fetch | build"],
        ["Critic weights", "python3 -m agents.learning.bates_granger fit | compare"],
        ["Self-improving critic", "python3 -m agents.learning.policy learn | status | promote --yes | rollback --yes"],
        ["Walk-forward", "python3 -m agents.learning.walk_forward --ledger data/learning/ledger_walkforward_mistral.csv --name mistral"],
        ["Service", "uvicorn src.api.server:app --host 127.0.0.1 --port 8766"],
        ["This report", "python3 docs/final_report/build_report.py"],
    ], widths=[1.6, 4.8], size=8.5)
