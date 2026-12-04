# Final Demo Runbook

## Demo objective

Demonstrate an auditable stock-risk application that ingests market, SEC,
macro, and news data; runs specialist agents; detects disagreement; and
produces an evidence-backed verdict in the web portal.

The system provides research guidance only, not personal financial advice.

## 30-minute presentation plan

| Time | Segment | Evidence to show |
|---:|---|---|
| 0:00-2:00 | Problem and motivation | A single model can produce a confident but untraceable answer. |
| 2:00-5:00 | Requirements and architecture | `docs/ARCHITECTURE_DIAGRAM.md` and the Bronze -> Silver -> Gold flow. |
| 5:00-8:00 | Data sources and management | Yahoo Finance, SEC EDGAR, FRED, NewsAPI; immutable Bronze and cleaned Silver. |
| 8:00-12:00 | Model design | Fundamental FinBERT, Market Mistral/Qwen LoRA, Sentiment FinBERT, Macro v2, Claude/local critic. |
| 12:00-15:00 | Evaluation | Model comparison charts, validation metrics, confusion matrices, and limitations. |
| 15:00-20:00 | Live portal demo | Search a ticker, ask a financial question, generate a full verdict, open JSON/PDF. |
| 20:00-24:00 | Contradiction and self-healing demo | Use a ticker with disagreement; show retries, confidence warnings, revision rounds, and human-review flag. |
| 24:00-27:00 | Testing and monitoring | `/docs`, `/api/health`, `/api/runtime`, Policy A-H evidence, MLflow/local JSONL lineage. |
| 27:00-30:00 | Results and limitations | What works, fallback behavior, news coverage gaps, and next steps. |

## Startup

Run from the repository root with the virtual environment active:

```bash
source .venv/bin/activate
uvicorn src.api.server:app --host 127.0.0.1 --port 8766 --workers 1
```

Open these pages:

```text
http://127.0.0.1:8766/frontend/index.html
http://127.0.0.1:8766/docs
```

The API process must remain alive during the demo. Do not use `--reload`:
model runtimes are warmed once at startup and verdict artifacts are written
under `data/`.

Verify the process before presenting:

```bash
curl http://127.0.0.1:8766/api/health
curl http://127.0.0.1:8766/api/runtime
```

Expected runtime checks:

```text
model_warmup_completed: true
fundamental_finbert_cached: true
sentiment_finbert_cached: true
specialist_max_workers: 4
```

The market model may show `market_lora_remote: true` and
`market_lora_cached: false` when it is served by the permanent Modal endpoint.
That is expected: the remote service owns the Market model runtime.

## Demo sequence

1. Search `AAPL` and show company, price history, freshness, and feature priority.
2. Ask: `What is the financial status of Apple?` and explain the focused fundamental response.
3. Ask: `Can I invest in Apple?` and run the full specialist flow.
4. Show the five scorecards: Fundamental, Market, Sentiment, Macro, and Critic.
5. Open the contradiction panel and explain confidence, evidence, and review state.
6. Open the generated JSON and PDF artifacts.
7. Compare `AAPL` and `MSFT`; confirm the comparison runs fresh reviews for both tickers.
8. Repeat the same verdict request and point out the cached-result status.

Keep a prepared fallback screenshot and saved JSON/PDF verdict available in case
an external API, NewsAPI quota, Claude key, or Modal endpoint is unavailable.

## Rubric evidence map

### Overall presentation

- Architecture: `docs/ARCHITECTURE_DIAGRAM.md`
- Full technical description: `docs/END_TO_END_SYSTEM_DOCUMENTATION.md`
- Pipeline deep dive: `PIPELINE_DEEP_DIVE.md`
- Generated charts: `data/reports/`

### Machine learning modeling

- Fundamental FinBERT training notebook and inference code.
- Market QLoRA/Mistral training notebook and inference code.
- Dedicated News FinBERT sentiment agent.
- Macro v2 Phi-4-mini LoRA artifacts and point-in-time pipeline.
- Claude/local weighted critic and bounded debate revision loop.

### Evaluation results

- `agents/evaluation/compare_agent_evaluations.py`
- `agents/evaluation/evaluate_market_rule.py`
- `agents/market/evaluate_lora.py`
- `agents/evaluation/plot_model_comparison.py`
- `data/reports/` model-comparison and pipeline charts.

State clearly that the original Gold labels are heuristic weak labels. Do not
present them as verified ground truth. Report validation metrics separately from
forward-outcome or human-reviewed labels.

### Web portal and system demo

- FastAPI: `src/api/server.py`
- Interactive API documentation: `/docs`
- Browser portal: `frontend/index.html`
- JSON/PDF audit artifacts: `data/verdicts/`
- Monitoring: `/api/monitoring`, MLflow, or local JSONL fallback.

### Testing

Run before the presentation:

```bash
python -m unittest discover -s tests -q
git diff --check
node --check frontend/app.js
```

Record the test count and result in the final slides. Do not claim a test passed
unless the command was run on the submitted revision.

