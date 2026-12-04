# Google Drive Submission Manifest

This is the upload plan for the group directory. Keep the repository itself as
the source of truth for code and documentation, and use Drive for generated
datasets, model adapters, PDFs, videos, and presentation materials.

## Upload these folders/files

### 1. Project documents

- `README.md`
- `docs/END_TO_END_SYSTEM_DOCUMENTATION.md`
- `docs/ARCHITECTURE_DIAGRAM.md`
- `docs/FINAL_DEMO_RUNBOOK.md`
- `docs/PROJECT_UPDATE_2026-11-02.md`
- `docs/project_updates_last_week.txt`
- `PIPELINE_DEEP_DIVE.md`
- `DATA_INGESTION_DEEP_DIVE.md`
- `data_pipeline_diagram.md`
- `GCP_SETUP.md`

### 2. Source programs

- `src/`
- `agents/`
- `data_preprocessing/`
- `frontend/`
- `deployment/`
- `config.py`
- `ingest.py`
- `clean.py`
- `eda.py`
- `split.py`
- `pipeline_large_scale.py`
- `requirements.txt`
- `.env.example`
- `tests/`

### 3. Data evidence

Upload a representative, reproducible snapshot:

- `data/gold/gold_risk_scores_ALL.csv`
- `data/gold/gold_insights.csv`
- `data/gold/ticker_universe.csv`
- `data/gold/feature_priority_scores.csv`
- `data/gold/feature_priority_summary.csv`
- `data/gold/feature_freshness.csv`
- `data/gold/market_validation.jsonl`
- `data/gold/run_report.json`
- `data/reports/`
- selected `data/verdicts/*.json` and `data/verdicts/*.pdf`

If the full Bronze/Silver snapshot is required by the course, upload those
folders to Drive as a separate dated archive. They are large generated outputs,
not source code.

### 4. Model evidence

Upload model adapters and metrics separately:

- Fundamental FinBERT adapter directory and evaluation metrics.
- Market Mistral/Qwen LoRA adapter directory and evaluation metrics.
- Macro v2 adapter directory, `metrics.json`, `train_log.csv`, and forecasts.
- Training notebooks for each model.
- Model comparison charts and JSON outputs.

Do not place multi-gigabyte base-model caches in the submission folder unless
the instructor explicitly requests them. The adapter, base-model name, training
configuration, and metrics are sufficient to document reproducibility.

### 5. Demo materials

- `Demo1_Video/Video.mp4`
- final presentation slides in PDF and editable format
- screenshots for LOW, MODERATE, HIGH, contradiction, `/docs`, and comparison
- the final demo runbook

## Do not upload

- `.env` or any API keys
- `__pycache__/`, `.venv/`, `venv/`
- MLflow databases or temporary logs unless requested
- duplicate model checkpoints
- `*.safetensors`, `*.bin`, or base-model caches in Git
- temporary files such as `:memory:.ses`
- raw credentials, tokens, or private endpoint keys

## Suggested Drive layout

```text
298A_Final_Submission/
├── 01_Project_Documents/
├── 02_Source_Code/
├── 03_Data_Snapshot/
│   ├── bronze/
│   ├── silver/
│   └── gold/
├── 04_Models_and_Metrics/
├── 05_Reports_and_Screenshots/
├── 06_Demo_Video/
└── 07_Final_Presentation/
```

Before sharing the folder, open the JSON and PDF verdicts, run the API locally,
and confirm that no `.env` file or secret appears in the uploaded folders.

