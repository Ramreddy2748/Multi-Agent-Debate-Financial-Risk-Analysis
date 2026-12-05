# Evaluation data

Every reported model metric must come from these files, so all models are compared on identical rows.

| Path | What it is | Built by |
|---|---|---|
| `holdout_split.csv`, `holdout_manifest.json` | Fixed ticker-level train/val/test split (70/15/15, seed 42, stratified by sector x market label). Fingerprint `94f2aef15b1a15c1`. | `python3 agents/evaluation/holdout.py build` |
| `market_forward/` | **Primary market benchmark.** Point-in-time features → realized volatility over the next 60 trading days. Test is held out by ticker *and* time. Balanced tercile labels. | `python3 agents/evaluation/build_forward_targets.py` |
| `market_forward/test_same_period.jsonl` | Secondary market test: the same 75 test companies at the 3 training-period dates (225 rows). Unseen companies but a seen period, so report it as a second number. | same |
| `market/` | Legacy target (Gold `volatility_risk`, a formula of trailing volatility) on the same split, gold_* leakage removed. Kept for continuity; heavily imbalanced (test: 62 LOW / 12 MOD / 2 HIGH). | `holdout.py export --jsonl data/eval/market_source.jsonl --name market` |

## Rules

1. Train only on `train.jsonl`. Select checkpoints or thresholds only on `val.jsonl`. Report only on `test.jsonl`, with no `--limit`.
2. Training scripts refuse data that contains val or test tickers.
3. Every metrics file records `holdout_fingerprint`. Results with different fingerprints are not comparable.
4. Do not rebuild the split with `--force` unless you accept that earlier results become invalid.

## One prompt format everywhere

`agents/market/prompt.py` (`prompt_for`, version `market_pit_v1`) builds every market-model prompt: the training and test files, `evaluate_lora.py` (local and remote), the live app (`critic_agent.py`) and the Modal endpoint, which uses the messages it receives as they are. `tests/test_market_prompt_parity.py` fails if any of these drift apart. The model's answer is only `{"market_risk_score", "market_risk_label"}`, which fits the app's 48-token budget. Ground truth sits in each row's `meta`.

## Retraining market adapters (GPU)

**Recommended:** run everything on Hugging Face with one command. See [docs/HUGGINGFACE_RUNBOOK.md](../../docs/HUGGINGFACE_RUNBOOK.md). The manual commands below are for any other GPU machine.

```bash
python3 agents/market/train_mistral_7b.py --train-jsonl data/eval/market_forward/train.jsonl \
  --eval-jsonl data/eval/market_forward/val.jsonl --output-dir models/market_mistral_7b_lora
python3 agents/market/finetune_lora.py --train-jsonl data/eval/market_forward/train.jsonl \
  --base-model Qwen/Qwen2.5-1.5B-Instruct --output-dir models/market_sentiment_lora
python3 agents/market/evaluate_lora.py --base-model <base> --adapter-dir <adapter> \
  --test-jsonl data/eval/market_forward/test.jsonl --output-json <adapter>/evaluation_metrics.json
```

Pre-existing adapters were trained on all tickers and on leaked inputs, so their old metrics are not valid holdout results.
