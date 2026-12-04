# Market models on Hugging Face: train, evaluate, serve

Everything runs on Hugging Face. Jobs do the training and evaluation, private Hub repos store adapters and results, and an Inference Endpoint serves the chosen model to the app. Nothing needs to run on the Mac except the app itself.

## 0. One-time setup

- A Hugging Face Pro account (or Team/Enterprise org) with billing. Jobs require it.
- `pip install -U "huggingface_hub[cli]"`, then `hf auth login`.
- Accept the license on the model page for any gated base model (for example `mistralai/Mistral-7B-Instruct-v0.3`).
- Build the evaluation data once: `python3 agents/evaluation/holdout.py build` and `python3 agents/evaluation/build_forward_targets.py`.

## 1. Train and evaluate every model (one command)

```bash
HF_USER=<you> MODELS="mistral7b=mistralai/Mistral-7B-Instruct-v0.3 qwen15=Qwen/Qwen2.5-1.5B-Instruct <name3>=<base3> <name4>=<base4>" \
  bash scripts/hf_jobs/launch_market_jobs.sh
hf jobs ps                 # status
hf jobs logs <job-id>      # live log
```

Each job runs on `a10g-small` (24 GB, about $1/hr, billed per minute) and does four things:

1. trains on `data/eval/market_forward/train.jsonl`, with validation on `val.jsonl`. Every model gets the same trainer and hyperparameters, and LoRA is applied to all linear layers;
2. evaluates on `test.jsonl` (75 rows, unseen companies and period) and `test_same_period.jsonl` (225 rows), using the serving prompt and a 48-token budget;
3. uploads the adapter, tokenizer, `training_metrics.json`, `eval_*.json` and `predictions_*.jsonl` to the private repo `<you>/market-<name>-lora`;
4. is deleted afterwards. Only what was uploaded survives.

Pull the results in: `hf download <you>/market-<name>-lora --local-dir models/market_<name>_lora`.

## 2. Pick the winner

Compare `eval_test.json` across models, using macro F1, accuracy and parse rate. The bar to beat is the rule baseline: 0.71 accuracy, 0.71 macro F1 and MAE 1.30 on the same 75 rows. Every file records `holdout_fingerprint`, which must be `94f2aef15b1a15c1` for all of them.

## 3. Serve the winner with an Inference Endpoint

1. Merge the adapter into the base model, which is the most reliable thing for an endpoint to serve. See the command in `agents/market/merge_adapter.py`; it pushes `<you>/market-<name>-merged`, which is private.
2. In the Hub, open the merged repo and go to **Deploy → Inference Endpoints**:
   - GPU: 1× A10G for 7B, or 1× T4 / L4 for small models.
   - Container: Text Generation Inference (TGI), the default.
   - Security: **Protected**, so a token is required.
   - **Scale to zero** after about 15 minutes idle, so you only pay while it's used. The first call after idle takes a few minutes to wake.
3. Point the app at it:

```bash
export MARKET_LORA_REMOTE_URL=https://<id>.<region>.aws.endpoints.huggingface.cloud
export HF_TOKEN=<token with access to the endpoint>
export MARKET_LORA_BASE_MODEL=<base model name, shown in the UI>
uvicorn src.api.server:app --port 8766
```

**Labels in the app.** The market agent labels every company with the evaluated rule in `agents/market/labels.py` (Fama-French 30/40/30 percentiles, score = 1 + 9 × percentile). A model's score is converted to a percentile with the inverse of the scale it was trained on: set `MARKET_LORA_SCORE_SCHEME=v1` (the default) for the current adapters, and `v2` for adapters retrained on the 30/40/30 targets. Without a model, the app uses the past-60-day-volatility percentile, which is the best-performing baseline in `data/reports/market_model_comparison.md`.

The app detects the `*.endpoints.huggingface.cloud` URL and calls its OpenAI-compatible `/v1/chat/completions` route. It sends the same messages that were used in training (`agents/market/prompt.py`), with temperature 0 and 48 max tokens. To force the client type, set `MARKET_LORA_REMOTE_KIND=hf` (or `modal` for the old endpoint).

4. Final check: score the deployed endpoint itself. The merge and fp16 serving can differ slightly from the 4-bit evaluation, so measure what you actually serve:

```bash
python3 agents/market/evaluate_lora.py --base-model <base> --adapter-dir models/market_<name>_lora \
  --remote-url "$MARKET_LORA_REMOTE_URL" \
  --test-jsonl data/eval/market_forward/test.jsonl --output-json models/market_<name>_lora/eval_test_endpoint.json
```

## Costs at a glance

| Step | Hardware | Typical time | About |
|---|---|---|---|
| Train and evaluate a 7B model | a10g-small | 1–1.5 h | $1–1.5 |
| Train and evaluate a ~1.5B model | a10g-small | 20–40 min | under $1 |
| Merge | a10g-small | about 10 min | about $0.20 |
| Endpoint (7B) | 1× A10G | only while awake | hourly, scale-to-zero |

Prices from Hugging Face's Jobs pricing page; check current rates before running.
