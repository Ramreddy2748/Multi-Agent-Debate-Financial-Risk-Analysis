#!/usr/bin/env bash
# Runs INSIDE a Hugging Face Job (GPU). Launched by scripts/hf_jobs/launch_market_jobs.sh.
#
# Train one market LoRA on the canonical split, evaluate it on both test sets
# with the exact serving prompt / token budget, then upload adapter + metrics to
# a private model repo. The container is deleted afterwards, so everything that
# matters is uploaded at the end.
#
# Required env: BASE_MODEL, RUN_NAME, WORKSPACE_REPO, OUT_REPO   Secret: HF_TOKEN
set -euo pipefail

: "${BASE_MODEL:?}" "${RUN_NAME:?}" "${WORKSPACE_REPO:?}" "${OUT_REPO:?}" "${HF_TOKEN:?}"
EPOCHS="${EPOCHS:-3}"
# Longest market_pit_v1 example is 438 tokens (Mistral) / 391 (Qwen): 512 truncates nothing
# and halves compute versus the trainer's 1024 default.
MAX_LENGTH="${MAX_LENGTH:-512}"

# jinja2>=3.1.6 is required by transformers' apply_chat_template; the pytorch image ships 3.1.5.
pip install -q -U transformers peft accelerate bitsandbytes datasets scipy huggingface_hub "jinja2>=3.1.6"
python3 -c "import transformers, peft, jinja2, torch; print('versions:', transformers.__version__, peft.__version__, jinja2.__version__, torch.__version__, 'cuda', torch.cuda.is_available())"

hf download "$WORKSPACE_REPO" --repo-type dataset --local-dir /w
cd /w
OUT="out/$RUN_NAME"

if [ "${SKIP_TRAIN:-0}" = "1" ]; then
  # Evaluation-only rerun: reuse the adapter a previous job already uploaded.
  echo "=== [$RUN_NAME] SKIP_TRAIN=1 -> downloading existing adapter from $OUT_REPO"
  hf download "$OUT_REPO" --local-dir "$OUT"
  test -f "$OUT/adapter_config.json"
else
  echo "=== [$RUN_NAME] train $BASE_MODEL"
  python3 agents/market/train_mistral_7b.py \
    --base-model "$BASE_MODEL" \
    --train-jsonl data/eval/market_forward/train.jsonl \
    --eval-jsonl  data/eval/market_forward/val.jsonl \
    --epochs "$EPOCHS" \
    --max-length "$MAX_LENGTH" \
    --output-dir "$OUT"

  # Save the trained adapter immediately so an evaluation failure cannot lose the training run.
  hf upload "$OUT_REPO" "$OUT" . --private --exclude "checkpoint-*/*" \
    --commit-message "market_pit_v1 adapter $RUN_NAME ($BASE_MODEL)"
fi

for SET in test test_same_period; do
  echo "=== [$RUN_NAME] evaluate on $SET"
  python3 agents/market/evaluate_lora.py \
    --base-model "$BASE_MODEL" \
    --adapter-dir "$OUT" \
    --test-jsonl "data/eval/market_forward/$SET.jsonl" \
    --output-json "$OUT/eval_$SET.json" \
    --predictions-jsonl "$OUT/predictions_$SET.jsonl" \
    --max-new-tokens 48
  # Upload each evaluation as soon as it finishes so an interrupted job keeps finished results.
  hf upload "$OUT_REPO" "$OUT" . --private --include "eval_$SET.json" --include "predictions_$SET.jsonl" \
    --commit-message "market_pit_v1 eval $SET $RUN_NAME"
done

echo "=== [$RUN_NAME] upload to $OUT_REPO"
# Upload adapter, tokenizer/chat template, training + eval metrics; skip optimizer checkpoints.
hf upload "$OUT_REPO" "$OUT" . --private --exclude "checkpoint-*/*" \
  --commit-message "market_pit_v1 run $RUN_NAME ($BASE_MODEL)"
echo "=== [$RUN_NAME] done"
