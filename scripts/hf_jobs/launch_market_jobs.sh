#!/usr/bin/env bash
# Run on your Mac. Uploads the evaluation workspace to a private HF dataset repo,
# then starts one Hugging Face GPU Job per model (train + evaluate + upload).
#
# Prereqs: HF Pro (or Team/Enterprise org) with billing, `pip install -U "huggingface_hub[cli]"`,
# `hf auth login`, and the license accepted for any gated base model (e.g. Mistral).
#
# Usage:
#   HF_USER=<your-hf-username> bash scripts/hf_jobs/launch_market_jobs.sh
#   # optional: FLAVOR=a10g-small TIMEOUT=4h MODELS="qwen15=Qwen/Qwen2.5-1.5B-Instruct ..."
#
# Then watch:  hf jobs ps      Logs:  hf jobs logs <job-id>
set -euo pipefail
cd "$(dirname "$0")/../.."

: "${HF_USER:?Set HF_USER to your Hugging Face username}"
# `--secrets HF_TOKEN` forwards the token from this shell's environment.
export HF_TOKEN="${HF_TOKEN:-$(hf auth token 2>/dev/null || true)}"
: "${HF_TOKEN:?Run 'hf auth login' (or export HF_TOKEN) first}"

# Jobs are paid from prepaid credits; when they run out, running jobs are cancelled mid-way.
python3 -c "
from huggingface_hub import whoami
w = whoami()
if not w.get('canPay'):
    raise SystemExit('Hugging Face account cannot pay for Jobs (no credits / payment method). '
                     'Add credits at huggingface.co/settings/billing, then rerun.')
" || exit 1
FLAVOR="${FLAVOR:-a10g-small}"
TIMEOUT="${TIMEOUT:-4h}"
WORKSPACE_REPO="${WORKSPACE_REPO:-$HF_USER/risk-market-eval-workspace}"
IMAGE="${IMAGE:-pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel}"
# name=base_model pairs. Add your two extra models here.
MODELS="${MODELS:-mistral7b=mistralai/Mistral-7B-Instruct-v0.3 qwen15=Qwen/Qwen2.5-1.5B-Instruct}"

echo "Checking the canonical split and dataset exist..."
test -f data/eval/holdout_split.csv && test -f data/eval/market_forward/train.jsonl

echo "Uploading workspace -> $WORKSPACE_REPO (private dataset)"
INCLUDES=()
for pattern in "config.py" "agents/__init__.py" "agents/evaluation/*.py" "agents/market/*.py" \
               "data/eval/holdout_split.csv" "data/eval/holdout_manifest.json" "data/eval/market_forward/*" \
               "scripts/hf_jobs/*.sh"; do
  INCLUDES+=(--include "$pattern")   # the CLI takes one pattern per --include
done
hf upload "$WORKSPACE_REPO" . . --repo-type dataset --private "${INCLUDES[@]}" \
  --commit-message "market eval workspace"

for pair in $MODELS; do
  name="${pair%%=*}"; base="${pair#*=}"
  out_repo="$HF_USER/market-$name-lora"
  echo "Launching job: $name ($base) -> $out_repo"
  hf jobs run --detach --flavor "$FLAVOR" --timeout "$TIMEOUT" --secrets HF_TOKEN \
    -e BASE_MODEL="$base" -e RUN_NAME="$name" -e WORKSPACE_REPO="$WORKSPACE_REPO" -e OUT_REPO="$out_repo" -e SKIP_TRAIN="${SKIP_TRAIN:-0}" \
    "$IMAGE" bash -c "pip install -q huggingface_hub && \
      hf download $WORKSPACE_REPO scripts/hf_jobs/run_market_job.sh --repo-type dataset --local-dir /boot && \
      bash /boot/scripts/hf_jobs/run_market_job.sh"
done

cat <<EOF

Jobs started. When they finish, pull results into the project:
  hf download $HF_USER/market-<name>-lora --local-dir models/market_<name>_lora
Each repo holds the adapter, training_metrics.json, eval_test.json, eval_test_same_period.json
and the per-row predictions.
EOF
