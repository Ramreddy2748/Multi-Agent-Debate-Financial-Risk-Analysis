"""Merge a market LoRA adapter into its base model and push it for HF Inference Endpoints.

Inference Endpoints (TGI) serve a plain model repo most reliably, so the
winning adapter is merged into fp16 base weights and pushed as a private repo.
The adapter repo's tokenizer and chat template are copied, so the endpoint
applies the same template used in training.

Needs ~16 GB RAM for a 7B model. Easiest as an HF Job:
  hf jobs run --flavor a10g-small --timeout 1h --secrets HF_TOKEN \
    pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel bash -c \
    "pip install -q transformers peft accelerate 'huggingface_hub[cli]' && \
     hf download <you>/risk-market-eval-workspace agents/market/merge_adapter.py --repo-type dataset --local-dir /w && \
     python3 /w/agents/market/merge_adapter.py --base-model mistralai/Mistral-7B-Instruct-v0.3 \
       --adapter <you>/market-mistral7b-lora --out-repo <you>/market-mistral7b-merged"
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True, help="Adapter repo id or local folder")
    parser.add_argument("--out-repo", required=True, help="Private repo to push the merged model to")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import tempfile

    from huggingface_hub import HfApi

    base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.float16, device_map="auto")
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)  # same chat template as training
    # Save in small shards first: writing a 7B model as one shard copies all ~14.5 GB
    # to CPU RAM at once, which kills a 15 GB a10g-small job.
    with tempfile.TemporaryDirectory(dir="/tmp") as out:
        merged.save_pretrained(out, max_shard_size="2GB")
        tokenizer.save_pretrained(out)
        api = HfApi()
        api.create_repo(args.out_repo, private=True, exist_ok=True)
        api.upload_folder(folder_path=out, repo_id=args.out_repo, commit_message="Merged market LoRA (fp16)")
    print(f"Pushed merged model to {args.out_repo}")


if __name__ == "__main__":
    main()
