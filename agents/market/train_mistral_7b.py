"""QLoRA trainer for the Market/Volatility Agent (any causal LM via --base-model).

Used for every compared model so hyper-parameters are identical across them.

The input JSONL must contain chat-style rows with a ``messages`` field. The
saved adapter can be loaded by the existing market inference/remote endpoint.

Typical Colab run (canonical holdout, see agents/evaluation/holdout.py):
  python3 agents/market/train_mistral_7b.py \
    --train-jsonl data/eval/market_forward/train.jsonl \
    --eval-jsonl data/eval/market_forward/val.jsonl \
    --output-dir models/market_mistral_7b_lora
"""

from __future__ import annotations

import argparse
import json
import os
import inspect
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Native transformers classes by default (Mistral, Qwen, Llama, Phi-3/4 are all built in).
# Hub "remote code" for e.g. Phi-4-mini breaks on recent transformers; opt in with TRUST_REMOTE_CODE=1.
TRUST_REMOTE_CODE = os.getenv("TRUST_REMOTE_CODE", "0") == "1"
sys.path.insert(0, str(PROJECT_ROOT))

from agents.evaluation.holdout import guard_training_rows, split_fingerprint  # noqa: E402


DEFAULT_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"


def load_messages(path: Path, limit: int | None = None) -> list[list[dict[str, str]]]:
    rows: list[list[dict[str, str]]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            messages = item.get("messages")
            if isinstance(messages, list) and messages:
                rows.append(messages)
            if limit and len(rows) >= limit:
                break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Mistral 7B with QLoRA for market risk JSON output.")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-model", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--eval-jsonl", default=None, help="Validation JSONL (canonical val split). Overrides --eval-fraction.")
    parser.add_argument("--eval-fraction", type=float, default=0.15)
    parser.add_argument("--allow-holdout-overlap", action="store_true", help="Skip the val/test ticker leakage guard.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    try:
        import torch
        from datasets import Dataset, DatasetDict
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            "Install Colab dependencies first: pip install -U torch transformers datasets "
            f"peft accelerate bitsandbytes\nOriginal error: {exc}"
        ) from exc

    if not torch.cuda.is_available() and not args.no_4bit:
        raise SystemExit("CUDA GPU not detected. Select a Colab GPU or pass --no-4bit for CPU testing.")

    train_path = Path(args.train_jsonl)
    output_dir = Path(args.output_dir)
    messages = load_messages(train_path, args.limit)
    if len(messages) < 20:
        raise SystemExit(f"Expected at least 20 training examples, found {len(messages)} in {train_path}")
    guard_training_rows(messages, allow_test=args.allow_holdout_overlap)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=TRUST_REMOTE_CODE)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def format_messages(row: list[dict[str, str]]) -> str:
        if tokenizer.chat_template:
            return tokenizer.apply_chat_template(row, tokenize=False, add_generation_prompt=False)
        return "\n\n".join(f"{item['role'].upper()}: {item['content']}" for item in row) + tokenizer.eos_token

    dataset = Dataset.from_dict({"text": [format_messages(row) for row in messages]})
    if args.eval_jsonl:
        eval_messages = load_messages(Path(args.eval_jsonl))
        eval_dataset = Dataset.from_dict({"text": [format_messages(row) for row in eval_messages]})
        split = DatasetDict({"train": dataset, "test": eval_dataset})
    else:
        split = dataset.train_test_split(test_size=args.eval_fraction, seed=42)

    def tokenize(batch):
        encoded = tokenizer(
            batch["text"],
            max_length=args.max_length,
            truncation=True,
            padding="max_length",
        )
        encoded["labels"] = [ids[:] for ids in encoded["input_ids"]]
        return encoded

    tokenized = split.map(tokenize, batched=True, remove_columns=["text"])
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_4bit = torch.cuda.is_available() and not args.no_4bit
    quantization = None
    if use_4bit:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        quantization_config=quantization,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=TRUST_REMOTE_CODE,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            # "all-linear" = every linear layer except the output head. For
            # Mistral/Qwen/Llama this equals q/k/v/o/gate/up/down; it also works
            # for architectures with fused projections (e.g. Phi qkv_proj).
            target_modules="all-linear",
        ),
    )
    model.print_trainable_parameters()

    training_kwargs = dict(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        fp16=torch.cuda.is_available() and dtype == torch.float16,
        bf16=torch.cuda.is_available() and dtype == torch.bfloat16,
        remove_unused_columns=False,
    )
    # Transformers renamed this argument; support both Colab versions.
    parameter_name = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments).parameters else "evaluation_strategy"
    training_kwargs[parameter_name] = "epoch"

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**training_kwargs),
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    metrics = {
        "base_model": args.base_model,
        "train_examples": len(tokenized["train"]),
        "eval_examples": len(tokenized["test"]),
        "train_jsonl": args.train_jsonl,
        "eval_jsonl": args.eval_jsonl,
        "holdout_fingerprint": split_fingerprint(),
        "epochs": args.epochs,
        "max_length": args.max_length,
        "qlora_4bit": use_4bit,
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
    }
    (output_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    print(json.dumps(metrics, indent=2, default=str))
    print(f"Saved Mistral QLoRA adapter to {output_dir}")


if __name__ == "__main__":
    main()
