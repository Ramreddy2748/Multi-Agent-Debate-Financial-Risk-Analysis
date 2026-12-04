"""Persistent GPU endpoint for the trained Market LoRA agent.

Deploy from the project root:
    python -m pip install modal
    modal setup
    modal deploy deployment/modal_market_endpoint.py

The command prints a stable HTTPS URL. Set that URL in MARKET_LORA_REMOTE_URL.
The adapter directory is mounted into the container and is not committed to Git.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ADAPTER_DIR = PROJECT_ROOT / "models" / "market_mistral_7b_lora"
REMOTE_ADAPTER_DIR = "/models/market_mistral_7b_lora"
BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"

app = modal.App("financial-risk-market-mistral")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "bitsandbytes",
        "fastapi[standard]",
    )
    .add_local_dir(ADAPTER_DIR, REMOTE_ADAPTER_DIR)
)


def extract_json(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[index:])
            if isinstance(parsed, dict):
                candidates.append(parsed)
        except json.JSONDecodeError:
            continue
    if not candidates:
        raise ValueError("Model did not return a JSON object")
    return candidates[-1]


@app.cls(image=image, gpu="T4", min_containers=1, scaledown_window=300, timeout=180)
class MarketModel:
    @modal.enter()
    def load_model(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=quantization,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model = PeftModel.from_pretrained(base, REMOTE_ADAPTER_DIR)
        self.model.eval()

    @modal.fastapi_endpoint(method="POST", docs=True)
    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        # Preferred: the caller sends the exact training-format messages built by
        # agents/market/prompt.py. The endpoint never rewrites them.
        messages = payload.get("messages")
        if not (isinstance(messages, list) and messages):
            # Legacy clients that only send features (pre market_pit_v1 adapters).
            prompt = json.dumps(
                {
                    "ticker": payload.get("ticker", "UNKNOWN"),
                    "feature_schema": payload.get("feature_schema", "market_only_v1"),
                    "task": "Assess market volatility and price risk. Return strict JSON only.",
                    "features": payload.get("features", {}),
                }
            )
            messages = [
                {"role": "system", "content": "You are a financial risk agent. Return strict JSON."},
                {"role": "user", "content": prompt},
            ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=min(int(payload.get("max_new_tokens", 220)), 220),
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        # Decode only the generated tokens: the prompt itself contains JSON, so
        # parsing the full sequence could silently return the input as the answer.
        generated = outputs[0][inputs["input_ids"].shape[-1]:]
        decoded = self.tokenizer.decode(generated, skip_special_tokens=True)
        return {
            "ok": True,
            "ticker": payload.get("ticker", "UNKNOWN"),
            "prompt_version": payload.get("prompt_version"),
            "prediction": extract_json(decoded),
        }
