"""HTTP client for a remotely served market LoRA (used by the app AND evaluate_lora.py).

Two server kinds are supported; both receive the exact training-format messages
from ``agents.market.prompt``:

* ``hf``    Hugging Face Inference Endpoint (TGI, OpenAI-compatible
            ``/v1/chat/completions``). Auth: ``HF_TOKEN``.
* ``modal`` Legacy custom endpoint (deployment/modal_market_endpoint.py) that
            accepts {"messages": ...} and returns {"prediction": {...}}.

The kind is taken from ``MARKET_LORA_REMOTE_KIND`` or inferred from the URL
(``*.endpoints.huggingface.cloud`` -> hf).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


def remote_kind(url: str) -> str:
    kind = os.getenv("MARKET_LORA_REMOTE_KIND", "").strip().lower()
    if kind in {"hf", "modal"}:
        return kind
    return "hf" if "endpoints.huggingface.cloud" in url else "modal"


def extract_json(text: str) -> dict[str, Any] | None:
    """Return the last JSON object in ``text`` (model output only, never the prompt)."""
    decoder = json.JSONDecoder()
    found = None
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and ("market_risk_score" in parsed or "risk_score" in parsed):
            found = parsed
    if found is None:
        # The merged fp16 model sometimes keeps writing extra keys after the two it was
        # trained on and is cut off by the token budget, leaving the outer JSON unclosed
        # (only nested objects such as "features" parse). The answer fields come first,
        # so read them directly.
        import re

        score = re.search(r'"market_risk_score"\s*:\s*(-?\d+(?:\.\d+)?)', text)
        label = re.search(r'"market_risk_label"\s*:\s*"(LOW|MODERATE|HIGH)"', text, re.IGNORECASE)
        if score and label:
            found = {"market_risk_score": float(score.group(1)), "market_risk_label": label.group(1).upper()}
    return found


def _post(url: str, payload: dict[str, Any], timeout: int, token: str | None) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def call_remote(
    messages: list[dict[str, str]],
    url: str,
    timeout: int = 120,
    max_new_tokens: int = 48,
    ticker: str | None = None,
    token: str | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Send messages to the remote model. Returns (prediction_dict_or_None, raw_text_or_error)."""
    kind = remote_kind(url)
    token = token if token is not None else os.getenv("HF_TOKEN")
    try:
        if kind == "hf":
            endpoint = url.rstrip("/")
            if not endpoint.endswith("/chat/completions"):
                endpoint += "/v1/chat/completions"
            body = _post(endpoint, {
                "model": os.getenv("MARKET_LORA_HF_MODEL", "tgi"),
                "messages": messages,
                "max_tokens": max_new_tokens,
                "temperature": 0.0,
                "stream": False,
            }, timeout, token)
            text = body["choices"][0]["message"]["content"]
            return extract_json(text), text

        body = _post(url, {"ticker": ticker, "messages": messages, "max_new_tokens": max_new_tokens}, timeout, token)
        for key in ("prediction", "raw_output"):
            if isinstance(body.get(key), dict):
                return body[key], json.dumps(body)
        return (body if isinstance(body, dict) else None), json.dumps(body)
    except urllib.error.HTTPError as exc:
        return None, f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:300]}"
    except Exception as exc:  # network, JSON, schema
        return None, f"{type(exc).__name__}: {exc}"
