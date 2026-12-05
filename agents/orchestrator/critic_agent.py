"""
critic_agent.py

Critic / Orchestrator Agent
---------------------------
Runs the three project agents for one ticker, prints every agent output,
and produces one final risk decision.

The critic can optionally use an OpenAI-compatible LLM endpoint for the final
reasoning step. If no critic API key is configured, it uses a transparent
weighted rule-based decision so the pipeline still runs locally.

Example:
    python agents/critic_agent.py A
    python agents/critic_agent.py A --company "Agilent Technologies" --sector Healthcare
    python agents/critic_agent.py A --use-llm
"""

from __future__ import annotations

from agents.model_lock import MODEL_LOCK, locked

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import statistics
import sys
import urllib.error
import urllib.request
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SILVER_DIR = PROJECT_ROOT / "data" / "silver"
GOLD_DIR = PROJECT_ROOT / "data" / "gold"
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=True)
except Exception:
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ[key.strip()] = value.strip().strip('"').strip("'")
MARKET_LORA_ADAPTER_DIR = Path(os.getenv("MARKET_LORA_ADAPTER_DIR", PROJECT_ROOT / "models" / "market_sentiment_lora"))
MARKET_LORA_BASE_MODEL = os.getenv("MARKET_LORA_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
MARKET_LORA_ENABLED = os.getenv("MARKET_LORA_ENABLED", "0").lower() in {"1", "true", "yes"}
MARKET_LORA_MAX_NEW_TOKENS = int(os.getenv("MARKET_LORA_MAX_NEW_TOKENS", "48"))
MARKET_LORA_REMOTE_URL = os.getenv("MARKET_LORA_REMOTE_URL", "").strip()
MARKET_LORA_REMOTE_TIMEOUT = int(os.getenv("MARKET_LORA_REMOTE_TIMEOUT", "600"))
FUNDAMENTAL_FINBERT_ENABLED = os.getenv("FUNDAMENTAL_FINBERT_ENABLED", "0").lower() in {"1", "true", "yes"}
FUNDAMENTAL_MAX_AGE_DAYS = 456  # 15 months: annual report cycle + filing delay
FUNDAMENTAL_FINBERT_MODEL_DIR = Path(os.getenv("FUNDAMENTAL_FINBERT_MODEL_DIR", PROJECT_ROOT / "models" / "fundamental_agent_finbert"))
sys.path.insert(0, str(PROJECT_ROOT))

from agents.fundamental.finbert import predict_fundamental_finbert
from agents.market.prompt import FEATURE_SCHEMA as MARKET_LORA_FEATURE_SCHEMA
from agents.market import live_scoring as market_live
from agents.market import labels as ff_labels
from agents.orchestrator import critic_rule
from agents.market.prompt import build_messages, prompt_for
from agents.market.remote_client import call_remote, remote_kind
from agents.orchestrator.policy_evidence import build_policy_evidence_trail
from agents.sentiment.finbert import run_sentiment_agent
from agents.shared.financial_rag import build_rag_context

_MARKET_LORA_RUNTIME: dict[str, Any] | None = None
_MARKET_LORA_LAST_ERROR: str | None = None


def _safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if value is None or value == "":
            return default
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return default
        return number
    except Exception:
        return default


def _label_from_score(score: float) -> str:
    if score <= 3.5:
        return "LOW"
    if score <= 6.0:
        return "MODERATE"
    return "HIGH"


def _clamp_score(score: float) -> float:
    return round(max(1.0, min(10.0, float(score))), 2)


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _sanitize_llm_verdict(result: dict[str, Any]) -> dict[str, Any] | None:
    """Make an LLM critic verdict consistent with project rules, or reject it."""
    try:
        score = _clamp_score(result.get("final_risk_score"))
    except (TypeError, ValueError):
        return None
    try:
        confidence = float(result.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    result["final_risk_score"] = score
    result["final_risk_label"] = _label_from_score(score)
    result["confidence"] = round(max(0.0, min(1.0, confidence)), 2)
    result["disagreement_detected"] = _as_bool(result.get("disagreement_detected"))
    result["requires_human_review"] = _as_bool(result.get("requires_human_review"))
    return result


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def attach_rag_context(output: dict[str, Any], agent: str, query: str) -> dict[str, Any]:
    """Attach curated, prioritized financial rules to a live agent output."""
    try:
        context = build_rag_context(agent=agent, query=query, limit=4)
    except Exception as exc:
        output.setdefault("rag_context", {"status": "unavailable", "error": str(exc)})
        return output

    terms = context.get("terms", [])
    output["rag_context"] = {
        "status": "active" if terms else "empty",
        "source": context.get("source"),
        "term_ids": [term.get("id") for term in terms],
        "context": context.get("context", ""),
    }
    if terms:
        output.setdefault("evidence", []).append(
            "RAG retrieved prioritized financial rules: "
            + ", ".join(str(term.get("term")) for term in terms)
            + "."
        )
    return output


def _latest_row(rows: list[dict[str, str]], date_columns: tuple[str, ...]) -> dict[str, str]:
    if not rows:
        return {}
    for col in date_columns:
        dated = [r for r in rows if r.get(col)]
        if dated:
            return sorted(dated, key=lambda r: str(r.get(col, "")))[-1]
    return rows[-1]


def _usd_m(value: Any) -> float:
    """Normalize values that may be raw USD or already USD millions."""
    number = _safe_float(value, 0.0) or 0.0
    if abs(number) > 1_000_000:
        return number / 1_000_000.0
    return number


def _load_gold_context(ticker: str) -> dict[str, str]:
    rows = _read_csv(GOLD_DIR / "gold_risk_scores_ALL.csv")
    ticker = ticker.upper()
    for row in rows:
        if str(row.get("ticker", "")).upper() == ticker:
            return row
    return {}


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract the final JSON object from chatty causal-LM output."""
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    for match in re.finditer(r"\{", text):
        try:
            parsed, _ = decoder.raw_decode(text[match.start():])
            if isinstance(parsed, dict):
                candidates.append(parsed)
        except json.JSONDecodeError:
            continue
    for parsed in reversed(candidates):
        if any(key in parsed for key in ("risk_score", "market_risk_score", "market_sentiment_risk_score", "combined_risk", "score")):
            return parsed
    if candidates:
        return candidates[-1]
    raise ValueError("LoRA output did not contain valid JSON")


@locked
def _load_market_lora_runtime() -> dict[str, Any] | None:
    global _MARKET_LORA_RUNTIME, _MARKET_LORA_LAST_ERROR
    _MARKET_LORA_LAST_ERROR = None
    if _MARKET_LORA_RUNTIME is not None:
        return _MARKET_LORA_RUNTIME

    if not MARKET_LORA_ENABLED:
        _MARKET_LORA_LAST_ERROR = "MARKET_LORA_ENABLED is false."
        return None
    if not (MARKET_LORA_ADAPTER_DIR / "adapter_config.json").exists():
        _MARKET_LORA_LAST_ERROR = f"Missing adapter_config.json at {MARKET_LORA_ADAPTER_DIR}."
        return None

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        _MARKET_LORA_LAST_ERROR = f"Missing LoRA inference dependency: {exc}"
        return None

    try:
        tokenizer = AutoTokenizer.from_pretrained(MARKET_LORA_BASE_MODEL, trust_remote_code=True)
        requested_device = os.getenv("MODEL_DEVICE", "auto").lower().strip()
        use_cuda = requested_device == "cuda" or (requested_device == "auto" and torch.cuda.is_available())
        use_mps = requested_device == "mps" or (
            requested_device == "auto"
            and bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        )
        if requested_device == "cpu":
            use_cuda = False
            use_mps = False
        dtype = torch.float16 if use_cuda or use_mps else None
        model = AutoModelForCausalLM.from_pretrained(
            MARKET_LORA_BASE_MODEL,
            torch_dtype=dtype,
            device_map="auto" if use_cuda else None,
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(model, str(MARKET_LORA_ADAPTER_DIR))
        if not use_cuda and use_mps:
            model = model.to("mps")
        model.eval()
        _MARKET_LORA_RUNTIME = {"tokenizer": tokenizer, "model": model}
        return _MARKET_LORA_RUNTIME
    except Exception as exc:
        _MARKET_LORA_LAST_ERROR = f"Failed to load market LoRA runtime: {type(exc).__name__}: {exc}"
        return None


def _run_market_lora_remote(prompt: dict[str, Any]) -> dict[str, Any] | None:
    """Send the exact training-format messages to the remote model.

    Works with a Hugging Face Inference Endpoint (default for *.endpoints.huggingface.cloud,
    auth via HF_TOKEN) or the legacy Modal endpoint; see agents/market/remote_client.py.
    """
    global _MARKET_LORA_LAST_ERROR
    if not MARKET_LORA_REMOTE_URL:
        return None

    candidate, raw = call_remote(
        prompt["messages"],
        MARKET_LORA_REMOTE_URL,
        timeout=MARKET_LORA_REMOTE_TIMEOUT,
        max_new_tokens=MARKET_LORA_MAX_NEW_TOKENS,
        ticker=prompt.get("ticker"),
    )
    if candidate is None:
        _MARKET_LORA_LAST_ERROR = f"Remote LoRA ({remote_kind(MARKET_LORA_REMOTE_URL)}) failed: {raw[:300]}"
        return None
    candidate_text = json.dumps(candidate, default=str).lower()
    if any(term in candidate_text for term in ("json parse error", "parse error", "invalid json")):
        _MARKET_LORA_LAST_ERROR = "Remote LoRA returned an invalid or truncated JSON prediction."
        return None
    return candidate


def _run_market_lora(prompt: dict[str, Any]) -> dict[str, Any] | None:
    """Run the market LoRA on a prompt built by ``agents.market.prompt.prompt_for``."""
    global _MARKET_LORA_LAST_ERROR
    remote_result = _run_market_lora_remote(prompt)
    if remote_result is not None:
        return remote_result
    if MARKET_LORA_REMOTE_URL and _MARKET_LORA_LAST_ERROR:
        return None

    runtime = _load_market_lora_runtime()
    if runtime is None:
        return None

    try:
        import torch

        tokenizer = runtime["tokenizer"]
        model = runtime["model"]
        messages = prompt["messages"]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = f"SYSTEM: {messages[0]['content']}\n\nUSER: {messages[1]['content']}\n\nASSISTANT:"
        device = next(model.parameters()).device
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with MODEL_LOCK, torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MARKET_LORA_MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        # Decode only generated tokens; the prompt itself contains JSON.
        generated = outputs[0][inputs["input_ids"].shape[-1]:]
        decoded = tokenizer.decode(generated, skip_special_tokens=True)
        return _extract_json_object(decoded)
    except Exception as exc:
        _MARKET_LORA_LAST_ERROR = f"LoRA inference failed: {type(exc).__name__}: {exc}"
        return None


def predict_market_lora_payload(features: dict[str, Any]) -> dict[str, Any]:
    """Direct API helper for VSCode/Colab tests of the market LoRA adapter."""
    normalized_features = {
        "ticker": str(features.get("ticker") or "UNKNOWN").upper(),
        "annualized_volatility": _safe_float(features.get("annualized_volatility"), 0.0) or 0.0,
        "beta": _safe_float(features.get("beta"), 1.0) or 1.0,
        "max_drawdown": _safe_float(features.get("max_drawdown"), 0.0) or 0.0,
        "price_vs_52w_high_pct": _safe_float(features.get("price_vs_52w_high_pct"), 0.0) or 0.0,
        "ytd_return_pct": _safe_float(features.get("ytd_return_pct"), 0.0) or 0.0,
        "rolling_vol_30d": _safe_float(features.get("rolling_vol_30d"), 0.0) or 0.0,
        "rolling_vol_60d": _safe_float(features.get("rolling_vol_60d"), 0.0) or 0.0,
    }
    fallback_score = _clamp_score(
        1.0
        + min((normalized_features["annualized_volatility"] * 100.0) / 50.0, 1.0) * 3.0
        + min(max(normalized_features["beta"] - 0.8, 0.0) / 1.2, 1.0) * 2.0
        + min(abs(min(normalized_features["max_drawdown"], 0.0)) / 0.40, 1.0) * 2.0
        + min(abs(min(normalized_features["price_vs_52w_high_pct"], 0.0)) / 40.0, 1.0) * 1.0
        + min(abs(min(normalized_features["ytd_return_pct"], 0.0)) / 35.0, 1.0) * 1.0
    )
    # Caller-supplied features (API test helper): wrap them in the shared prompt
    # format. Live agent runs use prompt_for() so features are point-in-time.
    supplied = {k: v for k, v in normalized_features.items() if k != "ticker"}
    raw = _run_market_lora({
        "ticker": normalized_features["ticker"],
        "features": supplied,
        "messages": build_messages(normalized_features["ticker"], None, supplied, []),
    })
    baseline = market_live.volatility_percentile(normalized_features["ticker"], SILVER_DIR)
    if raw is None:
        if baseline:
            fallback = market_live.combine(None, baseline["percentile"])
            explanation = "Market LoRA was unavailable; label from the past-volatility percentile."
        else:
            fallback = {"risk_score": fallback_score, "risk_label": _label_from_score(fallback_score)}
            explanation = "Market LoRA was unavailable and no price history exists; legacy rule estimate."
        return {
            "ok": False,
            "claim_type": "MARKET_RULE_BASED",
            "fallback_reason": _MARKET_LORA_LAST_ERROR,
            "prediction": {
                "risk_score": fallback["risk_score"],
                "risk_label": fallback["risk_label"],
                "confidence": 0.5,
                "explanation": explanation,
            },
            "features": normalized_features,
            "feature_schema": MARKET_LORA_FEATURE_SCHEMA,
        }
    normalized = _normalize_market_lora_output(raw, normalized_features, baseline)
    return {
        "ok": True,
        "claim_type": "LORA_MODEL_INFERENCE",
        "model_name": MARKET_LORA_BASE_MODEL,
        "adapter_dir": str(MARKET_LORA_ADAPTER_DIR),
        "inference_backend": f"remote_{remote_kind(MARKET_LORA_REMOTE_URL)}" if MARKET_LORA_REMOTE_URL else "local",
        "prediction": {
            "risk_score": normalized["risk_score"],
            "risk_label": normalized["risk_label"],
            "confidence": normalized["confidence"],
            "explanation": normalized["explanation"],
        },
        "raw_output": normalized["raw_output"],
        "features": normalized_features,
        "feature_schema": MARKET_LORA_FEATURE_SCHEMA,
    }


def _normalize_market_lora_output(
    raw: dict[str, Any],
    features: dict[str, Any],
    baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    """Turn a LoRA answer into the evaluated label scheme (Fama-French 30/40/30 percentiles).

    The model's 1-10 score is converted to a percentile with the exact inverse of
    the scale it was trained on, then cross-checked against the past-volatility
    percentile (``baseline``). A disagreement of more than a whole band blends
    the two and lowers confidence. Labels are never read from the model's text.
    """
    raw_score = _safe_float(
        raw.get("market_risk_score") if raw.get("market_risk_score") is not None else raw.get("risk_score"),
        None,
    )
    baseline_pct = baseline["percentile"] if baseline else None
    model_pct = market_live.model_percentile(_clamp_score(raw_score)) if raw_score is not None else None
    if model_pct is None and baseline_pct is None:
        model_pct = 0.5  # nothing usable: neutral middle of the universe
    final = market_live.combine(model_pct, baseline_pct)
    calibration_applied = final["calibration_applied"]
    confidence = _safe_float(raw.get("confidence"), 0.65)
    # Model-generated confidence is not calibrated probability. Keep it below
    # certainty even when the adapter emits 1.0.
    confidence = round(max(0.0, min(0.85, confidence or 0.65)), 2)
    if calibration_applied or raw_score is None:
        confidence = min(confidence, 0.55)
    pct_text = f"{final['percentile']:.0%}"
    if calibration_applied:
        explanation = (
            f"Model placed the company at the {model_pct:.0%} percentile but its past volatility is at the "
            f"{baseline_pct:.0%} percentile; blended to {pct_text} ({final['risk_label']})."
        )
    else:
        explanation = (
            f"Model places the company at the {pct_text} percentile of the universe for expected volatility "
            f"over the next 60 trading days: {final['risk_label']} under the 30/40/30 rule."
        )
    return {
        "risk_score": final["risk_score"],
        "risk_label": final["risk_label"],
        "percentile": final["percentile"],
        "label_scheme": final["label_scheme"],
        "confidence": confidence,
        "explanation": explanation,
        "raw_output": raw,
        "raw_model_score": raw_score,
        "model_percentile": None if model_pct is None else round(model_pct, 4),
        "baseline_percentile": None if baseline_pct is None else round(baseline_pct, 4),
        "calibration_applied": calibration_applied,
        "evidence": [
            f"LoRA adapter {MARKET_LORA_ADAPTER_DIR.name} placed the company at the {pct_text} percentile "
            f"(score {final['risk_score']:.2f}, {final['risk_label']}).",
            *([f"Past 60-day volatility percentile is {baseline_pct:.0%}."] if baseline_pct is not None else []),
            f"Annualized volatility is {features['annualized_volatility']:.2%}; beta is {features['beta']:.2f}.",
            f"Max drawdown is {features['max_drawdown']:.2%}.",
            f"Price is {features['price_vs_52w_high_pct']:.2f}% versus its 52-week high.",
            "Labels: bottom 30% LOW, middle 40% MODERATE, top 30% HIGH (Fama & French 1993 breakpoints).",
        ],
    }


def run_fundamental_agent(ticker: str, company_name: Optional[str] = None, as_of: Optional[str] = None) -> dict[str, Any]:
    """Rule implementation matching the fundamental fine-tune target logic.

    ``as_of`` keeps only filings whose ``filed`` date is on or before it, so a
    back-test never sees a report that had not been published yet.
    """
    ticker = ticker.upper()
    rows = _read_csv(SILVER_DIR / f"silver_edgar_{ticker}.csv")
    if as_of:
        rows = [r for r in rows if str(r.get("filed") or "")[:10] and str(r.get("filed"))[:10] <= str(as_of)[:10]]
    row = _latest_row(rows, ("end_date", "filed"))

    if not row:
        return {
            "agent": "Fundamental Agent",
            "ticker": ticker,
            "risk_score": 5.0,
            "risk_label": "MODERATE",
            "confidence": 0.15,
            "evidence": [f"No EDGAR silver file found for {ticker}."],
            "positive_signals": [],
            "negative_signals": ["Fundamental data unavailable."],
            "claim_type": "FALLBACK_ESTIMATE",
        }

    model_row = {
        **row,
        "ticker": ticker,
        "company": company_name or row.get("company") or ticker,
    }
    if FUNDAMENTAL_FINBERT_ENABLED:
        finbert_output = predict_fundamental_finbert(model_row, FUNDAMENTAL_FINBERT_MODEL_DIR, as_of=as_of)
        if finbert_output is not None:
            finbert_output["as_of_date"] = row.get("end_date") or row.get("filed")
            return finbert_output

    cash = _usd_m(row.get("cash_usd_m"))
    debt = _usd_m(row.get("long_term_debt"))
    net_income = _usd_m(row.get("net_income_usd_m"))
    operating_income = _usd_m(row.get("operating_income_usd_m"))
    revenue = _usd_m(row.get("revenue") or row.get("revenue_alt"))
    equity = _usd_m(row.get("stockholders_equity_usd_m") or row.get("stockholders_equity"))

    debt_to_cash = debt / (cash + 1.0)
    debt_to_equity = debt / (equity + 1.0) if equity > 0 else 3.0
    profit_margin = net_income / (revenue + 1.0) if revenue > 0 else 0.0
    operating_margin = operating_income / (revenue + 1.0) if revenue > 0 else 0.0

    score = (
        min(debt_to_cash / 5.0, 1.0) * 2.5
        + min(debt_to_equity / 2.0, 1.0) * 2.5
        + (1.0 - max(min(profit_margin / 0.20, 1.0), -1.0)) * 2.5
        + (1.0 - max(min(operating_margin / 0.25, 1.0), -1.0)) * 2.5
    )
    score = _clamp_score(score)

    positive, negative = [], []
    if debt_to_cash <= 2:
        positive.append("Cash reserves are reasonable relative to long-term debt.")
    else:
        negative.append("Long-term debt is elevated relative to cash reserves.")

    if debt_to_equity <= 1:
        positive.append("Debt-to-equity does not indicate severe leverage pressure.")
    elif debt_to_equity <= 2:
        negative.append("Debt-to-equity indicates moderate leverage exposure.")
    else:
        negative.append("Debt-to-equity indicates high leverage pressure.")

    if profit_margin >= 0.08:
        positive.append("Profit margin indicates positive earnings strength.")
    elif profit_margin >= 0:
        negative.append("Profit margin is low, limiting financial flexibility.")
    else:
        negative.append("Negative profit margin indicates profitability stress.")

    if operating_margin >= 0.10:
        positive.append("Operating margin shows stable core business performance.")
    elif operating_margin >= 0:
        negative.append("Operating margin is thin, suggesting limited operational cushion.")
    else:
        negative.append("Negative operating margin indicates weak core operations.")

    return {
        "agent": "Fundamental Agent",
        "ticker": ticker,
        "company": company_name or row.get("company") or ticker,
        "as_of_date": row.get("end_date") or row.get("filed"),
        "risk_score": score,
        "risk_label": _label_from_score(score),
        "confidence": 0.78 if rows else 0.15,
        "claim_type": "FUNDAMENTAL_RULE_BASED",
        "metrics": {
            "cash_usd_m": round(cash, 2),
            "long_term_debt_usd_m": round(debt, 2),
            "revenue_usd_m": round(revenue, 2),
            "profit_margin": round(profit_margin, 4),
            "operating_margin": round(operating_margin, 4),
            "debt_to_cash": round(debt_to_cash, 4),
            "debt_to_equity": round(debt_to_equity, 4),
        },
        "evidence": [
            f"Cash {cash:.2f} USDm versus long-term debt {debt:.2f} USDm.",
            f"Profit margin {profit_margin:.2%}; operating margin {operating_margin:.2%}.",
            f"Debt-to-equity {debt_to_equity:.2f}.",
        ],
        "positive_signals": positive,
        "negative_signals": negative,
        "overall_assessment": (
            f"Fundamental risk is {_label_from_score(score)} based on leverage, "
            "profitability, and operating margin."
        ),
    }


def run_market_sentiment_agent(ticker: str, company_name: Optional[str] = None) -> dict[str, Any]:
    """Market and volatility agent; headline analysis is delegated to Sentiment Agent."""
    ticker = ticker.upper()
    price_rows = _read_csv(SILVER_DIR / f"silver_prices_{ticker}.csv")
    price_row = _latest_row(price_rows, ("date",))
    if not price_row:
        return {
            "agent": "Market + Volatility Agent",
            "ticker": ticker,
            "risk_score": 5.0,
            "risk_label": "MODERATE",
            "confidence": 0.15,
            "evidence": [f"No price silver file found for {ticker}."],
            "positive_signals": [],
            "negative_signals": ["Market data unavailable."],
            "claim_type": "FALLBACK_ESTIMATE",
        }

    daily_returns = [
        x for x in (_safe_float(r.get("daily_return")) for r in price_rows)
        if x is not None
    ]
    last_30_returns = daily_returns[-30:]
    realized_vol_30d = statistics.pstdev(last_30_returns) if len(last_30_returns) >= 2 else 0.0
    close_values = [
        x for x in (_safe_float(r.get("close")) for r in price_rows)
        if x is not None and x > 0
    ]
    max_drawdown = 0.0
    if close_values:
        peak = close_values[0]
        drawdowns = []
        for value in close_values:
            peak = max(peak, value)
            drawdowns.append((value - peak) / peak)
        max_drawdown = min(drawdowns)

    rolling_vol_30d = _safe_float(price_row.get("rolling_vol_30d"), realized_vol_30d) or 0.0
    rolling_vol_60d = _safe_float(price_row.get("rolling_vol_60d"), rolling_vol_30d) or rolling_vol_30d
    beta = _safe_float(price_row.get("beta"), 1.0) or 1.0
    price_vs_high = _safe_float(price_row.get("price_vs_52w_high_pct"), 0.0) or 0.0
    ytd_return = _safe_float(_load_gold_context(ticker).get("ytd_return_pct"), 0.0) or 0.0

    # In this project some silver files store rolling volatility as an
    # annualized decimal (for example 0.26 = 26%), while raw daily-return
    # volatility is usually much smaller. Handle both forms.
    annual_vol_pct = (
        rolling_vol_30d * 100
        if rolling_vol_30d > 0.10
        else rolling_vol_30d * math.sqrt(252) * 100
    )
    vol_component = min(annual_vol_pct / 50.0, 1.0) * 3.0
    beta_component = min(max(beta - 0.8, 0.0) / 1.2, 1.0) * 2.0
    drawdown_component = min(abs(min(max_drawdown, 0.0)) / 0.40, 1.0) * 2.0
    high_gap_component = min(abs(min(price_vs_high, 0.0)) / 40.0, 1.0) * 1.0
    ytd_component = min(abs(min(ytd_return, 0.0)) / 35.0, 1.0) * 1.0
    score = _clamp_score(1.0 + vol_component + beta_component + drawdown_component + high_gap_component + ytd_component)

    lora_features = {
        "ticker": ticker,
        "annualized_volatility": annual_vol_pct / 100.0,
        "beta": beta,
        "max_drawdown": max_drawdown,
        "price_vs_52w_high_pct": price_vs_high,
        "ytd_return_pct": ytd_return,
        "rolling_vol_30d": rolling_vol_30d,
        "rolling_vol_60d": rolling_vol_60d,
    }
    # The LoRA must see exactly the training prompt: point-in-time features from
    # the shared builder, not the snapshot-based features computed above.
    lora_wanted = MARKET_LORA_ENABLED or bool(MARKET_LORA_REMOTE_URL)
    lora_prompt = prompt_for(ticker, silver_dir=SILVER_DIR) if lora_wanted else None
    # Yahoo's beta when it exists; otherwise the beta the model was given (computed from
    # returns) instead of the 1.0 placeholder (SNDK, CTVA, FDXF, FISV, HONA, Q).
    prompt_beta = _safe_float(((lora_prompt or {}).get("features") or {}).get("beta"))
    if _safe_float(price_row.get("beta")) is None and prompt_beta is not None:
        beta = prompt_beta
        lora_features["beta"] = beta
    lora_result = _run_market_lora({**lora_prompt, "ticker": ticker}) if lora_prompt else None
    baseline = market_live.volatility_percentile(ticker, SILVER_DIR, prompt=lora_prompt)
    if lora_result is not None:
        normalized_lora = _normalize_market_lora_output(lora_result, lora_features, baseline)
        return {
            "agent": "Market + Volatility Agent",
            "ticker": ticker,
            "company": company_name or price_row.get("long_name") or ticker,
            "as_of_date": price_row.get("date"),
            "risk_score": normalized_lora["risk_score"],
            "risk_label": normalized_lora["risk_label"],
            "confidence": normalized_lora["confidence"],
            "claim_type": "LORA_MODEL_INFERENCE",
            "model_name": MARKET_LORA_BASE_MODEL,
            "inference_backend": f"remote_{remote_kind(MARKET_LORA_REMOTE_URL)}" if MARKET_LORA_REMOTE_URL else "local",
            "adapter_dir": str(MARKET_LORA_ADAPTER_DIR.relative_to(PROJECT_ROOT) if MARKET_LORA_ADAPTER_DIR.is_relative_to(PROJECT_ROOT) else MARKET_LORA_ADAPTER_DIR),
            "metrics": {
                "rolling_vol_30d": round(rolling_vol_30d, 6),
                "rolling_vol_60d": round(rolling_vol_60d, 6),
                "annualized_volatility_pct": round(annual_vol_pct, 2),
            "beta": round(beta, 4),
            "max_drawdown_pct": round(max_drawdown * 100, 2),
                "price_vs_52w_high_pct": round(price_vs_high, 2),
                "ytd_return_pct": round(ytd_return, 2),
                "raw_model_score": normalized_lora["raw_model_score"],
                "model_percentile": normalized_lora["model_percentile"],
                "baseline_percentile": normalized_lora["baseline_percentile"],
                "percentile": normalized_lora["percentile"],
                "label_scheme": normalized_lora["label_scheme"],
                "model_score_scheme": market_live.score_scheme(),
                "calibration_applied": normalized_lora["calibration_applied"],
            },
            "evidence": normalized_lora["evidence"],
            "positive_signals": [
                "Fine-tuned market volatility LoRA adapter was available and used for this specialist verdict."
            ],
            "negative_signals": (
                ["LoRA percentile conflicted with the past-volatility percentile by more than one band; blended."]
                if normalized_lora["calibration_applied"] else []
            ),
            "overall_assessment": normalized_lora["explanation"],
            "raw_model_output": normalized_lora["raw_output"],
        }

    positive, negative = [], []
    if rolling_vol_30d <= rolling_vol_60d:
        positive.append("Short-term volatility is not above medium-term volatility.")
    else:
        negative.append("Short-term volatility is above medium-term volatility.")

    if beta <= 1.0:
        positive.append("Beta is at or below market sensitivity.")
    elif beta > 1.5:
        negative.append("Beta indicates high market sensitivity.")

    if price_vs_high > -15:
        positive.append("Price remains relatively close to its 52-week high.")
    elif price_vs_high < -30:
        negative.append("Price is far below its 52-week high.")

    if MARKET_LORA_ENABLED and _MARKET_LORA_LAST_ERROR:
        negative.append(f"Market LoRA fallback reason: {_MARKET_LORA_LAST_ERROR}")

    if baseline is None and not lora_wanted:
        baseline = market_live.volatility_percentile(ticker, SILVER_DIR)
    if baseline:
        # Evaluated fallback: past-volatility percentile, labelled 30/40/30.
        final = market_live.combine(None, baseline["percentile"])
        risk_score, risk_label, basis = final["risk_score"], final["risk_label"], (
            f"its past 60-day volatility ({baseline['annualized_volatility']:.1%}) ranks at the "
            f"{baseline['percentile']:.0%} percentile of {baseline['reference_companies']} reference companies "
            "(bottom 30% LOW, middle 40% MODERATE, top 30% HIGH)"
        )
        claim_type = "MARKET_VOLATILITY_PERCENTILE"
    else:
        risk_score, risk_label = score, _label_from_score(score)
        basis = "a legacy volatility, beta, drawdown and YTD formula (insufficient history for a percentile)"
        claim_type = "MARKET_RULE_BASED"

    return {
        "agent": "Market + Volatility Agent",
        "ticker": ticker,
        "company": company_name or price_row.get("long_name") or ticker,
        "as_of_date": price_row.get("date"),
        "risk_score": risk_score,
        "risk_label": risk_label,
        "confidence": 0.80 if baseline else 0.5,
        "claim_type": claim_type,
        "metrics": {
            "rolling_vol_30d": round(rolling_vol_30d, 6),
            "rolling_vol_60d": round(rolling_vol_60d, 6),
            "annualized_volatility_pct": round(annual_vol_pct, 2),
            "beta": round(beta, 4),
                "max_drawdown_pct": round(max_drawdown * 100, 2),
            "price_vs_52w_high_pct": round(price_vs_high, 2),
            "ytd_return_pct": round(ytd_return, 2),
            "market_lora_enabled": MARKET_LORA_ENABLED,
            "market_lora_remote_url_configured": bool(MARKET_LORA_REMOTE_URL),
            "market_lora_fallback_reason": _MARKET_LORA_LAST_ERROR,
            "percentile": None if not baseline else round(baseline["percentile"], 4),
            "label_scheme": market_live.SCHEME if baseline else "legacy_3.5_6.0",
        },
        "evidence": [
            f"Annualized 30-day volatility is {annual_vol_pct:.2f}%.",
            f"Beta is {beta:.2f}; price is {price_vs_high:.2f}% versus 52-week high.",
            f"Maximum observed drawdown is {max_drawdown:.2%}.",
        ],
        "positive_signals": positive,
        "negative_signals": negative,
        "overall_assessment": f"Market risk is {risk_label} because {basis}.",
    }


def run_macro_agent_safe(ticker: str, sector: Optional[str] = None, company_name: Optional[str] = None) -> dict[str, Any]:
    """Use the macro agent if available, otherwise fall back to local rules."""
    ticker = ticker.upper()
    sector = sector or _load_gold_context(ticker).get("sector") or "General"

    try:
        sys.path.insert(0, str(PROJECT_ROOT))
        from agents.macro.agent import run_macro_agent

        result = run_macro_agent(ticker=ticker, sector=sector, company_name=company_name or ticker)
        if "macro_risk_score" in result and "risk_score" not in result:
            result["risk_score"] = result["macro_risk_score"]
        result.setdefault("agent", "Macro-Economic Agent")
        result.setdefault("risk_label", _label_from_score(float(result.get("risk_score", 5.0))))
        return result
    except Exception as exc:
        return _local_macro_agent(ticker, sector, company_name, error=str(exc))



def _local_macro_agent(
    ticker: str,
    sector: str,
    company_name: Optional[str] = None,
    error: Optional[str] = None,
) -> dict[str, Any]:
    rows = _read_csv(SILVER_DIR / "silver_macro.csv")
    row = _latest_row(rows, ("date",))

    if not row:
        return {
            "agent": "Macro-Economic Agent",
            "ticker": ticker,
            "company": company_name or ticker,
            "sector": sector,
            "risk_score": 5.0,
            "macro_risk_score": 5.0,
            "risk_label": "MODERATE",
            "confidence": 0.10,
            "evidence": ["Macro data unavailable."],
            "claim_type": "FALLBACK_ESTIMATE",
        }

    fed = _safe_float(row.get("fed_funds_rate"), 0.0) or 0.0
    cpi = _safe_float(row.get("cpi"), 0.0) or 0.0
    treasury = _safe_float(row.get("treasury_10y"), 0.0) or 0.0
    unemployment = _safe_float(row.get("unemployment"), 0.0) or 0.0
    gdp_growth = _safe_float(row.get("gdp_growth"), 0.0) or 0.0
    yield_curve = _safe_float(row.get("yield_curve_10y2y"))
    vix = _safe_float(row.get("vix"))
    oil = _safe_float(row.get("wti_oil"))

    cpi_prev = None
    if len(rows) > 250:
        cpi_prev = _safe_float(rows[-252].get("cpi"))
    cpi_yoy = ((cpi - cpi_prev) / abs(cpi_prev) * 100.0) if cpi and cpi_prev else 0.0

    score = 3.0
    score += min(max(fed - 2.5, 0.0) / 3.0, 1.0) * 2.0
    score += min(max(cpi_yoy - 2.0, 0.0) / 4.0, 1.0) * 1.5
    score += min(max(unemployment - 4.5, 0.0) / 3.0, 1.0) * 1.5
    score += 1.0 if gdp_growth < 0 else 0.0
    score += 0.5 if treasury > 4.5 else 0.0
    score += 0.75 if yield_curve is not None and yield_curve < 0 else 0.0
    score += min(max(vix - 20.0, 0.0) / 20.0, 1.0) * 1.0 if vix is not None else 0.0
    score += min(max(oil - 85.0, 0.0) / 40.0, 1.0) * 0.5 if oil is not None else 0.0
    score = _clamp_score(score)

    sensitivity_note = "General macro sensitivity."
    if sector in {"Real Estate", "Utilities"}:
        score = _clamp_score(score + 0.75)
        sensitivity_note = "Rate-sensitive sector; higher rates raise refinancing and valuation pressure."
    elif sector in {"Consumer Staples", "Health Care", "Healthcare"}:
        score = _clamp_score(score - 0.35)
        sensitivity_note = "Defensive sector; macro pressure is partially cushioned by stable demand."
    elif sector in {"Information Technology", "Technology", "Consumer Discretionary"}:
        score = _clamp_score(score + 0.35)
        sensitivity_note = "Growth-sensitive sector; higher rates can pressure valuations."

    expanded_macro = []
    if yield_curve is not None:
        expanded_macro.append(f"10Y-2Y yield spread is {yield_curve:.2f}%")
    if vix is not None:
        expanded_macro.append(f"VIX is {vix:.2f}")
    if oil is not None:
        expanded_macro.append(f"WTI oil is {oil:.2f}")

    evidence = [
        f"Fed funds rate is {fed:.2f}%; 10Y Treasury is {treasury:.2f}%.",
        f"Unemployment is {unemployment:.2f}%; GDP growth is {gdp_growth:.2f}%.",
        f"CPI YoY estimate is {cpi_yoy:.2f}%.",
    ]
    if expanded_macro:
        evidence.append("; ".join(expanded_macro) + ".")
    else:
        evidence.append("Expanded macro fields (10Y-2Y spread, VIX, WTI oil) are unavailable; rerun ingestion and cleaning to populate them.")
    if error:
        evidence.append(f"LLM macro agent unavailable, local macro rules used: {error}")

    return {
        "agent": "Macro-Economic Agent",
        "ticker": ticker,
        "company": company_name or ticker,
        "sector": sector,
        "as_of_date": row.get("date"),
        "risk_score": score,
        "macro_risk_score": score,
        "risk_label": _label_from_score(score),
        "confidence": 0.70,
        "claim_type": "RULE_BASED_ESTIMATE",
        "metrics": {
            "fed_funds_rate": round(fed, 2),
            "cpi": round(cpi, 3),
            "cpi_yoy_pct": round(cpi_yoy, 2),
            "treasury_10y": round(treasury, 2),
            "unemployment": round(unemployment, 2),
            "gdp_growth": round(gdp_growth, 2),
            "yield_curve_10y2y": round(yield_curve, 2) if yield_curve is not None else None,
            "vix": round(vix, 2) if vix is not None else None,
            "wti_oil": round(oil, 2) if oil is not None else None,
        },
        "evidence": evidence,
        "positive_signals": [],
        "negative_signals": [sensitivity_note] if score > 6 else [],
        "sector_sensitivity": sensitivity_note,
        "overall_assessment": f"Macro risk is {_label_from_score(score)} for {sector}.",
    }


# Weights for combining the four specialist scores: Bates-Granger inverse-MSE
# weights fitted on training companies, labels by Fama-French 30/40/30
# (agents/orchestrator/critic_rule.py, docs section 27.14). The weighted critic uses
# them, and the LLM critic prompt states them so Claude does not invent its own.
CRITIC_WEIGHTS = critic_rule.weights_by_name()


def _weighted_critic(agent_outputs: list[dict[str, Any]], query: str = "") -> dict[str, Any]:
    total_weight = 0.0
    available_agents: list[str] = []
    excluded_agents: list[str] = []
    for output in agent_outputs:
        agent = output.get("agent", "")
        score = _safe_float(output.get("risk_score") or output.get("macro_risk_score"))
        if score is None:
            excluded_agents.append(agent or "Unknown Agent")
            continue
        total_weight += critic_rule.weights().get(critic_rule.NAME_TO_KEY.get(agent, ""), 0.0)
        available_agents.append(agent or "Unknown Agent")

    combined = critic_rule.predict(critic_rule.by_name(agent_outputs))
    final_score = combined["score"] if combined else None
    final_label = combined["label"] if combined else "INSUFFICIENT_EVIDENCE"
    labels = [
        o.get("risk_label") for o in agent_outputs
        if o.get("risk_label") and _safe_float(o.get("risk_score") or o.get("macro_risk_score")) is not None
    ]
    disagreement = len(set(labels)) > 1

    evidence = []
    for output in agent_outputs:
        evidence.append(
            f"{output.get('agent')}: {output.get('risk_label')} "
            f"({output.get('risk_score', output.get('macro_risk_score'))}/10)"
        )

    main_risks = []
    risk_offsets = []
    for output in sorted(
        agent_outputs,
        key=lambda o: _safe_float(o.get("risk_score") or o.get("macro_risk_score"), 0.0) or 0.0,
        reverse=True,
    ):
        for item in output.get("negative_signals", [])[:2]:
            if item not in main_risks:
                main_risks.append(item)
        for item in output.get("positive_signals", [])[:2]:
            if item not in risk_offsets:
                risk_offsets.append(item)

    agent_by_name = {output.get("agent"): output for output in agent_outputs}
    fundamental_label = agent_by_name.get("Fundamental Agent", {}).get("risk_label")
    market_label = agent_by_name.get("Market + Volatility Agent", {}).get("risk_label")
    sentiment_label = agent_by_name.get("Sentiment Agent", {}).get("risk_label")
    macro_label = agent_by_name.get("Macro-Economic Agent", {}).get("risk_label")

    fundamental_phrase = {
        "LOW": "fundamental strength",
        "MODERATE": "mixed fundamentals",
        "HIGH": "fundamental weakness",
    }.get(fundamental_label, "fundamental evidence")
    market_phrase = {
        "LOW": "low market pressure",
        "MODERATE": "moderate market pressure",
        "HIGH": "high market pressure",
    }.get(market_label, "market evidence")
    sentiment_phrase = {
        "LOW": "supportive headline sentiment",
        "MODERATE": "mixed headline sentiment",
        "HIGH": "negative headline sentiment",
    }.get(sentiment_label, "headline sentiment evidence")
    macro_phrase = {
        "LOW": "supportive macro conditions",
        "MODERATE": "moderate macro conditions",
        "HIGH": "macro pressure",
    }.get(macro_label, "macro conditions")

    missing_evidence = [
        f"{output.get('agent', 'Agent')} has no usable risk score and was excluded from aggregation."
        for output in agent_outputs
        if _safe_float(output.get("risk_score") or output.get("macro_risk_score")) is None
    ]
    return {
        "agent": "LLM-Based Critic Agent",
        "critic_type": "llm_based_critic_with_local_fallback",
        "query": query,
        "final_risk_score": final_score,
        "final_risk_label": final_label,
        "weighted_average": combined["weighted_average"] if combined else None,
        "risk_percentile": combined["percentile"] if combined else None,
        "combination_rule": {
            "method": critic_rule.config().get("method"),
            "weights": CRITIC_WEIGHTS,
            "label_rule": critic_rule.label_rule_text(),
        },
        "confidence": (0.72 if not disagreement else 0.60) if total_weight else 0.0,
        "disagreement_detected": disagreement,
        "requires_human_review": bool(excluded_agents),
        "available_agents": available_agents,
        "excluded_agents": excluded_agents,
        "missing_evidence": missing_evidence,
        "weights_renormalized": bool(excluded_agents and total_weight),
        "agent_scorecard": evidence,
        "main_risk_drivers": main_risks[:5],
        "risk_offsets": risk_offsets[:5],
        "final_decision": (
            f"Final risk is {final_label} at {final_score if final_score is not None else 'unavailable'}/10. "
            f"The critic combined {fundamental_phrase}, {market_phrase}, "
            f"{sentiment_phrase}, and {macro_phrase}."
            + (" Missing evidence was excluded from the weighted score and requires human review." if excluded_agents else "")
        ),
    }


def _quality_review_reasons(agent_outputs: list[dict[str, Any]]) -> list[str]:
    """Return deterministic review triggers that an LLM cannot override."""
    reasons: list[str] = []
    labels = [str(o.get("risk_label")) for o in agent_outputs if o.get("risk_label")]
    scores = [
        value for value in (
            _safe_float(o.get("risk_score", o.get("macro_risk_score")))
            for o in agent_outputs
        ) if value is not None
    ]
    if len(set(labels)) > 1:
        reasons.append("specialist agents disagree on risk labels")
    if len(scores) >= 2 and max(scores) - min(scores) >= 2.0:
        reasons.append(f"specialist score spread is {max(scores) - min(scores):.2f} points")
    for output in agent_outputs:
        claim_type = str(output.get("claim_type", "")).upper()
        evidence = " ".join(str(item) for item in output.get("evidence", []))
        warnings = output.get("data_quality_warnings", [])
        if "NO_NEWS" in claim_type or "NEWS COVERAGE IS UNAVAILABLE" in evidence.upper():
            reasons.append("news evidence is unavailable")
        if warnings:
            reasons.append(f"{output.get('agent', 'Agent')} reported data-quality warnings")
        if "FALLBACK" in claim_type or "RULE_BASED" in claim_type and output.get("fallback_reason"):
            reasons.append(f"{output.get('agent', 'Agent')} used a fallback")
    return list(dict.fromkeys(reasons))


def _freshness_review_reasons(agent_outputs: list[dict[str, Any]]) -> list[str]:
    """Flag specialist evidence that is missing, stale, or badly misaligned."""
    dated: list[tuple[str, date, int]] = []
    warnings: list[str] = []
    today = date.today()
    default_limit = int(os.getenv("MAX_EVIDENCE_AGE_DAYS", "90"))
    # Fundamental's as-of date is the annual report's period end. Reports come out once a
    # year, about two months after that date, so the latest available one can be up to
    # ~15 months old; only older than that means a missed filing.
    limits = {"Fundamental Agent": int(os.getenv("MAX_FUNDAMENTAL_AGE_DAYS", str(FUNDAMENTAL_MAX_AGE_DAYS)))}
    for output in agent_outputs:
        agent = str(output.get("agent", "Agent"))
        max_lag_days = limits.get(agent, default_limit)
        raw_date = output.get("as_of_date")
        if not raw_date:
            if agent in {"Fundamental Agent", "Market + Volatility Agent", "Macro-Economic Agent"}:
                warnings.append(f"{agent} has no as-of date")
            continue
        try:
            parsed = datetime.fromisoformat(str(raw_date).replace("Z", "+00:00")).date()
        except ValueError:
            warnings.append(f"{agent} has an invalid as-of date: {raw_date}")
            continue
        dated.append((agent, parsed, max_lag_days))
        age = (today - parsed).days
        if age > max_lag_days:
            warnings.append(f"{agent} evidence is {age} days old (limit {max_lag_days})")
        if parsed > today:
            warnings.append(f"{agent} as-of date {parsed.isoformat()} is in the future")

    if dated:
        latest = max(parsed for _, parsed, _ in dated)
        for agent, parsed, max_lag_days in dated:
            lag = (latest - parsed).days
            if lag > max_lag_days:
                warnings.append(f"{agent} is {lag} days older than the newest specialist evidence")
    return list(dict.fromkeys(warnings))


def _enforce_review_guardrails(final: dict[str, Any], agent_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    freshness_warnings = _freshness_review_reasons(agent_outputs)
    reasons = _quality_review_reasons(agent_outputs) + [f"freshness: {item}" for item in freshness_warnings]
    if not reasons:
        return final
    final["requires_human_review"] = True
    final["disagreement_detected"] = True if any("disagree" in reason or "spread" in reason for reason in reasons) else final.get("disagreement_detected", False)
    try:
        final["confidence"] = min(float(final.get("confidence", 0.60)), 0.55)
    except (TypeError, ValueError):
        final["confidence"] = 0.55
    final["quality_review_reasons"] = reasons
    final["freshness_warnings"] = freshness_warnings
    decision = str(final.get("final_decision", "Final verdict generated."))
    if "human review" not in decision.lower():
        final["final_decision"] = decision.rstrip(".") + ". Human review is required because evidence quality or specialist agreement thresholds were not met."
    return final


def _critic_prompt(agent_outputs: list[dict[str, Any]], query: str) -> dict[str, Any]:
    # The same weighted score the rule critic would give, so the LLM starts from the
    # project's numbers instead of making up weights (JevEval finding, PR #15).
    reference = _weighted_critic(agent_outputs, query)
    return {
        "query": query,
        "agent_outputs": agent_outputs,
        "scoring_rules": {
            "agent_weights": CRITIC_WEIGHTS,
            "weights_method": "Bates-Granger (1969): weight proportional to 1 / error on training companies",
            "missing_agents": (
                "If an agent has no risk_score, leave it out and divide by the sum of the "
                "remaining weights."
            ),
            "weighted_average_formula": "sum(weight * risk_score) / sum(weights of agents with a score)",
            "score_formula": "final_risk_score = 1 + 9 * percentile of the weighted average among training companies",
            "label_thresholds": "Fama-French 30/40/30: LOW if final_risk_score <= 3.7, MODERATE if <= 7.3, otherwise HIGH",
            "reference_weighted_average": reference.get("weighted_average"),
            "reference_weighted_score": reference.get("final_risk_score"),
            "reference_weighted_label": reference.get("final_risk_label"),
            "instructions": (
                "Use exactly these weights and thresholds. Do not invent other weights. "
                "Start from reference_weighted_score. If the evidence justifies moving away "
                "from it, change it by at most 1.0 point and explain why in final_decision, "
                "citing the agent outputs. Only state numbers that appear in agent_outputs "
                "or in these scoring_rules."
            ),
        },
        "required_output": {
            "agent": "LLM-Based Critic Agent",
            "final_risk_score": "number 1-10",
            "final_risk_label": "LOW/MODERATE/HIGH",
            "confidence": "0-1",
            "disagreement_detected": "boolean",
            "requires_human_review": "boolean",
            "agent_scorecard": ["short summary per agent"],
            "main_risk_drivers": ["top reasons"],
            "risk_offsets": ["positive reasons"],
            "final_decision": "clear final answer",
        },
    }


LLM_MAX_SHIFT = 1.0  # points the LLM critic may move away from the weighted rule


def _anchor_llm_score(llm: dict[str, Any], rule: dict[str, Any]) -> dict[str, Any]:
    """Keep the LLM critic within LLM_MAX_SHIFT of the weighted rule and label it 30/40/30.

    The prompt asks for this; enforcing it in code means a model that ignores the
    prompt still cannot invent its own weights or cut-offs (JevEval finding, PR #15).
    """
    score = _safe_float(llm.get("final_risk_score"))
    anchor = _safe_float(rule.get("final_risk_score"))
    if score is None or anchor is None:
        return llm
    bounded = round(min(anchor + LLM_MAX_SHIFT, max(anchor - LLM_MAX_SHIFT, score)), 2)
    if bounded != round(score, 2):
        llm["llm_score_before_anchor"] = score
    llm["final_risk_score"] = bounded
    llm["final_risk_label"] = ff_labels.label_from_score(bounded)
    llm["rule_reference"] = {
        "final_risk_score": anchor,
        "final_risk_label": rule.get("final_risk_label"),
        "weighted_average": rule.get("weighted_average"),
        "combination_rule": rule.get("combination_rule"),
    }
    return llm


def _extract_json_response(text: str) -> dict[str, Any] | None:
    start, end = text.find("{"), text.rfind("}") + 1
    if start >= 0 and end > start:
        return json.loads(text[start:end])
    return None


def _claude_critic(agent_outputs: list[dict[str, Any]], query: str) -> Optional[dict[str, Any]]:
    """Native Anthropic Claude critic. Returns None when not configured."""
    api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_API_KEY")
    if not api_key:
        return None

    model = os.getenv("CLAUDE_MODEL") or os.getenv("CRITIC_MODEL") or "claude-sonnet-5-5"
    prompt = _critic_prompt(agent_outputs, query)
    try:
        import requests

        body = {
            "model": model,
            "max_tokens": int(os.getenv("CRITIC_MAX_TOKENS", "4000")),
            "system": (
                "You are Claude acting as a financial critic/orchestrator. "
                "Compare the specialist agent outputs, explicitly check contradictions, "
                "resolve them into one auditable final verdict, and return compact strict JSON only. "
                "No markdown. Keep agent_scorecard, main_risk_drivers, and risk_offsets to at most 3 items each."
            ),
            "messages": [{"role": "user", "content": json.dumps(prompt, separators=(",", ":"))}],
        }
        if not model.startswith("claude-sonnet-5"):
            body["temperature"] = 0.1

        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": os.getenv("ANTHROPIC_VERSION", "2023-06-01"),
                "content-type": "application/json",
            },
            json=body,
            timeout=int(os.getenv("CRITIC_TIMEOUT_SECONDS", "60")),
        )
        try:
            response.raise_for_status()
        except Exception as exc:
            detail = response.text[:1000] if getattr(response, "text", None) else str(exc)
            return {
                "agent": "Claude Critic Agent",
                "critic_type": "llm_failed_fallback_needed",
                "error": f"Claude critic failed: {response.status_code} {detail}",
            }
        payload = response.json()
        text = "".join(
            block.get("text", "")
            for block in payload.get("content", [])
            if block.get("type") == "text"
        )
        result = _extract_json_response(text)
        if result:
            result["critic_type"] = f"claude:{model}"
            result["agent"] = result.get("agent") or "Claude Critic Agent"
            return result
        return {
            "agent": "Claude Critic Agent",
            "critic_type": "llm_failed_fallback_needed",
            "error": f"Claude critic returned non-parseable JSON: {text[:500]}",
        }
    except Exception as exc:
        return {
            "agent": "Claude Critic Agent",
            "critic_type": "llm_failed_fallback_needed",
            "error": f"Claude critic failed: {exc}",
        }

    return None


def _openai_compatible_critic(agent_outputs: list[dict[str, Any]], query: str) -> Optional[dict[str, Any]]:
    """Optional OpenAI-compatible critic. Returns None when not configured."""
    api_key = os.getenv("CRITIC_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        return None

    base_url = os.getenv("CRITIC_BASE_URL")
    model = os.getenv("CRITIC_MODEL", "gpt-4o-mini")
    if os.getenv("DEEPSEEK_API_KEY") and not os.getenv("CRITIC_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        base_url = base_url or "https://api.deepseek.com"
        model = os.getenv("CRITIC_MODEL", "deepseek-chat")

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        prompt = _critic_prompt(agent_outputs, query)
        response = client.chat.completions.create(
            model=model,
            temperature=0.1,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a financial critic agent. Compare the specialist agent outputs, "
                        "resolve disagreements, and return strict JSON only."
                    ),
                },
                {"role": "user", "content": json.dumps(prompt, indent=2)},
            ],
        )
        text = response.choices[0].message.content or ""
        result = _extract_json_response(text)
        if result:
            result["critic_type"] = f"llm:{model}"
            return result
    except Exception as exc:
        return {
            "agent": "LLM-Based Critic Agent",
            "critic_type": "llm_failed_fallback_needed",
            "error": str(exc),
        }

    return None


def _llm_critic(agent_outputs: list[dict[str, Any]], query: str) -> Optional[dict[str, Any]]:
    provider = os.getenv("CRITIC_PROVIDER", "").strip().lower()
    if provider in {"anthropic", "claude"} or os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_API_KEY"):
        claude_result = _claude_critic(agent_outputs, query)
        if claude_result:
            return claude_result
    return _openai_compatible_critic(agent_outputs, query)


def _system_mode() -> str:
    mode = os.getenv("SYSTEM_MODE", "baseline").strip().lower()
    return "self_healing" if mode in {"self_healing", "self-healing", "healing"} else "baseline"


ABSTAIN_LABELS = {"UNAVAILABLE", "INSUFFICIENT_EVIDENCE"}


def _is_abstention(output: Any) -> bool:
    """An agent explicitly declining to score (e.g. Sentiment with zero headlines).

    Abstentions carry no score and must be EXCLUDED from the weighted verdict, not
    replaced by a neutral 5.0 fallback that would be averaged in.
    """
    return (
        isinstance(output, dict)
        and bool(output.get("agent"))
        and output.get("risk_score", output.get("macro_risk_score")) is None
        and str(output.get("risk_label", "")).upper() in ABSTAIN_LABELS
    )


def _valid_agent_output(output: Any) -> bool:
    if not isinstance(output, dict) or not output.get("agent"):
        return False
    if _is_abstention(output):
        return True
    raw_score = output.get("risk_score", output.get("macro_risk_score"))
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        return False
    return 0.0 <= score <= 10.0 and bool(output.get("risk_label"))


def _confidence_value(output: dict[str, Any]) -> Optional[float]:
    value = output.get("confidence")
    if isinstance(value, str):
        value = {"low": 0.33, "medium": 0.60, "high": 0.85}.get(value.strip().lower())
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _self_healing_confidence_threshold() -> float:
    try:
        return max(0.0, min(1.0, float(os.getenv("SELF_HEALING_MIN_CONFIDENCE", "0.50"))))
    except ValueError:
        return 0.50


def _low_confidence_reason(output: dict[str, Any], threshold: float) -> str:
    """Explain low confidence using only fields returned by the specialist."""
    confidence = _confidence_value(output)
    if confidence is None:
        return "The agent did not return a numeric confidence value."

    reasons = [
        f"Model confidence {confidence:.4f} is below the {threshold:.2f} threshold."
    ]
    probabilities = output.get("raw_probabilities")
    if isinstance(probabilities, dict):
        numeric = []
        for label, value in probabilities.items():
            try:
                numeric.append((str(label).upper(), float(value)))
            except (TypeError, ValueError):
                continue
        numeric.sort(key=lambda item: item[1], reverse=True)
        if len(numeric) >= 2:
            margin = numeric[0][1] - numeric[1][1]
            if margin < 0.15:
                reasons.append(
                    f"The top two class probabilities are close "
                    f"({numeric[0][0]} {numeric[0][1]:.4f} vs "
                    f"{numeric[1][0]} {numeric[1][1]:.4f}; margin {margin:.4f})."
                )

    if not output.get("evidence"):
        reasons.append("The agent returned limited supporting evidence.")
    if str(output.get("claim_type", "")).upper().endswith("FALLBACK") or output.get("fallback_reason"):
        reasons.append("The result depends on a fallback path.")
    return " ".join(reasons)


def _agent_execution_fallback(agent_name: str, error: str, mode: str) -> dict[str, Any]:
    return {
        "agent": agent_name,
        "risk_score": 5.0,
        "risk_label": "MODERATE",
        "confidence": 0.20,
        "claim_type": "AGENT_EXECUTION_FALLBACK",
        "evidence": [f"{agent_name} did not return a valid result: {error}"],
        "negative_signals": ["Agent output unavailable; human review is required."],
        "execution_mode": mode,
        "healing_actions": ["returned conservative fallback after failed validation"],
    }


def _run_one_specialist(
    agent_name: str,
    runner: Any,
    mode: str,
    confidence_threshold: float,
) -> dict[str, Any]:
    """Run one specialist, including its bounded self-healing retry."""
    attempts = 2 if mode == "self_healing" else 1
    last_error = "invalid agent output"
    for attempt in range(1, attempts + 1):
        try:
            output = runner()
            if not _valid_agent_output(output):
                raise ValueError("missing agent name, risk label, or numeric score")
            output = dict(output)
            output["execution_mode"] = mode
            output["attempts"] = attempt
            confidence = _confidence_value(output)
            if _is_abstention(output):
                # Retrying cannot create missing evidence; record it and exclude it from the verdict.
                output["data_quality_warnings"] = [
                    f"{agent_name} abstained: {output.get('overall_assessment') or 'no usable evidence'}",
                ]
                output["excluded_from_verdict"] = True
                return output
            low_confidence = confidence is not None and confidence < confidence_threshold
            if low_confidence and mode == "self_healing" and attempt < attempts:
                raise ValueError(
                    f"confidence {confidence:.4f} is below self-healing threshold "
                    f"{confidence_threshold:.4f}"
                )
            serialized_output = json.dumps(output, default=str).lower()
            failure_signal = any(term in serialized_output for term in (
                "json parse error", "parse error", "invalid json", "request failed", "timeout", "exception"
            ))
            if failure_signal and mode == "self_healing" and attempt < attempts:
                raise ValueError("agent returned an internal failure signal")

            warnings = []
            for evidence in [*output.get("evidence", []), *output.get("negative_signals", [])]:
                text = str(evidence).lower()
                if any(term in text for term in ("unavailable", "missing", "no news", "fallback")):
                    warnings.append(str(evidence))
            if failure_signal:
                warnings.append(str(output.get("overall_assessment", "Agent reported an internal failure signal.")))
            if low_confidence:
                reason = _low_confidence_reason(output, confidence_threshold)
                output["low_confidence_reason"] = reason
                warnings.append(reason)
            claim_type = str(output.get("claim_type", "")).upper()
            is_fallback = claim_type.endswith("FALLBACK") or "RULE_BASED" in claim_type or bool(output.get("fallback_reason"))
            if is_fallback:
                warnings.append(f"{agent_name} returned a fallback estimate.")
            if warnings:
                output["data_quality_warnings"] = warnings
                if mode == "self_healing":
                    action = (
                        "retried agent after detecting an internal failure signal" if failure_signal
                        else "retried agent after detecting low confidence" if low_confidence
                        else "recorded fallback estimate and reduced confidence" if is_fallback
                        else "flagged incomplete evidence and reduced confidence"
                    )
                    output["healing_actions"] = [action]
                    try:
                        output["confidence"] = round(min(float(output.get("confidence", 0.5)), 0.55), 4)
                    except (TypeError, ValueError):
                        output["confidence"] = 0.40
            return output
        except Exception as exc:
            last_error = str(exc)
            if attempt == attempts:
                return _agent_execution_fallback(agent_name, last_error, mode)
    return _agent_execution_fallback(agent_name, last_error, mode)


def run_specialist_agents(
    ticker: str,
    company_name: str,
    sector: str,
) -> list[dict[str, Any]]:
    """Run all specialists with optional reliability controls.

    All specialists are submitted together so the debate wall-clock time is
    bounded by the slowest agent rather than the sum of all agent times.
    Self-healing remains bounded to one retry per specialist and preserves the
    deterministic scorecard order in the returned list.
    """
    mode = _system_mode()
    confidence_threshold = _self_healing_confidence_threshold()
    runners = [
        ("Fundamental Agent", lambda: run_fundamental_agent(ticker, company_name=company_name)),
        ("Market + Volatility Agent", lambda: run_market_sentiment_agent(ticker, company_name=company_name)),
        ("Sentiment Agent", lambda: run_sentiment_agent(ticker, company_name=company_name)),
        ("Macro-Economic Agent", lambda: run_macro_agent_safe(ticker, sector=sector, company_name=company_name)),
    ]
    max_workers = max(1, min(len(runners), int(os.getenv("SPECIALIST_MAX_WORKERS", str(len(runners))))))
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="risk-agent") as executor:
        futures = [
            executor.submit(_run_one_specialist, name, runner, mode, confidence_threshold)
            for name, runner in runners
        ]
        # Fundamental / Sentiment / Macro labels: 30/40/30 rank among training companies
        # (docs section 27.15). Scores are unchanged.
        return [critic_rule.relabel_agent_output(future.result()) for future in futures]


def run_critic_agent(
    ticker: str,
    query: str = "",
    company_name: Optional[str] = None,
    sector: Optional[str] = None,
    use_llm: bool = False,
) -> dict[str, Any]:
    ticker = ticker.upper()
    gold = _load_gold_context(ticker)
    sector = sector or gold.get("sector") or "General"
    company_name = company_name or ticker

    outputs = run_specialist_agents(ticker, company_name=company_name, sector=sector)
    outputs = [
        attach_rag_context(
            output,
            agent={
                "Fundamental Agent": "fundamental",
                "Market + Volatility Agent": "market",
                "Sentiment Agent": "sentiment",
                "Macro-Economic Agent": "macro",
            }.get(str(output.get("agent")), "critic"),
            query=f"{ticker} {sector} financial risk evidence",
        )
        for output in outputs
    ]

    llm_result = _llm_critic(outputs, query) if use_llm else None
    final = None
    if llm_result and llm_result.get("critic_type") != "llm_failed_fallback_needed":
        # Reject a malformed LLM verdict (PR #15), then keep a valid one within
        # LLM_MAX_SHIFT of the weighted rule and relabel it 30/40/30.
        final = _sanitize_llm_verdict(llm_result)
        if final is not None:
            final = _anchor_llm_score(final, _weighted_critic(outputs, query=query))
    if final is None:
        final = _weighted_critic(outputs, query=query)
        if llm_result and llm_result.get("error"):
            final["llm_error"] = llm_result["error"]

    final = _enforce_review_guardrails(final, outputs)

    attach_rag_context(
        final,
        agent="critic",
        query=query or f"{ticker} specialist disagreement confidence and financial risk",
    )

    report = {
        "ticker": ticker,
        "query": query,
        "execution_mode": _system_mode(),
        "agent_outputs": outputs,
        "final_output": final,
    }
    final["policy_evidence_trail"] = build_policy_evidence_trail(report)
    return report


def print_critic_report(report: dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print(f"CRITIC AGENT REPORT - {report['ticker']}")
    print("=" * 72)

    for output in report["agent_outputs"]:
        print(f"\n[{output.get('agent')}]")
        print(json.dumps(output, indent=2))

    print("\n[FINAL LLM-BASED CRITIC OUTPUT]")
    print(json.dumps(report["final_output"], indent=2))
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all three agents and a critic agent for one ticker.")
    parser.add_argument("ticker", help="Ticker symbol, for example AAPL or A")
    parser.add_argument("--query", default="", help="Optional natural-language query for the critic.")
    parser.add_argument("--company", default=None, help="Optional company name.")
    parser.add_argument("--sector", default=None, help="Optional sector.")
    parser.add_argument("--use-llm", action="store_true", help="Use configured LLM critic instead of weighted fallback.")
    parser.add_argument("--save", default=None, help="Optional JSON output path.")
    parser.add_argument("--pdf", default=None, help="Optional PDF verdict path.")
    args = parser.parse_args()

    report = run_critic_agent(
        ticker=args.ticker,
        query=args.query,
        company_name=args.company,
        sector=args.sector,
        use_llm=args.use_llm,
    )
    print_critic_report(report)

    if args.save:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved report to {save_path}")

    if args.pdf:
        from agents.orchestrator.verdict_report import save_pdf_verdict

        pdf_path = save_pdf_verdict(report, args.pdf)
        print(f"Saved PDF verdict to {pdf_path}")


if __name__ == "__main__":
    main()
