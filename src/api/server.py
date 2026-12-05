"""
FastAPI backend for the stock-risk application.

Run:
    uvicorn src.api.server:app --host 127.0.0.1 --port 8766 --workers 1
"""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import config
from agents.orchestrator.critic_agent import (
    attach_rag_context,
    predict_market_lora_payload,
    run_critic_agent,
    run_fundamental_agent,
    run_macro_agent_safe,
    run_market_sentiment_agent,
)
from agents.market.remote_client import remote_kind
from agents.orchestrator import critic_rule
from agents.orchestrator.debate_state_machine import run_debate_state_machine
from agents.orchestrator.monitoring import log_verdict_run
from agents.orchestrator.verdict_report import save_json_verdict, save_pdf_verdict
from agents.sentiment.finbert import run_sentiment_agent


LOGGER = logging.getLogger(__name__)
APP_STARTED_AT = datetime.now(timezone.utc).isoformat()
MODEL_WARMUP_COMPLETED = False


FRONTEND_DIR = PROJECT_ROOT / "frontend"
DATA_DIR = PROJECT_ROOT / "data"
GOLD_PATH = DATA_DIR / "gold" / "gold_risk_scores_ALL.csv"
MONITORING_PATH = DATA_DIR / "gold" / "monitoring_runs.jsonl"
CHAT_TRAINING_CANDIDATES_PATH = DATA_DIR / "gold" / "chat_training_candidates.jsonl"
CHAT_FEEDBACK_PATH = DATA_DIR / "gold" / "chat_feedback.jsonl"
FEATURE_PRIORITY_PATH = DATA_DIR / "gold" / "feature_priority_scores.csv"
VERDICT_CACHE_TTL_SECONDS = int(os.getenv("VERDICT_CACHE_TTL_SECONDS", "300"))
_VERDICT_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_VERDICT_CACHE_LOCK = threading.Lock()


def _verdict_input_fingerprint(ticker: str) -> tuple[tuple[str, int, int], ...]:
    """Return a lightweight freshness fingerprint for cache invalidation."""
    paths = [
        GOLD_PATH,
        DATA_DIR / "silver" / f"silver_prices_{ticker}.csv",
        DATA_DIR / "silver" / f"silver_edgar_{ticker}.csv",
        DATA_DIR / "silver" / "silver_news_sentiment.csv",
        PROJECT_ROOT / "agents" / "macro" / "macro_v2" / "latest_forecast_per_sector.json",
        PROJECT_ROOT / "agents" / "macro" / "macro_v2" / "predictions_all.csv",
    ]
    fingerprint = []
    for path in paths:
        try:
            stat = path.stat()
            fingerprint.append((str(path), stat.st_mtime_ns, stat.st_size))
        except FileNotFoundError:
            fingerprint.append((str(path), 0, 0))
    return tuple(fingerprint)


def _verdict_cache_key(request: VerdictRequest, ticker: str, sector: str, company_name: str) -> str:
    return json.dumps(
        {
            "ticker": ticker,
            "company": company_name,
            "sector": sector,
            "query": request.query.strip(),
            "mode": request.mode,
            "use_llm": request.use_llm,
            "system_mode": os.getenv("SYSTEM_MODE", "baseline"),
            "inputs": _verdict_input_fingerprint(ticker),
        },
        sort_keys=True,
        default=str,
    )


class VerdictRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=12)
    company: str | None = None
    sector: str | None = None
    query: str = ""
    mode: Literal["critic", "debate"] = "critic"
    use_llm: bool = False


class SelfImprovingRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=12)
    company: str | None = None
    sector: str | None = None


class PromoteRequest(BaseModel):
    confirm: bool = False


class CompareRequest(BaseModel):
    tickers: list[str] = Field(..., min_length=2, max_length=5)
    run_debate: bool = False
    query: str = ""


class MarketLoraRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=12)
    annualized_volatility: float = 0.0
    beta: float = 1.0
    max_drawdown: float = 0.0
    price_vs_52w_high_pct: float = 0.0
    ytd_return_pct: float = 0.0
    rolling_vol_30d: float = 0.0
    rolling_vol_60d: float = 0.0


class ChatRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=12)
    company: str | None = None
    sector: str | None = None
    query: str = Field(..., min_length=1, max_length=500)


class ChatFeedbackRequest(BaseModel):
    feedback_id: str = Field(..., min_length=1, max_length=80)
    ticker: str = Field(..., min_length=1, max_length=12)
    query: str = Field(..., min_length=1, max_length=500)
    rating: Literal["good", "needs_review"]
    correction: str = Field(default="", max_length=1000)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _gold_rows() -> list[dict[str, str]]:
    return _read_csv(GOLD_PATH)


def _find_company(ticker: str) -> dict[str, str]:
    ticker = ticker.upper()
    for row in _gold_rows():
        if row.get("ticker", "").upper() == ticker:
            return row
    raise HTTPException(status_code=404, detail=f"Ticker {ticker} not found in Gold table")


def _verdict_path(ticker: str) -> Path:
    return DATA_DIR / "verdicts" / f"{ticker.upper()}_risk_verdict.json"


def _debate_path(ticker: str) -> Path:
    return DATA_DIR / "verdicts" / f"{ticker.upper()}_debate_verdict.json"


def _pdf_path(ticker: str) -> Path:
    return DATA_DIR / "verdicts" / f"{ticker.upper()}_risk_verdict.pdf"


def _price_path(ticker: str) -> Path:
    return DATA_DIR / "silver" / f"silver_prices_{ticker.upper()}.csv"


def _feature_priority_payload(ticker: str) -> dict[str, Any]:
    """Return generated evidence priority and freshness for one ticker."""
    normalized = ticker.upper().strip()
    rows = [
        row for row in _read_csv(FEATURE_PRIORITY_PATH)
        if row.get("ticker", "").upper() == normalized
    ]
    if not rows:
        return {
            "available": False,
            "ticker": normalized,
            "message": "No feature-priority artifact is available for this ticker.",
            "top_features": [],
            "freshness": {},
        }

    def priority_score(row: dict[str, str]) -> float:
        return _safe_float(row.get("priority_score")) or 0.0

    ranked = sorted(rows, key=priority_score, reverse=True)
    statuses = [str(row.get("freshness_status") or "UNKNOWN").upper() for row in rows]
    freshness_status = (
        "EXPIRED" if "EXPIRED" in statuses else
        "STALE" if "STALE" in statuses else
        "RECENT" if "RECENT" in statuses else "UNKNOWN"
    )
    top_features = []
    for row in ranked[:8]:
        top_features.append({
            "feature": row.get("feature") or row.get("feature_name") or "Unknown feature",
            "source": row.get("source") or "-",
            "priority_score": round(priority_score(row), 3),
            "priority_band": row.get("priority_band") or "-",
            "freshness_status": row.get("freshness_status") or "UNKNOWN",
            "age_days": _safe_float(row.get("age_days")),
            "value": row.get("value") or "-",
            "reason": row.get("priority_reason") or row.get("reason") or "-",
        })
    return {
        "available": True,
        "ticker": normalized,
        "feature_count": len(rows),
        "high_priority_count": sum(
            str(row.get("priority_band") or "").upper() in {"HIGH", "CRITICAL"}
            for row in rows
        ),
        "top_features": top_features,
        "freshness": {
            "status": freshness_status,
            "stale_or_expired_count": sum(status in {"STALE", "EXPIRED"} for status in statuses),
            "missing_value_count": sum(
                _safe_float(row.get("data_quality")) == 0.0
                for row in rows
            ),
        },
        "artifact": str(FEATURE_PRIORITY_PATH.relative_to(PROJECT_ROOT)),
    }


def _safe_float(value: Any) -> float | None:
    try:
        parsed = float(value)
        return parsed
    except (TypeError, ValueError):
        return None


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _latest_trainer_state(model_dir: Path) -> dict[str, Any] | None:
    states = sorted(model_dir.glob("checkpoint-*/trainer_state.json"))
    if not states:
        direct = model_dir / "trainer_state.json"
        states = [direct] if direct.exists() else []
    best_state = None
    best_step = -1
    for path in states:
        data = _read_json(path)
        if not data:
            continue
        step = int(data.get("global_step") or 0)
        if step >= best_step:
            best_step = step
            best_state = data
    return best_state


def _training_series(model_dir: Path) -> dict[str, Any]:
    state = _latest_trainer_state(model_dir)
    if not state:
        return {"available": False, "train_loss": [], "eval_loss": [], "summary": {}}

    train_loss = []
    eval_loss = []
    for item in state.get("log_history", []):
        step = item.get("step")
        epoch = item.get("epoch")
        if item.get("loss") is not None:
            train_loss.append({
                "step": step,
                "epoch": epoch,
                "loss": round(float(item["loss"]), 6),
            })
        if item.get("eval_loss") is not None:
            eval_loss.append({
                "step": step,
                "epoch": epoch,
                "loss": round(float(item["eval_loss"]), 6),
            })

    summary = {
        "global_step": state.get("global_step"),
        "epoch": state.get("epoch"),
        "max_steps": state.get("max_steps"),
        "train_batch_size": state.get("train_batch_size"),
        "best_metric": state.get("best_metric"),
    }
    return {
        "available": True,
        "train_loss": train_loss,
        "eval_loss": eval_loss,
        "summary": summary,
    }


def _model_registry() -> list[dict[str, Any]]:
    finbert_dir = PROJECT_ROOT / "models" / "fundamental_agent_finbert"
    lora_dir = PROJECT_ROOT / "models" / "market_sentiment_lora"
    mistral_lora_dir = PROJECT_ROOT / "models" / "market_mistral_lora"
    configured_lora_dir = Path(os.getenv("MARKET_LORA_ADAPTER_DIR", lora_dir))
    finbert_metrics = _read_json(finbert_dir / "training_metrics.json") or {}

    return [
        {
            "agent": "Fundamental Agent",
            "model": "ProsusAI/finbert fine-tuned classifier",
            "backend": "local_transformers",
            "status": "active" if finbert_dir.exists() else "fallback_rules",
            "claim_type": "FINBERT_MODEL_INFERENCE",
            "data": "SEC EDGAR Silver fundamentals + Gold risk labels",
            "train_examples": _count_jsonl(DATA_DIR / "gold" / "fundamental_finetune_data.jsonl"),
            "model_dir": "models/fundamental_agent_finbert",
            "metrics": finbert_metrics,
            "training": _training_series(finbert_dir),
        },
        {
            "agent": "Market + Volatility Agent",
            "model": os.getenv("MARKET_LORA_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct") + " + LoRA",
            "backend": (
                f"remote_{remote_kind(os.environ['MARKET_LORA_REMOTE_URL'])}"
                if os.getenv("MARKET_LORA_REMOTE_URL", "").strip() else "local_transformers"
            ),
            "status": (
                "active"
                if os.getenv("MARKET_LORA_ENABLED", "0").lower() in {"1", "true", "yes"}
                or os.getenv("MARKET_LORA_REMOTE_URL", "").strip()
                else "fallback_rules"
            ),
            "claim_type": "LORA_MODEL_INFERENCE",
            "data": "Point-in-time Yahoo price features -> realized volatility over the next 60 trading days",
            "train_examples": _count_jsonl(DATA_DIR / "eval" / "market_forward" / "train.jsonl"),
            "model_dir": str(configured_lora_dir.relative_to(PROJECT_ROOT) if configured_lora_dir.is_relative_to(PROJECT_ROOT) else configured_lora_dir),
            "metrics": {},
            "training": _training_series(configured_lora_dir),
        },
        {
            "agent": "Market Mistral LoRA Candidate",
            "model": "mistralai/Mistral-7B-Instruct-v0.3 + LoRA",
            "backend": "local_transformers_or_remote_colab",
            "status": "trained_available_not_active" if mistral_lora_dir.exists() else "not_trained_yet",
            "claim_type": "LORA_MODEL_INFERENCE",
            "data": "Yahoo price and volatility features + Gold risk labels",
            "train_examples": _count_jsonl(DATA_DIR / "gold" / "market_sentiment_finetune_data.jsonl"),
            "model_dir": "models/market_mistral_lora",
            "metrics": {},
            "training": _training_series(mistral_lora_dir),
        },
        {
            "agent": "Sentiment Agent",
            "model": os.getenv("SENTIMENT_FINBERT_MODEL", "ProsusAI/finbert"),
            "backend": "local_transformers",
            "status": "active_if_news_available",
            "claim_type": "FINBERT_SENTIMENT_INFERENCE",
            "data": "NewsAPI headline title/description text per ticker",
            "train_examples": 0,
            "model_dir": "downloaded from Hugging Face cache",
            "metrics": {},
            "training": {"available": False, "train_loss": [], "eval_loss": [], "summary": {}},
        },
        {
            "agent": "Macro-Economic Agent",
            "model": "DeepSeek macro reasoning when DEEPSEEK_API_KEY is configured",
            "backend": "api_or_rules",
            "status": "llm_configured" if os.getenv("DEEPSEEK_API_KEY") else "rule_based_active",
            "claim_type": "RULE_BASED_ESTIMATE / MACRO_LLM_INFERENCE",
            "data": "FRED macro series: rates, CPI, unemployment, GDP, yield curve, VIX, WTI oil",
            "train_examples": 0,
            "model_dir": "",
            "metrics": {},
            "training": {"available": False, "train_loss": [], "eval_loss": [], "summary": {}},
        },
        {
            "agent": "Critic / Orchestrator",
            "model": os.getenv("CLAUDE_MODEL") or os.getenv("CRITIC_MODEL", "weighted critic; optional Claude/OpenAI-compatible LLM"),
            "backend": "weighted_rules_or_api",
            "status": "llm_configured" if (
                os.getenv("ANTHROPIC_API_KEY")
                or os.getenv("CLAUDE_API_KEY")
                or os.getenv("CRITIC_API_KEY")
                or os.getenv("OPENAI_API_KEY")
                or os.getenv("DEEPSEEK_API_KEY")
            ) else "weighted_rules_active",
            "claim_type": "llm_based_critic_with_local_fallback",
            "data": "Specialist agent outputs, confidence, disagreement flags, and evidence trail",
            "train_examples": 0,
            "model_dir": "",
            "metrics": {},
            "training": {"available": False, "train_loss": [], "eval_loss": [], "summary": {}},
        },
    ]


def _price_metadata(ticker: str) -> dict[str, str]:
    """Company name/sector/industry live in the Silver prices file, not the
    Gold table (which is missing `company` entirely and has a blank `sector`
    for a few tickers ingested before the sector-labeled batch run)."""
    rows = _read_csv(_price_path(ticker))
    if not rows:
        return {}
    latest = rows[-1]
    return {
        "company": latest.get("long_name") or "",
        "sector": latest.get("sector") or "",
        "industry": latest.get("industry") or "",
    }


def _company_payload(row: dict[str, str]) -> dict[str, Any]:
    ticker = row.get("ticker", "")
    score = _safe_float(row.get("composite_risk"))
    meta = _price_metadata(ticker)
    return {
        **row,
        "company": row.get("company") or meta.get("company") or ticker,
        "sector": row.get("sector") or meta.get("sector") or "Unknown sector",
        "industry": row.get("industry") or meta.get("industry") or "",
        "composite_risk_num": score,
        "ann_volatility_pct_num": _safe_float(row.get("ann_volatility_pct")),
        "max_drawdown_pct_num": _safe_float(row.get("max_drawdown_pct")),
        "has_verdict": _verdict_path(ticker).exists(),
        "has_debate": _debate_path(ticker).exists(),
        "has_price_history": _price_path(ticker).exists(),
    }


def _gold_fallback_verdict(row: dict[str, str]) -> dict[str, Any]:
    ticker = row.get("ticker", "UNKNOWN")
    name = row.get("company") or ticker
    score = _safe_float(row.get("composite_risk")) or 5.0
    label = row.get("risk_label") or "MODERATE"
    def component_driver(label_text: str, key: str) -> str:
        value = _safe_float(row.get(key))
        return f"{label_text} {value:.2f}/10" if value is not None else f"{label_text} -/10"

    decision = {
        "LOW": f"{name} ({ticker}) is a lower-risk candidate for further research based on the Gold feature table.",
        "MODERATE": f"{name} ({ticker}) should stay on the watchlist pending deeper review of volatility, drawdown, and sector exposure.",
        "HIGH": f"{name} ({ticker}) is high risk in the Gold feature table and should require review before investment consideration.",
    }.get(label, f"{name} ({ticker}) should be reviewed before investment consideration.")
    return {
        "agent": "Gold Table Fallback",
        "critic_type": "gold_table_fallback",
        "final_risk_score": round(score, 2),
        "final_risk_label": label,
        "confidence": None,
        "disagreement_detected": False,
        "requires_human_review": label == "HIGH",
        "final_decision": decision,
        "main_risk_drivers": [
            component_driver("Fundamental risk", "fundamental_risk"),
            component_driver("Volatility risk", "volatility_risk"),
            component_driver("Sentiment risk", "sentiment_risk"),
            component_driver("Macro risk", "macro_risk"),
        ],
        "risk_offsets": [],
        "policy_evidence_trail": [
            {
                "policy_id": "A",
                "policy_name": "Data provenance",
                "status": "PASS",
                "evidence": ["Fallback verdict generated from data/gold/gold_risk_scores_ALL.csv."],
            },
            {
                "policy_id": "H",
                "policy_name": "Confidence and fallback disclosure",
                "status": "WARN",
                "evidence": ["No generated per-ticker agent verdict JSON was found."],
            },
        ],
    }


def _risk_label_from_score(score: float | None) -> str:
    if score is None:
        return "MODERATE"
    if score <= 3.5:
        return "LOW"
    if score <= 6.0:
        return "MODERATE"
    return "HIGH"


CHAT_INTENTS: dict[str, dict[str, Any]] = {
    "fundamental": {
        "label": "Financial fundamentals",
        "agents": ["Fundamental Agent"],
        "keywords": {
            "financial", "finance", "fundamental", "fundamentals", "balance", "debt",
            "cash", "revenue", "income", "profit", "margin", "earnings", "leverage",
            "asset", "assets", "liability", "liabilities", "equity", "status",
        },
    },
    "market": {
        "label": "Market and volatility",
        "agents": ["Market + Volatility Agent"],
        "keywords": {
            "market", "price", "volatility", "volatile", "beta", "drawdown", "return",
            "returns", "momentum", "trend", "technical", "moving", "performance",
        },
    },
    "sentiment": {
        "label": "News sentiment",
        "agents": ["Sentiment Agent"],
        "keywords": {
            "news", "headline", "headlines", "sentiment", "media", "article", "articles",
            "positive", "negative", "public", "coverage",
        },
    },
    "macro": {
        "label": "Macro-economic conditions",
        "agents": ["Macro-Economic Agent"],
        "keywords": {
            "macro", "economy", "economic", "rate", "rates", "fed", "inflation", "cpi",
            "gdp", "unemployment", "vix", "oil", "yield", "treasury", "recession",
        },
    },
    "investment": {
        "label": "Full investment verdict",
        "agents": [
            "Fundamental Agent",
            "Market + Volatility Agent",
            "Sentiment Agent",
            "Macro-Economic Agent",
            "Critic / Orchestrator Agent",
        ],
        "keywords": {
            "invest", "investment", "buy", "sell", "hold", "verdict", "overall",
            "risk", "safe", "should", "can i", "recommend", "recommendation",
        },
    },
}


def _chat_intent(query: str) -> dict[str, Any]:
    normalized = f" {query.lower()} "

    # Specific specialist intents win over broad investment words such as
    # "risk" so a question like "financial risk of Apple" stays fundamental.
    for intent_id in ("fundamental", "sentiment", "market", "macro"):
        intent = CHAT_INTENTS[intent_id]
        if any(f" {word} " in normalized or word in normalized for word in intent["keywords"]):
            return {"id": intent_id, **intent}

    investment = CHAT_INTENTS["investment"]
    if any(word in normalized for word in investment["keywords"]):
        return {"id": "investment", **investment}
    return {"id": "investment", **investment}


def _agent_score(agent_output: dict[str, Any]) -> float | None:
    return _safe_float(agent_output.get("risk_score")) or _safe_float(agent_output.get("macro_risk_score"))


def _focused_final_output(
    row: dict[str, Any],
    query: str,
    intent: dict[str, Any],
    agent_outputs: list[dict[str, Any]],
) -> dict[str, Any]:
    scores = [score for score in (_agent_score(output) for output in agent_outputs) if score is not None]
    confidences = [
        confidence
        for confidence in (_safe_float(output.get("confidence")) for output in agent_outputs)
        if confidence is not None
    ]
    final_score = round(sum(scores) / len(scores), 2) if scores else 5.0
    # One agent answered: use its own label (30/40/30 for every agent, docs 27.15).
    own_labels = {str(o.get("risk_label")) for o in agent_outputs if _agent_score(o) is not None}
    final_label = own_labels.pop() if len(agent_outputs) == 1 and len(own_labels) == 1 else _risk_label_from_score(final_score)
    confidence = round(sum(confidences) / len(confidences), 2) if confidences else None
    drivers: list[str] = []
    offsets: list[str] = []
    for output in agent_outputs:
        drivers.extend(str(item) for item in output.get("negative_signals", []) if item)
        offsets.extend(str(item) for item in output.get("positive_signals", []) if item)
        if not output.get("negative_signals"):
            drivers.extend(str(item) for item in (output.get("evidence") or [])[:2] if item)

    ticker = row.get("ticker", "UNKNOWN")
    company = row.get("company") or ticker
    return {
        "agent": "Chat Intent Router",
        "critic_type": f"focused_chat_{intent['id']}",
        "final_risk_score": final_score,
        "final_risk_label": final_label,
        "confidence": confidence,
        "disagreement_detected": False,
        "requires_human_review": final_label == "HIGH" or (confidence is not None and confidence < 0.5),
        "final_decision": (
            f"For \"{query}\", the chatbot routed {company} ({ticker}) to "
            f"{intent['label'].lower()} and returned {final_label} risk at {final_score:.2f}/10."
        ),
        "main_risk_drivers": drivers[:4],
        "risk_offsets": offsets[:3],
        "policy_evidence_trail": [
            {
                "policy_id": "A",
                "policy_name": "Question routing",
                "status": "PASS",
                "evidence": [f"Natural-language query classified as {intent['label']}."],
            },
            {
                "policy_id": "B",
                "policy_name": "Focused agent execution",
                "status": "PASS",
                "evidence": [f"Agents run: {', '.join(intent['agents'])}."],
            },
        ],
    }


def _chat_answer(
    row: dict[str, Any],
    query: str,
    intent: dict[str, Any],
    agent_outputs: list[dict[str, Any]],
    final_output: dict[str, Any],
) -> dict[str, Any]:
    label = final_output.get("final_risk_label") or "MODERATE"
    class_name = f"risk-{str(label).lower()}"
    agent_names = ", ".join(output.get("agent", "Agent") for output in agent_outputs)
    bullets = [
        f"Question intent: {intent['label']}.",
        f"Agents run: {agent_names}.",
        (
            "Confidence unavailable."
            if final_output.get("confidence") is None
            else f"Confidence: {float(final_output['confidence']):.2f}."
        ),
    ]
    for output in agent_outputs:
        claim = output.get("claim_type")
        if claim:
            bullets.append(f"{output.get('agent', 'Agent')} used {claim}.")
        bullets.extend(str(item) for item in (output.get("evidence") or [])[:2] if item)

    return {
        "stance": f"{intent['label']} answer",
        "className": class_name,
        "body": final_output.get("final_decision"),
        "bullets": bullets[:7],
        "drivers": final_output.get("main_risk_drivers", []),
        "offsets": final_output.get("risk_offsets", []),
    }


def _run_chat_agents(
    ticker: str,
    company_name: str,
    sector: str,
    intent: dict[str, Any],
    query: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    intent_id = intent["id"]
    if intent_id == "fundamental":
        outputs = [attach_rag_context(
            critic_rule.relabel_agent_output(run_fundamental_agent(ticker, company_name=company_name)),
            "fundamental",
            query or f"{ticker} fundamental financial risk",
        )]
        return outputs, _focused_final_output({"ticker": ticker, "company": company_name}, query, intent, outputs)
    if intent_id == "market":
        outputs = [attach_rag_context(
            run_market_sentiment_agent(ticker, company_name=company_name),
            "market",
            query or f"{ticker} market volatility risk",
        )]
        return outputs, _focused_final_output({"ticker": ticker, "company": company_name}, query, intent, outputs)
    if intent_id == "sentiment":
        outputs = [attach_rag_context(
            critic_rule.relabel_agent_output(run_sentiment_agent(ticker, company_name=company_name)),
            "sentiment",
            query or f"{ticker} financial news sentiment risk",
        )]
        return outputs, _focused_final_output({"ticker": ticker, "company": company_name}, query, intent, outputs)
    if intent_id == "macro":
        outputs = [attach_rag_context(
            critic_rule.relabel_agent_output(run_macro_agent_safe(ticker, sector=sector, company_name=company_name)),
            "macro",
            query or f"{ticker} macroeconomic risk",
        )]
        return outputs, _focused_final_output({"ticker": ticker, "company": company_name}, query, intent, outputs)

    report = run_critic_agent(
        ticker=ticker,
        query=query,
        company_name=company_name,
        sector=sector,
        use_llm=os.getenv("CRITIC_LLM_ENABLED", "0").lower() in {"1", "true", "yes"},
    )
    return report.get("agent_outputs", []), report.get("final_output", {})


def _run_debate_for_compare(ticker: str, query: str = "") -> dict[str, Any]:
    row = _company_payload(_find_company(ticker))
    report = run_debate_state_machine(
        ticker=ticker,
        query=query or f"Compare {ticker} against another company.",
        company_name=row.get("company") or ticker,
        sector=row.get("sector") or "General",
    )
    path = _debate_path(ticker)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log_verdict_run(report, run_type="compare_debate_state_machine", artifact_paths=[str(path)])
    return report


def _compare_companies(tickers: list[str], run_debate: bool = False, query: str = "") -> dict[str, Any]:
    unique_tickers = []
    for ticker in tickers:
        normalized = ticker.upper().strip()
        if normalized and normalized not in unique_tickers:
            unique_tickers.append(normalized)

    if len(unique_tickers) < 2:
        raise HTTPException(status_code=400, detail="Provide at least two different tickers to compare")

    companies_payload = []
    for ticker in unique_tickers:
        row = _company_payload(_find_company(ticker))
        debate = _run_debate_for_compare(ticker, query=query) if run_debate else _read_json(_debate_path(ticker))
        verdict = _read_json(_verdict_path(ticker))
        final = debate or verdict
        verdict_source = "debate" if debate else "critic" if verdict else "gold_fallback"
        final_output = (final or {}).get("final_output") or _gold_fallback_verdict(row)
        companies_payload.append({
            "ticker": ticker,
            "company": row,
            "final_output": final_output,
            "score": _safe_float(final_output.get("final_risk_score")) or row.get("composite_risk_num"),
            "label": final_output.get("final_risk_label") or row.get("risk_label"),
            "confidence": _safe_float(final_output.get("confidence")),
            "has_generated_verdict": final is not None,
            "verdict_source": verdict_source,
        })

    ranked = sorted(companies_payload, key=lambda item: item.get("score") if item.get("score") is not None else 99.0)
    lowest = ranked[0]
    highest = ranked[-1]
    score_delta = None
    if lowest.get("score") is not None and highest.get("score") is not None:
        score_delta = round(float(highest["score"]) - float(lowest["score"]), 2)

    return {
        "tickers": unique_tickers,
        "count": len(companies_payload),
        "comparison_mode": "fresh_debate" if run_debate else "saved_verdicts",
        "companies": companies_payload,
        "summary": {
            "lower_risk_ticker": lowest["ticker"],
            "higher_risk_ticker": highest["ticker"],
            "score_delta": score_delta,
            "decision": (
                f"{lowest['ticker']} has the lower current project risk score"
                + (f" by {score_delta:.2f} points." if score_delta is not None else ".")
            ),
        },
    }


app = FastAPI(
    title="Financial Risk Multi-Agent API",
    version="1.0.0",
    description="Production-style API for company risk scores, verdicts, debate, and monitoring lineage.",
)


@app.on_event("startup")
def warm_model_runtimes() -> None:
    """Load enabled local models once when the API process starts.

    The agent modules retain these runtimes in module-level caches. Keeping
    startup loading explicit prevents the first user request from paying the
    model-load cost and makes repeated loading visible as a process restart.
    """
    global MODEL_WARMUP_COMPLETED
    LOGGER.info("API process started: pid=%s started_at=%s", os.getpid(), APP_STARTED_AT)

    if os.getenv("FUNDAMENTAL_FINBERT_ENABLED", "0").lower() in {"1", "true", "yes"}:
        try:
            from agents.fundamental.finbert import _load_runtime

            _load_runtime()
            LOGGER.info("Fundamental FinBERT runtime warmed and cached")
        except Exception as exc:
            LOGGER.warning("Fundamental FinBERT warmup failed: %s", exc)

    try:
        from agents.sentiment.finbert import _load_sentiment_finbert_runtime

        _load_sentiment_finbert_runtime()
        LOGGER.info("Sentiment FinBERT runtime warmed and cached")
    except Exception as exc:
        LOGGER.warning("Sentiment FinBERT warmup failed: %s", exc)

    market_enabled = os.getenv("MARKET_LORA_ENABLED", "0").lower() in {"1", "true", "yes"}
    remote_market = bool(os.getenv("MARKET_LORA_REMOTE_URL", "").strip())
    if market_enabled and not remote_market:
        try:
            from agents.orchestrator.critic_agent import _load_market_lora_runtime

            _load_market_lora_runtime()
            LOGGER.info("Market LoRA runtime warmed and cached")
        except Exception as exc:
            LOGGER.warning("Market LoRA warmup failed: %s", exc)

    MODEL_WARMUP_COMPLETED = True
    LOGGER.info("Model warmup completed: pid=%s", os.getpid())

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8766", "http://localhost:8766"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")
app.mount("/data", StaticFiles(directory=DATA_DIR), name="data")


@app.get("/")
def index() -> RedirectResponse:
    return RedirectResponse(url="/frontend/index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "pid": os.getpid(),
        "started_at": APP_STARTED_AT,
        "model_warmup_completed": MODEL_WARMUP_COMPLETED,
        "verdict_cache_ttl_seconds": VERDICT_CACHE_TTL_SECONDS,
        "cached_verdicts": len(_VERDICT_CACHE),
        "gold_table": GOLD_PATH.exists(),
        "companies": len(_gold_rows()),
    }


@app.get("/api/runtime")
def runtime_status() -> dict[str, Any]:
    """Expose cache state without exposing model weights or secrets."""
    from agents.fundamental.finbert import _RUNTIME as fundamental_runtime
    from agents.orchestrator.critic_agent import _MARKET_LORA_RUNTIME as market_runtime
    from agents.sentiment.finbert import _SENTIMENT_FINBERT_RUNTIME as sentiment_runtime

    return {
        "pid": os.getpid(),
        "started_at": APP_STARTED_AT,
        "model_warmup_completed": MODEL_WARMUP_COMPLETED,
        "fundamental_finbert_cached": fundamental_runtime is not None,
        "sentiment_finbert_cached": sentiment_runtime is not None,
        "market_lora_cached": market_runtime is not None,
        "market_lora_remote": bool(os.getenv("MARKET_LORA_REMOTE_URL", "").strip()),
        "market_lora_endpoint_configured": bool(os.getenv("MARKET_LORA_REMOTE_URL", "").strip()),
        "specialist_max_workers": int(os.getenv("SPECIALIST_MAX_WORKERS", "4")),
        "verdict_cache_ttl_seconds": VERDICT_CACHE_TTL_SECONDS,
        "cached_verdicts": len(_VERDICT_CACHE),
        "reload_warning": "Do not use Uvicorn --reload; verdict artifacts are written under data/.",
    }


@app.get("/api/models/training")
def model_training() -> dict[str, Any]:
    models = _model_registry()
    return {
        "count": len(models),
        "models": models,
        "notes": [
            "Training loss is available only for locally saved fine-tuned models with trainer_state.json.",
            "API-only or rule-based agents do not have local training loss curves.",
        ],
    }


@app.post("/api/agents/market-lora/predict")
def market_lora_predict(request: MarketLoraRequest) -> dict[str, Any]:
    return predict_market_lora_payload(request.model_dump())


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    ticker = request.ticker.upper().strip()
    row = _company_payload(_find_company(ticker))
    company_name = request.company or row.get("company") or ticker
    sector = request.sector or row.get("sector") or "General"
    intent = _chat_intent(request.query)
    feedback_id = f"chat_{ticker}_{uuid.uuid4().hex[:12]}"
    agent_outputs, final_output = _run_chat_agents(
        ticker=ticker,
        company_name=company_name,
        sector=sector,
        intent=intent,
        query=request.query,
    )
    answer = _chat_answer(row, request.query, intent, agent_outputs, final_output)
    _append_jsonl(
        CHAT_TRAINING_CANDIDATES_PATH,
        {
            "feedback_id": feedback_id,
            "timestamp": _utc_now(),
            "ticker": ticker,
            "company": company_name,
            "sector": sector,
            "query": request.query,
            "intent_id": intent["id"],
            "intent_label": intent["label"],
            "ran_agents": [output.get("agent", "Agent") for output in agent_outputs],
            "agent_outputs": agent_outputs,
            "final_output": final_output,
            "answer": answer,
            "review_status": "pending_human_feedback",
        },
    )
    return {
        "ok": True,
        "feedback_id": feedback_id,
        "ticker": ticker,
        "company": row,
        "query": request.query,
        "intent": {
            "id": intent["id"],
            "label": intent["label"],
            "agents": intent["agents"],
        },
        "ran_agents": [output.get("agent", "Agent") for output in agent_outputs],
        "agent_outputs": agent_outputs,
        "final_output": final_output,
        "answer": answer,
    }


@app.post("/api/chat/feedback")
def chat_feedback(request: ChatFeedbackRequest) -> dict[str, Any]:
    record = {
        "feedback_id": request.feedback_id,
        "timestamp": _utc_now(),
        "ticker": request.ticker.upper().strip(),
        "query": request.query,
        "rating": request.rating,
        "correction": request.correction.strip(),
    }
    _append_jsonl(CHAT_FEEDBACK_PATH, record)
    return {"ok": True, "saved": True, "feedback": record}


@app.get("/api/companies")
def companies() -> dict[str, Any]:
    rows = [_company_payload(row) for row in _gold_rows()]
    rows.sort(key=lambda row: row.get("composite_risk_num") or 0.0, reverse=True)
    return {"count": len(rows), "companies": rows}


@app.get("/api/compare")
def compare_get(tickers: str) -> dict[str, Any]:
    return _compare_companies(tickers.split(","))


@app.post("/api/compare")
def compare_post(request: CompareRequest) -> dict[str, Any]:
    return _compare_companies(request.tickers, run_debate=request.run_debate, query=request.query)


@app.get("/api/companies/{ticker}")
def company(ticker: str) -> dict[str, Any]:
    row = _find_company(ticker)
    return {"company": _company_payload(row)}


@app.get("/api/companies/{ticker}/prices")
def company_prices(ticker: str) -> dict[str, Any]:
    path = _price_path(ticker)
    if not path.exists():
        return {"ticker": ticker.upper(), "count": 0, "prices": []}
    rows = _read_csv(path)
    prices = [
        {
            "date": row.get("date"),
            "close": _safe_float(row.get("close")),
            "daily_return": _safe_float(row.get("daily_return")),
            "rolling_vol_30d": _safe_float(row.get("rolling_vol_30d")),
        }
        for row in rows
    ]
    return {"ticker": ticker.upper(), "count": len(prices), "prices": prices}


@app.get("/api/companies/{ticker}/feature-priority")
def company_feature_priority(ticker: str) -> dict[str, Any]:
    return _feature_priority_payload(ticker)


@app.get("/api/verdicts/{ticker}")
def get_verdict(ticker: str) -> dict[str, Any]:
    row = _find_company(ticker)
    company_payload = _company_payload(row)
    verdict_path = _verdict_path(ticker)
    debate_path = _debate_path(ticker)
    pdf_path = _pdf_path(ticker)
    verdict = _read_json(verdict_path)
    debate = _read_json(debate_path)
    debate_final = (debate or {}).get("final_output")
    critic_final = (verdict or {}).get("final_output")
    # Show the newer of the two saved runs, so the scorecards match the latest critic run.
    if debate_final and critic_final and verdict_path.stat().st_mtime > debate_path.stat().st_mtime:
        debate_final = None
    final = debate_final or critic_final or _gold_fallback_verdict(company_payload)
    active_type = "debate" if debate_final else "critic" if critic_final else "fallback"
    return {
        "ticker": ticker.upper(),
        "company": company_payload,
        "verdict": verdict,
        "debate": debate,
        "final_output": final,
        "active_verdict_type": active_type,
        "fallback": verdict is None and debate is None,
        "json_url": f"/data/verdicts/{ticker.upper()}_risk_verdict.json" if verdict_path.exists() else None,
        "debate_url": f"/data/verdicts/{ticker.upper()}_debate_verdict.json" if debate_path.exists() else None,
        "pdf_url": f"/data/verdicts/{ticker.upper()}_risk_verdict.pdf" if pdf_path.exists() else None,
    }


@app.post("/api/verdict")
def generate_verdict(request: VerdictRequest) -> dict[str, Any]:
    ticker = request.ticker.upper().strip()
    row = _find_company(ticker)
    sector = request.sector or row.get("sector") or "General"
    company_name = request.company or row.get("company") or ticker
    cache_key = _verdict_cache_key(request, ticker, sector, company_name)

    if VERDICT_CACHE_TTL_SECONDS > 0:
        with _VERDICT_CACHE_LOCK:
            cached = _VERDICT_CACHE.get(cache_key)
            if cached and time.monotonic() - cached[0] < VERDICT_CACHE_TTL_SECONDS:
                response = dict(cached[1])
                response["cached"] = True
                return response
            if cached:
                _VERDICT_CACHE.pop(cache_key, None)

    if request.mode == "debate":
        report = run_debate_state_machine(
            ticker=ticker,
            query=request.query,
            company_name=company_name,
            sector=sector,
        )
        path = _debate_path(ticker)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        artifact_paths = [str(path)]
        pdf_path = None
        run_type = "debate_state_machine"
    else:
        report = run_critic_agent(
            ticker=ticker,
            query=request.query,
            company_name=company_name,
            sector=sector,
            use_llm=request.use_llm or os.getenv("CRITIC_LLM_ENABLED", "0").lower() in {"1", "true", "yes"},
        )
        json_path = Path(save_json_verdict(report))
        pdf_path = Path(save_pdf_verdict(report))
        artifact_paths = [str(json_path), str(pdf_path)]
        run_type = "critic_verdict"

    tracking = log_verdict_run(report, run_type=run_type, artifact_paths=artifact_paths)
    response = {
        "ok": True,
        "ticker": ticker,
        "mode": request.mode,
        "cached": False,
        "report": report,
        "tracking": tracking,
        "json_url": f"/data/verdicts/{ticker}_risk_verdict.json",
        "pdf_url": f"/data/verdicts/{ticker}_risk_verdict.pdf" if pdf_path else None,
    }
    if VERDICT_CACHE_TTL_SECONDS > 0:
        with _VERDICT_CACHE_LOCK:
            _VERDICT_CACHE[cache_key] = (time.monotonic(), response)
    return response


# ── Self-improving critic ───────────────────────────────────────────────────
# The current critic and the learned policy score the SAME agent outputs, so the
# comparison isolates what learning from outcomes changes.

LIVE_PREDICTIONS_PATH = DATA_DIR / "learning" / "live_predictions.jsonl"


def _current_view(final: dict[str, Any]) -> dict[str, Any]:
    from agents.orchestrator import critic_rule

    return {
        "final_risk_score": final.get("final_risk_score"),
        "final_risk_label": final.get("final_risk_label"),
        "requires_human_review": bool(final.get("requires_human_review")),
        "review_reasons": final.get("quality_review_reasons") or [],
        "confidence": final.get("confidence"),
        "weights": critic_rule.weights_by_name(),
        "weights_method": "Bates-Granger (1969): weight proportional to 1 / error on training companies",
        "label_rule": critic_rule.label_rule_text(),
    }


@app.get("/api/self-improving/status")
def self_improving_status() -> dict[str, Any]:
    from agents.learning import policy as learned

    active, candidate = learned.load("active"), learned.load("candidate")
    return {
        "active": learned.summary(active),
        "candidate": learned.summary(candidate),
        "in_use": (active or candidate or {}).get("version"),
        "ledger_rows": max(0, sum(1 for _ in learned.LEDGER_PATH.open()) - 1) if learned.LEDGER_PATH.exists() else 0,
    }


@app.get("/api/self-improving/overview")
def self_improving_overview(split: Literal["test", "val"] = "test") -> dict[str, Any]:
    """Current vs self-improving verdicts for every held-out company, against what actually happened."""
    from agents.learning import policy as learned

    policy = learned.load("best")
    if policy is None:
        raise HTTPException(status_code=409, detail="No learned policy yet. Build the ledger and run: python3 -m agents.learning.policy learn")
    return {"ok": True, "policy": learned.summary(policy), **learned.overview(policy, split=split)}


@app.get("/api/self-improving/company/{ticker}")
def self_improving_company(ticker: str) -> dict[str, Any]:
    """One company's current vs self-improving verdicts at past dates, against what actually happened."""
    from agents.learning import policy as learned

    policy = learned.load("best")
    if policy is None:
        raise HTTPException(status_code=409, detail="No learned policy yet. Build the ledger and run: python3 -m agents.learning.policy learn")
    return {"ok": True, "policy": learned.summary(policy), **learned.company_history(policy, ticker)}


@app.get("/api/self-improving/scores")
def self_improving_scores() -> dict[str, Any]:
    """Raw vs self-improving score for every company with a saved verdict (no model calls).

    Raw is the verdict the dashboard shows (debate if present, else critic); the learned
    policy is applied to that same report's saved agent outputs.
    """
    from agents.learning import policy as learned

    policy = learned.load("best")
    if policy is None:
        return {"policy_version": None, "scores": {}}
    # Latest live run per ticker (written by /compare) under this policy: same numbers as the top card.
    live: dict[str, Any] = {}
    if LIVE_PREDICTIONS_PATH.exists():
        for line in LIVE_PREDICTIONS_PATH.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Only reuse records that fed the policy the market signal it was learned on
            # (older records without market_input passed the LoRA score to a rule-trained policy).
            if (rec.get("policy_version") == policy.get("version") and rec.get("ticker")
                    and rec.get("market_input") == learned.market_input_of(policy)):
                live[rec["ticker"]] = {**rec["learned"], "logged_at": rec.get("logged_at")}
    scores: dict[str, Any] = {}
    for path in sorted((DATA_DIR / "verdicts").glob("*_risk_verdict.json")):
        ticker = path.name.removesuffix("_risk_verdict.json")
        report_path = _debate_path(ticker)
        report = _read_json(report_path) or {}
        if not report.get("final_output") or not report.get("agent_outputs"):
            report_path, report = path, _read_json(path) or {}
        final, outputs = report.get("final_output") or {}, report.get("agent_outputs") or []
        raw = _safe_float(final.get("final_risk_score"))
        improved = live.get(ticker)
        source = "live" if improved is not None else "saved"
        if improved is None and outputs:
            try:
                improved = learned.apply_to_outputs(policy, outputs)
            except Exception:  # an old report with an unexpected shape
                improved = None
        if raw is None or improved is None:
            continue
        scores[ticker] = {
            "raw": raw,
            "raw_label": final.get("final_risk_label"),
            "learned": improved["final_risk_score"],
            "learned_label": improved["final_risk_label"],
            "delta": round(float(improved["final_risk_score"]) - raw, 2),
            "source": source,  # live = fresh agent run; saved = agent scores from the saved verdict file
            "as_of": improved.get("logged_at") if source == "live" else datetime.fromtimestamp(report_path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
        }
    return {"policy_version": policy.get("version"), "scores": scores}


@app.post("/api/self-improving/compare")
def self_improving_compare(request: SelfImprovingRequest) -> dict[str, Any]:
    from agents.learning import policy as learned

    policy = learned.load("best")
    if policy is None:
        raise HTTPException(status_code=409, detail="No learned policy yet. Build the ledger and run: python3 -m agents.learning.policy learn")
    verdict = generate_verdict(VerdictRequest(ticker=request.ticker, company=request.company, sector=request.sector))
    report = verdict["report"]
    outputs = report.get("agent_outputs") or []
    current = _current_view(report.get("final_output") or {})
    improved = learned.apply_to_outputs(policy, outputs)
    if improved is None:
        raise HTTPException(status_code=422, detail="No agent produced a usable score for this company.")

    changes = []
    if current["final_risk_label"] != improved["final_risk_label"]:
        changes.append(f"Label changes from {current['final_risk_label']} to {improved['final_risk_label']}.")
    try:
        delta = round(float(improved["final_risk_score"]) - float(current["final_risk_score"]), 2)
    except (TypeError, ValueError):
        delta = None
    if delta is not None and abs(delta) >= 0.05:
        changes.append(f"Score moves {delta:+.2f} ({current['final_risk_score']} → {improved['final_risk_score']}).")
    if current["requires_human_review"] != improved["requires_human_review"]:
        changes.append("Human review " + ("is now required." if improved["requires_human_review"] else "is no longer required."))
    top = max(improved["contributions"], key=lambda c: c["effective_weight"])
    changes.append(f"Biggest learned driver: {top['agent']} ({top['effective_weight']:.0%} of the weight vs {top['baseline_weight']:.0%} today).")

    record = {
        "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ticker": verdict["ticker"],
        "as_of_dates": {o.get("agent"): o.get("as_of_date") for o in outputs},
        "scores": learned.scores_from_outputs(outputs, learned.market_input_of(policy)),
        "current": {k: current[k] for k in ("final_risk_score", "final_risk_label", "requires_human_review")},
        "learned": {k: improved[k] for k in ("final_risk_score", "final_risk_label", "requires_human_review")},
        "policy_version": policy["version"],
        "market_input": improved.get("market_input"),
    }
    LIVE_PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LIVE_PREDICTIONS_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")

    return {
        "ok": True,
        "ticker": verdict["ticker"],
        "cached_verdict": verdict.get("cached", False),
        "agent_outputs": [
            {"agent": o.get("agent"), "risk_score": o.get("risk_score", o.get("macro_risk_score")),
             "risk_label": o.get("risk_label"), "claim_type": o.get("claim_type")}
            for o in outputs
        ],
        "current": current,
        "self_improving": improved,
        "changes": changes,
        "policy": learned.summary(policy),
    }


@app.post("/api/self-improving/promote")
def self_improving_promote(request: PromoteRequest) -> dict[str, Any]:
    """Human approval step: make the gated candidate the active policy."""
    from agents.learning import policy as learned

    if not request.confirm:
        raise HTTPException(status_code=400, detail="Set confirm=true to approve the candidate policy.")
    try:
        promoted = learned.promote()
    except SystemExit as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    return {"ok": True, "active": learned.summary(promoted)}


@app.get("/api/monitoring")
def monitoring(ticker: str | None = None) -> dict[str, Any]:
    rows = _read_jsonl(MONITORING_PATH)
    if ticker:
        rows = [row for row in rows if row.get("ticker") == ticker.upper()]
    return {"count": len(rows), "records": rows}


@app.get("/api/artifacts/{ticker}/pdf")
def verdict_pdf(ticker: str) -> FileResponse:
    path = _pdf_path(ticker)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"No PDF verdict found for {ticker.upper()}")
    return FileResponse(path, media_type="application/pdf", filename=path.name)
