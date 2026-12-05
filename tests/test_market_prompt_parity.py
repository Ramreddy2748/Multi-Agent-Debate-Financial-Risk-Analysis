"""Training, evaluation and the live app must send the market LoRA identical prompts."""

import json
from pathlib import Path

import pytest

from agents.market import evaluate_lora
from agents.market.prompt import SYSTEM_PROMPT, build_messages, prompt_for
from agents.orchestrator import critic_agent

ROOT = Path(__file__).resolve().parents[1]
TEST_JSONL = ROOT / "data" / "eval" / "market_forward" / "test.jsonl"
def _rows():
    if not TEST_JSONL.exists():
        pytest.skip("forward dataset not built")
    return [json.loads(line) for line in TEST_JSONL.read_text().splitlines()[:5]]


def test_dataset_prompt_equals_shared_builder():
    for row in _rows():
        meta = row["meta"]
        # The Silver snapshot used to build this forward dataset is intentionally
        # not committed. Rebuild the prompt from the dataset's point-in-time
        # features/evidence so CI tests prompt-format parity without depending on
        # a developer's refreshed local data directory.
        user = json.loads(row["messages"][1]["content"])
        rebuilt = build_messages(
            meta["ticker"],
            meta["as_of_date"],
            user["features"],
            user["evidence"],
        )
        assert rebuilt == row["messages"][:2]


def test_live_app_sends_shared_prompt(monkeypatch):
    row = _rows()[0]
    ticker = row["meta"]["ticker"]
    user = json.loads(row["messages"][1]["content"])
    captured = {}

    def fake_lora(prompt):
        captured.update(prompt)
        return {"market_risk_score": 5.0, "market_risk_label": "MODERATE"}

    monkeypatch.setattr(critic_agent, "MARKET_LORA_ENABLED", True)
    monkeypatch.setattr(critic_agent, "_run_market_lora", fake_lora)
    monkeypatch.setattr(
        critic_agent,
        "prompt_for",
        lambda *_args, **_kwargs: {
            "messages": row["messages"][:2],
            "features": user["features"],
            "evidence": user["evidence"],
            "as_of_date": row["meta"]["as_of_date"],
        },
    )
    result = critic_agent.run_market_sentiment_agent(ticker)
    assert result["claim_type"] == "LORA_MODEL_INFERENCE"
    assert captured["messages"] == row["messages"][:2]
    assert captured["messages"][0]["content"] == SYSTEM_PROMPT


def test_remote_eval_sends_stored_messages(monkeypatch):
    row = _rows()[0]
    example = {
        "ticker": row["meta"]["ticker"],
        "system": row["messages"][0]["content"],
        "user": row["messages"][1]["content"],
        "features": {},
    }
    sent = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"prediction": {"market_risk_label": "LOW"}}'

    def fake_urlopen(request, timeout):
        sent.update(json.loads(request.data))
        return FakeResponse()

    monkeypatch.setattr(evaluate_lora.urllib.request, "urlopen", fake_urlopen)
    evaluate_lora._run_remote_prediction(example, "http://x", timeout=1, max_new_tokens=48)
    assert sent["messages"] == row["messages"][:2]


def test_target_fits_serving_token_budget():
    for row in _rows():
        # ~4 chars/token: the assistant target must fit well inside 48 new tokens.
        assert len(row["messages"][2]["content"]) < 100
