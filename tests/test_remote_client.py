"""The remote client must send training-format messages to HF Inference Endpoints and Modal alike."""

import json

from agents.market import remote_client


class _Resp:
    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": '{"output_format":{"market_risk_score":"x"}}'}]


def test_hf_endpoint_uses_chat_completions(monkeypatch):
    seen = {}

    def fake(request, timeout):
        seen["url"] = request.full_url
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.data)
        return _Resp({"choices": [{"message": {"content": '{"market_risk_score":7.1,"market_risk_label":"HIGH"}'}}]})

    monkeypatch.delenv("MARKET_LORA_REMOTE_KIND", raising=False)
    monkeypatch.setattr(remote_client.urllib.request, "urlopen", fake)
    pred, _ = remote_client.call_remote(MESSAGES, "https://abc.us-east-1.aws.endpoints.huggingface.cloud", token="t")
    assert seen["url"].endswith("/v1/chat/completions")
    assert seen["auth"] == "Bearer t"
    assert seen["body"]["messages"] == MESSAGES
    assert seen["body"]["max_tokens"] == 48 and seen["body"]["temperature"] == 0.0
    assert pred == {"market_risk_score": 7.1, "market_risk_label": "HIGH"}


def test_modal_endpoint_receives_messages(monkeypatch):
    seen = {}

    def fake(request, timeout):
        seen["body"] = json.loads(request.data)
        return _Resp({"prediction": {"market_risk_label": "LOW"}})

    monkeypatch.delenv("MARKET_LORA_REMOTE_KIND", raising=False)
    monkeypatch.setattr(remote_client.urllib.request, "urlopen", fake)
    pred, _ = remote_client.call_remote(MESSAGES, "https://x.modal.run/predict", token="")
    assert seen["body"]["messages"] == MESSAGES
    assert pred == {"market_risk_label": "LOW"}


def test_unparseable_output_is_none_not_prompt(monkeypatch):
    monkeypatch.setattr(remote_client.urllib.request, "urlopen",
                        lambda request, timeout: _Resp({"choices": [{"message": {"content": "sorry, no json"}}]}))
    pred, raw = remote_client.call_remote(MESSAGES, "https://a.endpoints.huggingface.cloud", token="t")
    assert pred is None and raw == "sorry, no json"
