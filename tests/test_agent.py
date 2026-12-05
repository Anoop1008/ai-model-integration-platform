"""Analyst agent: the loop, tools, guardrails and limits. A scripted fake LLM plays each scenario (no network)."""

import pytest

from app.agent import MAX_STEPS, Analyst
from app.llm import LLMError
from tests.conftest import VALID


def call(name, args=None, id_="c1"):
    return {"role": "model", "parts": [{"functionCall": {"name": name, "args": args or {}, "id": id_}, "thoughtSignature": "sig"}]}


def text(t):
    return {"role": "model", "parts": [{"text": t}]}


class ScriptedClient:
    """Returns the scripted messages in order and records what it was sent."""

    model = "fake-model"
    retries = 0

    def __init__(self, *script):
        self.script, self.sent = list(script), []

    def generate_with_tools(self, system, contents, tools):
        self.sent.append([dict(c) for c in contents])
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step, {"input": 100, "output": 20}


@pytest.fixture
def analyst_with(client):
    def make(fake):
        return Analyst(client.app.state.pipeline, client.app.state.store, fake)
    return make


def test_direct_answer_uses_no_tools(analyst_with):
    r = analyst_with(ScriptedClient(text("I can only help with this churn service."))).ask("Write me a poem")
    assert (r["mode"], r["tool_calls"], r["steps"]) == ("agent", 0, [])


def test_tool_then_answer_and_history_is_kept_intact(analyst_with, client):
    client.post("/predict/churn", json=VALID)  # one stored prediction for the summary tool
    fake = ScriptedClient(call("get_prediction_summary"), text("1 prediction so far, 100% predicted to churn."))
    r = analyst_with(fake).ask("How many predictions so far?")
    assert r["mode"] == "agent" and r["tool_calls"] == 1
    assert r["steps"][0]["tool"] == "get_prediction_summary" and r["steps"][0]["result"]["total"] == 1
    second_call = fake.sent[1]
    assert second_call[1]["parts"][0]["thoughtSignature"] == "sig"  # model message sent back unchanged
    assert second_call[2]["parts"][0]["functionResponse"]["id"] == "c1"  # tool result matched to its call


def test_predict_tool_validates_arguments_and_does_not_store(analyst_with, client):
    bad = {**VALID, "contract_type": "weekly"}
    fake = ScriptedClient(call("predict_customer", bad), call("predict_customer", VALID, "c2"), text("86.2%, likely to churn."))
    r = analyst_with(fake).ask("Score this customer")
    first, second = r["steps"]
    assert not first["ok"] and "contract_type" in first["result"]["error"]  # error returned to the model as data
    assert second["ok"] and second["result"]["prediction"] == "Churn"
    assert client.get("/metrics/summary").json()["total"] == 0  # a what-if is not written to the log


def test_unknown_tool_is_refused_not_run(analyst_with):
    fake = ScriptedClient(call("delete_all_predictions"), text("I cannot do that."))
    an = analyst_with(fake)
    r = an.ask("Delete everything")
    assert not r["steps"][0]["ok"] and "unknown tool" in r["steps"][0]["result"]["error"]
    assert an.metrics()["unknown_tools"] == 1


def test_step_limit_stops_the_loop(analyst_with):
    fake = ScriptedClient(*[call("get_input_drift", id_=f"c{i}") for i in range(MAX_STEPS)])
    r = analyst_with(fake).ask("Loop forever")
    assert (r["mode"], r["reason"], r["tool_calls"]) == ("fallback", "limit_reached", MAX_STEPS)


def test_llm_failure_and_missing_key_fall_back(analyst_with):
    r = analyst_with(ScriptedClient(LLMError("HTTP 503"))).ask("Is there drift?")
    assert (r["mode"], r["reason"]) == ("fallback", "llm_error")
    r = analyst_with(None).ask("Is there drift?")
    assert (r["mode"], r["reason"]) == ("fallback", "not_configured")


def test_drift_tool_reports_insufficient_data(analyst_with):
    fake = ScriptedClient(call("get_input_drift"), text("Not enough data yet."))
    r = analyst_with(fake).ask("Is there drift?")
    assert r["steps"][0]["result"]["status"] == "insufficient_data"


def test_endpoint_validates_input_and_has_its_own_rate_limit(client):
    assert client.post("/analyst/ask", json={"question": "x" * 301}).status_code == 422  # input guardrail
    assert client.post("/analyst/ask", json={"question": "   "}).status_code == 422
    r = client.post("/analyst/ask", json={"question": "Is there drift?"})
    assert r.status_code == 200 and r.json()["reason"] == "not_configured"  # tests run without a key

    from app.security import RateLimiter

    original, client.app.state.analyst_limiter = client.app.state.analyst_limiter, RateLimiter(1)
    try:
        assert [client.post("/analyst/ask", json={"question": "hi"}).status_code for _ in range(2)] == [200, 429]
    finally:
        client.app.state.analyst_limiter = original
    assert "analyst" in client.get("/metrics/llm").json()
