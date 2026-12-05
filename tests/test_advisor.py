"""Retention advisor: drivers, retrieval, LLM path, guardrails, fallback, cache, and the Gemini client's retries.
No network: a fake client stands in for Gemini, and httpx.MockTransport for the HTTP layer."""

import httpx
import pytest

from app.advisor import Advisor
from app.llm import GeminiClient, LLMError
from app.schemas import ChurnRequest
from tests.conftest import VALID

LOYAL = {"tenure_months": 60, "monthly_charges": 45.0, "total_charges": 2700.0, "support_tickets": 0, "contract_type": "two-year"}


class FakeClient:
    """Stands in for GeminiClient. `answer` is returned (or raised) by generate_json."""

    model = "fake-model"
    retries = 0

    def __init__(self, answer=None, embed_error=False):
        self.answer, self.embed_error, self.calls = answer, embed_error, 0

    def embed(self, texts, model, task, dims):
        if self.embed_error:
            raise LLMError("embedding down")
        return [[1.0] * dims for _ in texts]  # any vector works; ranking is then decided by keywords + this constant

    def generate_json(self, system, prompt, schema):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer, {"input": 100, "output": 50}


@pytest.fixture
def advisor_with(client):
    """Fresh Advisor on the app's pipeline and index, with the given fake client."""
    def make(fake, **kw):
        base = client.app.state.advisor
        return Advisor(base.pipeline, base.index, fake, **kw)
    return make


def good_answer(source_ids):
    return {"summary": "High risk, mainly because of short tenure.", "key_drivers": ["Tenure 5 months: +14 points"],
            "actions": [{"action": f"Do what {s} says.", "source_id": s} for s in source_ids], "caveat": "A model score, not a fact."}


def test_drivers_point_the_right_way(advisor_with):
    adv = advisor_with(None)
    risky, loyal = ChurnRequest(**VALID), ChurnRequest(**LOYAL)
    d = {x["feature"]: x["impact_points"] for x in adv.drivers(risky, adv.pipeline.predict(risky).churn_probability)}
    assert d["tenure_months"] > 0 and d["support_tickets"] > 0  # short tenure and many tickets raise risk
    d = {x["feature"]: x["impact_points"] for x in adv.drivers(loyal, adv.pipeline.predict(loyal).churn_probability)}
    assert d["contract_type"] < 0  # a two-year contract lowers risk vs the typical month-to-month


def test_keyword_retrieval_finds_the_right_policies(advisor_with):
    adv = advisor_with(None)  # no client -> keyword-only search
    sources, mode = adv.retrieve("Customer likely to churn. many support tickets, repeated service problems. new customer, short tenure.")
    assert mode == "keyword"
    assert {"support-escalation", "new-customer-onboarding"} <= {s["id"] for s in sources}


def test_llm_answer_is_used_and_cited(advisor_with):
    fake = FakeClient()
    adv = advisor_with(fake)
    req = ChurnRequest(**VALID)
    sources, _ = adv.retrieve(adv._query_text(req, {"prediction": "Churn", "risk_level": "High"}, adv.drivers(req, 0.86)))
    fake.answer = good_answer([s["id"] for s in sources])
    r = adv.advise(req)
    assert r["meta"]["mode"] == "llm" and r["meta"]["retrieval"] == "hybrid"
    assert {a["source_id"] for a in r["advice"]["actions"]} <= {s["id"] for s in r["sources"]}


def test_guardrail_drops_actions_with_made_up_citations(advisor_with):
    adv = advisor_with(FakeClient(good_answer(["refund-everyone-policy"])))
    r = adv.advise(ChurnRequest(**VALID))
    assert r["meta"]["mode"] == "llm" and r["advice"]["actions"] == []
    assert adv.metrics()["guardrail_drops"] == 1


@pytest.mark.parametrize("answer, reason", [
    ({"key_drivers": [], "actions": [], "caveat": ""}, "invalid_output"),  # no summary
    (LLMError("HTTP 503"), "llm_error"),
])
def test_bad_or_failed_llm_falls_back(advisor_with, answer, reason):
    adv = advisor_with(FakeClient(answer))
    r = adv.advise(ChurnRequest(**VALID))
    assert r["meta"]["mode"] == "fallback" and r["meta"]["reason"] == reason
    assert "86.2%" in r["advice"]["summary"]  # the fallback still explains, from the real numbers


def test_no_api_key_means_fallback(advisor_with):
    r = advisor_with(None).advise(ChurnRequest(**VALID))
    assert r["meta"]["mode"] == "fallback" and r["meta"]["reason"] == "not_configured"


def test_embedding_failure_degrades_to_keyword_search(advisor_with):
    fake = FakeClient(good_answer([]), embed_error=True)
    r = advisor_with(fake).advise(ChurnRequest(**VALID))
    assert r["meta"]["retrieval"] == "keyword" and r["meta"]["mode"] == "llm"


def test_cache_hit_skips_the_llm_and_failures_are_not_cached(advisor_with):
    fake = FakeClient(good_answer([]))
    adv = advisor_with(fake)
    first, second = adv.advise(ChurnRequest(**VALID)), adv.advise(ChurnRequest(**VALID))
    assert (first["meta"]["cached"], second["meta"]["cached"], fake.calls) == (False, True, 1)
    failing = FakeClient(LLMError("timeout"))
    adv = advisor_with(failing)
    adv.advise(ChurnRequest(**VALID)), adv.advise(ChurnRequest(**VALID))
    assert failing.calls == 2  # a fallback is never cached, so the next request tries the LLM again


def test_cache_evicts_least_recently_used(advisor_with):
    adv = advisor_with(FakeClient(good_answer([])), cache_size=1)
    adv.advise(ChurnRequest(**VALID))
    adv.advise(ChurnRequest(**LOYAL))  # evicts VALID
    assert adv.advise(ChurnRequest(**VALID))["meta"]["cached"] is False


def test_advisor_endpoint_and_metrics(client):
    r = client.post("/advisor", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["meta"]["mode"] == "fallback"  # tests run without GEMINI_API_KEY
    assert body["prediction"]["prediction"] == "Churn" and body["sources"]
    assert client.post("/advisor", json={**VALID, "tenure_months": -1}).status_code == 422
    m = client.get("/metrics/llm").json()
    assert m["configured"] is False and m["requests"] >= 1 and m["chunks"] == 8


def test_advisor_has_its_own_rate_limit(client):
    from app.security import RateLimiter

    original, client.app.state.advisor_limiter = client.app.state.advisor_limiter, RateLimiter(1)
    try:
        assert [client.post("/advisor", json=VALID).status_code for _ in range(2)] == [200, 429]
        assert client.post("/predict/churn", json=VALID).status_code == 200  # predictions have their own budget
    finally:
        client.app.state.advisor_limiter = original


def _client(handler):
    return GeminiClient("test-key", "m", http=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda s: None)


OK_BODY = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"summary": "hi"}'}]}}],
           "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2}}


def test_gemini_client_retries_transient_errors():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503) if len(calls) == 1 else httpx.Response(200, json=OK_BODY)

    c = _client(handler)
    assert c.generate_json("s", "p", {}) == ({"summary": "hi"}, {"input": 3, "output": 2})
    assert (len(calls), c.retries) == (2, 1)


def test_gemini_client_does_not_retry_client_errors_and_gives_up_on_timeouts():
    c = _client(lambda r: httpx.Response(400))
    with pytest.raises(LLMError, match="HTTP 400"):
        c.generate_json("s", "p", {})
    assert c.retries == 0

    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    c = _client(timeout)
    with pytest.raises(LLMError, match="timeout"):
        c.generate_json("s", "p", {})
    assert c.retries == 2  # max_retries, then give up


def test_gemini_client_rejects_cut_off_output():
    body = {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": '{"summ'}]}}]}
    with pytest.raises(LLMError, match="MAX_TOKENS"):
        _client(lambda r: httpx.Response(200, json=body)).generate_json("s", "p", {})


def test_rag_retrieval_on_fixed_test_set_does_not_regress(advisor_with):
    """Offline (keyword) retrieval on the labelled RAG test set must stay at its measured level
    (evaluation/results/rag_eval.json: Hit@3 1.0, Recall@3 0.708). Hybrid search is evaluated with the
    real embeddings by evaluation/evaluate_rag.py; it needs the API, so it is not run in tests."""
    import json
    from pathlib import Path

    from evaluation.evaluate_rag import evaluate_retrieval

    cases = json.loads((Path(__file__).parent.parent / "evaluation" / "rag_cases.json").read_text(encoding="utf-8"))["cases"]
    summary, per_case = evaluate_retrieval(advisor_with(None), cases)
    assert {c["mode"] for c in per_case} == {"keyword"}
    assert summary["hit_at_3"] == 1.0 and summary["recall_at_3"] >= 0.70
