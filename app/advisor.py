"""Retention advisor: explains a churn prediction and recommends actions with RAG + an LLM.

Flow for one customer:
  1. predict with the TensorFlow pipeline (never trust a score sent by the client)
  2. what-if drivers: real numbers for "why", computed by the model, not guessed by the LLM
  3. retrieve playbook chunks: hybrid search (embeddings + TF-IDF keywords), with a relevance floor
  4. LLM writes the explanation and actions, using only those facts and sources (JSON mode)
  5. guardrails check the output (schema, citations, lengths); any failure -> template fallback
  6. response cache (LRU + TTL) so repeated customers cost nothing
"""

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.llm import GeminiClient, LLMError
from app.pipeline import InferencePipeline
from app.schemas import ChurnRequest

logger = logging.getLogger("churn-api.advisor")

PROMPT_VERSION = "advisor-v1"  # part of the cache key: changing the prompt invalidates cached answers
NUMERIC = ("tenure_months", "monthly_charges", "total_charges", "support_tickets")
TYPICAL_CONTRACT = "month-to-month"  # the most common contract in the training data (55%)
VECTOR_WEIGHT = 0.7  # hybrid score = 0.7 * embedding similarity + 0.3 * keyword similarity
TOP_K = 3

SYSTEM_PROMPT = """You help a telecom retention agent decide what to do about one customer.
Rules:
- Use ONLY the FACTS and SOURCES given. Do not invent numbers, discounts, policies or customer details.
- Every action must come from one source and give that source's id in source_id. If no source fits, return no actions.
- Explain the prediction from the driver numbers. Do not claim certainty: it is a model score, not a fact.
- Never suggest telling the customer their churn score.
- Plain, short sentences for a non-technical agent."""

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "summary": {"type": "STRING", "description": "2 or 3 sentences: what the model predicts for this customer and why."},
        "key_drivers": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Up to 3 short reasons, each based on a driver number."},
        "actions": {
            "type": "ARRAY",
            "description": "Up to 3 recommended actions, each from one source. Empty if no source applies.",
            "items": {"type": "OBJECT", "properties": {"action": {"type": "STRING"}, "source_id": {"type": "STRING"}},
                      "required": ["action", "source_id"]},
        },
        "caveat": {"type": "STRING", "description": "One sentence: a limit of this advice or what to check before acting."},
    },
    "required": ["summary", "key_drivers", "actions", "caveat"],
}

LABELS = {"tenure_months": "Tenure", "monthly_charges": "Monthly charges", "total_charges": "Total charges",
          "support_tickets": "Support tickets", "contract_type": "Contract"}


def _median(ref: dict) -> float:
    """Training median from the drift bins: bin b covers [edges[b-1], edges[b]) (drift.py uses searchsorted
    side="right"), so the median is the lower edge of the first bin where the cumulative share reaches 50%."""
    b = int(np.searchsorted(np.cumsum(ref["proportions"]), 0.5))
    value = ref["edges"][max(b - 1, 0)]
    return int(value) if float(value).is_integer() else round(value, 2)


def _fmt(feature: str, value) -> str:
    if feature == "tenure_months":
        return f"{value} months"
    if feature in ("monthly_charges", "total_charges"):
        return f"{float(value):,.2f}"
    return str(value)


class KnowledgeIndex:
    """The playbook chunks with their embeddings (from build_knowledge.py) plus a TF-IDF index built at startup."""

    def __init__(self, data: dict):
        self.chunks = data["chunks"]
        self.embedding_model, self.dims, self.version = data["embedding_model"], data["dims"], data.get("built_utc", "")
        self.vectors = np.array([c["embedding"] for c in self.chunks], dtype=np.float32)
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.tfidf_matrix = self.tfidf.fit_transform([f"{c['title']}. {c['text']}" for c in self.chunks])

    @classmethod
    def load(cls, path: Path) -> "KnowledgeIndex":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def search(self, query: str, query_vector: list[float] | None, k: int = TOP_K) -> tuple[list[dict], str]:
        """Returns (top chunks with scores, mode). Without a query vector it degrades to keyword search."""
        keyword = (self.tfidf_matrix @ self.tfidf.transform([query]).T).toarray().ravel()  # TF-IDF rows are unit length: dot = cosine
        if query_vector is not None:
            q = np.asarray(query_vector, dtype=np.float32)
            vector = self.vectors @ (q / np.linalg.norm(q))
            scores, mode = VECTOR_WEIGHT * vector + (1 - VECTOR_WEIGHT) * keyword, "hybrid"
        else:
            scores, mode = keyword, "keyword"
        top = np.argsort(-scores)[:k]
        return [{**{f: self.chunks[i][f] for f in ("id", "doc", "title", "text")}, "score": round(float(scores[i]), 3)} for i in top], mode


class Advisor:
    def __init__(self, pipeline: InferencePipeline, index: KnowledgeIndex, client: GeminiClient | None,
                 min_score: dict | None = None, cache_size: int = 256, cache_ttl: float = 3600.0):
        self.pipeline, self.index, self.client = pipeline, index, client
        # Relevance floor per mode, set from measured scores: relevant policies scored 0.54-0.63 hybrid /
        # 0.10-0.22 keyword; unrelated ones 0.49-0.52 / 0.02-0.06. Hybrid scores run higher (embedding part).
        self.min_score = min_score or {"hybrid": 0.50, "keyword": 0.08}
        self.typical = {f: _median(pipeline.training_stats["features"][f]) for f in NUMERIC}
        self.typical["contract_type"] = TYPICAL_CONTRACT
        self.cache_size, self.cache_ttl = cache_size, cache_ttl
        self._cache: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self._lock = threading.Lock()
        self.stats = {"requests": 0, "cache_hits": 0, "llm_calls": 0, "llm_errors": 0, "fallbacks": 0,
                      "guardrail_drops": 0, "tokens_in": 0, "tokens_out": 0, "last_error": None}
        self._latencies: deque = deque(maxlen=200)

    # ---- 2. why: what-if drivers ---------------------------------------------------------------
    def drivers(self, req: ChurnRequest, probability: float) -> list[dict]:
        """For each feature: how much the churn probability changes if only that feature were typical.
        shortcut: one feature at a time, ignoring that tenure and total charges move together; fine as an explanation, not a causal claim."""
        out = []
        for feature, typical in self.typical.items():
            value = getattr(req, feature)
            if value == typical:
                continue
            p_typical = self.pipeline.infer(self.pipeline.preprocess(req.model_copy(update={feature: typical})))
            impact = round((probability - p_typical) * 100, 1)  # percentage points; positive = raises churn risk
            if abs(impact) >= 1:
                out.append({"feature": feature, "label": LABELS[feature], "value": _fmt(feature, value),
                            "typical": _fmt(feature, typical), "impact_points": impact})
        return sorted(out, key=lambda d: -abs(d["impact_points"]))

    # ---- 3. retrieval ----------------------------------------------------------------------------
    def _query_text(self, req: ChurnRequest, pred: dict, drivers: list[dict]) -> str:
        """The retrieval query, in words, built only from features that differ from a typical customer.
        Listing every field made a customer with 0 tickets match the support-escalation policy."""
        outlook = "likely to churn" if pred["prediction"] == "Churn" else "likely to stay"
        parts = [f"Customer {outlook}, {pred['risk_level'].lower()} churn risk."]
        for d in drivers:
            f = d["feature"]
            if f == "contract_type":
                phrase = f"{req.contract_type} contract"
            else:
                value = getattr(req, f)
                higher = value > self.typical[f]
                phrase = {"tenure_months": ("long-standing customer" if higher else
                                            "new customer, short tenure" if value < 12 else "shorter tenure than typical"),
                          "monthly_charges": ("high monthly price" if higher else "low monthly price"),
                          "total_charges": ("high total spend" if higher else "low total spend"),
                          "support_tickets": ("many support tickets, repeated service problems" if value >= 3 else
                                              "more support tickets than typical" if higher else "few support tickets")}[f]
            parts.append(f"{phrase} ({'raises' if d['impact_points'] > 0 else 'lowers'} churn risk).")
        # The contract is always stated: policies are keyed on it, and month-to-month (the typical value,
        # so never a driver) was missing from the query, which hid the contract-upgrade policy (found by the RAG eval).
        if not any(d["feature"] == "contract_type" for d in drivers):
            parts.append(f"{req.contract_type} contract.")
        return " ".join(parts)

    def retrieve(self, query: str) -> tuple[list[dict], str]:
        vector = None
        if self.client is not None:
            try:
                vector = self.client.embed([query], self.index.embedding_model, "RETRIEVAL_QUERY", self.index.dims)[0]
            except LLMError as e:  # embedding down: keep going with keyword search only
                self._error(f"embedding: {e}")
        chunks, mode = self.index.search(query, vector)
        return [c for c in chunks if c["score"] >= self.min_score[mode]], mode

    # ---- 4/5. generation + guardrails --------------------------------------------------------------
    def _prompt(self, req: ChurnRequest, pred: dict, drivers: list[dict], sources: list[dict]) -> str:
        facts = [f"Prediction: {pred['prediction']} (churn probability {pred['churn_probability']:.1%}, cut-off {pred['threshold']:.0%}, {pred['risk_level']} risk).",
                 "Customer: " + "; ".join(f"{LABELS[f]} {_fmt(f, getattr(req, f))}" for f in LABELS) + "."]
        facts += [f"Driver: {d['label']} {d['value']} (typical {d['typical']}) changes churn probability by {d['impact_points']:+.1f} points."
                  for d in drivers] or ["Driver: no feature differs much from a typical customer."]
        src = [f"[{s['id']}] {s['title']}: {s['text']}" for s in sources] or ["(no relevant playbook source found)"]
        return "FACTS\n" + "\n".join(facts) + "\n\nSOURCES\n" + "\n".join(src)

    def _check(self, raw: dict, sources: list[dict]) -> dict:
        """Output guardrails. Raises ValueError on anything unusable; silently drops actions citing unknown sources."""
        summary = raw.get("summary")
        if not isinstance(summary, str) or not summary.strip() or len(summary) > 900:
            raise ValueError("bad summary")
        titles = {s["id"]: s["title"] for s in sources}
        actions = []
        for a in raw.get("actions") or []:
            if isinstance(a, dict) and a.get("source_id") in titles and isinstance(a.get("action"), str) and a["action"].strip():
                actions.append({"action": a["action"].strip()[:400], "source_id": a["source_id"], "source_title": titles[a["source_id"]]})
            else:
                with self._lock:
                    self.stats["guardrail_drops"] += 1  # an action without a real citation is not shown
        drivers = [d.strip()[:200] for d in raw.get("key_drivers") or [] if isinstance(d, str) and d.strip()][:3]
        caveat = raw.get("caveat") if isinstance(raw.get("caveat"), str) else ""
        return {"summary": summary.strip(), "key_drivers": drivers, "actions": actions[:3], "caveat": caveat.strip()[:400]}

    def _fallback(self, pred: dict, drivers: list[dict], sources: list[dict], reason: str) -> dict:
        """Deterministic answer without the LLM, built from the same facts and sources."""
        outlook = "likely to churn" if pred["prediction"] == "Churn" else "likely to stay"
        top = ", ".join(f"{d['label'].lower()} {d['value']} ({d['impact_points']:+.1f} points)" for d in drivers[:3])
        summary = f"The model rates this customer {outlook}: churn probability {pred['churn_probability']:.1%} against a {pred['threshold']:.0%} cut-off ({pred['risk_level']} risk)."
        if top:
            summary += f" Biggest factors compared with a typical customer: {top}."
        actions = [{"action": f"Follow the playbook section “{s['title']}”.", "source_id": s["id"], "source_title": s["title"]} for s in sources]
        return {"summary": summary, "key_drivers": [f"{d['label']} {d['value']}: {d['impact_points']:+.1f} points" for d in drivers[:3]],
                "actions": actions, "caveat": f"Written without the LLM ({reason}); based only on the model's numbers and the retrieved playbook sections."}

    # ---- the whole flow ------------------------------------------------------------------------------
    def advise(self, req: ChurnRequest) -> dict:
        started = time.perf_counter()
        with self._lock:
            self.stats["requests"] += 1
        key = self._cache_key(req)
        hit = self._cache_get(key)
        if hit is not None:
            with self._lock:
                self.stats["cache_hits"] += 1
            return {**hit, "meta": {**hit["meta"], "cached": True, "latency_ms": round((time.perf_counter() - started) * 1000, 1)}}

        result = self.pipeline.predict(req)
        pred = {"prediction": result.prediction, "churn_probability": result.churn_probability,
                "risk_level": result.risk_level, "threshold": self.pipeline.threshold}
        drivers = self.drivers(req, result.churn_probability)
        sources, retrieval = self.retrieve(self._query_text(req, pred, drivers))
        meta = {"mode": "llm", "reason": None, "model": self.client.model if self.client else None, "cached": False,
                "retrieval": retrieval, "prompt_version": PROMPT_VERSION, "tokens": None}

        if self.client is None:
            advice, meta["mode"], meta["reason"] = self._fallback(pred, drivers, sources, "LLM not configured"), "fallback", "not_configured"
        else:
            t0 = time.perf_counter()
            try:
                raw, tokens = self.client.generate_json(SYSTEM_PROMPT, self._prompt(req, pred, drivers, sources), RESPONSE_SCHEMA)
                with self._lock:
                    self.stats["llm_calls"] += 1
                    self.stats["tokens_in"] += tokens["input"]
                    self.stats["tokens_out"] += tokens["output"]
                    self._latencies.append((time.perf_counter() - t0) * 1000)
                advice, meta["tokens"] = self._check(raw, sources), tokens
            except LLMError as e:
                self._error(f"generate: {e}")
                advice, meta["mode"], meta["reason"] = self._fallback(pred, drivers, sources, "LLM unavailable"), "fallback", "llm_error"
            except ValueError as e:
                self._error(f"guardrail: {e}")
                advice, meta["mode"], meta["reason"] = self._fallback(pred, drivers, sources, "LLM answer failed checks"), "fallback", "invalid_output"
        if meta["mode"] == "fallback":
            with self._lock:
                self.stats["fallbacks"] += 1

        response = {"prediction": pred, "drivers": drivers, "sources": sources, "advice": advice, "meta": meta}
        if meta["mode"] == "llm":  # only cache good answers, so a temporary outage is not remembered
            self._cache_put(key, response)
        response["meta"] = {**meta, "latency_ms": round((time.perf_counter() - started) * 1000, 1)}
        return response

    # ---- 6. cache and metrics -------------------------------------------------------------------------
    def _cache_key(self, req: ChurnRequest) -> str:
        parts = [json.dumps(req.model_dump(), sort_keys=True), PROMPT_VERSION, self.client.model if self.client else "", self.index.version]
        return hashlib.sha256("|".join(parts).encode()).hexdigest()

    def _cache_get(self, key: str) -> dict | None:
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            stored_at, value = entry
            if time.monotonic() - stored_at > self.cache_ttl:  # TTL: expired answers are dropped
                del self._cache[key]
                return None
            self._cache.move_to_end(key)  # LRU: mark as recently used
            return value

    def _cache_put(self, key: str, value: dict) -> None:
        with self._lock:
            self._cache[key] = (time.monotonic(), value)
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)  # evict the least recently used

    def _error(self, message: str) -> None:
        logger.warning("advisor: %s", message)
        with self._lock:
            self.stats["llm_errors"] += 1
            self.stats["last_error"] = message

    def metrics(self) -> dict:
        with self._lock:
            s, lat = dict(self.stats), sorted(self._latencies)
        pct = lambda q: round(lat[min(len(lat) - 1, int(q * len(lat)))], 1) if lat else None  # noqa: E731
        return {"configured": self.client is not None, "model": self.client.model if self.client else None,
                "embedding_model": self.index.embedding_model, "chunks": len(self.index.chunks), **s,
                "retries": self.client.retries if self.client else 0,
                "cache_hit_rate": round(s["cache_hits"] / s["requests"], 3) if s["requests"] else None,
                "llm_latency_ms_p50": pct(0.5), "llm_latency_ms_p95": pct(0.95), "cache_entries": len(self._cache)}
