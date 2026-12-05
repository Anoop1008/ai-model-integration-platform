"""Evaluate the retention advisor's RAG on a fixed test set (evaluation/rag_cases.json).

Two questions, as RAG should be judged:
1. Retrieval quality: does the advisor fetch the policies a human marked as relevant?
   Measured for hybrid search (real Gemini embeddings) and keyword-only search (the offline fallback):
   Hit@3 (at least one relevant policy served), Recall@3 (share of relevant policies served),
   Precision@3 (share of served policies that are relevant), MRR (1 / rank of the first relevant one).
2. Answer quality, with the real LLM: every action must cite a served policy (citation validity),
   actions should come from relevant policies (action relevance), and every number in the answer must
   appear in the facts or the sources (grounding: a number found nowhere is a likely hallucination).

Run (needs GEMINI_API_KEY in the environment or .env):  python evaluation/evaluate_rag.py
Writes evaluation/results/rag_eval.json.
"""

import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.advisor import Advisor, KnowledgeIndex  # noqa: E402
from app.llm import GeminiClient  # noqa: E402
from app.pipeline import InferencePipeline  # noqa: E402
from app.schemas import ChurnRequest  # noqa: E402
from build_knowledge import api_key  # noqa: E402

CASES = Path(__file__).parent / "rag_cases.json"
OUT = Path(__file__).parent / "results" / "rag_eval.json"
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in NUMBER.findall(text)}


def retrieval_scores(served: list[str], expected: set[str]) -> dict:
    hits = [i for i, doc in enumerate(served) if doc in expected]
    return {
        "hit": bool(hits),
        "recall": len(expected & set(served)) / len(expected),
        "precision": len(hits) / len(served) if served else 0.0,
        "rr": 1 / (hits[0] + 1) if hits else 0.0,
    }


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    return {"hit_at_3": round(sum(r["hit"] for r in rows) / n, 3), "recall_at_3": round(sum(r["recall"] for r in rows) / n, 3),
            "precision_at_3": round(sum(r["precision"] for r in rows) / n, 3), "mrr": round(sum(r["rr"] for r in rows) / n, 3)}


def evaluate_retrieval(advisor: Advisor, cases: list[dict]) -> tuple[dict, list[dict]]:
    """Runs the advisor's own retrieval (query construction + search + relevance floor), as users get it."""
    per_case = []
    for c in cases:
        req = ChurnRequest(**c["customer"])
        r = advisor.pipeline.predict(req)
        pred = {"prediction": r.prediction, "risk_level": r.risk_level}
        sources, mode = advisor.retrieve(advisor._query_text(req, pred, advisor.drivers(req, r.churn_probability)))
        served = [s["id"] for s in sources]
        per_case.append({"name": c["name"], "mode": mode, "served": served, "expected": c["expected"],
                         **retrieval_scores(served, set(c["expected"]))})
    return summarise(per_case), per_case


def evaluate_answers(advisor: Advisor, cases: list[dict], pause: float) -> tuple[dict, list[dict]]:
    per_case = []
    for i, c in enumerate(cases):
        if i:
            time.sleep(pause)  # stay well under the free tier's requests-per-minute limit
        req = ChurnRequest(**c["customer"])
        drops_before = advisor.stats["guardrail_drops"]
        out = advisor.advise(req)
        a = out["advice"]
        allowed_text = advisor._prompt(req, out["prediction"], out["drivers"], out["sources"])
        allowed = numbers(allowed_text)
        answer_text = " ".join([a["summary"], *a["key_drivers"], *(x["action"] for x in a["actions"]), a["caveat"]])
        # A number is grounded if it appears in the facts or sources (allowing 0.862 -> 86.2 for percentages).
        unsupported = sorted(n for n in numbers(answer_text)
                             if not any(abs(n - v) < 0.051 or abs(n - v * 100) < 0.051 for v in allowed))
        cited = [x["source_id"] for x in a["actions"]]
        dropped = advisor.stats["guardrail_drops"] - drops_before  # actions removed for citing a non-served source
        per_case.append({
            "name": c["name"], "mode": out["meta"]["mode"], "reason": out["meta"]["reason"],
            "actions": len(cited), "dropped_by_guardrail": dropped,
            "relevant_actions": sum(s in c["expected"] for s in cited),
            "unsupported_numbers": unsupported, "tokens": out["meta"]["tokens"], "latency_ms": out["meta"]["latency_ms"],
            "summary": a["summary"],
        })
    llm = [r for r in per_case if r["mode"] == "llm"]
    total_actions = sum(r["actions"] for r in llm)
    proposed = total_actions + sum(r["dropped_by_guardrail"] for r in llm)
    return {
        "cases": len(per_case), "llm_answers": len(llm), "fallbacks": len(per_case) - len(llm),
        "citation_validity": round(total_actions / proposed, 3) if proposed else None,
        "action_relevance": round(sum(r["relevant_actions"] for r in llm) / total_actions, 3) if total_actions else None,
        "answers_fully_grounded": round(sum(not r["unsupported_numbers"] for r in llm) / len(llm), 3) if llm else None,
        "avg_latency_ms": round(sum(r["latency_ms"] for r in llm) / len(llm), 1) if llm else None,
        "avg_tokens_in": round(sum(r["tokens"]["input"] for r in llm) / len(llm)) if llm else None,
        "avg_tokens_out": round(sum(r["tokens"]["output"] for r in llm) / len(llm)) if llm else None,
    }, per_case


def main() -> None:
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    pipeline = InferencePipeline.load()
    index = KnowledgeIndex.load(ROOT / "artifacts" / "knowledge_index.json")
    client = GeminiClient(api_key(), model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"))

    keyword_summary, keyword_cases = evaluate_retrieval(Advisor(pipeline, index, None), cases)
    hybrid_summary, hybrid_cases = evaluate_retrieval(Advisor(pipeline, index, client), cases)
    answer_summary, answer_cases = evaluate_answers(Advisor(pipeline, index, client), cases, pause=4.0)

    result = {
        "test_set": "evaluation/rag_cases.json", "cases": len(cases), "model": client.model, "embedding_model": index.embedding_model,
        "retrieval": {"hybrid": hybrid_summary, "keyword_only": keyword_summary},
        "answers": answer_summary,
        "per_case": {"retrieval_hybrid": hybrid_cases, "retrieval_keyword": keyword_cases, "answers": answer_cases},
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("retrieval", "answers")}, indent=2))


if __name__ == "__main__":
    main()
