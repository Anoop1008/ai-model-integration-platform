"""Offline RAG indexing: chunk the retention playbook and embed each chunk with Gemini.

Writes artifacts/knowledge_index.json. Like train.py it runs once, offline; the server only
loads the result, so it can start (and answer, in keyword mode) even when Gemini is down.

Run (needs GEMINI_API_KEY in the environment or in .env):  python build_knowledge.py
"""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.llm import GeminiClient

ROOT = Path(__file__).resolve().parent
KNOWLEDGE = ROOT / "app" / "knowledge"
OUT = ROOT / "artifacts" / "knowledge_index.json"
EMBED_MODEL = "gemini-embedding-2"
DIMS = 768  # Matryoshka-style truncation: 4x smaller than the full 3,072 with little quality loss


def chunk(path: Path) -> list[dict]:
    """One chunk per policy document. Chunk size is a trade-off: per-section chunks (tried first) split
    "who qualifies" from "the actions", so retrieval returned eligibility text without the action.
    Each policy is ~100-150 words, small enough to be one chunk. Sections stay readable inside it."""
    text = path.read_text(encoding="utf-8")
    title = text.splitlines()[0].lstrip("# ").strip()
    sections = []
    for section in re.split(r"^## ", text, flags=re.M)[1:]:
        heading, _, body = section.partition("\n")
        sections.append(f"{heading.strip()}: {' '.join(body.split())}")
    return [{"id": path.stem, "doc": path.stem, "title": title, "text": " ".join(sections)}]


def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key and (ROOT / ".env").exists():  # convenience for local runs; .env is git-ignored
        m = re.search(r'^\s*GEMINI_API_KEY\s*=\s*["\']?([^"\'\r\n]+)', (ROOT / ".env").read_text(encoding="utf-8-sig"), re.M)
        key = m.group(1).strip() if m else None
    if not key:
        raise SystemExit("GEMINI_API_KEY not set")
    return key


def main() -> None:
    chunks = [c for p in sorted(KNOWLEDGE.glob("*.md")) for c in chunk(p)]
    client = GeminiClient(api_key(), model="unused")
    vectors = np.array(client.embed([f"{c['title']}. {c['text']}" for c in chunks], EMBED_MODEL, "RETRIEVAL_DOCUMENT", DIMS))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)  # unit length: cosine similarity becomes a dot product
    for c, v in zip(chunks, vectors):
        c["embedding"] = [round(float(x), 6) for x in v]
    OUT.write_text(json.dumps({"embedding_model": EMBED_MODEL, "dims": DIMS, "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "chunks": chunks}), encoding="utf-8")
    print(f"{len(chunks)} chunks from {len({c['doc'] for c in chunks})} documents, {DIMS}-dim embeddings -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
