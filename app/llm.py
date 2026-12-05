"""Minimal Google Gemini REST client: JSON generation and embeddings.

Plain httpx instead of the Google SDK: two endpoints are all we need, and every
reliability rule (timeout, retry, backoff) is visible here.
"""

import json
import random
import time

import httpx

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models/"
RETRY_STATUS = {429, 500, 502, 503, 504}  # transient: rate limited or server trouble. 4xx otherwise = our bug, no retry.


class LLMError(Exception):
    """Any failure talking to the LLM. Callers fall back instead of failing the request."""


class GeminiClient:
    def __init__(self, api_key: str, model: str, thinking_level: str | None = "minimal", timeout: float = 12.0,
                 max_retries: int = 2, http: httpx.Client | None = None, sleep=time.sleep):
        self.model = model
        self.thinking_level = thinking_level
        self.max_retries = max_retries
        self.retries = 0  # total retries made, for /metrics/llm
        self._sleep = sleep
        # The key travels only in this header; it is never logged or put in an error message.
        self._http = http or httpx.Client(timeout=timeout, headers={"x-goog-api-key": api_key})

    def _post(self, path: str, body: dict) -> dict:
        for attempt in range(self.max_retries + 1):
            try:
                r = self._http.post(BASE_URL + path, json=body)
            except httpx.TimeoutException:
                error, retry_after = "timeout", None
            except httpx.TransportError as e:
                error, retry_after = f"network error ({type(e).__name__})", None
            else:
                if r.status_code == 200:
                    return r.json()
                if r.status_code not in RETRY_STATUS:
                    raise LLMError(f"HTTP {r.status_code}")
                error, retry_after = f"HTTP {r.status_code}", r.headers.get("retry-after")
            if attempt == self.max_retries:
                raise LLMError(error)
            # Exponential backoff with jitter (0.5 s, 1 s, ...), honouring Retry-After, capped at 4 s so
            # a request never hangs; jitter stops many clients retrying at the same instant.
            delay = float(retry_after) if retry_after and retry_after.isdigit() else 0.5 * 2 ** attempt + random.uniform(0, 0.25)
            self.retries += 1
            self._sleep(min(delay, 4.0))
        raise LLMError("unreachable")

    def generate_json(self, system: str, prompt: str, schema: dict, temperature: float = 0.2, max_tokens: int = 700) -> tuple[dict, dict]:
        """Returns (parsed JSON, token usage). Gemini's JSON mode constrains the output to `schema`."""
        config = {"temperature": temperature, "maxOutputTokens": max_tokens,
                  "responseMimeType": "application/json", "responseSchema": schema}
        if self.thinking_level:
            config["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        data = self._post(f"{self.model}:generateContent", {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": config,
        })
        try:
            candidate = data["candidates"][0]
            if candidate.get("finishReason") != "STOP":  # e.g. MAX_TOKENS or SAFETY: the JSON may be cut off
                raise LLMError(f"finish reason {candidate.get('finishReason')}")
            text = "".join(p.get("text", "") for p in candidate["content"]["parts"])
            parsed = json.loads(text)
        except (KeyError, IndexError, json.JSONDecodeError) as e:
            raise LLMError(f"unreadable response ({type(e).__name__})") from e
        usage = data.get("usageMetadata", {})
        return parsed, {"input": usage.get("promptTokenCount", 0), "output": usage.get("candidatesTokenCount", 0)}

    def generate_with_tools(self, system: str, contents: list[dict], tools: list[dict], max_tokens: int = 600) -> tuple[dict, dict]:
        """One step of an agent loop. Returns (the model's message, token usage).
        The message goes back into `contents` UNCHANGED: Gemini 3 attaches a thoughtSignature to each
        part that must be returned with the history, or the next call is rejected."""
        config = {"temperature": 0, "maxOutputTokens": max_tokens}
        if self.thinking_level:
            config["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        data = self._post(f"{self.model}:generateContent", {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
            "tools": [{"functionDeclarations": tools}],
            "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},  # the model decides: call a tool or answer
            "generationConfig": config,
        })
        try:
            candidate = data["candidates"][0]
            if candidate.get("finishReason") != "STOP":
                raise LLMError(f"finish reason {candidate.get('finishReason')}")
            message = candidate["content"]
            message["parts"]  # noqa: B018 (must exist)
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unreadable response ({type(e).__name__})") from e
        usage = data.get("usageMetadata", {})
        return message, {"input": usage.get("promptTokenCount", 0), "output": usage.get("candidatesTokenCount", 0)}

    def embed(self, texts: list[str], model: str, task: str, dims: int) -> list[list[float]]:
        """Embeds a batch of texts in one call. task: RETRIEVAL_DOCUMENT for the playbook, RETRIEVAL_QUERY for questions."""
        data = self._post(f"{model}:batchEmbedContents", {"requests": [
            {"model": f"models/{model}", "content": {"parts": [{"text": t}]}, "taskType": task, "outputDimensionality": dims}
            for t in texts
        ]})
        try:
            return [e["values"] for e in data["embeddings"]]
        except (KeyError, TypeError) as e:
            raise LLMError("unreadable embedding response") from e

    def close(self) -> None:
        self._http.close()
