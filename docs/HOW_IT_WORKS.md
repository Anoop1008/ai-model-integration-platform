# How It Works

A plain-English walkthrough of this project, written so you can explain every part of it in an interview. All numbers come from real runs (see `PROGRESS.md` and `benchmarks/results/`).

## The one-sentence pitch

> A TensorFlow model that predicts whether a telecom customer will leave, served by a FastAPI service that loads the model once, keeps the server responsive under load, logs every prediction to SQL, watches for input drift, is protected by an API key and rate limiting, and runs in Docker on Render.

## Follow one request

When someone presses **Predict churn** on the web page:

1. **Browser** (`app/static/index.html` + `app.js`) sends `POST /predict/churn` with five fields as JSON.
2. **Security checks** (`app/security.py`): a per-IP rate limit (429 if exceeded), then the `X-API-Key` header if the server has `API_KEY` set (401 if missing or wrong).
3. **Validation** (`app/schemas.py`): Pydantic checks types and ranges. Bad input (e.g. tenure `-5`) stops here with HTTP 422 and a list of what is wrong. The model never sees it.
4. **Thread pool hand-off** (`app/main.py`): the handler passes the work to a worker thread with `run_in_threadpool`, so the server can keep answering other requests.
5. **Preprocess** (`app/pipeline.py`): the same fitted scikit-learn `ColumnTransformer` used in training scales the numbers and one-hot encodes the contract type. Output: 7 numbers.
6. **Infer**: the TensorFlow model turns those 7 numbers into a churn probability between 0 and 1.
7. **Postprocess**: probability becomes a readable answer: `Churn`/`Retain`, a confidence score, a risk level (Low under 0.3, Medium under 0.71, High otherwise; 0.71 is also the churn cut-off), latency, and model version.
8. **Log to SQL** (`app/store.py`): inputs and outputs are inserted as one row in SQLite, in the same worker thread. `/metrics/recent`, `/metrics/drift` and `/metrics/summary` are SQL queries over that table.
9. **Response**: JSON goes back; the page shows it.

## Every file, in one line each

| File | What it does | Why it exists |
|---|---|---|
| `train.py` | Makes 2,000 synthetic customers, trains the model, saves artifacts | Reproducible training (fixed seed 42) |
| `artifacts/churn_model.keras` | The trained TensorFlow model | Committed so Render does not retrain |
| `artifacts/preprocessor.joblib` | The fitted scaler + encoder | Serving must transform data exactly like training did |
| `artifacts/training_stats.json` | Training data distribution, metrics | Reference point for drift |
| `app/schemas.py` | Input/output contracts | Reject bad input before it reaches the model |
| `app/pipeline.py` | preprocess → infer → postprocess | Each step separate, so each can be tested and timed |
| `app/drift.py` | PSI drift calculation | Basic warning when live inputs stop looking like training data |
| `app/store.py` | SQLite prediction log | Every prediction is kept and can be queried with SQL |
| `app/security.py` | API key, rate limit, Content-Security-Policy | Protects the API and the page |
| `app/main.py` | FastAPI app, endpoints, error handlers | Ties it together |
| `app/static/index.html`, `app.js` | The web pages | Lets anyone use the model without curl; script in its own file so no inline scripts are needed |
| `tests/test_api.py` | 26 automated tests | Proves behaviour; catches regressions |
| `benchmarks/latency_check.py` | Load test | Measures the before/after |
| `Dockerfile` | Container recipe | Same environment everywhere |
| `render.yaml` | Render deployment config | Infrastructure as code |

## The four ideas worth knowing cold

### 1. Load the model once, at startup

Loading a model means reading files from disk and building it in memory. If you do that inside the request handler, **every** request pays that cost.

- **Where**: `lifespan()` in `app/main.py` runs once when the server starts and stores the model in `app.state`.
- **Proof**: the `baseline-naive` git tag loads per request. At 1 request at a time, predict p50 was 49.05 ms (naive) vs 6.48 ms (optimized).
- **Bonus**: a **warm-up** prediction at startup, because the very first TensorFlow call is slow (it builds its graph). Better the server pays that than the first user.

### 2. Don't block the event loop

FastAPI runs on one **event loop**: a single thread that juggles many requests by switching between them whenever one is *waiting* (on network, disk...). Model inference doesn't wait, it *computes*. If you compute directly in an `async def` handler, the loop is stuck and **no other request moves**, not even `/health`, which does nothing.

- **Fix**: `await run_in_threadpool(pipeline.predict, req)` moves the computation to a worker thread; the loop stays free.
- **Proof**: with 25 requests at once, `/health` p95 was **1226.93 ms** in the naive version vs **67.71 ms** optimized. `/health` does no work, so its slowness in the naive version is purely the blocked loop.

### 3. `tf.function`: the fix found by measuring

The first "optimized" version still got slow at 25 concurrent requests (predict p50 352.83 ms). Cause: calling a Keras model directly runs a lot of **Python** code per call, and Python's **GIL** (global interpreter lock) lets only one thread run Python at a time, so the worker threads queued up.

- **Fix**: wrap the forward pass in `tf.function`, which compiles it into a TensorFlow graph that runs mostly outside Python.
- **Proof**: one inference went from 1.98 ms to 0.31 ms; at 25 concurrent, predict p50 dropped to 84.77 ms and throughput rose from 61.62 to 183.37 req/s.
- **Interview value**: shows you measured instead of assuming the first fix worked.

### 4. Drift with PSI

A model is only right for data that looks like its training data. **PSI (Population Stability Index)** measures how far recent inputs have moved from training.

- Training values for each number (e.g. tenure) were split into 10 bins of equal size; `training_stats.json` stores the bin edges and the share in each bin (~10%).
- Recent requests are put into the same bins. If, say, 40% now fall in one bin that held 10%, the distribution has shifted.
- `PSI = Σ (actual% − expected%) × ln(actual% / expected%)`. Under 0.1 stable, 0.1–0.25 moderate, over 0.25 significant.
- Needs 50+ requests; fewer gives `insufficient_data` because small samples are noisy. Even at ~60 requests drawn from the *training* distribution, some features read "moderate" purely from sampling noise. More requests make it more reliable.
- It is a **basic indicator**: numeric features only, in memory, no alerts, and it checks inputs, not whether predictions were correct.

### 5. Security, in layers

- **Rate limit first** (`RateLimiter`): at most 60 predictions per minute per client IP (sliding window), else 429 with `Retry-After`. It runs before the key check, so it also slows anyone guessing keys. Behind Render's proxy the TCP peer is the proxy, so the visitor IP is read from `CF-Connecting-IP`, which Cloudflare (in front of Render) overwrites, so clients can't fake it. `X-Forwarded-For` is *not* trusted: the first version did, and a live test showed a faked header bought a fresh budget every request. Good interview story: found by testing the live site, not the laptop.
- **API key** (`require_api_key`): when `API_KEY` is set, prediction and metrics calls need the `X-API-Key` header. Compared with `hmac.compare_digest`, which takes the same time wherever the strings differ, so the key can't be guessed one character at a time. Off on the public demo so the interviewer can click straight in; one environment variable turns it on.
- **Input validation**: Pydantic rejects wrong types, out-of-range values and unknown fields (422).
- **SQL injection**: every query uses `?` parameters.
- **Browser side**: a Content-Security-Policy lets the page load scripts, fonts and data only from its own origin and forbids inline scripts (that's why the script is in `app.js`); `nosniff` stops browsers guessing file types.
- **Errors**: 500s return a generic message; details stay in server logs. **Container**: non-root user.

### 6. SQL prediction log

- Every prediction is one row in a SQLite table (inputs, outputs, model version, time). SQLite ships with Python: no server to run.
- Reads are SQL: last 10 (`ORDER BY id DESC LIMIT 10`), drift window (last 1,000), and a summary with `COUNT`, `AVG`, `GROUP BY risk_level` and `GROUP BY contract_type`.
- **Measured, then fixed**: the first version made predictions under load clearly slower (p50 157 vs 84 ms at 10 concurrent). Cause: the `@app.middleware("http")` used for headers adds per-request overhead, plus a second thread hop. Plain ASGI middleware and one combined thread call brought it back to the old numbers within noise.
- Limit: on free hosting the disk is wiped on redeploy. For durable history, swap SQLite for PostgreSQL in `app/store.py`.

### 7. The retention advisor: RAG + LLM

After a prediction, **Explain & recommend** calls `POST /advisor`:

1. **Why, from the model**: each feature is set to a typical value (training median) one at a time; how much the churn probability moves is that feature's impact. Real numbers, so the LLM explains facts instead of guessing.
2. **Retrieve (RAG)**: 8 short policy documents (made-up retention playbook) were embedded offline (`build_knowledge.py`, `gemini-embedding-2`). The customer's situation is written as a sentence, embedded, and compared with every policy: **hybrid search** = 70% meaning (cosine similarity of embeddings) + 30% keywords (TF-IDF). Top 3 above a relevance floor.
3. **Generate**: Gemini (`gemini-3.5-flash-lite`) gets a strict system prompt (only these facts and sources, cite every action), low temperature, and must answer in a fixed **JSON schema**.
4. **Guardrails**: no summary means invalid; an action citing a source that was not retrieved is dropped. Inputs are numbers and a fixed contract list, so a user cannot inject instructions.
5. **Reliability**: timeout, **retry with exponential backoff and jitter** on 429/5xx, and a **fallback** template answer if anything fails or no key is set.
6. **Cache**: identical customers are answered from an **LRU cache with a TTL** (0.1 ms instead of ~2.5 s, no tokens spent).
7. **Monitor**: `/metrics/llm` shows calls, latency, tokens, cache hit rate, fallbacks and retries.

**How RAG quality is measured**: `evaluation/evaluate_rag.py` runs 12 labelled customers. Retrieval: Hit@3 1.0, Recall@3 0.86, MRR 0.81 (hybrid). Answers: 100% of actions cite a retrieved policy, 100% of answers contain only numbers from the facts or sources. It also found a bug (month-to-month never appeared in the query, hiding the contract-upgrade policy); fixing it was a trade-off (hybrid recall up, keyword-only recall and MRR down), reported as such.

**Two things found by measuring**: per-section chunks split "who qualifies" from "the actions", so retrieval returned eligibility text without the action; one chunk per (short) policy fixed it. And a query listing every field matched a 0-ticket customer to the support-escalation policy; building the query only from features that differ from typical fixed that.

### 8. The Analyst: a tool-calling agent

You ask one question in plain English; the agent answers by calling tools. **Agent = model + harness**: Gemini decides which tool to call; `app/agent.py` (the harness) runs it and keeps it safe.

1. **Tools** (all read-only): `get_prediction_summary` (SQL totals), `get_input_drift` (PSI), `predict_customer` (the model; arguments checked by the same Pydantic schema as the API).
2. **The loop**: question to Gemini, which answers or asks for tools; the harness runs them and sends the results back; repeat. **Stop rules**: at most 4 model calls, 3 tool calls per step, 8,000 tokens; otherwise "could not finish" plus the partial trace.
3. **Safety**: tools can't write, delete or reach the internet, so a prompt injection ("ignore your rules...") can at worst produce a wrong answer. Unknown tools are refused, bad arguments go back to the model as an error, input is 1 to 300 characters, and the system prompt limits the topic.
4. **Context engineering**: tool results are trimmed to the needed fields; no chat history.
5. **Transparency**: every answer shows each tool call, its arguments and its result.
6. **Measured**: 11 fixed questions: right tools 11/11, numbers grounded 100%, injection and off-topic refused 3/3, no prompt leaks, ~1.2 s and ~1.7 steps per question. One run hit the free tier's per-minute limit (HTTP 429): the client retried, then the agent fell back as designed.

## Other decisions you may be asked about

- **Why fit the preprocessor on the train split only?** Fitting on all data leaks test-set information (its mean/std) into training, making test scores look better than reality.
- **Why save and reuse the fitted preprocessor?** If serving scaled data differently from training, the model would get numbers it never learned from, giving silently wrong predictions. Called *training/serving skew*.
- **Why pin exact library versions?** A `joblib` file saved by one scikit-learn version may not load correctly in another.
- **Why one worker?** Each uvicorn worker is a separate process with its own copy of the model. On a 512 MB instance, one is the safe choice; concurrency comes from the thread pool.
- **Why non-root in Docker?** If the app is compromised, the attacker can't modify system files.
- **Why is memory ~300 MB?** That is Python + TensorFlow + the model, loaded and ready. Live on Render: 301.0 MB idle, 304.2 MB peak under load, limit 512 MB. It can't be 0 while running.
- **Why does Render feel slower than local?** Two reasons: ~290 ms network round trip, and the free instance has 0.15 of a CPU.
- **Why does the page use `novalidate`?** So the API's Pydantic validation is the single source of truth and its 422 errors are visible.

## Likely questions, short answers

| Question | Answer |
|---|---|
| How accurate is it? | 0.7825 accuracy, 0.8554 ROC-AUC on its synthetic test set. On the independent IBM Telco benchmark (7,043 customers): ROC-AUC 0.82 vs 0.83 for a model trained on that data, accuracy 0.73–0.77 depending on the guessed ticket count. Ranks well. The cut-off was then tuned to 0.71 on half that data; on the other half accuracy rose 0.752 → 0.787. |
| What's ROC-AUC? | Chance the model ranks a random churner above a random non-churner. 0.5 = guessing, 1.0 = perfect. |
| What happens with bad input? | 422 with a consistent JSON body listing each problem; the model is never called. |
| What if the model crashes mid-request? | 500 with a generic JSON message; details go to server logs, not the client. |
| What is your agent and how is it kept safe? | A Gemini tool-calling loop with 3 read-only tools (SQL summary, drift, model), at most 4 steps and 8,000 tokens. Safety is mostly by design: tools can't change anything, so injection can only cause a wrong answer; plus an allow-list, Pydantic-validated arguments, input limits, a scoped system prompt and a visible trace. Measured: right tools 11/11, injection refused 3/3, 0 leaks. |
| Loop vs graph? MCP? | A free loop suits open questions; a graph (LangGraph) suits fixed steps you must verify. My tools could be exposed through an MCP server so other AI apps can use them; I didn't need that for one app. |
| How do you measure RAG quality? | A fixed set of 12 labelled customers: retrieval Hit@3, Recall@3, Precision@3 and MRR; answers checked for citation validity, grounding (every number must appear in facts or sources) and action relevance. Hybrid: Hit@3 1.0, Recall@3 0.86; answers 100% cited and grounded. Limits: 12 cases, labels by one person, after-fix numbers measured on the same cases. |
| How do you know it works? | 54 pytest tests (9 for the agent with a scripted fake LLM) (15 for the advisor, with a fake LLM so no network is needed), including 20 concurrent requests, drift going from `insufficient_data` to `significant`, SQL aggregates, 401 without the key, and 429 after the limit. |
| How does the LLM part work? | RAG: retrieve the relevant policies with hybrid search (embeddings + keywords), then the LLM writes the explanation and actions in a fixed JSON schema, citing only retrieved sources. Guardrails drop uncited actions; timeout, retry with backoff and a template fallback keep it reliable; an LRU+TTL cache makes repeats free. |
| Why RAG instead of fine-tuning? | The knowledge is policy that changes; editing a document and re-running `build_knowledge.py` updates answers, and every action cites its source. Fine-tuning would freeze today's policy into the model and could not cite it. |
| What would you add for real production? | PostgreSQL instead of SQLite (durable, several instances), per-user auth (OAuth/JWT) instead of one shared key, rate-limit counts in Redis, monitoring with alerts, real data, model versioning/rollback, CI. |
| How is it secured? | Per-IP rate limit, optional API key (constant-time compare), Pydantic validation, parameterised SQL, CSP and `nosniff` headers, no internals in errors, non-root container, secrets only in environment variables. |
| Why SQLite? | Zero setup, part of Python, plenty for one process. The store is one small class, so moving to PostgreSQL changes one file. |
| Why test on another dataset? | A test split from the same generator only shows the model learned the generator. Independent data shows whether the patterns transfer. |
| Why 0.71 and not 0.5? | 0.5 flagged 35% of customers when 26.5% churn. 0.71 maximised accuracy on held-out tuning data: flagged customers are right 66% of the time, but only 40% of churners are caught. A business choice: suits costly retention offers. |
| Why tune on one half and report on the other? | Picking a value and grading it on the same rows overstates how good it is. |
| Biggest limitation? | Synthetic data; on free hosting the SQLite file is wiped on redeploy; ~200 MB memory headroom on the free plan. |

## Try it yourself

- Live: https://churn-inference-api.onrender.com (page) and `/docs` (Swagger).
- Locally: `uvicorn app.main:app --port 8000`, open http://localhost:8000.
- See the naive version: `git checkout baseline-naive`, then `git checkout main` to return.
