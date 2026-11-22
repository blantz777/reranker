# Reranker

Cross-encoder reranker server for the Ai-router RAG pipeline: `BAAI/bge-reranker-v2-m3` via
sentence-transformers (PyTorch), exposing `POST /rerank` with the same JSON contract as TEI (Text
Embeddings Inference), so `TeiScoringModel` in Ai-router works without any Java changes. The router finds it through
`cluster.reranker.url` in `~/git/ai/cluster-build/config/cluster.properties` (Ai-router's
`reranker.properties` maps it to `cluster.reranker.base-url`).

Runs on the 128GB M1 Ultra (`defiant.blantz.net`, the router host) on its GPU (`--device mps`).

| Where | Device | 20 wiki-length chunks |
|---|---|---|
| M1 Ultra 128GB (current host) | GPU (MPS) | ~0.3 s; 0.4–0.65 s while a model generates on the same GPU |
| M1 Ultra 128GB | CPU | ~1.5 s |
| M2 Max 32GB (previous host, until 2026-10-30) | CPU | ~2.4 s |
| Intel Mini (TEI Docker, before that) | CPU | ~90 s |

On the M2 Max it had to run on CPU: the critics' model fills most of that 32GB machine's GPU
memory. The M1 Ultra has room for the reranker's ~2.5 GB next to its Ollama models. While it
reranks (~0.3 s per RAG question) a model generating on the same GPU runs at roughly half speed.

## Request / response format

```json
// POST /rerank
{ "query": "...", "texts": ["chunk1", "chunk2", ...], "truncate": true }

// Response — descending score order, indexed to original input position
[{"index": 1, "score": 0.97}, {"index": 0, "score": 0.23}]
```

Limits, set by environment variables (in the plist's `EnvironmentVariables`, if ever needed):

| Variable | Default | Over the limit |
|---|---|---|
| `RERANKER_MAX_TEXTS` | 256 texts per request | 413, whatever `truncate` says |
| `RERANKER_MAX_TEXT_CHARS` | 8,000 characters per text (and for the query) | cut to the limit when `truncate` is true or absent (the router always sends true); 413 when false, as TEI does |

Requests are scored one at a time (a lock around `model.predict`): FastAPI runs the handler in
its thread pool, and the model on MPS is not safe for concurrent calls.

---

## Setup (on defiant)

### 1. Install Python dependencies

Use Homebrew's Python 3.12 (PyTorch has wheels for it; the system Python 3.9 is too old for
current sentence-transformers):

```bash
cd ~/git/ai/reranker
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

The model weights (~2.3 GB) download from Hugging Face into `~/.cache/huggingface` on first run.

### 2. Start the server manually (optional check)

```bash
.venv/bin/python rerank_server.py --model BAAI/bge-reranker-v2-m3 --port 8090 --device mps
```

You should see `Model ready in …s` and `Uvicorn running on http://0.0.0.0:8090`. Stop it (Ctrl-C)
before installing the launchd service, which uses the same port.

---

## Testing

### Unit tests (no server needed)

```bash
cd ~/git/ai/reranker
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q       # tests/, 95% line + branch coverage gate (pyproject.toml)
```

`~/git/ai/cluster-build/check-all.sh` runs the same suite (`./check-all.sh reranker` for this repo
alone).

### Functional test suite

Run on defiant while the server is up:

```bash
cd ~/git/ai/reranker
.venv/bin/python test_rerank.py
```

Expected output:

```
── /health ──
  [PASS] status=ok

── /rerank basic ──
  Latency: 8.3ms
  [PASS] returns 4 results
  [PASS] all have index+score fields
  [PASS] scores are descending
  [PASS] correct chunk scores highest (index 1 or 2)
  [PASS] index field covers all input positions

  Full ranking:
    [1] score=0.9821 → Paris is the capital and largest city of France.
    [2] score=0.7134 → The Eiffel Tower is a famous landmark in Paris, France.
    [0] score=0.0023 → Berlin is the capital and largest city of Germany.
    [3] score=0.0011 → London is the capital of the United Kingdom.

── /rerank empty texts ──
  [PASS] empty texts → empty list

── latency target (<50ms for 4 chunks) ──
  [PASS] latency < 50ms

ALL TESTS PASSED
```

### Quick curl smoke test (from anywhere on the LAN)

Use `/usr/bin/curl` on defiant: MacPorts' `curl` is blocked from LAN addresses by macOS Local
Network privacy.

```bash
/usr/bin/curl -s -X POST http://defiant.blantz.net:8090/rerank \
  -H "Content-Type: application/json" \
  -d '{"query":"capital of France","texts":["Paris is the capital","London is the capital"],"truncate":true}' \
  | python3 -m json.tool
```

### Health check

```bash
/usr/bin/curl http://defiant.blantz.net:8090/health
# {"status":"ok","model":"BAAI/bge-reranker-v2-m3"}
```

---

## Install as a launchd service

`com.lantz.reranker.plist` runs `.venv/bin/python3 rerank_server.py … --device mps` on port 8090
and restarts it if it exits.

**1. Install and load:**

```bash
cp ~/git/ai/reranker/com.lantz.reranker.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.lantz.reranker.plist
```

**2. Confirm it's running:**

```bash
/usr/bin/curl http://localhost:8090/health
tail -f /tmp/reranker.log
```

**3. Point the router at it:** set `cluster.reranker.url` in `cluster.properties` (currently
`http://defiant.blantz.net:8090`) and restart the router.

### Managing the launchd service

`restart.sh` restarts the login agent through `cluster-build/ops/restart-service.sh` and waits for
`/health`. There is no deploy script: the service runs from this checkout, so edit in place and
restart.

```bash
# Restart and wait for /health
~/git/ai/reranker/restart.sh

# Stop
launchctl unload ~/Library/LaunchAgents/com.lantz.reranker.plist

# Start
launchctl load ~/Library/LaunchAgents/com.lantz.reranker.plist

# Tail log
tail -f /tmp/reranker.log

# Check status
launchctl list | grep reranker
```

---

## File reference

| File | Purpose |
|---|---|
| `rerank_server.py` | FastAPI server — PyTorch cross-encoder, TEI-compatible `/rerank` endpoint |
| `requirements.txt` | Python dependencies |
| `requirements-dev.txt` | Test dependencies (pytest, coverage) |
| `pyproject.toml` | pytest configuration and the 95% coverage gate |
| `tests/` | Unit tests for `rerank_server.py` |
| `test_rerank.py` | Functional test suite — run against a live server |
| `restart.sh` | Restart the launchd agent and wait for `/health` |
| `com.lantz.reranker.plist` | launchd service definition (defiant, `--device mps`) |
| `README.md` | This file |
