# Reranker

Cross-encoder reranker server for the Ai-router RAG pipeline: `BAAI/bge-reranker-v2-m3` via
sentence-transformers (PyTorch), exposing `POST /rerank` with the same JSON contract as TEI (Text
Embeddings Inference), so `TeiScoringModel` in Ai-router works without any Java changes. The router finds it through
`cluster.reranker.url` in `~/git/ai/cluster-build/config/cluster.properties` (Ai-router's
`rag.properties` maps it to `cluster.reranker.base-url`).

Runs on the 128GB M1 Ultra (`defiant.blantz.net`, the router host) on its GPU (`--device mps`).

It also serves an embedding model, `Qwen/Qwen3-Embedding-0.6B` (`--embed-model`, 1024 dimensions,
inputs read up to `--embed-max-tokens` 1024 tokens), on `POST /embed`: the router's code search
embeds with it (cluster-build#26). Without `--embed-model`, `/embed` answers
404. Its own lock, so a code index batch doesn't hold up a chat's rerank; ~1.2 GB more GPU memory.

| Where | Device | 20 wiki-length chunks |
|---|---|---|
| M1 Ultra 128GB (current host) | GPU (MPS) | ~0.3 s; 0.4–0.65 s while a model generates on the same GPU |
| M1 Ultra 128GB | CPU | ~1.5 s |
| M2 Max 32GB (previous host, until 2026-10-30) | CPU | ~2.4 s |
| Intel Mini (TEI Docker, before that) | CPU | ~90 s |

On the M2 Max it had to run on CPU: the critics' model fills most of that 32GB machine's GPU
memory. The M1 Ultra has room for the reranker's ~2.5 GB next to its Ollama models. While it
reranks (~0.3 s per RAG question) a model generating on the same GPU runs at roughly half speed.

**GPU memory is given back after every request** (reranker#3). PyTorch on MPS keeps each buffer a
batch needed, for the next one; with the code indexer's `/embed` batches the process grew to 22 GB
of GPU memory for ~3.5 GB of models. On defiant, already deep in swap, those buffers were paged
out between requests, and reranks took 5–40 s (median 4–6 s in busy hours, past the router's 10 s
timeout). The server now calls `torch.mps.empty_cache()` after each `/rerank` and `/embed`: it
stays at ~3.3 GB, and 20 chunks take ~0.5 s. `/health` shows `gpu_memory` (`driver_mb`: held,
`current_mb`: in use). The log line gives the scoring time and, apart, the wait for the model's
lock (`waited …ms`), so queueing and slow scoring can be told apart.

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

```json
// POST /embed (TEI's contract)
{ "inputs": ["text1", "text2"], "normalize": true, "truncate": true }   // or "inputs": "text"

// Response — one vector per input, in input order
[[0.012, -0.031, ...], [...]]
```

The caller adds any query instruction itself (the router sends Qwen3's `Instruct: …\nQuery: `
before a question, nothing before a chunk). The same two limits apply; `/health` adds
`embed_model` when one is loaded.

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

You should see `Model ready in …s` and `Uvicorn running on http://127.0.0.1:8090`. Stop it
(Ctrl-C) before deploying the launchd service, which uses the same port.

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

## Deploy (the launchd service)

Since 2026-11-22 (reranker#1) the service runs a release, not this checkout, like the other
services. `deploy.sh` (commit first; redirect its output to a file, never pipe it):

1. copies `rerank_server.py` and `requirements.lock` at HEAD into
   `~/ai-env/reranker/releases/<time>-<commit>/`;
2. links it to a venv built from `requirements.lock` (`~/ai-env/reranker/venvs/<lock hash>`, built
   only when the lock changes);
3. points `~/ai-env/reranker/current` at it, installs `net.blantz.reranker.plist` in
   `~/Library/LaunchAgents` when it changed, and restarts the agent (`restart.sh`);
4. smoke-tests it: `/health`; a `/rerank` of two texts that must rank the relevant one first; an
   `/embed` returning a vector, when the plist names `--embed-model`; and nothing answering on the
   LAN address. A failure goes back to the previous release (on the first
   deploy, to the agent that ran from the checkout).

The newest 3 releases and their venvs are kept. `deploy.sh --rollback` goes back one,
`deploy.sh --list` shows them. The log is `~/ai-env/reranker/logs/reranker.log`.

**Who may call (reranker#4, cluster-build#56 phase 7):** the agent listens on the LAN
(`--host 0.0.0.0`) so `mini2`'s bible can ask `/embed`, behind two locks.

- **The key.** A request from this machine itself (loopback: the router, at
  `cluster.reranker.url=http://localhost:8090`) needs nothing. One from another machine needs
  `Authorization: Bearer <key>`; the key is the first line of the file named by `--api-key-file`
  (`~/.config/ai-secrets/reranker.api-key`, mode 600; `mini2` has its own copy under
  `/srv/ai/secrets/bible/`, and bible reads it as `reranker.api-key`). A wrong or missing
  key gets 401 `WWW-Authenticate: Bearer`; with no key file, or one that can't be read (logged),
  every machine but this one is refused. `/health` is behind it too.
- **The firewall rule.** A `pf` rule on defiant lets only `mini2`'s address reach port 8090 and
  blocks every other machine. The rules and the boot daemon (`net.blantz.pf`, loading
  `/etc/pf.blantz.conf` at every start) are in `cluster-build/ops/pf/`; `sudo ops/pf/install.sh`
  installs them and prints the 8090 rules. In place since 2026-12-18.

Check from `mini2` (200 with the key, 401 without) and from `mini1` (no connection at all):

```bash
ssh ai@10.0.1.253 'curl -s -o /dev/null -w "%{http_code}\n" -H "Authorization: Bearer $(cat /srv/ai/secrets/bible/reranker.api-key)" http://10.0.0.247:8090/health'
ssh ai@10.0.1.253 'curl -s -o /dev/null -w "%{http_code}\n" http://10.0.0.247:8090/health'
ssh ai@10.0.1.252 'curl -s -m 5 -o /dev/null -w "%{http_code}\n" http://10.0.0.247:8090/health'
```

Generate the key with `python3 -c 'import secrets; print(secrets.token_urlsafe(32))'` into the
file (mode 600), never into git or a chat. Rotating it: write the new key to both machines'
files, restart the reranker, then bible.

**Dependencies:** `requirements.txt` says what the server needs; `requirements.lock` pins every
package the service runs with (cluster-build#8). To update: a fresh venv, `pip install -r
requirements.txt`, `pip freeze > requirements.lock`, run the tests and `test_rerank.py`, commit,
deploy. The checkout's `.venv` is for development and the tests only.

```bash
~/git/ai/reranker/restart.sh                     # restart and wait for /health
launchctl list | grep reranker                   # status
tail -f ~/ai-env/reranker/logs/reranker.log      # log
```

---

## File reference

| File | Purpose |
|---|---|
| `rerank_server.py` | FastAPI server — PyTorch cross-encoder, TEI-compatible `/rerank` endpoint |
| `requirements.txt` | Python dependencies (what the server needs) |
| `requirements.lock` | Every runtime package pinned; the service's venv is built from it |
| `deploy.sh` | Release, restart, smoke test, rollback (`--rollback`, `--list`) |
| `requirements-dev.txt` | Test dependencies (pytest, coverage) |
| `pyproject.toml` | pytest configuration and the 95% coverage gate |
| `tests/` | Unit tests for `rerank_server.py` |
| `test_rerank.py` | Functional test suite — run against a live server |
| `restart.sh` | Restart the launchd agent and wait for `/health` |
| `net.blantz.reranker.plist` | launchd service definition (defiant, `--device mps`, LAN with a key for other machines, runs `~/ai-env/reranker/current`) |
| `README.md` | This file |

## Licence

This project is licensed under the GNU General Public License, version 3 or later (GPL-3.0-or-later). See [LICENSE](LICENSE).
