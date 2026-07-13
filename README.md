# Reranker

Cross-encoder reranker server for the Ai-router RAG pipeline. Replaces the TEI (Text Embeddings
Inference) Docker container running on CPU with a sentence-transformers server that uses the M2 Max
GPU via PyTorch MPS (Metal), reducing rerank latency from ~200–250ms to ~20–30ms.

Exposes `POST /rerank` with the same JSON contract as TEI so that `TeiScoringModel` in Ai-router
works without any Java changes. Just point `cluster.reranker.base-url` at this server.

## Request / response format

```json
// POST /rerank
{ "query": "...", "texts": ["chunk1", "chunk2", ...], "truncate": true }

// Response — descending score order, indexed to original input position
[{"index": 1, "score": 0.97}, {"index": 0, "score": 0.23}]
```

---

## Setup (run on the M2 Max at 10.0.1.247)

### 1. Copy the project

From your Mac:

```bash
scp -r ~/git/reranker brian@10.0.1.247:~/git/
```

### 2. Install Python dependencies

```bash
ssh brian@10.0.1.247
cd ~/git/reranker

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

`mlx-embedding-models` pulls in `mlx` automatically. The `bge-reranker-v2-m3` model weights
(~1.5 GB) download from Hugging Face on first run.

### 3. Start the server manually

```bash
source .venv/bin/activate
python rerank_server.py --model BAAI/bge-reranker-v2-m3 --port 8090
```

First run downloads the model. You should see:

```
Loading cross-encoder: BAAI/bge-reranker-v2-m3
Model ready in 4.2s
INFO:     Uvicorn running on http://0.0.0.0:8090
```

---

## Testing

### Functional test suite

Run from the M2 Max while the server is up:

```bash
cd ~/git/reranker && source .venv/bin/activate
python test_rerank.py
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

```bash
curl -s -X POST http://10.0.1.247:8090/rerank \
  -H "Content-Type: application/json" \
  -d '{"query":"capital of France","texts":["Paris is the capital","London is the capital"],"truncate":true}' \
  | python3 -m json.tool
```

### Health check

```bash
curl http://10.0.1.247:8090/health
# {"status":"ok","model":"BAAI/bge-reranker-v2-m3"}
```

---


## Install as a launchd service

Once testing passes, install as a persistent service that starts at login.

**1. Update the plist to use the venv Python:**

```bash
sed -i '' 's|/usr/bin/env.*|/Users/brian/git/reranker/.venv/bin/python3|' \
  ~/git/reranker/com.lantz.reranker.plist
```

Verify the edit looks correct — the `ProgramArguments` array should start with the venv path:

```bash
head -20 ~/git/reranker/com.lantz.reranker.plist
```

**2. Install and load:**

```bash
cp ~/git/reranker/com.lantz.reranker.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.lantz.reranker.plist
```

**3. Confirm it's running:**

```bash
curl http://localhost:8090/health
tail -f /tmp/reranker.log
```

**4. Stop the TEI Docker container:**

No router restart is needed — `cluster.reranker.base-url` in `reranker.properties` already
points at `10.0.1.247:8090`. Once the new server is healthy, stop TEI wherever it's running:

```bash
docker ps                          # find the container name
docker stop <tei-container-name>
```

### Managing the launchd service

```bash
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
| `rerank_server.py` | FastAPI server — MLX cross-encoder, TEI-compatible `/rerank` endpoint |
| `requirements.txt` | Python dependencies |
| `test_rerank.py` | Functional test suite — run against a live server |
| `com.lantz.reranker.plist` | launchd service definition |
| `README.md` | This file |
