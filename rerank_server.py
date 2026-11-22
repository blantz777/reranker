"""
PyTorch (sentence-transformers) cross-encoder reranker server.

Exposes POST /rerank with the same JSON contract as TEI (Text Embeddings Inference)
so that TeiScoringModel in Ai-router works without any Java changes.

Request:
  { "query": "...", "texts": ["chunk1", "chunk2", ...], "truncate": true }

Response (descending score order, indexed to original position):
  [{"index": 2, "score": 0.97}, {"index": 0, "score": 0.45}, ...]

Limits (environment variables, read at startup):
  RERANKER_MAX_TEXTS       texts per request (default 256); more is refused with 413.
  RERANKER_MAX_TEXT_CHARS  characters per text and for the query (default 8000). Longer input is
                           cut to the limit when "truncate" is true (the default, and what the
                           router sends) and refused with 413 when it is false, as TEI does.
"""

import argparse
import logging
import os
import threading
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import CrossEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def env_int(name: str, default: int) -> int:
    """Reads a positive integer from the environment; falls back to the default when unset or bad."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        log.warning("%s=%r is not an integer; using %d", name, raw, default)
        return default
    if value <= 0:
        log.warning("%s=%d must be positive; using %d", name, value, default)
        return default
    return value


MAX_TEXTS = env_int("RERANKER_MAX_TEXTS", 256)
MAX_TEXT_CHARS = env_int("RERANKER_MAX_TEXT_CHARS", 8000)

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=DEFAULT_MODEL)
parser.add_argument("--host", default="127.0.0.1",
                    help="Address to listen on. Default loopback: only the router, on the same host,"
                         " calls it (cluster.reranker.url=http://localhost:8090). 0.0.0.0 for the LAN.")
parser.add_argument("--port", type=int, default=8090)
parser.add_argument("--device", default="cpu", choices=["cpu", "mps"],
                    help="Inference device. Default cpu to preserve GPU memory for Ollama models."
                         " Use mps where the GPU has memory to spare (~2.5 GB): on the 128GB"
                         " M1 Ultra it reranks 20 chunks in ~0.3s vs ~1.5s on cpu.")
args, _ = parser.parse_known_args()

log.info("Loading cross-encoder: %s (device=%s)", args.model, args.device)
t0 = time.time()
model = CrossEncoder(args.model, device=args.device)
# Warmup: compile MPS kernels now so the first real request isn't slow
model.predict([("warmup query", "warmup document")])
log.info("Model ready in %.1fs", time.time() - t0)

# The sync handler runs in FastAPI's thread pool, so requests can arrive concurrently; the model
# (and MPS) is not safe for concurrent predict calls, so they are serialized.
model_lock = threading.Lock()

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

app = FastAPI(title="Reranker", version="1.0")


class RerankRequest(BaseModel):
    query: str
    texts: list[str]
    truncate: Optional[bool] = True


@app.get("/health")
def health():
    return {"status": "ok", "model": args.model}


def fit(text: str, what: str, truncate: bool) -> str:
    """Cuts text to MAX_TEXT_CHARS when truncating; refuses it with 413 otherwise."""
    if len(text) <= MAX_TEXT_CHARS:
        return text
    if truncate:
        return text[:MAX_TEXT_CHARS]
    raise HTTPException(
        status_code=413,
        detail=f"{what} has {len(text)} characters, more than the maximum {MAX_TEXT_CHARS};"
               " send truncate=true to cut it",
    )


@app.post("/rerank")
def rerank(req: RerankRequest):
    if not req.texts:
        return []
    if len(req.texts) > MAX_TEXTS:
        raise HTTPException(
            status_code=413,
            detail=f"{len(req.texts)} texts, more than the maximum {MAX_TEXTS} per request",
        )
    truncate = req.truncate is not False  # null counts as the default, true
    query = fit(req.query, "query", truncate)
    texts = [fit(t, f"texts[{i}]", truncate) for i, t in enumerate(req.texts)]

    t0 = time.time()
    try:
        with model_lock:
            scores = model.predict([(query, t) for t in texts]).tolist()
    except Exception as e:
        log.error("Scoring error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

    # predict() returns scores in input order; sort descending by score for TEI compat
    indexed = sorted(
        [{"index": i, "score": float(s)} for i, s in enumerate(scores)],
        key=lambda x: x["score"],
        reverse=True,
    )
    elapsed_ms = (time.time() - t0) * 1000
    log.info("Reranked %d chunks in %.1fms", len(texts), elapsed_ms)
    return indexed


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)
