# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""
PyTorch (sentence-transformers) cross-encoder reranker server, and optionally an embedding model.

Exposes POST /rerank with the same JSON contract as TEI (Text Embeddings Inference)
so that TeiScoringModel in Ai-router works without any Java changes.

Request:
  { "query": "...", "texts": ["chunk1", "chunk2", ...], "truncate": true }

Response (descending score order, indexed to original position):
  [{"index": 2, "score": 0.97}, {"index": 0, "score": 0.45}, ...]

With --embed-model, also POST /embed, TEI's embedding contract (cluster-build#26: the router's code
search embeds with Qwen3-Embedding-0.6B here):

Request:
  { "inputs": "text" | ["text1", ...], "normalize": true, "truncate": true }

Response (one vector per input, in input order):
  [[0.01, -0.2, ...], ...]

A query instruction (Qwen3's "Instruct: ...\nQuery: ") is the caller's to prepend. Without
--embed-model, /embed answers 404.

Who may call (reranker#4, cluster-build#56 phase 7): a request from this machine itself (loopback:
the router) needs nothing. One from another machine needs `Authorization: Bearer <key>`, the
key being the one line of --api-key-file (or RERANKER_API_KEY_FILE); without a key set, or with a
wrong one, it gets 401, so a server listening on the LAN (--host 0.0.0.0) with no key refuses
everyone but loopback. The firewall rule on the host is the first lock, this the second.

Limits (environment variables, read at startup):
  RERANKER_MAX_TEXTS       texts per request (default 256); more is refused with 413.
  RERANKER_MAX_TEXT_CHARS  characters per text and for the query (default 8000). Longer input is
                           cut to the limit when "truncate" is true (the default, and what the
                           router sends) and refused with 413 when it is false, as TEI does.

On mps, every request gives PyTorch's cached GPU buffers back afterwards (torch.mps.empty_cache).
PyTorch keeps every buffer a batch needed for the next one; over a day of the code indexer's
/embed batches the process held 22 GB of GPU memory for ~3.5 GB of models, on a host already deep
in swap, and its reranks stalled for 5-40 s while their buffers were paged back in (reranker#3).
Freeing them costs ~nothing next to a request. /health reports the GPU memory held.
"""

import argparse
import hmac
import ipaddress
import logging
import os
import threading
import time
from typing import Optional, Union

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sentence_transformers import CrossEncoder, SentenceTransformer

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
                         " calls it (cluster.reranker.url=http://localhost:8090). 0.0.0.0 for the LAN,"
                         " where a caller needs the --api-key-file key.")
parser.add_argument("--port", type=int, default=8090)
parser.add_argument("--api-key-file", default=os.environ.get("RERANKER_API_KEY_FILE", ""),
                    help="A file holding the key a caller from another machine must send as a"
                         " bearer token. Loopback callers need none; none set refuses the rest.")
parser.add_argument("--embed-model", default="",
                    help="An embedding model served on /embed (e.g. Qwen/Qwen3-Embedding-0.6B);"
                         " none by default.")
parser.add_argument("--embed-max-tokens", type=int, default=1024,
                    help="Tokens of each input the embedding model reads; the rest is cut.")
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

embedder = None
if args.embed_model:
    log.info("Loading embedding model: %s (device=%s)", args.embed_model, args.device)
    t0 = time.time()
    embedder = SentenceTransformer(args.embed_model, device=args.device)
    embedder.max_seq_length = args.embed_max_tokens
    embedder.encode(["warmup"], normalize_embeddings=True, show_progress_bar=False)
    log.info("Embedding model ready in %.1fs", time.time() - t0)

# Its own lock: the router's code indexer embeds in batches, and a chat's rerank shouldn't wait
# behind one.
embed_lock = threading.Lock()


def release_gpu_cache():
    """On mps, gives PyTorch's cached, unused GPU buffers back to the system (reranker#3)."""
    if args.device == "mps":
        import torch
        torch.mps.empty_cache()


def gpu_memory():
    """GPU memory this process holds (driver) and uses (current), in MB; None off mps."""
    if args.device != "mps":
        return None
    import torch
    return {"driver_mb": round(torch.mps.driver_allocated_memory() / 2**20),
            "current_mb": round(torch.mps.current_allocated_memory() / 2**20)}



def read_key(path: str) -> str:
    """The key in the file (its first line, trimmed); empty when none is set or it can't be read."""
    if not path:
        return ""
    try:
        with open(path, encoding="utf-8") as f:
            return f.readline().strip()
    except OSError as e:
        log.error("Can't read the API key file %s: %s; callers from other machines are refused",
                  path, e)
        return ""


API_KEY = read_key(args.api_key_file)


def from_this_machine(host: Optional[str]) -> bool:
    """True for a loopback address (also IPv4 mapped into IPv6); an unknown client is not."""
    try:
        address = ipaddress.ip_address(host or "")
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return address.is_loopback


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

app = FastAPI(title="Reranker", version="1.0")


@app.middleware("http")
async def require_key_off_this_machine(request: Request, call_next):
    """A caller from another machine must send the key; one on this machine needs nothing."""
    if from_this_machine(request.client.host if request.client else None):
        return await call_next(request)
    sent = request.headers.get("authorization", "")
    expected = f"Bearer {API_KEY}"
    if API_KEY and hmac.compare_digest(sent.encode(), expected.encode()):
        return await call_next(request)
    return JSONResponse({"detail": "a key is needed from another machine"}, status_code=401,
                        headers={"WWW-Authenticate": "Bearer"})


class RerankRequest(BaseModel):
    query: str
    texts: list[str]
    truncate: Optional[bool] = True


class EmbedRequest(BaseModel):
    inputs: Union[str, list[str]]
    normalize: Optional[bool] = True
    truncate: Optional[bool] = True


@app.get("/health")
def health():
    body = {"status": "ok", "model": args.model}
    if embedder is not None:
        body["embed_model"] = args.embed_model
    memory = gpu_memory()
    if memory is not None:
        body["gpu_memory"] = memory
    return body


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
            t1 = time.time()
            try:
                scores = model.predict([(query, t) for t in texts]).tolist()
            finally:
                release_gpu_cache()
    except Exception as e:
        log.error("Scoring error: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e

    # predict() returns scores in input order; sort descending by score for TEI compat
    indexed = sorted(
        [{"index": i, "score": float(s)} for i, s in enumerate(scores)],
        key=lambda x: x["score"],
        reverse=True,
    )
    log.info("Reranked %d chunks in %.1fms (waited %.1fms for the model)", len(texts),
             (time.time() - t1) * 1000, (t1 - t0) * 1000)
    return indexed


@app.post("/embed")
def embed(req: EmbedRequest):
    if embedder is None:
        raise HTTPException(status_code=404, detail="no embedding model; start with --embed-model")
    inputs = [req.inputs] if isinstance(req.inputs, str) else req.inputs
    if not inputs:
        return []
    if len(inputs) > MAX_TEXTS:
        raise HTTPException(
            status_code=413,
            detail=f"{len(inputs)} inputs, more than the maximum {MAX_TEXTS} per request",
        )
    truncate = req.truncate is not False
    texts = [fit(t, f"inputs[{i}]", truncate) for i, t in enumerate(inputs)]
    t0 = time.time()
    try:
        with embed_lock:
            t1 = time.time()
            try:
                vectors = embedder.encode(
                    texts, normalize_embeddings=req.normalize is not False,
                    show_progress_bar=False)
            finally:
                release_gpu_cache()
    except Exception as e:
        log.error("Embedding error: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e
    log.info("Embedded %d inputs in %.1fms (waited %.1fms for the model)", len(texts),
             (time.time() - t1) * 1000, (t1 - t0) * 1000)
    return [[float(x) for x in v] for v in vectors]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)
