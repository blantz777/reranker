"""
MLX cross-encoder reranker server.

Exposes POST /rerank with the same JSON contract as TEI (Text Embeddings Inference)
so that TeiScoringModel in Ai-router works without any Java changes.

Request:
  { "query": "...", "texts": ["chunk1", "chunk2", ...], "truncate": true }

Response (descending score order, indexed to original position):
  [{"index": 2, "score": 0.97}, {"index": 0, "score": 0.45}, ...]
"""

import argparse
import logging
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import CrossEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=DEFAULT_MODEL)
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

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

app = FastAPI(title="MLX Reranker", version="1.0")


class RerankRequest(BaseModel):
    query: str
    texts: list[str]
    truncate: Optional[bool] = True


@app.get("/health")
def health():
    return {"status": "ok", "model": args.model}


@app.post("/rerank")
def rerank(req: RerankRequest):
    if not req.texts:
        return []

    t0 = time.time()
    try:
        scores = model.predict([(req.query, t) for t in req.texts]).tolist()
    except Exception as e:
        log.error("Scoring error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

    # rank() returns scores in input order; sort descending by score for TEI compat
    indexed = sorted(
        [{"index": i, "score": float(s)} for i, s in enumerate(scores)],
        key=lambda x: x["score"],
        reverse=True,
    )
    elapsed_ms = (time.time() - t0) * 1000
    log.info("Reranked %d chunks in %.1fms", len(req.texts), elapsed_ms)
    return indexed


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=args.port)
