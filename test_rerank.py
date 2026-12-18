# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""
Functional test for the reranker server.

Run while the server is up:
  python test_rerank.py

Checks:
  - /health returns ok
  - /rerank returns scores in descending order
  - The most relevant chunk scores highest
  - Index field maps back to original input position
  - Empty texts list returns []
  - Response latency is printed
"""

import sys
import time
import urllib.request
import json

BASE = "http://localhost:8090"


def post(path, body):
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return json.loads(r.read())


def check(label, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {label}" + (f" — {detail}" if detail else ""))
    return condition


def main():
    all_ok = True

    # ── /health ──────────────────────────────────────────────────────────────
    print("\n── /health ──")
    try:
        h = get("/health")
        all_ok &= check("status=ok", h.get("status") == "ok", str(h))
    except Exception as e:
        print(f"  [FAIL] health check failed: {e}")
        sys.exit(1)

    # ── warmup (MPS kernel compilation on first call) ────────────────────────
    print("\n── warmup ──")
    post("/rerank", {"query": "warmup", "texts": ["warmup doc"], "truncate": True})
    print("  done")

    # ── /rerank basic ─────────────────────────────────────────────────────────
    print("\n── /rerank basic ──")
    query = "What is the capital of France?"
    texts = [
        "Berlin is the capital and largest city of Germany.",       # index 0 — wrong
        "Paris is the capital and largest city of France.",          # index 1 — correct
        "The Eiffel Tower is a famous landmark in Paris, France.",   # index 2 — related
        "London is the capital of the United Kingdom.",              # index 3 — wrong
    ]
    t0 = time.time()
    result = post("/rerank", {"query": query, "texts": texts, "truncate": True})
    elapsed_ms = (time.time() - t0) * 1000
    print(f"  Latency: {elapsed_ms:.1f}ms")

    all_ok &= check("returns 4 results", len(result) == 4, str(len(result)))
    all_ok &= check("all have index+score fields",
                    all("index" in r and "score" in r for r in result))

    # Scores should be descending
    scores = [r["score"] for r in result]
    all_ok &= check("scores are descending", scores == sorted(scores, reverse=True),
                    str(scores))

    # Find which original index scored highest
    top = result[0]["index"]
    all_ok &= check("correct chunk scores highest (index 1 or 2)", top in (1, 2),
                    f"top index={top}, score={result[0]['score']:.4f}")

    # Index field must cover all original positions
    returned_indices = sorted(r["index"] for r in result)
    all_ok &= check("index field covers all input positions",
                    returned_indices == [0, 1, 2, 3], str(returned_indices))

    # Print full ranking for inspection
    print("\n  Full ranking:")
    for r in result:
        print(f"    [{r['index']}] score={r['score']:.4f} → {texts[r['index']][:60]}")

    # ── /rerank empty ─────────────────────────────────────────────────────────
    print("\n── /rerank empty texts ──")
    result_empty = post("/rerank", {"query": "anything", "texts": []})
    all_ok &= check("empty texts → empty list", result_empty == [], str(result_empty))

    # ── latency target ────────────────────────────────────────────────────────
    print("\n── latency target (<50ms for 4 chunks) ──")
    all_ok &= check("latency < 50ms", elapsed_ms < 50, f"{elapsed_ms:.1f}ms")

    print(f"\n{'ALL TESTS PASSED' if all_ok else 'SOME TESTS FAILED'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
