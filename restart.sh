#!/bin/bash
# Restarts the reranker (login agent com.lantz.reranker) and waits for /health.
exec "$(dirname "$0")/../cluster-build/ops/restart-service.sh" com.lantz.reranker \
  http://localhost:8090/health 'rerank_server\.py'
