#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

# Restarts the reranker (login agent net.blantz.reranker) and waits for /health.
exec "$(dirname "$0")/../cluster-build/ops/restart-service.sh" net.blantz.reranker \
  http://localhost:8090/health 'rerank_server\.py'
