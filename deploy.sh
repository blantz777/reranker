#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

# Deploys the reranker like the other services (reranker#1): a release per commit, a smoke test,
# and the previous release back on failure.
#
#   deploy.sh              deploy this checkout's HEAD (refuses uncommitted changes)
#   deploy.sh --rollback   go back to the previous release
#   deploy.sh --list       the releases kept (* = current)
#
# Layout (~/ai-env/reranker):
#   releases/<time>-<commit>/   rerank_server.py, requirements.lock, venv -> ../../venvs/<lock hash>
#   venvs/<lock hash>/          built from requirements.lock with pip; rebuilt only when it changes
#   current -> releases/...     what the login agent runs (net.blantz.reranker.plist)
#   logs/reranker.log
# The newest 3 releases are kept, and the venvs they use.
#
# Smoke test: /health; a /rerank of two texts that ranks the relevant one first; when the plist
# names an --embed-model, an /embed that returns one vector (cluster-build#26); and on the LAN
# address, when the plist listens there (--host 0.0.0.0), a refusal (401) without the key and an
# answer (200) with the one in $KEY_FILE, or nothing at all when it listens on loopback only (reranker#4).
# Redirect output to a file; never pipe it.
set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
HOME_DIR=${RERANKER_HOME:-$HOME/ai-env/reranker}
LABEL=net.blantz.reranker
AGENT=$HOME/Library/LaunchAgents/$LABEL.plist
PYTHON=${RERANKER_PYTHON:-/opt/homebrew/bin/python3.12}
CURL=/usr/bin/curl
KEEP=3
KEY_FILE=${RERANKER_KEY_FILE:-$HOME/.config/ai-secrets/reranker.api-key}

mkdir -p "$HOME_DIR/releases" "$HOME_DIR/venvs" "$HOME_DIR/logs"
cd "$HOME_DIR"

current() { [[ -L current ]] && basename "$(readlink current)" || true; }

list() {
  local cur; cur=$(current)
  for r in $(ls releases | sort); do
    [[ $r == "$cur" ]] && echo "* $r" || echo "  $r"
  done
}

smoke() {
  echo "smoke reranker:"
  local ok=1
  if $CURL -fsS --max-time 10 http://localhost:8090/health >/dev/null; then
    echo "  ok    /health"
  else
    echo "  FAIL  /health" >&2; ok=0
  fi
  local out
  out=$($CURL -fsS --max-time 30 -H 'Content-Type: application/json' http://localhost:8090/rerank \
    -d '{"query":"What colour is the sky?","texts":["Bananas are yellow.","The sky is blue on a clear day."],"truncate":true}' || true)
  if [[ $out == '[{"index":1,'* ]]; then
    echo "  ok    /rerank ranks the relevant text first"
  else
    echo "  FAIL  /rerank: ${out:-no answer}" >&2; ok=0
  fi
  if grep -q -- '--embed-model' "$AGENT"; then
    out=$($CURL -fsS --max-time 30 -H 'Content-Type: application/json' http://localhost:8090/embed \
      -d '{"inputs":["class NodeGate {}"]}' || true)
    if [[ $out == '[['*']]' ]]; then
      echo "  ok    /embed returns a vector"
    else
      echo "  FAIL  /embed: ${out:0:200}" >&2; ok=0
    fi
  fi
  local lan code; lan=$(ipconfig getifaddr en0 2>/dev/null || true)
  if [[ -z $lan ]]; then
    echo "  skip  the LAN checks (no address on en0)"
  elif grep -qx '[[:space:]]*<string>0.0.0.0</string>' "$AGENT"; then
    # Listening on the LAN: this machine's own LAN address is another machine to the server (only
    # loopback is exempt), so it must refuse without the key and answer with it (reranker#4).
    code=$($CURL -s -o /dev/null -w '%{http_code}' --max-time 5 "http://$lan:8090/health" || true)
    if [[ $code == 401 ]]; then
      echo "  ok    the LAN address $lan refuses a caller without the key"
    else
      echo "  FAIL  /health on the LAN address $lan without a key answered ${code:-nothing}, not 401" >&2; ok=0
    fi
    code=$(printf 'Authorization: Bearer %s\n' "$(head -n 1 "$KEY_FILE")" |
      $CURL -s -o /dev/null -w '%{http_code}' --max-time 5 -H @- "http://$lan:8090/health" || true)
    if [[ $code == 200 ]]; then
      echo "  ok    the LAN address $lan answers a caller with the key"
    else
      echo "  FAIL  /health on the LAN address $lan with the key answered ${code:-nothing}, not 200" >&2; ok=0
    fi
  elif $CURL -fsS --max-time 5 "http://$lan:8090/health" >/dev/null 2>&1; then
    echo "  FAIL  answers on the LAN address $lan (should be loopback only)" >&2; ok=0
  else
    echo "  ok    not listening on the LAN ($lan)"
  fi
  [[ $ok == 1 ]] && echo "smoke reranker: passed"
  [[ $ok == 1 ]]
}

# Replaces the login agent's plist and loads it. `launchctl bootout` returns before launchd has
# unloaded the agent, and a bootstrap then fails with "5: Input/output error" (the first deploy,
# 2026-11-22, left the reranker down that way): wait until it is gone, and retry the bootstrap.
reload_agent() { # <plist to install>
  local domain
  domain="gui/$(id -u)"
  launchctl bootout "$domain/$LABEL" 2>/dev/null || true
  for _ in $(seq 1 30); do
    launchctl print "$domain/$LABEL" >/dev/null 2>&1 || break
    sleep 1
  done
  cp "$1" "$AGENT"
  for attempt in 1 2 3 4 5; do
    launchctl bootstrap "$domain" "$AGENT" 2>/dev/null && return 0
    sleep "$attempt"
  done
  echo "$LABEL: launchctl bootstrap failed" >&2
  return 1
}

# Installs the repo's plist when it differs from the installed one (reloading the agent), else
# restarts the agent; then waits for /health (restart.sh).
restart() {
  if ! cmp -s "$REPO/$LABEL.plist" "$AGENT"; then
    echo "$LABEL: installing the plist"
    reload_agent "$REPO/$LABEL.plist" || return 1
  fi
  "$REPO/restart.sh"
}

activate() { # <release>: point current at it, restart, smoke
  ln -sfh "releases/$1" current
  restart && smoke
}

prune() {
  local keep; keep=$(ls releases | sort | tail -n $KEEP)
  for r in releases/*; do
    [[ -e $r ]] || continue
    r=${r#releases/}
    grep -qx "$r" <<<"$keep" || { rm -rf "releases/$r"; echo "release: removed old $r"; }
  done
  local used=""
  for r in releases/*; do used+=" $(basename "$(readlink "$r/venv")")"; done
  for v in venvs/*; do
    [[ -e $v ]] || continue
    v=${v#venvs/}
    [[ " $used " == *" $v "* ]] || { rm -rf "venvs/$v"; echo "venv: removed unused $v"; }
  done
}

case "${1:-}" in
  --list) list; exit 0 ;;
  --rollback)
    cur=$(current)
    prev=$(ls releases | sort | grep -B1 -x "$cur" | head -1 || true)
    if [[ -z $cur || -z $prev || $prev == "$cur" ]]; then echo "no previous release" >&2; exit 1; fi
    echo "=== reranker: rolling back to $prev"
    activate "$prev"
    exit $? ;;
  "") ;;
  *) echo "usage: deploy.sh [--rollback|--list]" >&2; exit 2 ;;
esac

if [[ -n $(git -C "$REPO" status --porcelain -- rerank_server.py requirements.lock "$LABEL.plist") ]]; then
  echo "deploy.sh: commit rerank_server.py, requirements.lock and the plist first" >&2
  exit 1
fi
commit=$(git -C "$REPO" rev-parse --short HEAD)
rel="$(date +%Y%m%d-%H%M%S)-$commit"
mkdir "releases/$rel"
git -C "$REPO" archive HEAD rerank_server.py requirements.lock | tar -x -C "releases/$rel"

hash=$(shasum -a 256 "releases/$rel/requirements.lock" | cut -c1-12)
if [[ ! -f venvs/$hash/.complete ]]; then
  echo "venv: building $hash from requirements.lock"
  rm -rf "venvs/$hash"
  "$PYTHON" -m venv "venvs/$hash"
  "venvs/$hash/bin/pip" install --quiet --disable-pip-version-check -r "releases/$rel/requirements.lock"
  touch "venvs/$hash/.complete"
fi
ln -s "../../venvs/$hash" "releases/$rel/venv"

prev=$(current)
# The first deploy replaces the agent that ran from the git checkout: keep its plist to go back to.
[[ -z $prev && -f $AGENT ]] && cp "$AGENT" "$HOME_DIR/pre-release.plist"
echo "release: $rel (venv $hash)"
if activate "$rel"; then  # (a failure here must reach the rollback below, not end the script)
  prune
  echo "=== reranker: deployed $commit"
  exit 0
fi
echo "=== reranker: smoke test failed" >&2
if [[ -n $prev ]]; then
  echo "=== reranker: rolling back to $prev" >&2
  activate "$prev" || echo "=== reranker: the rollback failed too" >&2
elif [[ -f $HOME_DIR/pre-release.plist ]]; then
  echo "=== reranker: going back to the agent that ran from the git checkout" >&2
  rm -f current
  if reload_agent "$HOME_DIR/pre-release.plist" && "$REPO/restart.sh"; then
    echo "=== reranker: the checkout's agent runs again" >&2
  else
    echo "=== reranker: going back failed too: the reranker is DOWN" >&2
  fi
else
  echo "=== reranker: no previous release to go back to" >&2
fi
rm -rf "releases/$rel"
exit 1
