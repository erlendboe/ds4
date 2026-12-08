#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Warm up the long-prefill / DSA indexer JIT shape so the first real
# long-context request does not pay the Triton compile spike.
#
# Started in the background by start.sh / start-dsv4.sh when
# WARMUP_LONG_PREFILL=1 (default).  Set WARMUP_LONG_PREFILL=0 to skip.
set -u

URL="${WARMUP_URL:-http://127.0.0.1:8000}"
MODEL="${WARMUP_MODEL:-deepseek-v4-flash-vision-exp}"
CHARS="${WARMUP_CHARS:-900000}"   # ~225K tokens, just under the 237K/258K shapes
TIMEOUT_S="${WARMUP_TIMEOUT_S:-3600}"

# Wait for the HTTP server (the engine may still be loading).
for _ in $(seq 1 900); do
  if curl -sf --max-time 2 "$URL/v1/models" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

python3 - "$URL" "$MODEL" "$CHARS" "$TIMEOUT_S" <<'PY'
import json
import sys
import time
import urllib.request

url, model, chars, timeout = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
unit = "The quick brown fox jumps over the lazy dog. "
text = (unit * (chars // len(unit) + 1))[:chars]
body = {
    "model": model,
    "prompt": text,
    "max_tokens": 1,
    "temperature": 0.0,
    "stream": False,
}
req = urllib.request.Request(
    url + "/v1/completions",
    json.dumps(body).encode(),
    {"Content-Type": "application/json"},
)
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode())
    usage = d.get("usage") or {}
    print(f"long-prefill warmup done in {time.time()-t0:.0f}s "
          f"(prompt_tokens={usage.get('prompt_tokens')})", flush=True)
except Exception as e:
    print(f"long-prefill warmup failed after {time.time()-t0:.0f}s: {e!r}", flush=True)
    sys.exit(1)
PY
