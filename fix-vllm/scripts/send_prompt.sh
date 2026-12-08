#!/bin/bash
# send_prompt.sh - Send diagnostic prompts to the server on :8000 and print
# the content, reasoning, finish_reason and timing. Use this to test whether
# the NEW vLLM produces correct answers (not just reasoning/garbled output).
#
# Usage:  ./send_prompt.sh [PORT] [MAX_TOKENS]
#   PORT      default 8000
#   MAX_TOKENS default 200  (must be high enough to fit reasoning + answer)

set -euo pipefail

PORT="${1:-8000}"
MAX_TOKENS="${2:-200}"
MODEL="deepseek-v4-flash-vision-exp"
BASE="http://localhost:${PORT}/v1/chat/completions"

send() {
    local label="$1"
    local prompt="$2"
    echo "=== ${label}"
    echo "PROMPT: ${prompt}"
    local start=$(date +%s)
    local out
    out=$(curl -s -m 300 "$BASE" -H 'Content-Type: application/json' \
        -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"${prompt}\"}],\"max_tokens\":${MAX_TOKENS},\"stream\":false}" 2>&1)
    local end=$(date +%s)
    echo "$out" | python3 -c '
import sys, json, time
try:
    d = json.load(sys.stdin)
    c = d["choices"][0]
    m = c["message"]
    print("  content:   ", repr(m.get("content"))[:300])
    print("  reasoning: ", repr(m.get("reasoning"))[:200])
    print("  finish:    ", c["finish_reason"])
    print("  usage:     ", d["usage"])
except Exception as e:
    print("  RAW:", sys.stdin.read()[:500] if not sys.stdin.read() else e)
'
    echo "  elapsed:   $((end - start))s"
    echo ""
}

send "math" "What is 2+2? Answer with just the number."
send "counting" "Count from 1 to 20."
send "reasoning" "Think step by step: If a train travels 60 km in 2 hours, what is its average speed?"
send "facts" "Name the capital of France."
send "long" "Write a short 3-sentence paragraph about the ocean. Be concise."
