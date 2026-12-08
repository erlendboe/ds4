#!/usr/bin/env bash
# switch-to-new.sh - LEGACY shim.  The old /tmp/opencode launcher no longer
# exists.  Use the canonical ds4 launcher instead; this shim only preserves the
# old --no-spec spelling.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SPEC_METHOD="dspark"
for arg in "$@"; do
  case "$arg" in
    --no-spec) SPEC_METHOD="none" ;;
    --no-wait) : ;;  # canonical launcher runs in the foreground
    *) echo "ERROR: unknown argument: $arg" >&2; exit 1 ;;
  esac
done
echo "NOTE: switch-to-new.sh is legacy; running $ROOT/start.sh" >&2
SPEC_METHOD="$SPEC_METHOD" exec "$ROOT/start.sh"
