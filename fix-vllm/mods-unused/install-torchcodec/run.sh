#!/bin/bash
# install-torchcodec/run.sh
# vLLM probes for the optional `torchcodec` package when choosing the image
# decoder. Without it, vLLM prints a noisy traceback on startup:
#
#   Module torchcodec.decoders was found but failed to import
#   ModuleNotFoundError: No module named 'torchcodec'
#
# The message is harmless (vLLM falls back to Pillow), but installing
# torchcodec silences it and enables the faster native image decoder.
#
# The 0.17.x wheels bundle FFmpeg, so no system FFmpeg is required. The
# wheel is matched to the interpreter's platform automatically by pip.

set -e

PREFIX="[install-torchcodec]"
TORCHCODEC_VERSION="${TORCHCODEC_VERSION:-0.17.0}"

# Idempotency check: skip if a working torchcodec is already installed.
if python3 - <<'PYEOF' >/dev/null 2>&1
import torchcodec
from torchcodec.decoders import decode_image  # noqa: F401
PYEOF
then
    echo "$PREFIX already installed and importable - skipping"
    exit 0
fi

echo "$PREFIX installing torchcodec==${TORCHCODEC_VERSION}..."
pip install --no-cache-dir "torchcodec==${TORCHCODEC_VERSION}" 2>&1 | tail -3

# Verify the import works (the vLLM probe does a real import, not just a
# find_spec), so a broken install fails the build instead of silently
# leaving the warning in place.
if ! python3 - <<'PYEOF'
import torchcodec
from torchcodec.decoders import decode_image  # noqa: F401
print("torchcodec", torchcodec.__version__, "importable")
PYEOF
then
    echo "$PREFIX ERROR: torchcodec installed but not importable" >&2
    exit 1
fi

echo "$PREFIX done"
