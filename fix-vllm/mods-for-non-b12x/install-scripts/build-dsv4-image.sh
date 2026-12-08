#!/bin/bash
# build-dsv4-image.sh - Build the pre-baked DSV4 vLLM image.
#
# The pre-baked image = B12X base vLLM + EXL3 plugin + all required mods,
# committed as a single image. The recipe (dsv4.yaml) then runs this
# image directly with NO mods applied at launch, so startup is fast and mods
# cannot abort the launch.
#
# Usage:
#   ./build-dsv4-image.sh [OUT_IMAGE]
#
# Environment:
#   BASE_IMAGE   base image to build from   (default: vllm-node:latest)
#   OUT_IMAGE    image tag to produce        (default: vllm-node-dsv4-exl3:latest)
#   MODS_DIR     directory holding the mods  (default: <script_dir>/../mods)
#   FORCE        "1" rebuild even if OUT_IMAGE exists
#
# The build runs a container with host networking (the EXL3 plugin clones from
# GitHub and compiles exllamav3), applies each mod, then commits the result.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_IMAGE="${BASE_IMAGE:-vllm-node:latest}"
OUT_IMAGE="${OUT_IMAGE:-${1:-vllm-node-dsv4-exl3:latest}}"
if [[ -d "${SCRIPT_DIR}/mods" ]]; then
    MODS_DIR="${MODS_DIR:-${SCRIPT_DIR}/mods}"
else
    MODS_DIR="${MODS_DIR:-$(cd "${SCRIPT_DIR}/../mods" && pwd)}"
fi
FORCE="${FORCE:-0}"
BUILD_NAME="dsv4-build-$$"

# Mods to bake in, in apply order. The EXL3 plugin must come first so the
# exl3-* mods can patch vllm_exl3. Obsolete mods (targets removed in the new
# vLLM, e.g. b12x.py) are intentionally NOT listed here.
MODS=(
    install-torchcodec
    vllm-exl3-plugin
    fix-dsv4-optional-scale
    fix-dsv4-expert-mapping
    fix-exl3-fp8-delegate
    fix-exl3-empty-moe-markers
    fix-exl3-skip-empty-experts
    fix-dsv4-sm12x-oproj
    fix-dsv4-vl-image-dtype
    fix-dsv4-sm12x-workspace
    fix-dspark-buffer-load
    fix-dspark-context-wkv-load
    fix-dspark-draft-experts
    fix-dsv4-topk-draft-experts
    fix-dsv4-toolresult-image
)

echo "=== build-dsv4-image.sh"
echo "  base image:  $BASE_IMAGE"
echo "  out image:   $OUT_IMAGE"
echo "  mods dir:    $MODS_DIR"
echo "  mods:        ${#MODS[@]}"
echo ""

if [[ "$FORCE" != "1" ]] && docker image inspect "$OUT_IMAGE" >/dev/null 2>&1; then
    echo "--- $OUT_IMAGE already exists (set FORCE=1 to rebuild)"
    exit 0
fi

for m in "${MODS[@]}"; do
    if [[ ! -d "$MODS_DIR/$m" ]]; then
        echo "ERROR: mod not found: $MODS_DIR/$m" >&2
        exit 1
    fi
done

cleanup() { docker rm -f "$BUILD_NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo "--- starting build container"
docker rm -f "$BUILD_NAME" >/dev/null 2>&1 || true
docker run -d --name "$BUILD_NAME" --network host \
    --entrypoint /bin/bash "$BASE_IMAGE" -c "sleep infinity" >/dev/null

echo "--- applying mods"
docker exec "$BUILD_NAME" mkdir -p /mods
for m in "${MODS[@]}"; do
    echo "  [mod] $m"
    docker cp "$MODS_DIR/$m" "$BUILD_NAME:/mods/$m" >/dev/null
    if ! docker exec "$BUILD_NAME" bash -lc "cd /mods/$m && chmod +x run.sh && ./run.sh"; then
        echo "ERROR: mod failed: $m" >&2
        exit 1
    fi
done

echo "--- committing $OUT_IMAGE"
docker commit "$BUILD_NAME" "$OUT_IMAGE" >/dev/null
echo "=== done: $OUT_IMAGE"
