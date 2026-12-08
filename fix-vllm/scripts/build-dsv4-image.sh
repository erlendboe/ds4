#!/bin/bash
# build-dsv4-image.sh - Build the pre-baked DSV4 vLLM image.
#
# The pre-baked image = B12X base vLLM + EXL3 plugin + all required mods,
# committed as a single image. The recipe (dsv4-432.yaml) then runs this
# image directly with NO mods applied at launch, so startup is fast and mods
# cannot abort the launch.
#
# Usage:
#   ./build-dsv4-image.sh [OUT_IMAGE]
#
# Environment:
#   BASE_IMAGE   base image to build from   (default: vllm-node-b12x:latest,
#                the build-and-copy.sh --exp-b12x output; the mods below add
#                everything the GaelicThunder overlay baked in)
#   OUT_IMAGE    image tag to produce        (default: vllm-node-dsv4-b12x-sparkinfmoe:latest)
#   MODS_DIR     directory holding the mods  (default: <script_dir>/../mods)
#   MOD_PROFILE  mod set to apply            (default: sparkinfmoe, the
#                production configuration the ds4 launcher (start.sh) serves;
#                see the profile lists below)
#   FORCE        "1" rebuild even if OUT_IMAGE exists
#
# The build runs a container with host networking (the EXL3 plugin clones from
# GitHub and compiles exllamav3), applies each mod, then commits the result.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_IMAGE="${BASE_IMAGE:-vllm-node-b12x:latest}"
OUT_IMAGE="${OUT_IMAGE:-${1:-vllm-node-dsv4-b12x-sparkinfmoe:latest}}"
if [[ -d "${SCRIPT_DIR}/mods" ]]; then
    MODS_DIR="${MODS_DIR:-${SCRIPT_DIR}/mods}"
else
    MODS_DIR="${MODS_DIR:-${SCRIPT_DIR}/../mods}"
fi
FORCE="${FORCE:-0}"
BUILD_NAME="dsv4-build-$$"

# Reproducible build: start from the clean vllm-node-b12x image (the
# build-and-copy.sh --exp-b12x output), then apply the GaelicThunder overlay
# mods (EXL3 plugin + target-model fixes + b12x page-size / wo-projection +
# DSpark draft-config + instanttensor + mm-prefix + nvfp4_ds_mla), then the
# profile-specific mods. display-kv-mod is omitted: the new firmware handles the
# display card, so the DRM unlock / Display-KV shim is no longer needed.
#
# Re-applying every EXL3 patch on a base that already carries them makes target
# loading exceed unified memory at ~88% — the all-mods approach does not work.
# The default MOD_PROFILE is sparkinfmoe, the PRODUCTION configuration the ds4
# launcher (start.sh) serves: sparkinfer compressed-MLA + sparkinfer-moe swap.
# Set MOD_PROFILE=lean for the minimal subset.
MOD_PROFILE="${MOD_PROFILE:-sparkinfmoe}"

# Mods sourced from the GaelicThunder recipe's DSV4-One-DGX-Spark overlay
# (../DeepSeek-V4-Flash-Vision-One-DGX-Spark/overlay/dsvision). This list is
# the subset of the B12X mod set whose patch targets live in that overlay
# (the EXL3 plugin + target-model fixes). These are REQUIRED for every profile
# when building from the clean vllm-node-b12x image.
GAELICTHUNDER_MODS=(
    vllm-exl3-plugin
    fix-dsv4-optional-scale
    fix-dsv4-expert-mapping
    fix-exl3-empty-moe-markers
    fix-exl3-skip-empty-experts
)

# BASE_MODS = GAELICTHUNDER_MODS + the mods that were historically lumped into
# GAELICTHUNDER_MODS but are NOT from the ../DeepSeek-V4-Flash-Vision-One-DGX-
# Spark/overlay/dsvision overlay (the B12X / instanttensor / DSpark / nvfp4
# MLA fixes). Every profile builds on BASE_MODS; the profile lists below add
# only the mods on top of them.
BASE_MODS=(
    "${GAELICTHUNDER_MODS[@]}"
    fix-dsv4-sm12x-oproj
    fix-dsv4-vl-image-dtype
    fix-dsv4-sm12x-workspace
    fix-dspark-buffer-load
    fix-dspark-draft-config
    fix-dsv4-nvfp4-mla
    fix-b12x-indexed-page-size
    fix-b12x-wo-projection-fused
    fix-instanttensor-determine-buffer-size
    fix-instanttensor-order-check
)

FAST_MODS=(
    "${BASE_MODS[@]}"
    fix-nvfp4-swa-write
    fix-nvfp4-block-stride
    fix-nvfp4-rope-delta
    adapt-dummy-blocks-per-group
    fix-dspark-draft-experts
    fix-dsv4-topk-draft-experts
    fix-dsv4-toolresult-image
)

LEAN_MODS=(
    "${BASE_MODS[@]}"
    fix-anthropic-parallel-tools
    fix-exl3-fp8-delegate
    fix-b12x-mhc-env-gate
    adapt-dummy-blocks-per-group
    fix-dspark-draft-experts
    fix-dsv4-topk-draft-experts
    fix-dsv4-toolresult-image
    fix-nvfp4-swa-write
    fix-nvfp4-prefill-gather
    fix-nvfp4-block-stride
    fix-nvfp4-rope-delta
)

# Sparkinfer variant: the lean EXL3/capture fixes plus the sparkinfer package
# (installed by port-sparkinfer-mla for the sparkinfer-moe-swap MoE). The
# attention now routes through FlashInfer b12x (the base already does this), so
# the SparkInfer-prefill fixes (fix-sparkinfer-rope-delta /
# fix-sparkinfer-nvfp4-gather) and the DBG-print stripper (fix-silence-dbg) are
# no longer applied here; they are preserved under mods-for-sparkinfer/ and
# mods-unused/ respectively.
# diag-nvfp4-decode is diagnostic-only and lives in DIAG_MODS, not here.
SPARKINFER_MODS=(
    "${LEAN_MODS[@]}"
    port-sparkinfer-mla
)

# Full dsvision stack: sparkinfer compressed-MLA + the K2-patched in-tree EXL3
# config whose routed-expert MoE runs sparkinfer's mixed-trellis fused_moe
# (matches the old dsvision-spark server's decode speed).
SPARKINFMOE_MODS=(
    "${SPARKINFER_MODS[@]}"
    sparkinfer-moe-swap
)

# Fault-finding build: LEAN_MODS plus the diagnostic dump fixers, so the
# [DBG]/[DBG-*] prints (which the clean base does not bake in, and the
# production profile no longer strips) are available. Use MOD_PROFILE=diag and
# set the VLLM_DIAG_* env vars to "1" to capture diagnostics.
DIAG_MODS=()
for _m in "${LEAN_MODS[@]}"; do
    DIAG_MODS+=("$_m")
done
DIAG_MODS+=(fix-dbg-dumps diag-kv-layout diag-nvfp4-decode)

case "$MOD_PROFILE" in
    fast) MODS=("${FAST_MODS[@]}") ;;
    lean) MODS=("${LEAN_MODS[@]}") ;;
    sparkinfer) MODS=("${SPARKINFER_MODS[@]}") ;;
    sparkinfmoe) MODS=("${SPARKINFMOE_MODS[@]}") ;;
    diag) MODS=("${DIAG_MODS[@]}") ;;

    *) echo "ERROR: unknown MOD_PROFILE: $MOD_PROFILE (use fast, lean, diag, sparkinfer, or sparkinfmoe)" >&2; exit 1 ;;
esac

echo "=== build-dsv4-image.sh"
echo "  base image:  $BASE_IMAGE"
echo "  out image:   $OUT_IMAGE"
echo "  mods dir:    $MODS_DIR"
echo "  mods:        ${#MODS[@]} ($MOD_PROFILE profile)"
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
