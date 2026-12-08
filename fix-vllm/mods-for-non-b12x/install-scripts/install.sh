#!/bin/bash
# install.sh - Set up DSV4 Flash Vision on DGX Spark
#
# Usage:
#   ./install.sh <eugr-docker-dir>
#
# Example:
#   ./install.sh ~/spark-vllm-docker

set -euo pipefail

# --- Configuration -----------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EUGR_DIR="${1:-}"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
MODEL_DIR="${ROOT}/model"
MODS_DIR="$(cd "${SCRIPT_DIR}/../mods" && pwd)"
RECIPE_FILE="${SCRIPT_DIR}/dsv4.yaml"
START_SCRIPT="${SCRIPT_DIR}/start.sh"
BUILD_SCRIPT="${SCRIPT_DIR}/build-dsv4-image.sh"
WARMUP_SCRIPT="${SCRIPT_DIR}/warmup_long_prefill.sh"

# GaelicThunder repo (for download/convert scripts)
GAELICTHUNDER_REPO="https://github.com/GaelicThunder/DeepSeek-V4-Flash-Vision-One-DGX-Spark"
GAELICTHUNDER_DIR="${ROOT}/.gaelicthunder"

# HuggingFace model IDs
MIXEDK_PACK="vcruz305/DeepSeek-V4-Flash-Vision-Exp-MixedK"
KALIBRATED_PACK="GaelicThunder/DeepSeek-V4-Flash-Vision-Exp-ablit-EXL3-Kalibrated"

# --- Validation --------------------------------------------------------------
if [[ -z "$EUGR_DIR" ]]; then
    echo "ERROR: eugr docker directory not specified" >&2
    echo "Usage: $0 <eugr-docker-dir>" >&2
    exit 1
fi

if [[ ! -d "$EUGR_DIR" ]]; then
    echo "ERROR: eugr docker directory not found: $EUGR_DIR" >&2
    exit 1
fi

if [[ ! -f "$EUGR_DIR/run-recipe.sh" ]]; then
    echo "ERROR: $EUGR_DIR does not look like an eugr spark-vllm-docker checkout" >&2
    echo "       (expected run-recipe.sh)" >&2
    exit 1
fi

echo "=== DSV4 Flash Vision Installer ==="
echo "eugr docker:  $EUGR_DIR"
echo "model dir:    $MODEL_DIR"
echo "mods dir:     $MODS_DIR"
echo ""

# --- Step 1: Download and convert model if needed ----------------------------
if [[ -f "${MODEL_DIR}/tp1/rank-sliced-tp1-manifest.json" ]]; then
    echo "=== Model already converted - skipping download/convert"
else
    echo "=== Model not found - downloading and converting"

    # Clone GaelicThunder repo if not present
    if [[ ! -d "$GAELICTHUNDER_DIR" ]]; then
        echo "--- Cloning GaelicThunder repo"
        git clone "$GAELICTHUNDER_REPO" "$GAELICTHUNDER_DIR"
    fi

    cd "$GAELICTHUNDER_DIR"

    # Download and convert (MixedK route)
    echo "--- Downloading MixedK pack (~95 GB)"
    PACK=mixedk scripts/download.sh

    echo "--- Converting to rank-sliced tp1 layout (~30 min)"
    PACK=mixedk scripts/convert.sh

    # Link the converted checkpoint into our model dir
    echo "--- Linking converted checkpoint"
    mkdir -p "$MODEL_DIR"
    ln -sfn "${GAELICTHUNDER_DIR}/models/deepseek-v4-flash-vision-spark/tp1" \
            "${MODEL_DIR}/tp1"
    ln -sfn "${GAELICTHUNDER_DIR}/models/deepseek-v4-flash-vision-spark/dspark-draft-k64" \
            "${MODEL_DIR}/dspark-draft-k64"

    cd "$ROOT"
    echo "=== Model download and conversion complete"
fi

# --- Step 2: Copy/refresh mods into eugr docker directory --------------------
echo ""
echo "=== Copying mods to eugr docker directory"

if [[ ! -d "$MODS_DIR" ]]; then
    echo "ERROR: mods directory not found: $MODS_DIR" >&2
    exit 1
fi

mkdir -p "${EUGR_DIR}/mods"

COPIED=0
for mod in "$MODS_DIR"/*/; do
    mod_name="$(basename "$mod")"
    dest="${EUGR_DIR}/mods/${mod_name}"
    # Refresh (overwrite) so updated mods always propagate. Mods are idempotent
    # patch scripts, so overwriting is safe.
    rm -rf "$dest"
    cp -r "$mod" "$dest"
    echo "--- Installed mod: $mod_name"
    COPIED=$((COPIED + 1))
done

echo "=== Mods installed: $COPIED"

# --- Step 3: Copy recipe -----------------------------------------------------
echo ""
echo "=== Copying recipe"

if [[ ! -f "$RECIPE_FILE" ]]; then
    echo "ERROR: recipe file not found: $RECIPE_FILE" >&2
    exit 1
fi

RECIPE_NAME="$(basename "$RECIPE_FILE")"
RECIPE_DEST="${EUGR_DIR}/recipes/${RECIPE_NAME}"
cp "$RECIPE_FILE" "$RECIPE_DEST"
echo "=== Recipe installed: $RECIPE_NAME"

# Also copy the GaelicThunder reference files if present
if [[ -d "${ROOT}/reference" ]]; then
    if [[ -d "${EUGR_DIR}/reference" ]]; then
        echo "--- Skipping reference (already exists)"
    else
        cp -r "${ROOT}/reference" "${EUGR_DIR}/reference/"
        echo "=== Reference files copied"
    fi
fi

# --- Step 4: Copy start script and build script ------------------------------
echo ""
echo "=== Copying start script and build script"

START_DEST="${EUGR_DIR}/start-dsv4.sh"
cp "$START_SCRIPT" "$START_DEST"
chmod +x "$START_DEST"
echo "=== Start script installed: start-dsv4.sh"

WARMUP_DEST="${EUGR_DIR}/warmup_long_prefill.sh"
cp "$WARMUP_SCRIPT" "$WARMUP_DEST"
chmod +x "$WARMUP_DEST"
echo "=== Long-prefill warmup installed: warmup_long_prefill.sh"

BUILD_DEST="${EUGR_DIR}/build-dsv4-image.sh"
cp "$BUILD_SCRIPT" "$BUILD_DEST"
chmod +x "$BUILD_DEST"
echo "=== Build script installed: build-dsv4-image.sh"

# --- Done --------------------------------------------------------------------
echo ""
echo "=== Installation complete"
echo ""
echo "To build the pre-baked image and start the server:"
echo "  cd $EUGR_DIR"
echo "  ./start-dsv4.sh"
echo ""
echo "The start script builds the image automatically if it is missing."
echo "After updating the eugr vLLM base image, rebuild the image with:"
echo "  ./start-dsv4.sh --rebuild"
echo "  (or REBUILD=1 ./start-dsv4.sh)"
echo ""
