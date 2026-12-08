#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# install.sh - Download the DSpark drafters + target pack from Hugging Face.
#
# Usage:
#   ./install.sh [MODEL_DIR] [--full|--drafters-only]
#
# Downloads the per-stage drafters into MODEL_DIR and points start.sh at it. The
# target pack (tp1/) is downloaded from the public GaelicThunder repo (the
# drafters are built from its MTP layers). Also asks for the spark-vllm-docker
# directory (used for RUN_RECIPE) unless it is set in the environment.
#
#   MODEL_DIR (optional)  Directory to install into. Defaults to:
#                           - ~/models/deepseek-v4-flash-vision-kalibrated-spark
#                             if the old model is already installed there (only
#                             the new per-stage drafters are downloaded), or
#                           - ~/models/deepseek-v4-flash-vision-kalibrated-perstage
#                             for a fresh install.
#
# If the model is already downloaded, prints "model already downloaded" and
# exits without downloading. If the 'hf' command is missing, prints a warning
# and tells you how to download manually.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

REPO="erlendboe/DeepSeek-V4-Flash-Vision-Exp-ablit-EXL3-Kalibrated-perstage"
REPO_URL="https://huggingface.co/${REPO}"
TARGET_REPO="GaelicThunder/DeepSeek-V4-Flash-Vision-Exp-ablit-EXL3-Kalibrated"
TARGET_URL="https://huggingface.co/${TARGET_REPO}"
OLD_MODEL_DIR="${HOME}/models/deepseek-v4-flash-vision-kalibrated-spark"
NEW_MODEL_DIR="${HOME}/models/deepseek-v4-flash-vision-kalibrated-perstage"
SPARK_VLLM_DOCKER_DEFAULT="${HOME}/Applications/spark-vllm-docker"

# Write a default value into start.sh, using ${HOME} when the path is under
# $HOME and the absolute path otherwise.
home_default() {
    local path="$1"
    if [[ "$path" == "${HOME}/"* ]]; then
        printf '${HOME}/%s' "${path#${HOME}/}"
    else
        printf '%s' "$path"
    fi
}

# Point start.sh at the given model directory and spark-vllm-docker directory by
# replacing their defaults.
update_start() {
    local dir="$1"
    local model_default
    model_default=$(home_default "$dir")
    local escaped
    escaped=$(printf '%s' "$model_default" | sed 's/[&|\\]/\\&/g')
    sed -i "s#^MODEL_DIR=\"\${MODEL_DIR:-.*}\"#MODEL_DIR=\"\${MODEL_DIR:-$escaped}\"#" start.sh

    local recipe="${SPARK_VLLM_DOCKER_DIR}/run-recipe.sh"
    local recipe_default
    recipe_default=$(home_default "$recipe")
    local escaped_recipe
    escaped_recipe=$(printf '%s' "$recipe_default" | sed 's/[&|\\]/\\&/g')
    sed -i "s#^RUN_RECIPE=\"\${RUN_RECIPE:-.*}\"#RUN_RECIPE=\"\${RUN_RECIPE:-$escaped_recipe}\"#" start.sh
}

usage() {
    cat <<EOF
Usage: ./install.sh [MODEL_DIR] [--full|--drafters-only]

Downloads the per-stage drafters into MODEL_DIR and points start.sh at it. The
target pack (tp1/) is downloaded from the public GaelicThunder repo.

  MODEL_DIR (optional)  Directory to install into. Defaults to:
                          - ${OLD_MODEL_DIR}
                            if the old model is already installed there (only
                            the new per-stage drafters are downloaded), or
                          - ${NEW_MODEL_DIR}
                            for a fresh install.

  --full             Re-download the target pack (tp1/) even if it is already
                     present.
  --drafters-only    Download only the new per-stage drafters (requires the
                     target pack to be already installed).

  SPARK_VLLM_DOCKER_DIR  Directory containing run-recipe.sh (used for
                     RUN_RECIPE). Defaults to ${SPARK_VLLM_DOCKER_DEFAULT}.
                     If unset, install.sh looks for a spark-vllm-docker
                     directory under $HOME and uses it when exactly one is
                     found; otherwise it prompts.

Examples:
  ./install.sh
  ./install.sh ${NEW_MODEL_DIR}
  ./install.sh ${OLD_MODEL_DIR} --drafters-only
EOF
}

FULL=0
DRAFTERS_ONLY=0
MODEL_DIR=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --full) FULL=1; shift ;;
        --drafters-only) DRAFTERS_ONLY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) MODEL_DIR="$1"; shift ;;
    esac
done

# Resolve MODEL_DIR (auto-detect when not given).
if [[ -z "$MODEL_DIR" ]]; then
    if [[ -f "$OLD_MODEL_DIR/tp1/config.json" ]]; then
        MODEL_DIR="$OLD_MODEL_DIR"
        echo "Old model already installed at $MODEL_DIR — downloading only the new drafters."
    else
        MODEL_DIR="$NEW_MODEL_DIR"
        echo "No old model found — installing to $MODEL_DIR."
    fi
fi

# Resolve the spark-vllm-docker directory (used for RUN_RECIPE).
# If set in the environment, use it. Otherwise look for a spark-vllm-docker
# directory under $HOME; if exactly one is found, use it; otherwise prompt.
if [[ -z "${SPARK_VLLM_DOCKER_DIR+x}" ]]; then
    mapfile -t found < <(find "$HOME" -maxdepth 3 -type d -name "spark-vllm-docker" 2>/dev/null)
    if [[ "${#found[@]}" -eq 1 ]]; then
        SPARK_VLLM_DOCKER_DIR="${found[0]}"
        echo "Using spark-vllm-docker directory: ${SPARK_VLLM_DOCKER_DIR}"
        echo "To change it, set SPARK_VLLM_DOCKER_DIR=<path> and rerun install.sh, or edit RUN_RECIPE in start.sh."
    elif [[ "${#found[@]}" -gt 1 ]]; then
        read -r -p "Multiple spark-vllm-docker directories found. Which to use? [${SPARK_VLLM_DOCKER_DEFAULT}]: " answer
        if [[ -n "$answer" ]]; then SPARK_VLLM_DOCKER_DIR="$answer"; else SPARK_VLLM_DOCKER_DIR="$SPARK_VLLM_DOCKER_DEFAULT"; fi
    else
        read -r -p "spark-vllm-docker directory (contains run-recipe.sh) [${SPARK_VLLM_DOCKER_DEFAULT}]: " answer
        if [[ -n "$answer" ]]; then SPARK_VLLM_DOCKER_DIR="$answer"; else SPARK_VLLM_DOCKER_DIR="$SPARK_VLLM_DOCKER_DEFAULT"; fi
    fi
fi

if ! command -v hf >/dev/null 2>&1; then
    echo "WARNING: 'hf' command not found. Install the Hugging Face CLI, or download the model manually from:" >&2
    echo "  ${REPO_URL}  (the per-stage drafters)" >&2
    echo "  ${TARGET_URL}  (the target pack, tp1/)" >&2
    echo "into a directory, then set MODEL_DIR to that directory." >&2
    exit 1
fi

# Already downloaded?  Requires the target pack AND at least one per-stage drafter.
if [[ -f "$MODEL_DIR/tp1/config.json" && -f "$MODEL_DIR/dspark-draft-k128-perstage/config.json" ]]; then
    echo "model already downloaded"
    update_start "$MODEL_DIR"
    exit 0
fi

mkdir -p "$MODEL_DIR"

# Download the target pack (tp1/) from the public GaelicThunder repo, and the
# per-stage drafters from the erlendboe repo.
if [[ "$DRAFTERS_ONLY" == "1" ]]; then
    if [[ ! -f "$MODEL_DIR/tp1/config.json" ]]; then
        echo "ERROR: --drafters-only requires the target pack to be installed at $MODEL_DIR/tp1" >&2
        exit 1
    fi
    echo "=== Downloading only the new per-stage drafters into $MODEL_DIR"
    HF_HUB_DISABLE_PROGRESS_BARS=0 hf download "$REPO" --local-dir "$MODEL_DIR" --include "dspark-draft-*-perstage/*"
elif [[ "$FULL" == "1" || ! -f "$MODEL_DIR/tp1/config.json" ]]; then
    echo "=== Downloading the target pack (tp1/) from ${TARGET_REPO} (public, no token needed)"
    HF_HUB_DISABLE_PROGRESS_BARS=0 hf download "$TARGET_REPO" --local-dir "$MODEL_DIR" --include "tp1/*"
    echo "=== Downloading the per-stage drafters from ${REPO}"
    HF_HUB_DISABLE_PROGRESS_BARS=0 hf download "$REPO" --local-dir "$MODEL_DIR" --include "dspark-draft-*-perstage/*"
else
    echo "=== Target pack already present at $MODEL_DIR/tp1 — downloading only the new drafters"
    HF_HUB_DISABLE_PROGRESS_BARS=0 hf download "$REPO" --local-dir "$MODEL_DIR" --include "dspark-draft-*-perstage/*"
fi

# Verify the download produced what we need.
if [[ "$DRAFTERS_ONLY" != "1" && ! -f "$MODEL_DIR/tp1/config.json" ]]; then
    echo "ERROR: download did not produce $MODEL_DIR/tp1/config.json" >&2
    exit 1
fi
if [[ ! -f "$MODEL_DIR/dspark-draft-k128-perstage/config.json" ]]; then
    echo "ERROR: download did not produce the per-stage drafters" >&2
    exit 1
fi

echo "=== Downloaded. Pointing start.sh at $MODEL_DIR"
update_start "$MODEL_DIR"
echo "Done."
