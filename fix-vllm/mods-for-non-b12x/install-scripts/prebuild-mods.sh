#!/bin/bash
# prebuild-mods.sh - Apply the recipe mods ONCE into the vllm-node image so
# subsequent launches are fast and work offline (no downloads at launch).
#
# Usage:  ./prebuild-mods.sh [eugr-dir]
#         eugr-dir defaults to ${HOME}/Applications/spark-vllm-docker
#
# After this, `start.sh` launches from an image that already has all mods
# applied: the per-launch mod application is skipped (idempotent), so boot is
# fast and needs no internet. The original base image is kept as vllm-node-base.
set -euo pipefail
DS4_DIR="${DS4_DIR:-$(d=$(dirname "$0"); while [ ! -d "$d/fix-vllm" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done; echo "$d")}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EUGR_DIR="${1:-${EUGR_DIR:-${HOME}/Applications/spark-vllm-docker}}"
cd "$EUGR_DIR"

RECIPE="recipes/recipe.yaml"
BASE_IMAGE=$(python3 -c "import yaml; r=yaml.safe_load(open('$RECIPE')); print(r.get('container', 'vllm-node'))")
BASE_BACKUP="${BASE_IMAGE}-base"
TMP_CONTAINER="prebuild-mods"
MODELS_DIR="${MODELS_DIR:-${HOME}/models/deepseek-v4-flash-vision-kalibrated-spark}"

# 1. Ensure the base image exists (build only if missing).
if ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
    echo "=== Building base $BASE_IMAGE image..."
    ./run-recipe.sh "$RECIPE" --build-only --solo
fi

# 2. Backup the base image (only once, so re-runs keep the original base).
if ! docker image inspect "$BASE_BACKUP" >/dev/null 2>&1; then
    docker tag "$BASE_IMAGE" "$BASE_BACKUP"
fi

# 3. Launch a temporary container from the ORIGINAL base image (host network = internet).
docker rm -f "$TMP_CONTAINER" >/dev/null 2>&1 || true
docker run -d --name "$TMP_CONTAINER" --network host --entrypoint /bin/bash \
    --gpus all \
    -v "$MODELS_DIR:/models/dsv4-vision:ro" \
    "$BASE_BACKUP" -lc 'sleep infinity'

# 4. Apply all recipe mods (copy + run run.sh), exactly as launch-cluster.sh does.
mods=$(python3 -c "import yaml; r=yaml.safe_load(open('$RECIPE')); print('\n'.join(r.get('mods', [])))")
for mod in $mods; do
    name=$(basename "$mod")
    echo "=== Applying mod: $mod"
    docker exec -w / "$TMP_CONTAINER" mkdir -p "/workspace/mods/$name"
    docker cp "$mod/." "$TMP_CONTAINER:/workspace/mods/$name/"
    docker exec -w / "$TMP_CONTAINER" bash -c "cd /workspace/mods/$name && chmod +x run.sh && ./run.sh"
done

# 5. Commit the mods-applied container as the base image tag.
echo "=== Committing mods-applied image as $BASE_IMAGE..."
docker commit "$TMP_CONTAINER" "$BASE_IMAGE"

# 6. Clean up.
docker rm -f "$TMP_CONTAINER" >/dev/null 2>&1 || true
echo "=== Done. $BASE_IMAGE now has mods pre-applied; original saved as $BASE_BACKUP."
