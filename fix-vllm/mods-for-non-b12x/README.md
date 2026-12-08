# mods-for-non-b12x

Snapshot of everything needed for the **old regular `vllm-node` (non-B12X)
0.34 server**:

- `mods/` - old custom mods (the actual mod directories).
- `install-scripts/` - old `install.sh`, `build-dsv4-image.sh`,
  `prebuild-mods.sh`, `start.sh`, `dsv4.yaml`, and
  `warmup_long_prefill.sh`.
- `install-scripts/start.sh` uses the old `vllm-node-dsv4-exl3:latest` image,
  `fp8_ds_mla` KV, and `instanttensor` loader.

Rebuild the old image:

```bash
cd ~/Applications/ds4/fix-vllm/mods-for-non-b12x
BASE_IMAGE=vllm-node:latest \
MODS_DIR="$PWD/mods" \
OUT_IMAGE=vllm-node-dsv4-exl3:latest \
FORCE=1 install-scripts/build-dsv4-image.sh
```

Install the old bundle into an eugr checkout:

```bash
cd ~/Applications/ds4/fix-vllm/mods-for-non-b12x
install-scripts/install.sh ~/spark-vllm-docker
```

The DSpark draft-experts patcher is dual-compatible: it handles both the
0.34/regular `model.py` anchor and the B12X `config.num_hash_layers` anchor.
