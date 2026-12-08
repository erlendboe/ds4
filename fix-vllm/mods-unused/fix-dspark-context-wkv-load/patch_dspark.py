#!/usr/bin/env python3
"""Patch the DSpark draft model load_weights to load context_wkv_proj.

The context_wkv_proj weight is a single fused MergedColumnParallelLinear
weight in the checkpoint (context_wkv_proj.weight) with no per-shard
shard_id. The load_weights passes loaded_weight.shard_id to the weight
loader, which does not exist on a plain tensor. Pass None so the weight
loader handles the fused weight.
"""
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/usr/local/lib/python3.12/dist-packages")

OLD = (
    "            if name.startswith(\"model.context_wkv_proj.\"):\n"
    "                param = params_dict[name]\n"
    "                param.weight_loader(param, loaded_weight, loaded_weight.shard_id)\n"
    "                loaded_params.add(name)\n"
    "                continue\n"
)
NEW = (
    "            if name.startswith(\"model.context_wkv_proj.\"):\n"
    "                param = params_dict[name]\n"
    "                param.weight_loader(param, loaded_weight)\n"
    "                loaded_params.add(name)\n"
    "                continue\n"
)


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    target = root / "vllm" / "models" / "deepseek_v4" / "nvidia" / "dspark.py"
    if not target.exists():
        print(f"{target} not found - skipping", file=sys.stderr)
        return 1
    text = target.read_text()
    if NEW in text:
        print(f"{target.name}: already patched")
        return 0
    n = text.count(OLD)
    if n != 1:
        print(f"{target.name}: anchor count {n} != 1 - skipping (base handles fused weight)")
        return 0
    text = text.replace(OLD, NEW, 1)
    target.write_text(text)
    for pyc in target.parent.glob("__pycache__/*"):
        pyc.unlink(missing_ok=True)
    print(f"{target.name}: patched context_wkv_proj weight load")
    return 0


if __name__ == "__main__":
    sys.exit(main())
