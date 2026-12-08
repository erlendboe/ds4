#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Patch DSpark draft-model loading to use the draft model config.

load_dspark_model builds draft_vllm_config via dataclasses.replace(vllm_config)
without overriding model_config, so the draft model's MoE layers read the
TARGET config's n_routed_experts (e.g. 256) instead of the draft config's
(96). That makes mtp.{i}.ffn.gate.bias_vl / e_score_correction_bias (size 96)
fail to load into model.layers.{i}.ffn.gate.* params (size 256).

Set model_config=draft_model_config so the draft model is built with its own
config (expert count, hidden layers, MTP layers).
"""
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/usr/local/lib/python3.12/dist-packages")

OLD = (
    "        load_config=get_pp_safe_draft_load_config(vllm_config.load_config),\n"
    "    )\n"
)
NEW = (
    "        load_config=get_pp_safe_draft_load_config(vllm_config.load_config),\n"
    "        model_config=draft_model_config,\n"
    "    )\n"
)


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    target = root / "vllm" / "v1" / "worker" / "gpu" / "spec_decode" / "dspark" / "utils.py"
    if not target.exists():
        print(f"{target} not found - skipping", file=sys.stderr)
        return 1
    text = target.read_text()
    if NEW in text:
        print(f"{target.name}: already patched")
        return 0
    if OLD not in text:
        print(f"{target.name}: anchor not found", file=sys.stderr)
        return 1
    text = text.replace(OLD, NEW, 1)
    target.write_text(text)
    for pyc in target.parent.glob("__pycache__/*"):
        pyc.unlink(missing_ok=True)
    print(f"{target.name}: patched to use draft model config")
    return 0


if __name__ == "__main__":
    sys.exit(main())
