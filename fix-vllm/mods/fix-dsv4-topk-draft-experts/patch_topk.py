#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Allow the DSV4 Triton top-k router to handle draft (non-256/384) expert counts.

The DSpark draft checkpoints use fewer routed experts than the target
(64/96/160 vs 256).  ``can_use_dsv4_topk`` only accepts 256 and 384, so a
96-expert draft falls through to the native CUDA kernel
``topkGatingSoftplusSqrtKernelLauncher``, which only instantiates specific
expert counts (1,2,4,8,16,32,64,128,192,256,320,384,448,512,576) and aborts
with::

    RuntimeError: topkGatingSoftplusSqrtKernelLauncher,
    Unsupported expert number: 96

The Triton ``dsv4_topk`` kernel behind this gate is fully general in the
expert count (``BLOCK_N = next_power_of_2(num_experts)``) and already
hard-codes topk=6, which matches every draft config.  It produces the same
scores as the native kernel (sqrt(softplus(logits)) + bias, top-6, scaled by
``routed_scaling_factor`` and renormalized).

Fix: widen the accepted expert-count set to include the draft sizes so the
Triton kernel is used instead of the unsupported native kernel.
"""
import sys
from pathlib import Path

DEFAULT_PATH = (
    "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/"
    "fused_moe/router/dsv4_topk.py"
)

OLD = "        and gating_output.shape[1] in (256, 384)\n"
NEW = "        and gating_output.shape[1] in (64, 96, 160, 256, 384)\n"


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(DEFAULT_PATH)
    if not path.exists():
        print(f"  [error] not found: {path}", file=sys.stderr)
        return 1
    text = path.read_text()
    if NEW in text:
        print("  [skip] already patched")
        return 0
    n = text.count(OLD)
    if n != 1:
        print(f"  [error] anchor count {n} != 1", file=sys.stderr)
        return 1
    text = text.replace(OLD, NEW, 1)
    path.write_text(text)
    print("  [patch] widened expert-count gate to (64, 96, 160, 256, 384)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
