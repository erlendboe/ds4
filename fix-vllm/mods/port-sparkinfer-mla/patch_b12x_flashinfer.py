#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Route the B12X compressed sparse MLA call to FlashInfer (b12x).

SparkInfer is deprecated; the b12x work now lives in FlashInfer under
``flashinfer/experimental/b12x``.  The step6c image ships FlashInfer's
``b12x`` compressed_sparse_mla kernel.  This patch keeps the SparkInfer
helpers installed (now unused) but routes both prefill (extend) and decode
through the FlashInfer b12x kernel.

This patch:

1. Adds the ``sparkinfer`` compressed-MLA helpers (``_run_compressed_mla`` and
   its validators) to ``vllm/models/deepseek_v4/nvidia/b12x.py`` (kept as dead
   code for reference; the imports are inside the function bodies so they do
   not run when the helpers are unused).
2. Renames the FlashInfer kernel entry point to
   ``_run_compressed_sparse_mla_flashinfer`` and installs a same-named wrapper
   that routes both ``mode == "extend"`` (prefill) and ``mode == "decode"`` to
   the FlashInfer helper. The wrapper keeps the existing call-site signature
   (including the now-unused ``mode`` argument) and forwards ``plan``.
3. Adds ``mode="decode"`` / ``mode="extend"`` to the two call sites.
4. Adds a ``reserve_profile_scratch`` override to the B12X attention class that
   reserves the FlashInfer plan scratch (the SparkInfer prefill scratch is no
   longer needed).

Idempotent: re-running is a no-op.
"""
from __future__ import annotations

import sys
from pathlib import Path

DEFAULT_PATH = (
    "/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/"
    "nvidia/b12x.py"
)
MARKER = "# SPARKINFER_MLA_PORT\n"
WRAPPER = '''# SPARKINFER_MLA_PORT
def _run_compressed_sparse_mla(
    *,
    q: torch.Tensor,
    output: torch.Tensor,
    attn_sink: torch.Tensor,
    scale: float,
    swa_k_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    swa_page_size: int,
    indexed_k_cache: torch.Tensor | None,
    indexed_indices: torch.Tensor | None,
    indexed_lens: torch.Tensor | None,
    indexed_page_size: int | None,
    plan: Plan | None = None,
    mode: Literal["decode", "extend"] = "decode",
) -> None:
    """Route prefill (extend) and decode to FlashInfer (b12x).

    SparkInfer is deprecated; the b12x work now lives in FlashInfer under
    ``flashinfer/experimental/b12x``.  Both prefill and decode use the
    FlashInfer b12x compressed sparse MLA kernel.  ``plan`` is required by
    FlashInfer and is supplied by both the decode and prefill forward paths.
    The ``mode`` argument is accepted for call-site compatibility but is not
    used, since FlashInfer's kernel selects decode vs prefill from the plan.
    """
    assert plan is not None
    _run_compressed_sparse_mla_flashinfer(
        q=q,
        output=output,
        attn_sink=attn_sink,
        scale=scale,
        swa_k_cache=swa_k_cache,
        swa_indices=swa_indices,
        swa_lens=swa_lens,
        swa_page_size=swa_page_size,
        indexed_k_cache=indexed_k_cache,
        indexed_indices=indexed_indices,
        indexed_lens=indexed_lens,
        indexed_page_size=indexed_page_size,
        plan=plan,
    )


'''

TYPING_OLD = "from typing import TYPE_CHECKING, Any, ClassVar, cast"
TYPING_NEW = "from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast"

WORKSPACE_OLD = (
    "from vllm.v1.worker.workspace import (\n"
    "    retain_cuda_graph_capture_resource,\n"
    ")"
)
WORKSPACE_NEW = (
    "from vllm.v1.worker.workspace import (\n"
    "    current_workspace_manager,\n"
    "    retain_cuda_graph_capture_resource,\n"
    ")"
)

CONST_OLD = "_DSV4_CACHE_PAD_ALIGNMENT_BYTES = 576\n"
CONST_NEW = (
    "_DSV4_CACHE_PAD_ALIGNMENT_BYTES = 576\n"
    "_DSV4_V_HEAD_DIM = 512\n"
    "_DECODE_SPLIT_TILE = 64\n"
    '_VALIDATE_DCP_INDICES_ENV = "VLLM_DSV4_DCP_VALIDATE_INDICES"\n'
)

# The clean B12X base lacks the 432-byte nvfp4 cache constant, the 576 pad
# alignment, and the `_cdiv` helper the sparkinfer helpers rely on. Insert
# them after the existing cache-bytes constant if they are missing.
CONST_INSERT_AFTER = "_DSV4_CACHE_BYTES_PER_TOKEN = 584\n"
CONST_BLOCK = (
    "_DSV4_NVFP4_CACHE_BYTES_PER_TOKEN = 432\n"
    "_DSV4_CACHE_PAD_ALIGNMENT_BYTES = 576\n"
    "_DSV4_V_HEAD_DIM = 512\n"
    "_DECODE_SPLIT_TILE = 64\n"
    '_VALIDATE_DCP_INDICES_ENV = "VLLM_DSV4_DCP_VALIDATE_INDICES"\n'
    "\n"
    "def _cdiv(x: int, y: int) -> int:\n"
    "    return (int(x) + int(y) - 1) // int(y)\n"
)

DEF_OLD = "def _run_compressed_sparse_mla(\n"
DEF_NEW = "def _run_compressed_sparse_mla_flashinfer(\n"

# The SparkInfer prefill scratch is larger than the FlashInfer plan scratch for
# the same prefill shape, so the workspace must be sized for it before it is
# locked.  Insert a reserve_profile_scratch override into the B12X attention
# class that reserves the SparkInfer prefill plan in addition to the base
# padded-Q scratch.
RESERVE_ANCHOR = "    def setup_b12x_wo_projection(self) -> None:\n"
RESERVE_METHOD = '''    def reserve_profile_scratch(self) -> None:
        # Only the FlashInfer plan scratch is needed now that both prefill and
        # decode route through FlashInfer; the larger SparkInfer prefill
        # scratch reservation is no longer required.
        if self.kv_cache_torch_dtype != torch.uint8:
            return
        device = self.q_norm.weight.device
        if device.type not in ("cuda", "xpu"):
            return
        super().reserve_profile_scratch()


'''

DECODE_PLAN_OLD = '            plan=self._b12x_mla_plan(\n                "decode",'
DECODE_PLAN_NEW = (
    '            mode="decode",\n'
    '            plan=self._b12x_mla_plan(\n                "decode",'
)
PREFILL_PLAN_OLD = '                plan=self._b12x_mla_plan(\n                    "extend",'
PREFILL_PLAN_NEW = (
    '                mode="extend",\n'
    '                plan=self._b12x_mla_plan(\n                    "extend",'
)


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(DEFAULT_PATH)
    text = path.read_text()

    if MARKER in text:
        print("  [skip] already patched")
        return 0

    helpers_path = Path(__file__).with_name("helpers.py")
    helpers = helpers_path.read_text().rstrip() + "\n\n"

    # The sparkinfer helpers use os.environ and the _DSV4_* / _cdiv names.
    # The clean B12X base lacks `import os` and the 432 / 576 / v-head / split
    # constants; insert them rather than requiring them.
    if "import os\n" not in text:
        if "import torch\n" not in text:
            print("  [error] no import torch anchor", file=sys.stderr)
            return 1
        text = text.replace("import torch\n", "import os\nimport torch\n", 1)
        print("  [patch] import os")
    if "_DSV4_CACHE_PAD_ALIGNMENT_BYTES = 576" not in text:
        if CONST_INSERT_AFTER not in text:
            print("  [error] anchor not found: constants", file=sys.stderr)
            return 1
        text = text.replace(CONST_INSERT_AFTER, CONST_INSERT_AFTER + CONST_BLOCK, 1)
        print("  [patch] constants")
    else:
        # The base already has the pad-alignment constant (step6c case); just
        # add the pieces the helpers need that may be missing.
        if "_DSV4_NVFP4_CACHE_BYTES_PER_TOKEN = 432" not in text:
            text = text.replace(
                "_DSV4_CACHE_PAD_ALIGNMENT_BYTES = 576\n",
                "_DSV4_CACHE_PAD_ALIGNMENT_BYTES = 576\n"
                "_DSV4_NVFP4_CACHE_BYTES_PER_TOKEN = 432\n",
                1,
            )
        if "def _cdiv(" not in text:
            text = text.replace(
                "_DSV4_CACHE_PAD_ALIGNMENT_BYTES = 576\n",
                "_DSV4_CACHE_PAD_ALIGNMENT_BYTES = 576\n"
                "\n"
                "def _cdiv(x: int, y: int) -> int:\n"
                "    return (int(x) + int(y) - 1) // int(y)\n",
                1,
            )
        # The helpers also reference _DSV4_V_HEAD_DIM, _DECODE_SPLIT_TILE and
        # _VALIDATE_DCP_INDICES_ENV; the step6c base carries the pad-alignment
        # constant but not these three, so add them if missing.
        if "_DSV4_V_HEAD_DIM = 512" not in text:
            text = text.replace(
                "_DSV4_CACHE_PAD_ALIGNMENT_BYTES = 576\n",
                "_DSV4_CACHE_PAD_ALIGNMENT_BYTES = 576\n"
                "_DSV4_V_HEAD_DIM = 512\n"
                "_DECODE_SPLIT_TILE = 64\n"
                '_VALIDATE_DCP_INDICES_ENV = "VLLM_DSV4_DCP_VALIDATE_INDICES"\n',
                1,
            )
        print("  [patch] constants")

    for old, new, name in (
        (TYPING_OLD, TYPING_NEW, "typing import"),
        (WORKSPACE_OLD, WORKSPACE_NEW, "workspace import"),
        (DEF_OLD, DEF_NEW, "kernel rename"),
        (DECODE_PLAN_OLD, DECODE_PLAN_NEW, "decode mode"),
        (PREFILL_PLAN_OLD, PREFILL_PLAN_NEW, "prefill mode"),
    ):
        if old not in text:
            print(f"  [error] anchor not found: {name}", file=sys.stderr)
            return 1
        text = text.replace(old, new, 1)
        print(f"  [patch] {name}")

    insert = helpers + WRAPPER + DEF_NEW
    text = text.replace(DEF_NEW, insert, 1)
    print("  [patch] helpers + wrapper")

    if RESERVE_ANCHOR not in text:
        print("  [error] anchor not found: reserve_profile_scratch", file=sys.stderr)
        return 1
    text = text.replace(RESERVE_ANCHOR, RESERVE_METHOD + RESERVE_ANCHOR, 1)
    print("  [patch] reserve_profile_scratch")

    path.write_text(text)

    final = path.read_text()
    checks = {
        "marker": MARKER in final,
        "sparkinfer_import": "from sparkinfer.attention.compressed_mla import" in final,
        "flashinfer_renamed": "def _run_compressed_sparse_mla_flashinfer(" in final,
        "wrapper": "def _run_compressed_sparse_mla(" in final,
        "decode_mode": 'mode="decode",' in final,
        "extend_mode": 'mode="extend",' in final,
        "reserve_scratch": "def reserve_profile_scratch(self) -> None:" in final,
    }
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        print(f"  [error] verification failed: {bad}", file=sys.stderr)
        return 1
    print("  [verify] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
