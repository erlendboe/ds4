# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# -*- coding: utf-8 -*-
"""Bump the FlashInfer DSV4 SM120 workspace buffer.

Fixes::
    ValueError: attention workspace insufficient for resolved plan
    at flashinfer/mla/_sparse_mla_sm120/_prepared.py:655 in functional_run
    during CUDA-graph capture (profile_cudagraph_memory) on DGX Spark
    (GB10 / SM121) with FLASHINFER_MLA_SPARSE_DSV4 + DSpark.

ROOT CAUSE: vLLM allocates a FIXED 128 MiB workspace buffer for the DSV4
SM120 sparse-MLA decode path:

    _FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE = 128 * 1024 * 1024
    (vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py)

FlashInfer's SM120 planner sizes its scratch (mid/mlse) from the actual
call shapes. The 2026-09-18 FlashInfer refactor (#5197, "unify SM120
execution, calibration and DSv4.1 support") increased the resolved-plan
workspace requirement so that, at DGX-Spark capture shapes (k=6 DSpark
verification batches, 1M context, max_num_seqs 16), the plan needs more
than 128 MiB. During CUDA-graph capture FlashInfer raises instead of
falling back to per-call allocations (``torch.cuda.is_current_stream_capturing()``
is True), so the server dies before startup.

FIX: enlarge the buffer to 512 MiB. It is a workspace scratch buffer,
not KV cache; 512 MiB is a modest, safe amount of extra GPU memory
(GB10 has ~119 GiB unified). Recompile NOT needed -- Python-only change.

Idempotent: detects the marker and exits 0 if already applied.

NOTE: if a future vLLM makes this size dynamic or env-tunable, drop this
mod. Also check eugr/upstream for a proper fix (the buffer size and the
FlashInfer refactor are both upstream concerns).
"""

import sys
from pathlib import Path

MARKER = "# spark-vllm mod: fix-dsv4-sm12x-workspace v1 (512MiB)"
OLD = "_FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE = 128 * 1024 * 1024"
NEW = (
    f"{MARKER}\n"
    "_FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE = 512 * 1024 * 1024\n"
)


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: patch_workspace.py <flashinfer_sparse.py>", file=sys.stderr)
        return 2
    path = Path(sys.argv[1])
    if not path.is_file():
        print(f"flashinfer_sparse.py not found: {path}", file=sys.stderr)
        return 1
    src = path.read_text()

    if MARKER in src:
        print("[fix-dsv4-sm12x-workspace] already applied - skipping")
        return 0
    n_old = src.count(OLD)
    if n_old != 1:
        # The 128 MiB assignment itself is gone (or duplicated). Either upstream
        # made the buffer dynamic/bigger (mod obsolete -> remove it) or the file
        # was refactored (re-base). Detect the most likely case: the constant
        # still exists but with a different value.
        if "_FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE =" in src:
            print(
                "[fix-dsv4-sm12x-workspace] ERROR: the DSV4 workspace buffer "
                "constant exists but is no longer 128 MiB. The upstream fix has "
                "landed in the base image - this mod is OBSOLETE. "
                "Remove 'mods/fix-dsv4-sm12x-workspace' from the recipe.",
                file=sys.stderr,
            )
        else:
            print(
                "[fix-dsv4-sm12x-workspace] ERROR: anchor count "
                f"{n_old} != 1 (_FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE = "
                "128 * 1024 * 1024). software may have made the buffer dynamic; "
                "re-base or drop the patch.",
                file=sys.stderr,
            )
        return 1

    new_src = src.replace(OLD, NEW)
    path.write_text(new_src)

    if MARKER not in new_src or "512 * 1024 * 1024" not in new_src:
        print("[fix-dsv4-sm12x-workspace] ERROR: patch applied but marker missing",
              file=sys.stderr)
        return 1
    print("[fix-dsv4-sm12x-workspace] workspace buffer 128MiB -> 512MiB applied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
