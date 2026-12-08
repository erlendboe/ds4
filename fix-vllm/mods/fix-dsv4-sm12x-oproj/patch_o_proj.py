# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# -*- coding: utf-8 -*-
"""SM12x o_proj repair for DeepSeek V4 fp8_einsum (port of ollie + upstream 8284955).

Fixes the exact crash::
    RuntimeError: Assertion error (.../DeepGEMM/csrc/.../layout.hpp:39): t.dim() == N
raised when the FlashInfer / FlashMLA / plain lora-rank o_proj path calls
DeepGEMM fp8_einsum with the flat checkpoint weight layout.

WHY THIS FILE IS SHAPE-AWARE (two variants):
Upstream vLLM changed o_proj.py over time. The current `main` shape wraps the
fp8_einsum in `if use_fp8:` with `(o_proj_input, o_scale)`, and its recipe line
uses a `block_size` variable (`(1, 1, block_size)`). Older commits / the eugr
fork used `(o_fp8, o_scale)` and a hardcoded `(1, 1, 128)`. This patcher detects
which variant is present and applies the matching edit, so the same mod works on
both. Two edits:

1. compute_fp8_einsum_recipe(): cap.major == 12 (GB10) must return
   (1, 128, 128), True  -- the (1,1,block_size)/(1,1,128) default for major>=10
   is wrong for SM12x and yields wrong-scale/corrupt o_proj (fixed in upstream
   commit 8284955 "Make SM12x fp8_einsum o_proj survive real checkpoints").

2. deep_gemm_fp8_o_proj(): fp8_einsum's "bhr,hdr->bhd" runs get_shape<3> on B
   and its scale; both must be 3D:
       weight       -> view(n_groups, o_lora_rank, -1)
       weight_scale -> view(n_groups, o_lora_rank // 128, -1)
   Checkpoints loaded via the b12x/FlashMLA/FlashInfer path keep the flat
   (n_groups*o_lora_rank, D) layout, which trips the DeepGEMM shape assert.

Idempotent: detects the markers and exits 0 if already applied.
Python-only source edit, no recompile.
"""

import sys
from pathlib import Path

# --- Variant A: CURRENT upstream main (uses block_size var, `if use_fp8:` block) ---
RECIPE_A_OLD = """    einsum_recipe = (1, 128, 128) if cap.major <= 9 else (1, 1, block_size)
    tma_aligned_scales = cap.major >= 10
    return einsum_recipe, tma_aligned_scales
"""
RECIPE_A_NEW = """    if cap.major == 12:
        # SM12x (GB10): DeepGEMM's (1, 128, 128) legacy recipe expects
        # MN-major TMA-aligned scales. Backport of upstream vllm o_proj
        # repair 8284955; the (1, 1, block_size) default for major>=10 is
        # wrong for SM12x and trips the einsum shape assert.
        return (1, 128, 128), True
    einsum_recipe = (1, 128, 128) if cap.major <= 9 else (1, 1, block_size)
    tma_aligned_scales = cap.major >= 10
    return einsum_recipe, tma_aligned_scales
"""

PROJ_A_OLD = """        fp8_einsum(
            "bhr,hdr->bhd",
            (o_proj_input, o_scale),
            (wo_a.weight, weight_scale),
            z,
            recipe=einsum_recipe,
        )
"""
PROJ_A_NEW = """        weight = wo_a.weight
        # fp8_einsum's "bhr,hdr->bhd" runs get_shape<3> on B and its scale and
        # does not reshape: both must be 3D (n_groups, o_lora_rank, D) and
        # (n_groups, o_lora_rank // 128, D // 128). Checkpoints loaded through
        # the b12x/FlashMLA/FlashInfer path keep the flat (n_groups*o_lora_rank,
        # D) layout, tripping the DeepGEMM shape assert. Backport of upstream
        # vllm o_proj repair 8284955.
        if weight.ndim == 2:
            weight = weight.view(n_groups, o_lora_rank, -1)
            weight_scale = weight_scale.view(n_groups, o_lora_rank // 128, -1)
        fp8_einsum(
            "bhr,hdr->bhd",
            (o_proj_input, o_scale),
            (weight, weight_scale),
            z,
            recipe=einsum_recipe,
        )
"""

# --- Variant B: older shape / eugr fork (uses (o_fp8, o_scale), hardcoded 128) ---
RECIPE_B_OLD = """    einsum_recipe = (1, 128, 128) if cap.major <= 9 else (1, 1, 128)
    tma_aligned_scales = cap.major >= 10
    return einsum_recipe, tma_aligned_scales
"""
RECIPE_B_NEW = """    if cap.major == 12:
        # SM12x (GB10): DeepGEMM's (1, 128, 128) legacy recipe expects
        # MN-major TMA-aligned scales. Backport of upstream vllm o_proj
        # repair 8284955; the (1, 1, 128) default for major>=10 is wrong
        # for SM12x and trips the einsum shape assert.
        return (1, 128, 128), True
    einsum_recipe = (1, 128, 128) if cap.major <= 9 else (1, 1, 128)
    tma_aligned_scales = cap.major >= 10
    return einsum_recipe, tma_aligned_scales
"""

PROJ_B_OLD = """    fp8_einsum(
        "bhr,hdr->bhd",
        (o_fp8, o_scale),
        (wo_a.weight, weight_scale),
        z,
        recipe=einsum_recipe,
    )
"""
PROJ_B_NEW = """    weight = wo_a.weight
    # fp8_einsum's "bhr,hdr->bhd" runs get_shape<3> on B and its scale and
    # does not reshape: both must be 3D (n_groups, o_lora_rank, D) and
    # (n_groups, o_lora_rank // 128, D // 128). Checkpoints loaded through
    # the b12x/FlashMLA/FlashInfer path keep the flat (n_groups*o_lora_rank,
    # D) layout, tripping the DeepGEMM shape assert. Backport of upstream
    # vllm o_proj repair 8284955.
    if weight.ndim == 2:
        weight = weight.view(n_groups, o_lora_rank, -1)
        weight_scale = weight_scale.view(n_groups, o_lora_rank // 128, -1)
    fp8_einsum(
        "bhr,hdr->bhd",
        (o_fp8, o_scale),
        (weight, weight_scale),
        z,
        recipe=einsum_recipe,
    )
"""

def _is_patched(src: str) -> bool:
    return (
        "if cap.major == 12:" in src
        and "return (1, 128, 128), True" in src
        and "if weight.ndim == 2:" in src
        and "weight.view(n_groups, o_lora_rank, -1)" in src
    )


MOD_MARKER = "# spark-vllm mod: fix-dsv4-sm12x-oproj v2"


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: patch_o_proj.py <o_proj.py>", file=sys.stderr)
        return 2
    path = Path(sys.argv[1])
    if not path.is_file():
        print(f"o_proj.py not found: {path}", file=sys.stderr)
        return 1
    src = path.read_text()

    if _is_patched(src):
        if MOD_MARKER in src:
            print("[fix-dsv4-sm12x-oproj] already applied - skipping")
            return 0
        # Fix markers WITHOUT our marker == upstream (or someone else) already
        # implemented the fix in the base image. Fail loudly so the user knows
        # the mod is obsolete and can remove it from the recipe.
        print(
            "[fix-dsv4-sm12x-oproj] ERROR: this vLLM already contains the SM12x "
            "o_proj repair WITHOUT this mod's marker. The upstream fix has landed "
            "in the base image - this mod is OBSOLETE. "
            "Remove 'mods/fix-dsv4-sm12x-oproj' from the recipe.",
            file=sys.stderr,
        )
        return 1

    # Decide which variant by which anchors are present (Variant A = current main).
    if src.count(RECIPE_A_OLD) == 1 and src.count(PROJ_A_OLD) == 1:
        new_src = src.replace(RECIPE_A_OLD, RECIPE_A_NEW).replace(PROJ_A_OLD, PROJ_A_NEW)
    elif src.count(RECIPE_B_OLD) == 1 and src.count(PROJ_B_OLD) == 1:
        new_src = src.replace(RECIPE_B_OLD, RECIPE_B_NEW).replace(PROJ_B_OLD, PROJ_B_NEW)
    else:
        print(
            "[fix-dsv4-sm12x-oproj] ERROR: could not match any known o_proj.py "
            "shape (upstream main or older fork). o_proj.py has changed again; "
            "the patch must be re-based.",
            file=sys.stderr,
        )
        # Report which anchors ARE present for quick re-basing.
        for name, blob in (
            ("A recipe", RECIPE_A_OLD),
            ("A proj", PROJ_A_OLD),
            ("B recipe", RECIPE_B_OLD),
            ("B proj", PROJ_B_OLD),
        ):
            print(f"  {name}: {'present' if blob in src else 'MISSING'}", file=sys.stderr)
        return 1

    # Stamp our marker so a later run can tell "this fix was applied by this mod"
    # from "upstream implemented the same fix" (which must fail loudly instead).
    new_src = f"{MOD_MARKER}\n" + new_src
    path.write_text(new_src)

    if not _is_patched(new_src):
        print("[fix-dsv4-sm12x-oproj] ERROR: patch applied but markers missing", file=sys.stderr)
        return 1
    print("[fix-dsv4-sm12x-oproj] o_proj SM12x repair applied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
