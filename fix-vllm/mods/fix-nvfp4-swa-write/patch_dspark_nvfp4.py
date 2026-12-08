#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Route the DSpark draft's context-KV insert through the nvfp4-432 writer.

``vllm/models/deepseek_v4/nvidia/dspark.py::_insert_context_kv`` bypasses
``DeepseekV4Attention._fused_qnorm_rope_kv_insert`` and calls the raw
``fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert`` op directly. For the
true-432 nvfp4_ds_mla cache that op writes fp8 UE8M0 records (448 fp8 + 8 scale
+ 128 bf16), so the draft's context KV is garbage when the nvfp4 decode reads
it -> near-zero speculative acceptance (tau ~1.0).

Insert an early branch to ``nvfp4_swa_insert.fused_qnorm_rope_kv_nvfp4_insert``
for nvfp4_ds_mla when the padded cache is disabled. Idempotent.
"""
import sys
import pathlib

MARKER = "[fix-nvfp4-swa-write:dspark]"
TARGET_REL = "models/deepseek_v4/nvidia/dspark.py"

ANCHOR = (
    "    if cache_dtype == torch.uint8:\n"
    "        # fp8_ds_mla UE8M0 paged layout\n"
    "        swa_2d = swa_cache.view(swa_cache.shape[0], -1)\n"
    "        q_out = attn._get_q_padded_scratch(dummy_q)\n"
    "        torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert.out(\n"
)

INSERT = (
    "    if cache_dtype == torch.uint8:\n"
    "        # fp8_ds_mla UE8M0 paged layout\n"
    "        swa_2d = swa_cache.view(swa_cache.shape[0], -1)\n"
    "        q_out = attn._get_q_padded_scratch(dummy_q)\n"
    "        # [fix-nvfp4-swa-write:dspark] true-432 nvfp4 needs the nvfp4 record\n"
    "        # writer; the stock fused_..._quant_insert writes fp8 UE8M0 records.\n"
    "        from vllm.models.deepseek_v4.attention import _use_padded_nvfp4_cache\n"
    "        if (\n"
    "            getattr(attn, \"kv_cache_dtype\", None) == \"nvfp4_ds_mla\"\n"
    "            and not _use_padded_nvfp4_cache()\n"
    "        ):\n"
    "            from vllm.models.deepseek_v4.common.ops.nvfp4_swa_insert import (\n"
    "                fused_qnorm_rope_kv_nvfp4_insert,\n"
    "            )\n"
    "            fused_qnorm_rope_kv_nvfp4_insert(\n"
    "                dummy_q,\n"
    "                kv,\n"
    "                q_out,\n"
    "                swa_2d,\n"
    "                slot_mapping,\n"
    "                positions,\n"
    "                cos_sin_cache,\n"
    "                attn.eps,\n"
    "                block_size,\n"
    "            )\n"
    "            return\n"
    "        torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert.out(\n"
)


def main() -> None:
    root = pathlib.Path(sys.argv[1])
    target = root / TARGET_REL
    if not target.exists():
        print(f"[fix-nvfp4-swa-write:dspark] {target} not found - skipping")
        return
    src = target.read_text()
    if MARKER in src:
        print("[fix-nvfp4-swa-write:dspark] already patched")
        return
    n = src.count(ANCHOR)
    if n != 1:
        raise SystemExit(
            f"[fix-nvfp4-swa-write:dspark] anchor count {n} != 1 in {target}"
        )
    target.write_text(src.replace(ANCHOR, INSERT, 1))
    for pyc in target.parent.glob("__pycache__/*"):
        pyc.unlink(missing_ok=True)
    print("[fix-nvfp4-swa-write:dspark] patched", target)


if __name__ == "__main__":
    main()
