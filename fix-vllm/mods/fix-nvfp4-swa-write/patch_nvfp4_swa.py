#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Wire the nvfp4-432 SWA KV writer into DeepseekV4Attention.

The stock ``_fused_qnorm_rope_kv_insert`` selects the fp8 UE8M0 fused op on
``cache_dtype == torch.uint8`` (true for both fp8_ds_mla and nvfp4_ds_mla).
For the true-432 nvfp4_ds_mla SWA cache this writes the wrong record layout,
so the nvfp4 decode reads garbage. Insert an early branch that routes
nvfp4_ds_mla (non-padded) to ``nvfp4_swa_insert.fused_qnorm_rope_kv_nvfp4_insert``.

Idempotent.
"""
import sys
import pathlib

MARKER = "[fix-nvfp4-swa-write]"
TARGET_REL = "models/deepseek_v4/attention.py"

ANCHOR = (
    "# kv is unchanged; attention reads kv solely via swa_kv_cache.\n"
    "        if cache_dtype == torch.uint8:\n"
)

INSERT = (
    "# kv is unchanged; attention reads kv solely via swa_kv_cache.\n"
    "        if cache_dtype == torch.uint8:\n"
    "            # [fix-nvfp4-swa-write] shared SWA slot probe (both paths)\n"
    "            import os as _os_swa\n"
    "            if (\n"
    '                _os_swa.getenv("VLLM_DIAG_NVFP4_SWA", "0") == "1"\n'
    "                and not torch.cuda.is_current_stream_capturing()\n"
    "            ):\n"
    "                import sys as _sys_swa\n"
    "                _sm = swa_metadata.slot_mapping\n"
    "                _n = min(6, int(_sm.numel()))\n"
    "                print(\n"
    '                    f"[diag-swa-slots] dtype={cache_dtype} "\n'
    '                    f"kv_dtype={getattr(self, \'kv_cache_dtype\', None)} "\n'
    "                    f\"nt={int(q.shape[0])} n_slots={int(_sm.numel())} \"\n"
    "                    f\"slots[:6]={[int(x) for x in _sm[:_n].tolist()]}\",\n"
    "                    file=_sys_swa.stderr,\n"
    "                )\n"
    "            # [fix-nvfp4-swa-write] true-432 nvfp4_ds_mla needs the nvfp4\n"
    "            # record layout; the fp8 UE8M0 op below writes the wrong bytes.\n"
    "            if (\n"
    '                getattr(self, "kv_cache_dtype", None) == "nvfp4_ds_mla"\n'
    "                and not _use_padded_nvfp4_cache()\n"
    "            ):\n"
    "                from vllm.models.deepseek_v4.common.ops.nvfp4_swa_insert import (\n"
    "                    fused_qnorm_rope_kv_nvfp4_insert,\n"
    "                )\n"
    "\n"
    "                q_out = self._get_q_padded_scratch(q)\n"
    "                return fused_qnorm_rope_kv_nvfp4_insert(\n"
    "                    q,\n"
    "                    kv,\n"
    "                    q_out,\n"
    "                    swa_kv_cache,\n"
    "                    swa_metadata.slot_mapping,\n"
    "                    positions,\n"
    "                    cos_sin_cache,\n"
    "                    self.eps,\n"
    "                    swa_metadata.block_size,\n"
    "                )\n"
)


def main() -> None:
    root = pathlib.Path(sys.argv[1])
    target = root / TARGET_REL
    src = target.read_text()
    if MARKER in src:
        print("[fix-nvfp4-swa-write] already patched")
        return
    n = src.count(ANCHOR)
    if n != 1:
        raise SystemExit(
            f"[fix-nvfp4-swa-write] anchor count {n} != 1 in {target}"
        )
    target.write_text(src.replace(ANCHOR, INSERT, 1))
    print("[fix-nvfp4-swa-write] patched", target)


if __name__ == "__main__":
    main()
