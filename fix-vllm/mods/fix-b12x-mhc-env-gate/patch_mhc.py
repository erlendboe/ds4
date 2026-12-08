#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Gate the B12X MHC path behind VLLM_USE_B12X_MHC (default off)."""
from __future__ import annotations
import sys
from pathlib import Path

DEFAULT_PATH = (
    "/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/"
    "nvidia/model.py"
)
MARKER = "# B12X_MHC_ENV_GATE\n"

HELPER = (
    "# B12X_MHC_ENV_GATE\n"
    "def _b12x_mhc_enabled() -> bool:\n"
    '    return os.environ.get("VLLM_USE_B12X_MHC", "0") == "1"\n'
    "\n\n"
)

OLD = (
    "        self._b12x_mhc = (\n"
    "            B12xMHCResidual(\n"
    "                hidden_size=self.hidden_size,\n"
    "                hc_mult=self.hc_mult,\n"
    "                rms_eps=self.rms_norm_eps,\n"
    "                hc_eps=self.hc_eps,\n"
    "                sinkhorn_iters=self.hc_sinkhorn_iters,\n"
    "            )\n"
    "            if isinstance(self.attn, DeepseekV4B12xAttention)\n"
    "            else None\n"
    "        )\n"
)
NEW = (
    "        self._b12x_mhc = (\n"
    "            B12xMHCResidual(\n"
    "                hidden_size=self.hidden_size,\n"
    "                hc_mult=self.hc_mult,\n"
    "                rms_eps=self.rms_norm_eps,\n"
    "                hc_eps=self.hc_eps,\n"
    "                sinkhorn_iters=self.hc_sinkhorn_iters,\n"
    "            )\n"
    "            if _b12x_mhc_enabled()\n"
    "            and isinstance(self.attn, DeepseekV4B12xAttention)\n"
    "            else None\n"
    "        )\n"
)


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(DEFAULT_PATH)
    text = path.read_text()
    if MARKER in text:
        print("  [skip] already patched")
        return 0
    n = text.count(OLD)
    if n != 1:
        print(f"  [error] _b12x_mhc block anchor count {n} != 1", file=sys.stderr)
        return 1
    if "\nimport os\n" not in text:
        n_imp = text.count("import typing\n")
        if n_imp != 1:
            print(f"  [error] import typing anchor count {n_imp} != 1", file=sys.stderr)
            return 1
        text = text.replace("import typing\n", "import typing\nimport os\n", 1)
        print("  [patch] import os")
    text = text.replace(OLD, NEW, 1)
    # Insert the helper after the module logger definition.
    anchor = "logger = init_logger(__name__)\n"
    n_log = text.count(anchor)
    if n_log != 1:
        print(f"  [error] logger anchor count {n_log} != 1", file=sys.stderr)
        return 1
    text = text.replace(anchor, anchor + "\n" + HELPER, 1)
    path.write_text(text)
    final = path.read_text()
    if MARKER not in final or "_b12x_mhc_enabled()" not in final:
        print("  [error] verification failed", file=sys.stderr)
        return 1
    print("  [verify] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
