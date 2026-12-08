#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Patch the DSpark draft decoder layer to use the draft's expert count.

The DSpark draft model (``dspark-draft-k96`` etc.) has far fewer routed
experts than the target model (96 vs 256).  ``DSparkDeepseekV4Model``
builds its decoder layers with ``get_current_vllm_config()`` -- the
*target's* config -- so ``DeepseekV4MoE`` defaults to the target's
``n_routed_experts`` (256).  The draft's ``mtp.*.ffn.gate.weight`` /
``mtp.*.ffn.experts`` tensors are 96 experts, so loading fails with:

    AssertionError: Attempted to load weight (torch.Size([96]))
                    into parameter (torch.Size([256]))

Fix: thread an optional ``n_routed_experts`` through
``DeepseekV4DecoderLayer`` into ``DeepseekV4MoE`` and have the dspark
model pass ``self.config.n_routed_experts`` (the draft's 96).

All other MoE fields (num_experts_per_tok, moe_intermediate_size,
swiglu_limit, expert_dtype, routed_scaling_factor, ...) are identical
between the draft and target, so only the expert count needs overriding.
"""
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/usr/local/lib/python3.12/dist-packages")

# --- model.py: DeepseekV4DecoderLayer signature --------------------------
OLD_SIG = (
    "    def __init__(\n"
    "        self,\n"
    "        vllm_config,\n"
    "        prefix,\n"
    "        topk_indices_buffer: torch.Tensor | None = None,\n"
    "        aux_stream_list: list[torch.cuda.Stream] | None = None,\n"
    "    ):\n"
    "        super().__init__()\n"
)
NEW_SIG = (
    "    def __init__(\n"
    "        self,\n"
    "        vllm_config,\n"
    "        prefix,\n"
    "        topk_indices_buffer: torch.Tensor | None = None,\n"
    "        aux_stream_list: list[torch.cuda.Stream] | None = None,\n"
    "        n_routed_experts: int | None = None,\n"
    "    ):\n"
    "        super().__init__()\n"
)

# --- model.py: pass n_routed_experts into the MoE -----------------------
OLD_FFN = (
    "        self.ffn = DeepseekV4MoE(\n"
    "            vllm_config,\n"
    "            prefix=f\"{prefix}.ffn\",\n"
    "            use_sequence_parallel=self.use_sequence_parallel,\n"
    "            num_hash_layers=config.mlp_layer_types.count(\"hash_moe\"),\n"
    "        )\n"
)
NEW_FFN = (
    "        self.ffn = DeepseekV4MoE(\n"
    "            vllm_config,\n"
    "            prefix=f\"{prefix}.ffn\",\n"
    "            use_sequence_parallel=self.use_sequence_parallel,\n"
    "            num_hash_layers=config.mlp_layer_types.count(\"hash_moe\"),\n"
    "            n_routed_experts=n_routed_experts,\n"
    "        )\n"
)

# B12X/vLLM 0.34 fork uses config.num_hash_layers instead of
# config.mlp_layer_types.count("hash_moe").
B12X_OLD_FFN = (
    "        self.ffn = DeepseekV4MoE(\n"
    "            vllm_config,\n"
    "            prefix=f\"{prefix}.ffn\",\n"
    "            use_sequence_parallel=self.use_sequence_parallel,\n"
    "            num_hash_layers=config.num_hash_layers,\n"
    "        )\n"
)
B12X_NEW_FFN = (
    "        self.ffn = DeepseekV4MoE(\n"
    "            vllm_config,\n"
    "            prefix=f\"{prefix}.ffn\",\n"
    "            use_sequence_parallel=self.use_sequence_parallel,\n"
    "            num_hash_layers=config.num_hash_layers,\n"
    "            n_routed_experts=n_routed_experts,\n"
    "        )\n"
)

# --- dspark.py: pass the draft's expert count ---------------------------
OLD_DSPARK = (
    "                DeepseekV4DecoderLayer(\n"
    "                    current_vllm_config,\n"
    "                    prefix=maybe_prefix(prefix, f\"layers.{self.num_hidden_layers + i}\"),\n"
    "                    topk_indices_buffer=self.topk_indices_buffer,\n"
    "                )\n"
)
NEW_DSPARK = (
    "                DeepseekV4DecoderLayer(\n"
    "                    current_vllm_config,\n"
    "                    prefix=maybe_prefix(prefix, f\"layers.{self.num_hidden_layers + i}\"),\n"
    "                    topk_indices_buffer=self.topk_indices_buffer,\n"
    "                    n_routed_experts=self.config.n_routed_experts,\n"
    "                )\n"
)


def patch(path: Path, replacements: list[tuple[str, str]], label: str) -> bool:
    text = path.read_text()
    changed = False
    for old, new in replacements:
        if new in text:
            print(f"  [skip] {label}: already patched")
            continue
        n = text.count(old)
        if n != 1:
            print(f"  [warn] {label}: anchor count {n} != 1", file=sys.stderr)
            continue
        text = text.replace(old, new, 1)
        changed = True
        print(f"  [patch] {label}")
    if changed:
        path.write_text(text)
    return changed


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    model_py = root / "vllm/models/deepseek_v4/nvidia/model.py"
    dspark_py = root / "vllm/models/deepseek_v4/nvidia/dspark.py"

    for p in (model_py, dspark_py):
        if not p.exists():
            print(f"  [error] missing {p}", file=sys.stderr)
            return 1

    print("=== DSpark draft-experts mod ===")
    patch(model_py, [(OLD_SIG, NEW_SIG)], "model.py: DecoderLayer signature")
    patch(model_py, [(OLD_FFN, NEW_FFN)], "model.py: MoE n_routed_experts")
    patch(model_py, [(B12X_OLD_FFN, B12X_NEW_FFN)], "model.py: MoE n_routed_experts (B12X)")
    patch(dspark_py, [(OLD_DSPARK, NEW_DSPARK)], "dspark.py: draft layer n_routed_experts")

    # Verify the anchors landed.
    model_text = model_py.read_text()
    dspark_text = dspark_py.read_text()
    ok = (
        "n_routed_experts: int | None = None,\n    ):\n        super().__init__()" in model_text
        and "n_routed_experts=n_routed_experts," in model_text
        and "n_routed_experts=self.config.n_routed_experts," in dspark_text
    )
    if not ok:
        print("  [error] verification failed", file=sys.stderr)
        return 1
    print("  [verify] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
