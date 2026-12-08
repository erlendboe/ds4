#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Route the B12x WO projection through the fused functional op.

The B12x ``DeepseekV4B12xAttention._run_b12x_wo_projection`` uses the "prepared"
WO-projection path (``module.bind_inv_rope`` + ``module.run_inv_rope``), which
splits the inverse-RoPE WO chain into Python-visible sub-steps: a standalone
"ordinary" WO-A GEMM, a separate "fused" WO-B GEMM, and an ``as_strided`` output
view. On the Kalibrated Vision Exp (mixed-K) model this prepared path corrupts
the layer-0 attention output (``x_after_attn`` all NaN from a finite input),
while the working dsvision-spark overlay uses the *functional* fused op
(``wo_projection_inv_rope_mxfp8`` -> ``torch.ops.b12x.wo_projection_inv_rope_mxfp8_fused``)
and produces correct output.

This patch replaces the prepared body with the functional fused-op call. The
fused op runs the whole quantize -> WO-A GEMM -> quantize -> WO-B GEMM chain
inside one opaque custom op, matching the working stack, and writes the result
into the caller's ``output`` tensor.

Idempotent: marker-detects and skips if already patched.
"""
import sys

TARGET = "vllm/models/deepseek_v4/nvidia/b12x.py"

OLD = '''        from b12x.preparation import require_prepared

        rows = int(o.shape[0])
        plan = self._b12x_wo_plans.get(rows, self._b12x_wo_plans.get(None))
        if plan is None:
            raise PreparationResourceUnavailableError(
                "B12x WO projection has no prepared capacity plan"
            )
        require_prepared(plan, "gemm.wo_projection", o.device)
        module = _require_b12x_wo_projection()
        binding = module.bind_inv_rope(
            plan,
            scratch=get_b12x_scratch_buffers(plan),
            o=o,
            positions=positions,
            cos_sin_cache=self.rotary_emb.cos_sin_cache,
            weights=self._b12x_wo_projection_weights,
            heads_per_group=self.n_local_heads // self.n_local_groups,
            nope_dim=self.nope_head_dim,
            rope_dim=self.rope_head_dim,
        )
        binding = replace(
            binding,
            output=output.as_strided(
                (rows, self.hidden_size, 1),
                (self.hidden_size, 1, rows * self.hidden_size),
            ),
        )
        retain_cuda_graph_capture_resource(binding)
        module.run_inv_rope(
            binding=binding, plan=plan, stream=current_stream().cuda_stream
        )'''

NEW = '''        # [fix-b12x-wo-projection-fused] Use the fused functional op (same as
        # the working dsvision-spark overlay) instead of the prepared
        # step-by-step path, which corrupts the Kalibrated mixed-K model.
        from flashinfer.experimental.b12x.gemm._shared.wo_mxfp8 import (
            wo_projection_inv_rope_mxfp8,
        )

        out = wo_projection_inv_rope_mxfp8(
            o=o,
            positions=positions,
            cos_sin_cache=self.rotary_emb.cos_sin_cache,
            weights=self._b12x_wo_projection_weights,
            heads_per_group=self.n_local_heads // self.n_local_groups,
            nope_dim=self.nope_head_dim,
            rope_dim=self.rope_head_dim,
            stream=current_stream().cuda_stream,
        )
        output.copy_(out)'''

MARKER = "[fix-b12x-wo-projection-fused]"


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: patch_b12x.py <python_root>", file=sys.stderr)
        return 2
    root = sys.argv[1].rstrip("/")
    path = f"{root}/{TARGET}"
    with open(path, "r") as f:
        src = f.read()

    if MARKER in src:
        print(f"already patched: {path}")
        return 0

    if OLD not in src:
        print(f"OLD block not found in {path}", file=sys.stderr)
        return 1

    src = src.replace(OLD, NEW, 1)
    with open(path, "w") as f:
        f.write(src)
    print(f"patched: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
