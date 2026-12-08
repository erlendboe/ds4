# DeepSeek V4 SM12x (GB10) o_proj fp8_einsum fix

**Required for `--attention-backend FLASHINFER_MLA_SPARSE_DSV4` (and FlashMLA)
on eugr b12x images.** Port of the Python-only repair that ollie's
gb10-serving-stacks bakes into his image (upstream vllm commit `8284955`,
"[Bugfix][DSv4] Make SM12x fp8_einsum o_proj survive real checkpoints",
2026-08-26).

## Symptom (exact)

Fresh model load succeeds — InstantTensor loads 156G in ~20s, draft (MTP)
loads — then the memory-profile dummy forward dies:

```
RuntimeError: Assertion error (/workspace/DeepGEMM/csrc/.../utils/layout.hpp:39): t.dim() == N
  vllm/models/deepseek_v4/nvidia/vl_model.py:297 -> model.py:1372 (self.attn) ->
  attention.py:414 (_o_proj) -> flashinfer_sparse.py:556 (_o_proj) ->
  ops/o_proj.py:105 (deep_gemm_fp8_o_proj) -> deep_gemm.py fp8_einsum
```

## Why

On SM12x (GB10), `deep_gemm_fp8_o_proj` feeds DeepGEMM's `fp8_einsum`
("bhr,hdr->bhd") with:

1. the default einsum recipe `(1, 1, 128)` for `cap.major >= 10` — SM12x needs
   `(1, 128, 128)` with TMA-aligned scales, otherwise the scale strides are
   wrong (silent corruption) and for flat weights the shape assert fires; and
2. the flat checkpoint weight layout `(n_groups*o_lora_rank, D)` — DeepGEMM
   runs `get_shape<3>` on the einsum operands, so weight and scale must be 3D
   (n_groups, o_lora_rank, D) and (n_groups, o_lora_rank//128, D//128).

Layers routed through the DeepGEMM scaled-mm path get reshaped correctly at
load; layers loaded outside it (b12x / FlashMLA / FlashInfer backends) keep the
flat layout, which trips the assert. That's exactly the FlashInfer path.

## Fix (this mod)

Python-only source edit of `o_proj.py`, no recompile:

- `compute_fp8_einsum_recipe()`: add an early `if cap.major == 12: return (1, 128, 128), True`.
- `deep_gemm_fp8_o_proj()`: before `fp8_einsum`, reshape a 2D weight/scale to 3D:
  ```python
  if weight.ndim == 2:
      weight = weight.view(n_groups, o_lora_rank, -1)
      weight_scale = weight_scale.view(n_groups, o_lora_rank // 128, -1)
  ```

## Status in eugr b12x

The local-inference-lab b12x fork does **not** carry this fix — `o_proj.py`
(last changed 09-08) and `flashinfer_sparse.py` (last changed 09-08) are
unpatched in both the nightly-20260910 image and the current fork HEAD, so a
fresh image build does NOT fix this crash. The mod is required on any current
b12x image when using FlashInfer/FlashMLA attention.

## Usage

```yaml
mods:
  - mods/fix-dsv4-sm12x-oproj
```

Idempotent: marker-detects the two edits and skips if already present.
