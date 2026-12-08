#!/usr/bin/env python3
"""Check whether deep_gemm fp8_einsum tracks autograd gradients (mimic o_proj)."""
import os
os.environ.setdefault("VLLM_EXL3_MODEL_DIR", "/models/dsv4-vision/tp1")
import torch
from vllm.utils.deep_gemm import fp8_einsum, _lazy_init
from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import fused_inv_rope_fp8_quant

_lazy_init()
print("initialized deep_gemm", flush=True)

# mimic o_proj: n_groups=8, heads_per_group=1, head_dim=4096 (nope 3584 + rope 512)
n_groups = 8
heads_per_group = 1
nope_dim = 3584
rope_dim = 512
o_lora_rank = 1024
quant_group_size = 128

o = torch.randn(8192, 8, 4096, dtype=torch.float32, device="cuda")
positions = torch.zeros(8192, dtype=torch.long, device="cuda")
cos_sin_cache = torch.randn(8192, 512, dtype=torch.float32, device="cuda")
o_proj_input, o_scale = fused_inv_rope_fp8_quant(
    o, positions, cos_sin_cache,
    n_groups=n_groups, heads_per_group=heads_per_group,
    nope_dim=nope_dim, rope_dim=rope_dim,
    quant_group_size=quant_group_size,
    tma_aligned_scales=True,
    quantize=True,
)
print("o_proj_input:", o_proj_input.shape, o_proj_input.dtype, flush=True)
print("o_scale:", o_scale.shape, o_scale.dtype, "strides:", o_scale.stride(), flush=True)

weight = torch.randn(8, 1024, 4096, dtype=torch.float32, device="cuda").to(torch.float8_e4m3fn)
weight_scale = torch.randn(8, 8, 32, dtype=torch.float32, device="cuda")
z = torch.empty((o_proj_input.shape[0], n_groups, o_lora_rank), device="cuda", dtype=torch.bfloat16)
fp8_einsum("bhr,hdr->bhd", (o_proj_input, o_scale), (weight, weight_scale), z, recipe=(1, 128, 128))
print("z requires_grad:", z.requires_grad, flush=True)
print("z shape:", z.shape, flush=True)
