# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4-432 SWA KV writer for DeepSeek-V4.

The stock ``fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert`` op writes the
``fp8_ds_mla`` UE8M0 layout (448 fp8 latent + 8 UE8M0 scale + 128 bf16 RoPE).
It is selected whenever the cache dtype is ``uint8``, which is true for both
``fp8_ds_mla`` and ``nvfp4_ds_mla``. For the true-432 ``nvfp4_ds_mla`` SWA
cache that is wrong: the reader expects

    [0, 256)   256 x E2M1 packed NoPE+RoPE latent (2/byte)
    [256, 288)  32 x E4M3 group-16 scales (group amax / 6.0)
    [288, 304)  16-byte zero pad
    [304, 432) 128-byte BF16 RoPE tail

This module mirrors the Q per-head RMSNorm + GPT-J RoPE (writing the padded
``q_out``) and writes the SWA KV row in the true-432 NVFP4 record. It is a
byte-for-byte mirror of the compressor's ``QUANT_BLOCK == 16`` branch in
``common/ops/fused_compress_quant_cache.py`` (same rotation, same scale math,
same E2M1 packing), so the sparkinfer decode reads it identically to the
compressed cache.
"""

import torch

from vllm.models.deepseek_v4.common.ops.fused_indexer_q import _fp32x2_to_fp4x2
from vllm.triton_utils import tl, triton

HEAD_DIM = 512
ROPE_DIM = 64
NOPE_DIM = HEAD_DIM - ROPE_DIM  # 448
HALF_ROPE = ROPE_DIM // 2  # 32
TOKEN_STRIDE = 432
SCALE_DIM = 32


@triton.jit
def _qnorm_rope_kernel(
    q_ptr,
    q_out_ptr,
    positions_ptr,
    cos_sin_ptr,
    eps,
    num_tokens,
    NUM_HEADS: tl.constexpr,
    PADDED_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    if token >= num_tokens:
        return

    offs = tl.arange(0, HEAD_DIM)
    out_base = q_out_ptr + (token * PADDED_HEADS + head) * HEAD_DIM

    if head >= NUM_HEADS:
        tl.store(out_base + offs, tl.zeros((HEAD_DIM,), dtype=tl.float32))
        return

    pos = tl.load(positions_ptr + token).to(tl.int64)
    pair = tl.arange(0, HALF_ROPE)
    cos = tl.load(cos_sin_ptr + pos * ROPE_DIM + pair).to(tl.float32)
    sin = tl.load(cos_sin_ptr + pos * ROPE_DIM + HALF_ROPE + pair).to(tl.float32)

    in_base = q_ptr + (token * NUM_HEADS + head) * HEAD_DIM
    x = tl.load(in_base + offs).to(tl.float32)
    rms = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps)

    # NoPE part: normalized, unrotated.
    tl.store(
        out_base + offs,
        (x * rms).to(q_out_ptr.type.element_ty),
        mask=offs < NOPE_DIM,
    )

    # GPT-J interleaved RoPE on the last ROPE_DIM dims.
    even = NOPE_DIM + pair * 2
    odd = even + 1
    xe = tl.load(in_base + even).to(tl.float32) * rms
    xo = tl.load(in_base + odd).to(tl.float32) * rms
    ne = xe * cos - xo * sin
    no = xe * sin + xo * cos
    tl.store(out_base + even, ne.to(q_out_ptr.type.element_ty))
    tl.store(out_base + odd, no.to(q_out_ptr.type.element_ty))


@triton.jit
def _kv_rope_nvfp4_insert_kernel(
    kv_ptr,
    slot_ptr,
    cache_ptr,
    positions_ptr,
    cos_sin_ptr,
    num_tokens,
    CACHE_BLOCK_SIZE: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    SCALE_DIM: tl.constexpr,
):
    token = tl.program_id(0)
    if token >= num_tokens:
        return

    slot = tl.load(slot_ptr + token)
    if slot == -1:
        return

    block_idx = slot // CACHE_BLOCK_SIZE
    pos_in_block = slot % CACHE_BLOCK_SIZE

    pos = tl.load(positions_ptr + token).to(tl.int64)
    base = kv_ptr + token * HEAD_DIM

    # Full rotated 512-D latent via interleaved GPT-J pairs (mirrors the
    # compressor's _fused_kv_compress_norm_rope_insert_sparse_attn).
    offs = tl.arange(0, HEAD_DIM)
    x = tl.load(base + offs).to(tl.float32)
    pair_2d = tl.reshape(x, (HEAD_DIM // 2, 2))
    even, odd = tl.split(pair_2d)
    pair_idx = tl.arange(0, HEAD_DIM // 2)
    rope_pair_local = pair_idx - (NOPE_DIM // 2)
    is_rope_pair = rope_pair_local >= 0
    cs_idx = tl.maximum(rope_pair_local, 0)
    cos_v = tl.load(
        cos_sin_ptr + pos * ROPE_DIM + cs_idx, mask=is_rope_pair, other=1.0
    )
    sin_v = tl.load(
        cos_sin_ptr + pos * ROPE_DIM + HALF_ROPE + cs_idx,
        mask=is_rope_pair,
        other=0.0,
    )
    new_even = even * cos_v - odd * sin_v
    new_odd = odd * cos_v + even * sin_v
    result = tl.interleave(new_even, new_odd)  # [HEAD_DIM] fp32

    quant_input = result.to(tl.bfloat16).to(tl.float32)
    quant_3d = tl.reshape(quant_input, (32, 8, 2))
    lo, hi = tl.split(quant_3d)
    amax = tl.maximum(tl.max(tl.abs(lo), axis=1), tl.max(tl.abs(hi), axis=1))
    raw_scale = tl.maximum(amax * (1.0 / 6.0), 2**-126)
    scale_fp8 = raw_scale.to(tl.float8e4nv)
    scale_f32 = scale_fp8.to(tl.float32)
    inv_scale = tl.reshape(1.0 / scale_f32, (32, 1))
    packed = _fp32x2_to_fp4x2(lo * inv_scale, hi * inv_scale)

    cache_block_ptr = cache_ptr + block_idx.to(tl.int64) * BLOCK_STRIDE
    fp8_ptr = cache_block_ptr + pos_in_block * TOKEN_STRIDE

    tl.store(fp8_ptr + tl.arange(0, 256), tl.reshape(packed, (256,)))
    tl.store(
        fp8_ptr + 256 + tl.arange(0, 32),
        scale_fp8.to(tl.uint8, bitcast=True),
    )
    tl.store(fp8_ptr + 288 + tl.arange(0, 16), 0)
    rope_ptr = (fp8_ptr + 304).to(tl.pointer_type(tl.bfloat16))
    rope_local = offs - NOPE_DIM
    tl.store(
        rope_ptr + rope_local,
        result.to(tl.bfloat16),
        mask=offs >= NOPE_DIM,
    )


def fused_qnorm_rope_kv_nvfp4_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    q_out: torch.Tensor,
    swa_kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    block_size: int,
) -> torch.Tensor:
    """Q norm+RoPE into ``q_out`` (padded heads zero-filled) and write the SWA
    KV row in the true-432 NVFP4 record. Drop-in for the fp8 op in the
    ``nvfp4_ds_mla`` (non-padded) path."""
    num_tokens = int(q.shape[0])
    num_heads = int(q.shape[1])
    padded_heads = int(q_out.shape[1])
    if num_tokens == 0:
        return q_out

    import os as _os
    import sys as _sys

    _diag = (
        _os.getenv("VLLM_DIAG_NVFP4_SWA", "0") == "1"
        and not torch.cuda.is_current_stream_capturing()
    )

    _qnorm_rope_kernel[(num_tokens, padded_heads)](
        q,
        q_out,
        positions,
        cos_sin_cache,
        float(eps),
        num_tokens,
        NUM_HEADS=num_heads,
        PADDED_HEADS=padded_heads,
        HEAD_DIM=HEAD_DIM,
        ROPE_DIM=ROPE_DIM,
        NOPE_DIM=NOPE_DIM,
        HALF_ROPE=HALF_ROPE,
    )

    cache_2d = swa_kv_cache.view(swa_kv_cache.shape[0], -1)
    block_stride = int(cache_2d.stride(0))
    _kv_rope_nvfp4_insert_kernel[(num_tokens,)](
        kv,
        slot_mapping,
        cache_2d,
        positions,
        cos_sin_cache,
        num_tokens,
        CACHE_BLOCK_SIZE=int(block_size),
        BLOCK_STRIDE=block_stride,
        HEAD_DIM=HEAD_DIM,
        ROPE_DIM=ROPE_DIM,
        NOPE_DIM=NOPE_DIM,
        HALF_ROPE=HALF_ROPE,
        TOKEN_STRIDE=TOKEN_STRIDE,
        SCALE_DIM=SCALE_DIM,
    )

    if _diag:
        try:
            _qf = q_out.float()
            _kf = kv.float()
            _sl = [int(x) for x in slot_mapping[: min(6, slot_mapping.numel())].tolist()]
            print(
                f"[diag-nvfp4-swa] nt={num_tokens} nh={num_heads} ph={padded_heads} "
                f"q_out_absmax={_qf.abs().max().item():.4f} "
                f"q_out_nan={torch.isnan(_qf).sum().item()} "
                f"kv_absmax={_kf.abs().max().item():.4f} "
                f"kv_nan={torch.isnan(_kf).sum().item()} slots[:6]={_sl}",
                file=_sys.stderr,
            )
        except Exception as _e:  # never break forward
            print(f"[diag-nvfp4-swa] dump failed: {_e}", file=_sys.stderr)

    return q_out
