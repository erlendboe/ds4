#!/usr/bin/env python3
"""Probe: test unpacking B12x prepared experts back to source-format weights.

Run INSIDE the vllm-servetest container (GPU).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "drafter-training", "scripts"))

os.environ.setdefault("VLLM_EXL3_MODEL_DIR", "/models/tp1")
os.environ.setdefault("VLLM_EXL3_TOTAL_LAYERS", "43")
os.environ.setdefault("VLLM_EXL3_PREFETCH", "off")
os.environ.setdefault("VLLM_EXL3_MADV_AFTER_H2D", "1")
os.environ.setdefault("VLLM_EXL3_TRELLIS_ARENA", "0")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("INSTANTTENSOR_BACKEND", "BUFFERED")
os.environ.setdefault("DISPLAY_KV_ENABLED", "1")
os.environ.setdefault("DISPLAY_KV_SKIP_PINS", "1")
os.environ.setdefault("DISPLAY_KV_MIN_TOTAL_BYTES", "3603526656")
os.environ.setdefault("DISPLAY_KV_MAX_ORDINARY_BYTES", "2798220288")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "12345")

try:
    import train_dspark_draft as T
except ImportError:
    print("probe needs ../drafter-training/scripts (not in this repo)", file=sys.stderr)
    sys.exit(1)
import torch


def inverse_local(row, col, rows, group_rows, q_cols, row_rotation):
    """Inverse of the _qweight_to_w4a8_n64_kernel local->(row,col) mapping.

    Given a source (row, col), return the packed linear index `local`.
    """
    n_rows = 128
    n32_count = n_rows // 32
    base_row = (row - row_rotation) % rows
    group = base_row // group_rows
    r_row = base_row % group_rows
    nt = r_row // 128
    n32 = (r_row % 128) // 32
    n8 = ((r_row % 128) % 32) // 8
    r8 = ((r_row % 128) % 32) % 8
    kt = col // 16
    k32 = (col % 16) // 4
    cgrp = col % 4
    inner = n8 + cgrp * 4 + r8 * 16
    within_k32 = n32 * 128 + inner
    within_kt = k32 * n32_count * 128 + within_k32
    within_n = kt * n_rows * 16 + within_kt
    group_local = nt * 128 * q_cols + within_n
    return group * group_rows * q_cols + group_local


def inverse_rp_scale(row, col, rows, scale_cols, row_rotation, half_rows, half_rows_pad, k_tiles_128):
    """Inverse of the _grid_to_w4a8_sfb_kernel mapping.

    Given a source scale (row, col), return the packed ELEMENT index within the expert.
    """
    if half_rows_pad > 0:
        is_up = (row >= row_rotation) & (row < row_rotation + half_rows)
        half_src_base = (row_rotation + half_rows) % (2 * half_rows)
        dst_row = torch.where(is_up, row - row_rotation,
                              half_rows_pad + (row - half_src_base))
    else:
        dst_row = (row - row_rotation) % rows
    nt = dst_row // 256
    r = dst_row % 256
    n32 = r // 8
    row8 = r % 8
    kt = col // 4
    return row8 + n32 * 8 + kt * 256 + nt * (k_tiles_128 * 256)


def unpack_scale_rp(packed: torch.Tensor, rows: int, k_dim: int, row_rotation: int | None = None,
                    gated_half_rows: int | None = None) -> torch.Tensor:
    """Reverse of _e8m0_scale_to_w4a8_sfb_inplace.

    packed: [E, ceil(rows/256), ceil(k_dim/128), 32, 8] int32
    returns: [E, rows, k_dim//32] uint8 (source scale)
    """
    E = int(packed.shape[0])
    scale_cols = k_dim // 32
    k_tiles_128 = -(-k_dim // 128)
    packed_flat = packed.reshape(E, -1)  # [E, sfb_elements]
    row = torch.arange(rows, device=packed.device)[:, None].expand(rows, scale_cols)
    col = torch.arange(scale_cols, device=packed.device)[None, :].expand(rows, scale_cols)
    rot = 0 if row_rotation is None else row_rotation
    half_rows = 0
    half_rows_pad = 0
    if gated_half_rows is not None:
        half_rows = int(gated_half_rows)
        half_rows_pad = -(-half_rows // 128) * 128
    el = inverse_rp_scale(row, col, rows, scale_cols, rot, half_rows, half_rows_pad, k_tiles_128)
    vals = packed_flat[:, el]
    kb = col % 4
    byte = (vals >> (8 * kb)) & 0xff
    return byte.to(torch.uint8)


def unpack_w4a8(packed: torch.Tensor, size_n: int, size_k: int, group_rows: int, row_rotation: int | None = None) -> torch.Tensor:
    """Reverse of _logical_weight_to_w4a8_n64_inplace.

    packed: [E, ceil(size_n/256), ceil(size_k/128), 4, 8, 32, 4] int32
    returns: [E, size_n, size_k//8] int32 (source, viewed as int32)
    """
    E = int(packed.shape[0])
    rows = size_n
    q_cols = size_k // 8
    packed_flat = packed.reshape(E, -1)  # [E, expert_words]
    row = torch.arange(rows, device=packed.device)[:, None].expand(rows, q_cols)
    col = torch.arange(q_cols, device=packed.device)[None, :].expand(rows, q_cols)
    rot = rows // 2 if row_rotation is None else row_rotation
    inv = inverse_local(row, col, rows, group_rows, q_cols, rot)
    source = packed_flat[:, inv]
    return source


def inverse_rp(row, col, rows, q_cols, row_rotation, half_rows, half_rows_pad, k_tiles_128):
    """Inverse of the _qweight_to_w4a8_rp_kernel mapping.

    Given a source (row, col), return the packed linear index within the expert.
    """
    if half_rows_pad > 0:
        # gated: swap halves. row_rotation is the SOURCE row of the up half.
        is_up = (row >= row_rotation) & (row < row_rotation + half_rows)
        half_src_base = (row_rotation + half_rows) % (2 * half_rows)
        dst_row = torch.where(is_up, row - row_rotation,
                              half_rows_pad + (row - half_src_base))
    else:
        dst_row = (row - row_rotation) % rows
    nt = dst_row // 256
    r = dst_row % 256
    n8c = r // 32
    n8i = (r % 32) // 8
    r8 = r % 8
    kt = col // 16
    k32 = (col % 16) // 4
    cgrp = col % 4
    idx = n8i + cgrp * 4 + r8 * 16 + n8c * 128 + k32 * 1024
    return (nt * k_tiles_128 + kt) * 4096 + idx


def unpack_rp(packed: torch.Tensor, size_n: int, size_k: int, row_rotation: int | None = None,
              gated_half_rows: int | None = None) -> torch.Tensor:
    """Reverse of _logical_weight_to_w4a8_rp_inplace.

    packed: [E, ceil(size_n/256), ceil(size_k/128), 4, 8, 32, 4] int32
    returns: [E, size_n, size_k//8] int32 (source, viewed as int32)
    """
    E = int(packed.shape[0])
    rows = size_n
    q_cols = size_k // 8
    n_tiles_256 = -(-rows // 256)
    k_tiles_128 = -(-q_cols // 16)
    packed_flat = packed.reshape(E, -1)  # [E, expert_words]
    row = torch.arange(rows, device=packed.device)[:, None].expand(rows, q_cols)
    col = torch.arange(q_cols, device=packed.device)[None, :].expand(rows, q_cols)
    rot = 0 if row_rotation is None else row_rotation
    half_rows = 0
    half_rows_pad = 0
    if gated_half_rows is not None:
        half_rows = int(gated_half_rows)
        half_rows_pad = -(-half_rows // 128) * 128
    inv = inverse_rp(row, col, rows, q_cols, rot, half_rows, half_rows_pad, k_tiles_128)
    source = packed_flat[:, inv]
    return source


def main():
    target = "/models/dsv4-vision/tp1"
    draft = "/models/dsv4-vision/dspark-draft-distilled-r2"
    max_len = 32
    kv_mem = 0
    draft_layers = 3

    target_model, draft_model, tokenizer, inner, cfg = T.load_models(
        target, draft, max_len, kv_mem, draft_layers, skip_draft=False
    )
    print("models loaded", flush=True)

    model = draft_model.model
    layers = list(model.layers)
    layer = layers[0]
    re = layer.ffn.experts.routed_experts
    prep = re._b12x_prepared_experts

    # Parameters for unpacking (from the plan)
    plan = prep.plan
    print(f"plan: num_experts={plan.num_experts} hidden_size={plan.hidden_size} intermediate_size={plan.intermediate_size}", flush=True)
    print(f"plan: source_format={plan.source_format} w13_layout={plan.w13_layout} quant_modes={plan.quant_modes}", flush=True)
    print(f"plan: transforms={plan.transforms}", flush=True)
    print(f"representation: weight_layout={getattr(prep.representation, 'weight_layout', None)}", flush=True)

    # w1 (fused w13) source params
    size_n_w1 = 2 * plan.intermediate_size  # w1_rows = 2*n for gated
    size_k_w1 = plan.hidden_size
    group_rows_w1 = plan.intermediate_size  # group_rows = n
    # w2 source params
    size_n_w2 = plan.hidden_size
    size_k_w2 = plan.intermediate_size
    group_rows_w2 = plan.intermediate_size

    print(f"w1: size_n={size_n_w1} size_k={size_k_w1} group_rows={group_rows_w1}", flush=True)
    print(f"w2: size_n={size_n_w2} size_k={size_k_w2} group_rows={group_rows_w2}", flush=True)

    # Unpack w1
    w1_unpacked = unpack_w4a8(prep.w1_fp4, size_n_w1, size_k_w1, group_rows_w1)
    print(f"w1_unpacked: shape={list(w1_unpacked.shape)} dtype={w1_unpacked.dtype}", flush=True)

    # Unpack w2
    w2_unpacked = unpack_w4a8(prep.w2_fp4, size_n_w2, size_k_w2, group_rows_w2)
    print(f"w2_unpacked: shape={list(w2_unpacked.shape)} dtype={w2_unpacked.dtype}", flush=True)

    # Get source-format scales from the B12x method's moe_kernel.fused_experts
    experts = re.quant_method.moe_kernel.fused_experts
    print(f"experts type: {type(experts).__name__}", flush=True)
    qc = experts.quant_config
    print(f"quant_config type: {type(qc).__name__}", flush=True)
    w1_scale = qc._w1.scale
    w2_scale = qc._w2.scale
    print(f"qc._w1.scale: shape={list(w1_scale.shape)} dtype={w1_scale.dtype}", flush=True)
    print(f"qc._w2.scale: shape={list(w2_scale.shape)} dtype={w2_scale.dtype}", flush=True)

    # Compare with original checkpoint
    from safetensors import safe_open
    with safe_open("/models/dsv4-vision/dspark-draft-distilled-r2/dspark-draft.safetensors", framework="pt", device="cpu") as f:
        orig_w13 = f.get_tensor("mtp.0.ffn.experts.routed_experts.w13_weight")
        print(f"orig w13_weight: shape={list(orig_w13.shape)} dtype={orig_w13.dtype}", flush=True)
        orig_w1 = f.get_tensor("mtp.0.ffn.experts.0.w1.weight")
        print(f"orig w1.weight: shape={list(orig_w1.shape)} dtype={orig_w1.dtype}", flush=True)
        orig_w3 = f.get_tensor("mtp.0.ffn.experts.0.w3.weight")
        print(f"orig w3.weight: shape={list(orig_w3.shape)} dtype={orig_w3.dtype}", flush=True)
        orig_w2 = f.get_tensor("mtp.0.ffn.experts.0.w2.weight")
        print(f"orig w2.weight: shape={list(orig_w2.shape)} dtype={orig_w2.dtype}", flush=True)
        orig_w1_scale = f.get_tensor("mtp.0.ffn.experts.0.w1.scale")
        print(f"orig w1.scale: shape={list(orig_w1_scale.shape)} dtype={orig_w1_scale.dtype}", flush=True)
        orig_w3_scale = f.get_tensor("mtp.0.ffn.experts.0.w3.scale")
        print(f"orig w3.scale: shape={list(orig_w3_scale.shape)} dtype={orig_w3_scale.dtype}", flush=True)
        orig_w2_scale = f.get_tensor("mtp.0.ffn.experts.0.w2.scale")
        print(f"orig w2.scale: shape={list(orig_w2_scale.shape)} dtype={orig_w2_scale.dtype}", flush=True)

    # The unpacked w1 is [E, 4096, 512] int32. View as uint8 [E, 4096, 2048].
    w1_u8 = w1_unpacked.view(torch.uint8)
    print(f"w1_u8: shape={list(w1_u8.shape)} dtype={w1_u8.dtype}", flush=True)

    # Split w1 into individual w1/w3: first half of dim 1 (rows)
    # w1 = w1_u8[:, :2048, :], w3 = w1_u8[:, 2048:, :]
    w1_indiv = w1_u8[:, :2048, :]
    w3_indiv = w1_u8[:, 2048:, :]
    print(f"w1_indiv: shape={list(w1_indiv.shape)}", flush=True)
    print(f"w3_indiv: shape={list(w3_indiv.shape)}", flush=True)

    # Unpack w2 with the rp inverse (row_rotation=0, non-gated)
    w2_unpacked_rp = unpack_rp(prep.w2_fp4, size_n_w2, size_k_w2, row_rotation=0)
    w2_u8 = w2_unpacked_rp.view(torch.uint8)
    print(f"w2_u8: shape={list(w2_u8.shape)} dtype={w2_u8.dtype}", flush=True)
    orig_w2_u8 = orig_w2.to(torch.uint8)
    d2 = (w2_u8[0].cpu() - orig_w2_u8).abs()
    print(f"w2[0] vs orig_w2: max={d2.max()} diff={(d2 != 0).sum().item()}", flush=True)

    # Unpack w1 scale (row_rotation=2048, gated) and compare with original scales
    w1_scale_unpacked = unpack_scale_rp(prep.w1_blockscale, size_n_w1, size_k_w1,
                                        row_rotation=2048, gated_half_rows=group_rows_w1)
    print(f"w1_scale_unpacked: shape={list(w1_scale_unpacked.shape)} dtype={w1_scale_unpacked.dtype}", flush=True)
    orig_w1_scale_u8 = orig_w1_scale.view(torch.uint8)
    orig_w3_scale_u8 = orig_w3_scale.view(torch.uint8)
    orig_w2_scale_u8 = orig_w2_scale.view(torch.uint8)
    # Test all row_rotation/gated combinations on the ACTUAL scale
    for rot in [0, 2048]:
        for gated in [False, True]:
            w1s_try = unpack_scale_rp(prep.w1_blockscale, size_n_w1, size_k_w1,
                                      row_rotation=rot,
                                      gated_half_rows=group_rows_w1 if gated else None)
            first = w1s_try[0, :2048, :].cpu()
            second = w1s_try[0, 2048:, :].cpu()
            d1 = (first - orig_w1_scale_u8).abs()
            d3 = (second - orig_w3_scale_u8).abs()
            d1b = (first - orig_w3_scale_u8).abs()
            d3b = (second - orig_w1_scale_u8).abs()
            print(f"scale rot={rot} gated={gated}: first-vs-w1 max={d1.max()} diff={(d1 != 0).sum().item()} | second-vs-w3 max={d3.max()} diff={(d3 != 0).sum().item()} | first-vs-w3 diff={(d1b != 0).sum().item()} | second-vs-w1 diff={(d3b != 0).sum().item()}", flush=True)

    # Unpack w2 scale (row_rotation=0, non-gated) and compare with original
    w2_scale_unpacked = unpack_scale_rp(prep.w2_blockscale, size_n_w2, size_k_w2, row_rotation=0)
    print(f"w2_scale_unpacked: shape={list(w2_scale_unpacked.shape)} dtype={w2_scale_unpacked.dtype}", flush=True)
    orig_w2_scale_u8 = orig_w2_scale.view(torch.uint8)
    d2s = (w2_scale_unpacked[0].cpu() - orig_w2_scale_u8).abs()
    print(f"w2_scale[0] vs orig_w2.scale: max={d2s.max()} diff={(d2s != 0).sum().item()}", flush=True)

    # Reconstruct the source scale from the original checkpoint (up-gate [w1.scale, w3.scale]),
    # apply the w4a8_mx swap (-> gate-first [w3.scale, w1.scale]), repack, and compare with prep.w1_blockscale.
    from flashinfer.experimental.b12x.moe.fused_moe._impl import _e8m0_scale_to_w4a8_sfb_inplace as _sfb
    w13_scale_src = torch.cat([orig_w1_scale.view(torch.uint8), orig_w3_scale.view(torch.uint8)], dim=0).to("cuda")  # [4096, 128]
    w13_scale_src = w13_scale_src.unsqueeze(0).expand(1, 4096, 128).contiguous()  # [1, 4096, 128]
    # Test both swapped and unswapped, and different row_rotations/gated
    for swap in [False, True]:
        src = w13_scale_src.clone()
        if swap:
            n = 2048
            tmp = src[:, :n].clone()
            src[:, :n] = src[:, n:]
            src[:, n:] = tmp
        for rot in [0, 2048]:
            for gated in [False, True]:
                sfb = _sfb(src.clone(), weight_E=1, rows=4096, k_dim=4096,
                           row_rotation=rot, gated_half_rows=2048 if gated else None)
                sfb0 = sfb[0].reshape(-1)
                prep0 = prep.w1_blockscale[0].reshape(-1)
                ds = (sfb0.cpu() - prep0.cpu()).abs()
                print(f"repack swap={swap} rot={rot} gated={gated}: max={ds.max()} diff={(ds != 0).sum().item()}", flush=True)

    # Directly compare unpacked scale with the constructed source [w1.scale, w3.scale]
    src_expected = torch.cat([orig_w1_scale.view(torch.uint8), orig_w3_scale.view(torch.uint8)], dim=0)  # [4096, 128]
    for rot in [0, 2048]:
        for gated in [False, True]:
            w1s_try = unpack_scale_rp(prep.w1_blockscale, size_n_w1, size_k_w1,
                                      row_rotation=rot,
                                      gated_half_rows=group_rows_w1 if gated else None)
            d = (w1s_try[0].cpu() - src_expected).abs()
            print(f"unpack rot={rot} gated={gated} vs [w1,w3]: max={d.max()} diff={(d != 0).sum().item()}", flush=True)
            d_sw = (w1s_try[0].cpu() - torch.cat([orig_w3_scale.view(torch.uint8), orig_w1_scale.view(torch.uint8)], dim=0)).abs()
            print(f"unpack rot={rot} gated={gated} vs [w3,w1]: max={d_sw.max()} diff={(d_sw != 0).sum().item()}", flush=True)

    # Try different row_rotations for w1 unpacking to find the correct permutation
    orig_w1_u8 = orig_w1.to(torch.uint8)
    orig_w3_u8 = orig_w3.to(torch.uint8)
    # rp inverse tests (the real w1_fp4 is rp layout since n64_repack=False)
    for rot in [0, 2048]:
        for gated in [False, True]:
            w1_try = unpack_rp(prep.w1_fp4, size_n_w1, size_k_w1, row_rotation=rot,
                                gated_half_rows=group_rows_w1 if gated else None)
            w1_try_u8 = w1_try.view(torch.uint8)
            first = w1_try_u8[0, :2048, :].cpu()
            second = w1_try_u8[0, 2048:, :].cpu()
            d1 = (first - orig_w1_u8).abs()
            d3 = (second - orig_w3_u8).abs()
            d1b = (first - orig_w3_u8).abs()
            d3b = (second - orig_w1_u8).abs()
            print(f"rp rot={rot} gated={gated}: first-vs-w1 max={d1.max()} diff={(d1 != 0).sum().item()} | second-vs-w3 max={d3.max()} diff={(d3 != 0).sum().item()} | first-vs-w3 diff={(d1b != 0).sum().item()} | second-vs-w1 diff={(d3b != 0).sum().item()}", flush=True)

    # Self-test: pack a random source, then unpack with unpack_w4a8, compare.
    from flashinfer.experimental.b12x.moe.fused_moe._impl import _logical_weight_to_w4a8_n64_inplace
    import torch as _t
    E, size_n, size_k = 4, 4096, 4096
    group_rows = 2048
    src = _t.randint(0, 256, (E, size_n, size_k // 2), dtype=_t.uint8, device="cuda")
    packed = _logical_weight_to_w4a8_n64_inplace(
        src.clone(),
        size_k=size_k,
        size_n=size_n,
        row_rotation=size_n // 2,
        group_rows=group_rows,
    )
    unpacked = unpack_w4a8(packed, size_n, size_k, group_rows)
    unpacked_u8 = unpacked.view(_t.uint8).reshape(E, size_n, size_k // 2)
    diff = (unpacked_u8 - src).abs()
    print(f"selftest unpack max diff: {diff.max().item()}", flush=True)
    print(f"selftest unpack differing: {(diff != 0).sum().item()} / {diff.numel()}", flush=True)

    # Self-test scale: repack a random logical scale, then unpack with unpack_scale_rp.
    from flashinfer.experimental.b12x.moe.fused_moe._impl import _e8m0_scale_to_w4a8_sfb_inplace
    scale_src = _t.randint(0, 256, (E, size_n, size_k // 32), dtype=_t.uint8, device="cuda")
    scale_packed = _e8m0_scale_to_w4a8_sfb_inplace(
        scale_src.clone(),
        weight_E=E,
        rows=size_n,
        k_dim=size_k,
        row_rotation=size_n // 2,
        gated_half_rows=group_rows,
    )
    scale_unpacked = unpack_scale_rp(scale_packed, size_n, size_k,
                                     row_rotation=size_n // 2, gated_half_rows=group_rows)
    scale_diff = (scale_unpacked - scale_src).abs()
    print(f"selftest scale unpack max diff: {scale_diff.max().item()}", flush=True)
    print(f"selftest scale unpack differing: {(scale_diff != 0).sum().item()} / {scale_diff.numel()}", flush=True)
    if (scale_diff != 0).any():
        idx = (scale_diff != 0).nonzero()[0]
        e, r, c = idx[0].item(), idx[1].item(), idx[2].item()
        print(f"first diff at (e={e}, row={r}, col={c}): got={scale_unpacked[e, r, c].item()} want={scale_src[e, r, c].item()}", flush=True)
        # print a few more differing positions
        nz = (scale_diff != 0).nonzero()
        for i in range(min(8, nz.shape[0])):
            e2, r2, c2 = nz[i, 0].item(), nz[i, 1].item(), nz[i, 2].item()
            print(f"  diff at (e={e2}, row={r2}, col={c2}): got={scale_unpacked[e2, r2, c2].item()} want={scale_src[e2, r2, c2].item()}", flush=True)

    # Also test row_rotation=0, non-gated
    scale_packed0 = _e8m0_scale_to_w4a8_sfb_inplace(
        scale_src.clone(),
        weight_E=E,
        rows=size_n,
        k_dim=size_k,
        row_rotation=None,
        gated_half_rows=None,
    )
    scale_unpacked0 = unpack_scale_rp(scale_packed0, size_n, size_k, row_rotation=None)
    scale_diff0 = (scale_unpacked0 - scale_src).abs()
    print(f"selftest scale rowrot=0 max diff: {scale_diff0.max().item()}", flush=True)
    print(f"selftest scale rowrot=0 differing: {(scale_diff0 != 0).sum().item()} / {scale_diff0.numel()}", flush=True)

    # Also test with row_rotation=0 (non-gated)
    packed0 = _logical_weight_to_w4a8_n64_inplace(
        src.clone(),
        size_k=size_k,
        size_n=size_n,
        row_rotation=None,
        group_rows=group_rows,
    )
    unpacked0 = unpack_w4a8(packed0, size_n, size_k, group_rows)
    unpacked0_u8 = unpacked0.view(_t.uint8).reshape(E, size_n, size_k // 2)
    diff0 = (unpacked0_u8 - src).abs()
    print(f"selftest rowrot=0 max diff: {diff0.max().item()}", flush=True)
    print(f"selftest rowrot=0 differing: {(diff0 != 0).sum().item()} / {diff0.numel()}", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
