"""Grad-tracking torch re-implementation of the DSpark draft forward.

Used for training so that `loss.backward()` reaches the trainable RMSNorm
weights. The forward math mirrors the TileLang / DeepGEMM kernels closely
enough for distillation gradients; the saved weights are later served with the
original kernels.

Run inside the container:
  python /ds4/fix-vllm/probes/torch_draft.py  (self-test)
"""
import torch
import torch.nn.functional as F
from vllm.model_executor.kernels.mhc.torch import (
    mhc_post_torch as _mhc_post_torch,
)


def deq_fp8(weight, scale_inv):
    """Dequantize an fp8 (out, in) weight with per-128x128 block scale_inv."""
    out, inp = weight.shape
    w = weight.to(torch.float32)
    s = scale_inv.to(torch.float32)
    return (w.view(out // 128, 128, inp // 128, 128)
            * s.view(out // 128, 1, inp // 128, 1)).view(out, inp).to(torch.bfloat16)


# MXFP4 E2M1 value table (matches the reference repo's FP4_TABLE).
FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequant_fp4_packed(weight_i8, scale, group=32):
    """Packed FP4 [N, K/2] (low nibble = even K, high nibble = odd K) with
    UE8M0 block scale [N, K/32] -> bf16 [N, K]. Scale value is 2^(b-127)."""
    x = weight_i8.view(torch.uint8)
    low = x & 0x0F
    high = (x >> 4) & 0x0F
    tab = FP4_TABLE.to(x.device)
    vals = torch.stack([tab[low.long()], tab[high.long()]], dim=-1).flatten(1)
    s = torch.exp2(scale.to(torch.float32) - 127.0).repeat_interleave(group, 1)
    return (vals * s).to(torch.bfloat16)


def act_qdq_fp8(x, block=32):
    """Fake-quantize x to fp8 e4m3 (per-32-group, power-of-two UE8M0 scale),
    then dequantize back to bf16. Mirrors the kernel's act_quant."""
    shape = x.shape
    xf = x.float().reshape(-1, block)
    amax = xf.abs().amax(dim=1, keepdim=True).clamp_min(1e-4)
    s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    y = (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s
    return y.reshape(shape).to(torch.bfloat16)


def _rms_norm(x, weight, eps):
    return F.rms_norm(x, (x.shape[-1],), weight, eps)


def mhc_pre_torch_with_norm(
    residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
    hc_post_mult_value, sinkhorn_repeat, norm_weight=None, norm_eps=1e-6,
):
    """mHC pre block, torch reference, with fused RMSNorm(norm_weight)."""
    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    hc_mult2 = hc_mult * hc_mult
    hc_mult3 = hc_mult * 2 + hc_mult2
    outer_shape = residual.shape[:-2]
    residual_flat = residual.view(-1, hc_mult, hidden_size)
    num_tokens = residual_flat.shape[0]

    x = residual_flat.view(num_tokens, hc_mult * hidden_size).to(torch.float32)
    mixes = torch.matmul(x, fn.t())
    sqrsum = x.square().sum(dim=-1, keepdim=True)
    mixes = mixes * torch.rsqrt(sqrsum / (hc_mult * hidden_size) + rms_eps)

    pre_logits = mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]
    pre_mix = torch.sigmoid(pre_logits) + hc_pre_eps
    post_logits = (mixes[:, hc_mult:2 * hc_mult] * hc_scale[1]
                   + hc_base[hc_mult:2 * hc_mult])
    post_mix = torch.sigmoid(post_logits) * hc_post_mult_value
    comb_logits = (mixes[:, 2 * hc_mult:].view(num_tokens, hc_mult, hc_mult)
                   * hc_scale[2] + hc_base[2 * hc_mult:].view(1, hc_mult, hc_mult))
    comb_mix = torch.softmax(comb_logits, dim=-1) + hc_sinkhorn_eps
    comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb_mix = comb_mix / (comb_mix.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)

    ol = torch.sum(pre_mix.unsqueeze(-1) * residual_flat.to(torch.float32), dim=1)
    if norm_weight is not None:
        sumsq = ol.square().sum(dim=-1, keepdim=True)
        rsqrt_norm = torch.rsqrt(sumsq / hidden_size + norm_eps)
        layer_input = (rsqrt_norm * norm_weight * ol).to(torch.bfloat16)
    else:
        layer_input = ol.to(torch.bfloat16)

    return (post_mix.view(*outer_shape, hc_mult, 1),
            comb_mix.view(*outer_shape, hc_mult, hc_mult),
            layer_input.view(*outer_shape, hidden_size))


def mhc_fused_torch(
    x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, rms_eps,
    hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
    norm_weight=None, norm_eps=1e-6,
):
    """mHC fused post+pre block, torch reference.

    Returns (residual_cur, post_mix, comb_mix, layer_input).
    """
    residual_cur = _mhc_post_torch(x, residual, post_layer_mix, comb_res_mix)
    post_mix, comb_mix, layer_input = mhc_pre_torch_with_norm(
        residual_cur, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
        hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
        norm_weight=norm_weight, norm_eps=norm_eps,
    )
    return residual_cur, post_mix, comb_mix, layer_input


def hc_head_torch(hs_flat, fn, hc_scale, hc_base, rms_eps, hc_eps):
    """hc_head fused kernel, torch reference."""
    num_tokens, hc_mult, hidden_size = hs_flat.shape
    hc_dim = hc_mult * hidden_size
    x = hs_flat.view(num_tokens, hc_dim).to(torch.float32)
    mixes = torch.matmul(x, fn.t())  # (T, hc_mult)
    sqrsum = x.square().sum(dim=-1, keepdim=True)
    rsqrt = torch.rsqrt(sqrsum / hc_dim + rms_eps)
    pre_mix = torch.sigmoid(mixes * rsqrt * hc_scale[0] + hc_base) + hc_eps
    out = torch.sum(pre_mix.unsqueeze(-1) * hs_flat.to(torch.float32), dim=1)
    return out.to(torch.bfloat16)


def _get_freqs_cis(rotary_emb, positions):
    """Complex RoPE freqs from the vLLM cos_sin_cache (GPT-J interleaved layout)."""
    cos_sin = rotary_emb.cos_sin_cache.index_select(0, positions.flatten())
    cos, sin = cos_sin.chunk(2, dim=-1)
    return torch.complex(cos.to(torch.float32), sin.to(torch.float32))


def _apply_rope(x, freqs_cis, inverse=False):
    """GPT-J style rotary embedding on the last dim (adjacent pairs as complex)."""
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    f = freqs_cis.conj() if inverse else freqs_cis
    if xc.ndim == 3:
        f = f.view(xc.size(0), 1, xc.size(-1))
    y = torch.view_as_real(xc * f).flatten(-2)
    return y.to(x.dtype)


def attn_torch(attn, x, positions, context_kv):
    """MLA attention, torch reference (dequantized). Attends to the context KV."""
    fused_w = deq_fp8(attn.fused_wqa_wkv.weight, attn.fused_wqa_wkv.weight_scale_inv)
    qr_kv = F.linear(x, fused_w)
    q_lora_rank = attn.q_lora_rank
    head_dim = attn.head_dim
    qr, kv = qr_kv.split([q_lora_rank, head_dim], dim=-1)
    qr = _rms_norm(qr, attn.q_norm.weight, attn.eps)
    kv = _rms_norm(kv, attn.kv_norm.weight, attn.eps)
    wq_b_w = deq_fp8(attn.wq_b.weight, attn.wq_b.weight_scale_inv)
    q = F.linear(qr, wq_b_w).view(-1, attn.n_local_heads, head_dim)
    nope_dim = attn.nope_head_dim
    rope_dim = attn.rope_head_dim
    q_nope, q_pe = q.split([nope_dim, rope_dim], dim=-1)
    ckv = _rms_norm(context_kv, attn.kv_norm.weight, attn.eps)
    kv_nope, kv_pe = ckv.split([nope_dim, rope_dim], dim=-1)
    freqs_cis = _get_freqs_cis(attn.rotary_emb, positions)
    q_pe = _apply_rope(q_pe, freqs_cis)
    kv_pe = _apply_rope(kv_pe, freqs_cis)
    scale = attn.scale
    scores = (torch.einsum("thd,sd->ths", q_nope, kv_nope)
              + torch.einsum("thr,sr->ths", q_pe, kv_pe)) * scale
    T = scores.shape[0]
    pos = torch.arange(T, device=scores.device)
    mask = pos[None, :] <= pos[:, None]
    scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
    sink = attn.attn_sink[:attn.n_local_heads]
    m = scores.amax(dim=-1, keepdim=True).clamp_min(-1e30)
    p = torch.exp(scores - m)
    denom = p.sum(-1, keepdim=True) + torch.exp(sink[None, :, None] - m)
    context = torch.einsum("ths,sd->thd", p / denom, ckv.float()).to(x.dtype)
    # inverse-RoPE the pe part, then o_proj
    context_nope = context[..., :-rope_dim]
    context_pe = _apply_rope(context[..., -rope_dim:], freqs_cis, inverse=True)
    context = torch.cat([context_nope, context_pe], dim=-1)
    n_groups = attn.n_local_groups
    heads_per_group = attn.n_local_heads // n_groups
    wo_a_w = deq_fp8(attn.wo_a.weight, attn.wo_a.weight_scale_inv).view(
        n_groups, attn.o_lora_rank, heads_per_group * head_dim
    )
    ctx = context.view(-1, n_groups, heads_per_group * head_dim)
    z = torch.einsum("tgi,goi->tgo", ctx, wo_a_w)
    wo_b_w = deq_fp8(attn.wo_b.weight, attn.wo_b.weight_scale_inv)
    return F.linear(act_qdq_fp8(z.flatten(1)), wo_b_w)


def _route(x, gate, ffn):
    """DeepSeek V4 sqrtsoftplus routing, mirroring vllm_topk_softplus_sqrt."""
    gate_out = F.linear(x.to(torch.float32), gate.weight.to(torch.float32))
    scores = torch.sqrt(F.softplus(gate_out))
    bias = gate.e_score_correction_bias
    if bias is not None:
        scores_for_choice = scores + bias.to(torch.float32)
    else:
        scores_for_choice = scores
    topk = ffn.n_activated_experts
    topk_indices = torch.topk(scores_for_choice, k=topk, dim=-1)[1]
    weights = scores.gather(1, topk_indices)
    if ffn.renormalize:
        weights = weights / (weights.sum(dim=-1, keepdim=True).clamp(min=1e-20))
    weights = weights * ffn.routed_scaling_factor
    return weights, topk_indices


def _expert_deq(sw, e, n):
    """Dequantize expert e's (w1=gate, w2=down, w3=up) from the captured source
    weights. w13 is gate-first (w31 layout): rows [0:n] = gate, [n:2n] = up."""
    w13, w2, w13_scale, w2_scale = sw
    w1 = dequant_fp4_packed(w13[e, :n], w13_scale[e, :n])
    w3 = dequant_fp4_packed(w13[e, n:], w13_scale[e, n:])
    w2e = dequant_fp4_packed(w2[e], w2_scale[e])
    return w1, w2e, w3


def ffn_torch(ffn, x, input_ids):
    """MoE, torch reference (dequantized MXFP4 experts + shared expert)."""
    weights, topk_ids = _route(x, ffn.gate, ffn)
    sw = ffn.experts.routed_experts._b12x_source_weights
    n = ffn.moe_intermediate_size
    limit = ffn.swiglu_limit
    routed = torch.zeros_like(x, dtype=torch.float32)
    for e in range(ffn.n_routed_experts):
        mask = (topk_ids == e)
        if not mask.any():
            continue
        w1, w2e, w3 = _expert_deq(sw, e, n)
        idx, top = torch.where(mask)
        xr = x[idx]
        gate = F.linear(act_qdq_fp8(xr), w1)
        up = F.linear(act_qdq_fp8(xr), w3)
        if limit and limit > 0:
            up = up.clamp(-limit, limit)
            gate = gate.clamp(max=limit)
        h = F.silu(gate) * up
        h = h * weights[idx, top, None]
        y = F.linear(act_qdq_fp8(h), w2e)
        routed[idx] += y
    shared = _shared_mlp(ffn, x)
    return (routed + shared).to(x.dtype)


def _shared_mlp(ffn, x):
    """Shared expert MLP, torch reference (fused gate_up_proj + down_proj)."""
    se = ffn.shared_experts
    if se is None:
        return torch.zeros_like(x, dtype=torch.float32)
    gate_up = deq_fp8(se.gate_up_proj.weight, se.gate_up_proj.weight_scale_inv)
    down = deq_fp8(se.down_proj.weight, se.down_proj.weight_scale_inv)
    n = ffn.moe_intermediate_size * ffn.n_shared_experts
    gate, up = gate_up.split([n, n], dim=0)
    gate = F.linear(act_qdq_fp8(x), gate)
    up = F.linear(act_qdq_fp8(x), up)
    limit = ffn.swiglu_limit
    if limit and limit > 0:
        up = up.clamp(-limit, limit)
        gate = gate.clamp(max=limit)
    h = F.silu(gate) * up
    return F.linear(act_qdq_fp8(h), down)


def draft_forward_torch(draft_model, input_ids, main_x, positions):
    """Grad-tracking draft forward. Returns hidden_states (T, hidden)."""
    model = draft_model.model
    hc_mult = model.hc_mult
    hidden_size = model.config.hidden_size
    head_dim = model.config.head_dim

    inputs_embeds = model.embed_tokens(input_ids)
    hidden_states = inputs_embeds.unsqueeze(-2).repeat(1, hc_mult, 1)

    # Context KV per layer (from main_x)
    context_wkv = model.context_wkv_proj(main_x).view(
        main_x.shape[0], model.num_dspark_layers, head_dim
    )

    residual = post_mix = res_mix = None
    for i, layer in enumerate(model.layers):
        context_kv = context_wkv[:, i]
        hidden_states, residual, post_mix, res_mix = _layer_torch(
            layer, hidden_states, residual, post_mix, res_mix,
            positions, context_kv, input_ids,
        )

    hidden_states = _mhc_post_torch(hidden_states, residual, post_mix, res_mix)
    hidden_states = hc_head_torch(
        hidden_states, model.hc_head_fn, model.hc_head_scale, model.hc_head_base,
        model.rms_norm_eps, model.hc_eps,
    )
    return hidden_states


def _layer_torch(layer, x, residual, post_mix, res_mix, positions, context_kv, input_ids):
    attn_norm_weight = layer.attn_norm.weight
    attn_norm_eps = layer.attn_norm.variance_epsilon
    if residual is None:
        # First layer: residual is the input x; mhc_pre returns 3 values.
        residual = x
        post_mix, res_mix, x = mhc_pre_torch_with_norm(
            residual, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
            layer.rms_norm_eps, layer.hc_eps, layer.hc_eps, layer.hc_post_alpha,
            layer.hc_sinkhorn_iters, norm_weight=attn_norm_weight, norm_eps=attn_norm_eps,
        )
    else:
        residual, post_mix, res_mix, x = mhc_fused_torch(
            x, residual, post_mix, res_mix, layer.hc_attn_fn, layer.hc_attn_scale,
            layer.hc_attn_base, layer.rms_norm_eps, layer.hc_eps, layer.hc_eps,
            layer.hc_post_alpha, layer.hc_sinkhorn_iters,
            norm_weight=attn_norm_weight, norm_eps=attn_norm_eps,
        )
    x = attn_torch(layer.attn, x, positions, context_kv)
    ffn_norm_weight = layer.ffn_norm.weight
    ffn_norm_eps = layer.ffn_norm.variance_epsilon
    residual, post_mix, res_mix, x = mhc_fused_torch(
        x, residual, post_mix, res_mix, layer.hc_ffn_fn, layer.hc_ffn_scale,
        layer.hc_ffn_base, layer.rms_norm_eps, layer.hc_eps, layer.hc_eps,
        layer.hc_post_alpha, layer.hc_sinkhorn_iters,
        norm_weight=ffn_norm_weight, norm_eps=ffn_norm_eps,
    )
    x = ffn_torch(layer.ffn, x, input_ids)
    return x, residual, post_mix, res_mix


if __name__ == "__main__":
    print("torch_draft module loaded")
