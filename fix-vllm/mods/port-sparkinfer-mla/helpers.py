# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
def _validate_index_matrix_for_b12x(
    *,
    name: str,
    indices: torch.Tensor,
    lens: torch.Tensor,
    rows: int,
    page_size: int,
    num_pages: int,
) -> None:
    if indices.ndim == 3 and indices.shape[1] == 1:
        indices_2d = indices[:, 0]
    elif indices.ndim == 2:
        indices_2d = indices
    else:
        raise RuntimeError(
            f"{name} indices must be [rows, width] or [rows, 1, width], "
            f"got {tuple(indices.shape)}"
        )

    if int(indices_2d.shape[0]) != rows:
        raise RuntimeError(
            f"{name} row count {int(indices_2d.shape[0])} != q rows {rows}"
        )
    if tuple(lens.shape) != (rows,):
        raise RuntimeError(f"{name} lens shape {tuple(lens.shape)} != ({rows},)")

    width = int(indices_2d.shape[1])
    max_slots = int(page_size) * int(num_pages)
    lens_min = int(lens.min().item()) if rows else 0
    lens_max = int(lens.max().item()) if rows else 0
    if lens_min < 0 or lens_max > width:
        raise RuntimeError(
            f"{name} lens out of range: min={lens_min}, max={lens_max}, width={width}"
        )

    if rows == 0 or width == 0:
        return

    offsets = torch.arange(width, device=indices_2d.device)
    prefix_mask = offsets.unsqueeze(0) < lens.unsqueeze(1)
    if not bool(prefix_mask.any().item()):
        return

    prefix_values = indices_2d[prefix_mask]
    bad_mask = (prefix_values < 0) | (prefix_values >= max_slots)
    if bool(bad_mask.any().item()):
        bad_value = int(prefix_values[bad_mask][0].item())
        raise RuntimeError(
            f"{name} contains out-of-cache slot {bad_value}; "
            f"valid range is [0, {max_slots}) with page_size={page_size}, "
            f"num_pages={num_pages}"
        )


def _maybe_validate_compressed_mla_inputs(
    *,
    q: torch.Tensor,
    swa_k_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    swa_page_size: int,
    indexed_k_cache: torch.Tensor | None,
    indexed_indices: torch.Tensor | None,
    indexed_lens: torch.Tensor | None,
    indexed_page_size: int | None,
) -> None:
    if os.environ.get(_VALIDATE_DCP_INDICES_ENV) != "1":
        return
    if torch.cuda.is_current_stream_capturing():
        return

    rows = int(q.shape[0])
    _validate_index_matrix_for_b12x(
        name="swa",
        indices=swa_indices,
        lens=swa_lens,
        rows=rows,
        page_size=swa_page_size,
        num_pages=int(swa_k_cache.shape[0]),
    )
    if indexed_k_cache is None:
        return
    assert indexed_indices is not None
    assert indexed_lens is not None
    assert indexed_page_size is not None
    _validate_index_matrix_for_b12x(
        name="indexed",
        indices=indexed_indices,
        lens=indexed_lens,
        rows=rows,
        page_size=indexed_page_size,
        num_pages=int(indexed_k_cache.shape[0]),
    )


def _run_compressed_mla(
    *,
    q: torch.Tensor,
    output: torch.Tensor,
    attn_sink: torch.Tensor | None,
    scale: float,
    swa_k_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    swa_page_size: int,
    indexed_k_cache: torch.Tensor | None,
    indexed_indices: torch.Tensor | None,
    indexed_lens: torch.Tensor | None,
    indexed_page_size: int | None,
    mode: Literal["decode", "extend"] = "decode",
    return_lse: bool = False,
    lse_scale: Literal["natural", "base2"] = "natural",
) -> torch.Tensor | None:
    """Plan, bind, and call b12x compressed MLA in plain eager Python.

    ``q`` is ``[tokens, padded_heads, 512]`` (heads pre-padded to
    {16,32,64,128} by the outer wrapper). Indices are global slot ids, so no
    indexed page table is needed.
    """
    from sparkinfer.attention.compressed_mla import (
        Caps as B12XCompressedMLAScratchCaps,
    )
    from sparkinfer.attention.compressed_mla import (
        plan as plan_compressed_mla_scratch,
    )
    from sparkinfer.attention.compressed_mla import (
        run as compressed_mla_decode_forward,
    )
    from sparkinfer.attention.compressed_mla import (
        split_chunks_for_contract as compressed_mla_split_chunks_for_contract,
    )

    rows, heads = int(q.shape[0]), int(q.shape[1])
    q = q.contiguous()
    swa_indices = swa_indices.contiguous()
    swa_lens = swa_lens.contiguous()
    if indexed_indices is not None:
        indexed_indices = indexed_indices.contiguous()
    if indexed_lens is not None:
        indexed_lens = indexed_lens.contiguous()

    _maybe_validate_compressed_mla_inputs(
        q=q,
        swa_k_cache=swa_k_cache,
        swa_indices=swa_indices,
        swa_lens=swa_lens,
        swa_page_size=swa_page_size,
        indexed_k_cache=indexed_k_cache,
        indexed_indices=indexed_indices,
        indexed_lens=indexed_lens,
        indexed_page_size=indexed_page_size,
    )

    # b12x checks total_width = swa_width + indexed_width against scratch.topk,
    # so the scratch must be planned for the combined dual-cache width.
    width = int(swa_indices.shape[-1])
    if indexed_indices is not None:
        width += int(indexed_indices.shape[-1])
    decode_split_cap = max(1, _cdiv(width, _DECODE_SPLIT_TILE))
    # Keep the legacy 64-wide split cap for decode, but let the b12x contract
    # select the smaller batched-prefill split count when rows > decode max.
    num_splits_cap = compressed_mla_split_chunks_for_contract(
        rows=max(1, rows),
        width=width,
        max_chunks=decode_split_cap,
    )

    plan = plan_compressed_mla_scratch(
        B12XCompressedMLAScratchCaps(
            device=q.device,
            num_q_heads=heads,
            max_q_rows=max(1, rows),
            max_width=width,
            head_dim=_DSV4_HEAD_DIM,
            v_head_dim=_DSV4_V_HEAD_DIM,
            page_size=int(swa_page_size),
            max_chunks_per_row=num_splits_cap,
        )
    )
    scratch = current_workspace_manager().get_simultaneous(*plan.shapes_and_dtypes())

    binding = plan.bind(
        scratch=scratch,
        q=q,
        swa_indices=swa_indices,
        swa_lengths=swa_lens,
        indexed_indices=indexed_indices,
        indexed_lengths=indexed_lens,
    )
    binding.scratch.mode = mode

    # attn_sink is sized to the model's padded_heads (max(n_local,64)); b12x
    # wants it at the real local head count (== q heads). Under DCP, only one
    # rank contributes the gathered sink so the LSE reducer does not count it
    # once per DCP rank.
    sink = attn_sink[:heads].contiguous() if attn_sink is not None else None
    # b12x writes the final O directly into `output` (no workspace-to-caller
    # DtoD copy); the [tokens, heads, 512] bf16 contiguous contract is enforced
    # by b12x and raises on mismatch.
    result = compressed_mla_decode_forward(
        binding=binding,
        swa_k_cache=swa_k_cache,
        swa_page_size=int(swa_page_size),
        indexed_k_cache=indexed_k_cache,
        indexed_page_size=indexed_page_size,
        attn_sink=sink,
        sm_scale=scale,
        expected_num_q_heads=heads,
        return_lse=return_lse,
        lse_scale=lse_scale,
        out=output,
        scale_format=(
            __import__(
                "sparkinfer.attention._shared.mla.traits",
                fromlist=["ScaleFormat"],
            ).ScaleFormat.NVFP4_E4M3
            if int(swa_k_cache.shape[1])
            == int(swa_page_size) * _DSV4_NVFP4_CACHE_BYTES_PER_TOKEN
            else None
        ),
        fp8_rope=False,
    )
    if return_lse:
        _, lse = cast(tuple[torch.Tensor, torch.Tensor], result)
        return lse
    return None


def _reserve_sparkinfer_mla_prefill_scratch(attn: "DeepseekV4B12xAttention") -> None:
    """Reserve the SparkInfer prefill scratch before the workspace is locked.

    The FlashInfer prefill plan scratch is smaller than the SparkInfer plan
    scratch for the same prefill shape, so routing prefill through SparkInfer
    needs the workspace sized for the larger plan.  This mirrors the plan the
    ``_run_compressed_mla`` helper builds for the ``extend`` path.
    """
    from sparkinfer.attention.compressed_mla import (
        Caps as B12XCompressedMLAScratchCaps,
    )
    from sparkinfer.attention.compressed_mla import (
        plan as plan_compressed_mla_scratch,
    )
    from sparkinfer.attention.compressed_mla import (
        split_chunks_for_contract as compressed_mla_split_chunks_for_contract,
    )

    device = attn.q_norm.weight.device
    rows = max(
        1,
        int(
            getattr(
                attn,
                "_b12x_mla_prefill_rows",
                attn.vllm_config.scheduler_config.max_num_batched_tokens,
            )
        ),
    )
    # The prefill SWA index rows are widened for vision (window + vision_max).
    # The indexed (sparse topk) width is the layer's compressed index width.
    swa_width = int(attn.window_size + attn.max_image_tokens)
    if attn.compress_ratio == 4:
        assert attn.topk_indices_buffer is not None
        indexed_width = int(attn.topk_indices_buffer.shape[-1])
    elif attn.compress_ratio > 1:
        indexed_width = _c128a_topk_width(
            attn.vllm_config.model_config.max_model_len, attn.compress_ratio
        )
    else:
        indexed_width = 0
    width = swa_width + indexed_width
    decode_split_cap = max(1, _cdiv(width, _DECODE_SPLIT_TILE))
    num_splits_cap = compressed_mla_split_chunks_for_contract(
        rows=rows,
        width=width,
        max_chunks=decode_split_cap,
    )

    plan = plan_compressed_mla_scratch(
        B12XCompressedMLAScratchCaps(
            device=device,
            num_q_heads=attn.padded_heads,
            max_q_rows=rows,
            max_width=width,
            head_dim=_DSV4_HEAD_DIM,
            v_head_dim=_DSV4_V_HEAD_DIM,
            page_size=int(attn.swa_cache_layer.block_size),
            max_chunks_per_row=num_splits_cap,
        )
    )
    current_workspace_manager().get_simultaneous(*plan.shapes_and_dtypes())

