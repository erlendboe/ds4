# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Register the routed-expert EXL3 implementation with a local vLLM runtime."""

__all__ = [
    "register",
    "get_speculative_draft_tokens",
    "parse_speculative_schedule",
    "is_adaptive_verification_enabled",
    "filter_speculative_candidates",
    "compute_mla_kv_cache_bytes",
    "validate_context_scaling",
    "runtime_diagnostics",
    "GroupedPrefillPlan",
    "grouped_prefill_enabled",
    "grouped_prefill_max_rows",
    "grouped_prefill_scratch_bytes",
    "plan_grouped_prefill",
    "DeepseekV41Plan",
    "plan_deepseek_v41",
    "source_weight_block_size",
    "is_deepseek_v41_source_quant",
    "should_delegate_dspark_source",
    "CpuOffloadPlan",
    "plan_exllamav3_cpu_offload",
    "UvaExpertLayerStatus",
    "inspect_exl3_moe_uva_layer",
    "validate_exl3_moe_uva_layer",
    "uva_expert_offload_required",
    "supported_config_bits",
    "native_qualified_bits",
]


def register() -> None:
    import logging
    _log = logging.getLogger("vllm_exl3")
    from . import exl3
    try:
        from vllm.model_executor.layers.quantization import register_quantization_config
        register_quantization_config("exl3")(exl3.Exl3Config)
        _log.info("vllm_exl3: registered legacy sparkinfer Exl3Config")
    except Exception as _e:
        _log.warning("vllm_exl3: Exl3Config registration skipped: %s", _e)
    _installers = []
    for _mod, _name in (
        (".bf16_madv_compat", "install_mixed_bf16_madv_compat"),
        (".deepseek_v41", "install_deepseek_v41_compat"),
        (".k78_compat", "install_k78_config_compat"),
        (".mixed_k_guard", "install_mixed_k_prescan_guard"),
        (".physical_k_compat", "install_physical_fused_k_compat"),
        (".runtime_policy", "install_native_row_policy"),
        (".tp_geometry_compat", "install_tp_geometry_compat"),
        (".uva_offload", "install_uva_expert_validation"),
    ):
        try:
            import importlib
            _m = importlib.import_module(_mod, __name__)
            _installers.append((_name, getattr(_m, _name)))
        except Exception as _e:
            _log.warning("vllm_exl3: import %s skipped: %s", _name, _e)
    for _name, _fn in _installers:
        try:
            _fn(exl3)
        except Exception as _e:
            _log.warning("vllm_exl3: compat %s skipped: %s", _name, _e)
    try:
        from .uma_load_memory import install_uma_load_memory
        install_uma_load_memory(exl3)
    except Exception as _e:
        _log.warning("vllm_exl3: uma_load_memory skipped: %s", _e)
    try:
        from .models import loader_shim  # noqa: F401
    except ModuleNotFoundError as exc:
        if not (exc.name or "").split(".")[0] == "vllm":
            raise
    except Exception as _e:
        _log.warning("vllm_exl3: loader_shim skipped: %s", _e)


def runtime_diagnostics():
    """Return effective EXL3 runtime policy and extension availability."""
    from . import exl3
    from .deepseek_v41 import plan_deepseek_v41
    from .k78_compat import native_qualified_bits, supported_config_bits
    from .prefill_policy import grouped_prefill_enabled, grouped_prefill_max_rows
    from .runtime_policy import diagnostics, fused_temp_rows_requested, native_row_cap
    from .uva_offload import (
        EXL3_MOE_UVA_PARAMETER_SEGMENTS,
        uva_expert_offload_required,
    )

    native = exl3._load_native_exl3_ext()
    installed = bool(getattr(exl3, "_vllm_exl3_per_bit_policy_installed", False))
    caps = {
        bits: (
            exl3._native_moe_max_rows(bits)
            if installed
            else native_row_cap(bits, exl3._native_moe_max_rows)
        )
        for bits in native_qualified_bits()
    }
    record = diagnostics(
        backend=exl3.get_moe_kernel_backend(),
        native_available=native is not None,
        native_abi=(
            int(getattr(native, "P2B_MOE_ABI_VERSION", 0))
            if native is not None
            else 0
        ),
        native_caps=caps,
        fused_rows_actual=exl3.TEMP_ROWS_FUSED,
        fused_rows_requested=fused_temp_rows_requested(exl3.TEMP_ROWS_FUSED),
        fat_threshold=exl3.FAT_EXPERT_THRESHOLD,
        fat_kernel_available=exl3._fat_kernel_available(),
        spec_schedule=exl3.os.environ.get(
            exl3.SPECULATIVE_SCHEDULE_ENV, "<default>"
        ),
        per_bit_policy_installed=installed,
    )
    # Which exllamav3 exl3_moe binding loaded: 30 positional args through 1.4.x, 35 from
    # 1.5.0. None when exllamav3 is not importable here.
    try:
        _ext = exl3.load_exllamav3_ext()
        record["exllamav3_exl3_moe_arity"] = exl3._exl3_moe_arity(_ext.exl3_moe)
    except Exception:
        record["exllamav3_exl3_moe_arity"] = None
    record["mixed_k"] = {
        "config_bits": list(supported_config_bits()),
        "exllamav3_moe_kernel_bits": list(range(1, 9)),
        "native_qualified_bits": list(native_qualified_bits()),
        "k78_config_compat_installed": bool(
            getattr(exl3, "_vllm_exl3_k78_compat_installed", False)
        ),
        "routed_allocation_scope": (
            "per-expert exact trellis shapes; uniform-K layers keep fused path"
        ),
        "tensor_level_mixed_k_within_layer": True,
        "heterogeneous_dispatch": "python_loop",
        "uniform_k_dispatch": "fused_when_available",
        "fused_k_source": "physical_trellis_geometry",
        "physical_fused_k_guard_installed": bool(
            getattr(exl3, "_vllm_exl3_physical_fused_k_compat_installed", False)
        ),
        "cudagraph_qualified": False,
        "recommended_first_boot": "eager",
        "arena_prescan_placement_contract": "linear_contiguous_global_expert_ids",
        "arena_prescan_guard_installed": bool(
            getattr(exl3, "_vllm_exl3_mixed_k_prescan_guard_installed", False)
        ),
        "legacy_shape_overlap_diagnostic": False,
        "legacy_shape_overlap_note": (
            "The old opt-in partial-copy trellis diagnostic is superseded by exact-shape "
            "per-expert trellis allocation. Non-trellis scale/marker shape mismatches "
            "remain hard failures."
        ),
        "note": (
            "K7/K8 are accepted for ExLlamaV3 execution. The custom native p2b "
            "path remains K2-K4. Routed experts store exact per-expert trellis "
            "shapes (including intra-expert w1/w2/w3 K disagreement). "
            "Heterogeneous packed K within a layer forces the LinearEXL3 "
            "python_loop; uniform-K layers still use the fused fast path using "
            "the K encoded by the loaded trellis, not a config default. "
            "The heterogeneous path is correctness-first and should remain eager "
            "until CUDA-graph qualification is completed."
        ),
    }
    record["tp_geometry"] = {
        "nested_moe_config_compat_installed": bool(
            getattr(exl3, "_vllm_exl3_tp_geometry_compat_installed", False)
        ),
        "resolution_order": (
            "RoutedExperts.moe_config.moe_parallel_config -> legacy layer attrs -> process TP"
        ),
        "note": (
            "Expert-parallel layouts can have MoE tp_size=1 while process TP is >1; "
            "weight slicing must use the per-MoE geometry."
        ),
    }
    record["grouped_prefill"] = {
        "requested": grouped_prefill_enabled(),
        "supported_bits": [2, 3],
        "max_rows_per_window": grouped_prefill_max_rows(),
        "execution_available": False,
    }
    record["deepseek_v41"] = {
        "compat_installed": bool(
            getattr(exl3, "_vllm_exl3_v41_compat_installed", False)
        ),
        "recommended_tp4_ep4": plan_deepseek_v41().to_dict(),
    }
    record["cpu_offload"] = {
        "execution_available": False,
        "owner": "external ExLlamaV3 experiment only",
        "note": (
            "vllm-exl3 does not provide a host-CPU expert compute backend; "
            "use plan_exllamav3_cpu_offload() for that external runtime contract"
        ),
    }
    record["uva_expert_offload"] = {
        "requested": uva_expert_offload_required(),
        "guard_installed": bool(
            getattr(
                getattr(exl3, "Exl3MoEMethod", object),
                "process_weights_after_loading",
                None,
            )
            and bool(
                getattr(
                    getattr(
                        exl3.Exl3MoEMethod,
                        "process_weights_after_loading",
                        None,
                    ),
                    "_vllm_exl3_uva_guard_wrapped",
                    False,
                )
            )
        ),
        "parameter_segments": list(EXL3_MOE_UVA_PARAMETER_SEGMENTS),
        "execution_model": "GPU kernels over vLLM mapped pinned-host UVA views",
        "qualification": "experimental; requires real GPU parity/performance testing",
    }
    return record


def __getattr__(name: str):
    """Expose helpers without making the plugin entry point eager."""
    if name in {
        "get_speculative_draft_tokens",
        "parse_speculative_schedule",
        "is_adaptive_verification_enabled",
        "filter_speculative_candidates",
        "compute_mla_kv_cache_bytes",
        "validate_context_scaling",
    }:
        from . import exl3

        return getattr(exl3, name)
    if name in {
        "GroupedPrefillPlan",
        "grouped_prefill_enabled",
        "grouped_prefill_max_rows",
        "grouped_prefill_scratch_bytes",
        "plan_grouped_prefill",
    }:
        from . import prefill_policy

        return getattr(prefill_policy, name)
    if name in {
        "DeepseekV41Plan",
        "plan_deepseek_v41",
        "source_weight_block_size",
        "is_deepseek_v41_source_quant",
        "should_delegate_dspark_source",
    }:
        from . import deepseek_v41

        return getattr(deepseek_v41, name)
    if name in {"CpuOffloadPlan", "plan_exllamav3_cpu_offload"}:
        from . import cpu_offload

        return getattr(cpu_offload, name)
    if name in {
        "UvaExpertLayerStatus",
        "inspect_exl3_moe_uva_layer",
        "validate_exl3_moe_uva_layer",
        "uva_expert_offload_required",
    }:
        from . import uva_offload

        return getattr(uva_offload, name)
    if name in {"supported_config_bits", "native_qualified_bits"}:
        from . import k78_compat

        return getattr(k78_compat, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
