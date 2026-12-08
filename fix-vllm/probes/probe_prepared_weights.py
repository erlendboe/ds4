import os
import torch

os.environ.setdefault("VLLM_EXL3_MODEL_DIR", "/models/tp1")
os.environ.setdefault("VLLM_EXL3_TOTAL_LAYERS", "43")
os.environ.setdefault("VLLM_EXL3_PREFETCH", "off")
os.environ.setdefault("VLLM_EXL3_MADV_AFTER_H2D", "1")
os.environ.setdefault("VLLM_EXL3_TRELLIS_ARENA", "0")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", "3600")
os.environ.setdefault("INSTANTTENSOR_BACKEND", "BUFFERED")

from vllm import LLM


def main():
    llm = LLM(
        model="/models/tp1",
        tokenizer="/models/tp1",
        spec_model="/models/dspark-draft-distilled-r2",
        spec_tokens=1,
        enforce_eager=True,
        max_model_len=64,
        load_format="instanttensor",
        quantization="exl3",
        dtype="bfloat16",
        kv_cache_dtype="fp8_ds_mla",
        attention_backend="B12X",
        moe_backend="b12x",
        linear_backend="b12x",
        gpu_memory_utilization=0.925,
        skip_mm_profiling=True,
        limit_mm_per_prompt={"image": 0},
    )
    print("LLM created", flush=True)
    mr = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    spec = mr.speculator.model
    print("spec model:", type(spec), flush=True)
    cfg = spec.model.config
    print("=== spec config ===", flush=True)
    for k in ("hidden_size", "num_hidden_layers", "n_routed_experts", "num_experts_per_tok",
              "n_shared_experts", "moe_intermediate_size", "num_hash_layers",
              "topk_method", "scoring_func", "norm_topk_prob", "routed_scaling_factor",
              "swiglu_limit", "hc_mult", "hc_sinkhorn_iters", "hc_eps", "rms_norm_eps"):
        print(f"  {k}: {getattr(cfg, k, None)!r}", flush=True)

    layer0 = spec.model.layers[0]
    ffn = layer0.ffn
    print("=== ffn ===", flush=True)
    print("ffn type:", type(ffn), flush=True)
    print("use_native_mega_moe:", ffn.use_native_mega_moe, flush=True)
    print("scoring_func:", ffn.scoring_func, "renormalize:", ffn.renormalize, flush=True)
    print("routed_scaling_factor:", ffn.routed_scaling_factor, flush=True)
    print("n_activated_experts:", ffn.n_activated_experts, flush=True)
    print("swiglu_limit:", ffn.swiglu_limit, flush=True)
    print("n_routed_experts:", ffn.n_routed_experts, flush=True)

    print("=== gate ===", flush=True)
    gate = ffn.gate
    print("gate type:", type(gate), flush=True)
    for n, p in gate.named_parameters():
        print(f"  gate.{n}: {tuple(p.shape)} {p.dtype} grad={p.requires_grad}", flush=True)
    print("gate.e_score_correction_bias:", None if gate.e_score_correction_bias is None else tuple(gate.e_score_correction_bias.shape), flush=True)
    print("gate.tid2eid:", None if gate.tid2eid is None else tuple(gate.tid2eid.shape), flush=True)
    print("gate.bias_vl:", None if gate.bias_vl is None else tuple(gate.bias_vl.shape), flush=True)

    print("=== shared_experts ===", flush=True)
    se = ffn.shared_experts
    print("shared type:", type(se), flush=True)
    for n, p in se.named_parameters():
        print(f"  shared.{n}: {tuple(p.shape)} {p.dtype} grad={p.requires_grad}", flush=True)

    print("=== routed_experts params ===", flush=True)
    re = ffn.experts.routed_experts
    for n, p in re.named_parameters():
        print(f"  re.{n}: {tuple(p.shape)} {p.dtype} grad={p.requires_grad}", flush=True)

    print("=== quant_method ===", flush=True)
    qm = re.quant_method
    print("quant_method type:", type(qm), flush=True)
    print("has moe_kernel:", hasattr(qm, "moe_kernel"), flush=True)
    mk = getattr(qm, "moe_kernel", None)
    print("moe_kernel type:", type(mk), flush=True)
    if mk is not None:
        print("has fused_experts:", hasattr(mk, "fused_experts"), flush=True)
        fe = getattr(mk, "fused_experts", None)
        print("fused_experts type:", type(fe), flush=True)
        if fe is not None:
            print("fe attrs:", [k for k in dir(fe) if not k.startswith("_")], flush=True)
            pe = getattr(fe, "_prepared_experts", None)
            print("_prepared_experts type:", type(pe), flush=True)
            if pe is not None:
                for k in ("num_experts", "intermediate_size", "hidden_size"):
                    print(f"  pe.{k}: {getattr(pe, k, None)!r}", flush=True)
                for k in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale", "w1_alpha", "w2_alpha"):
                    v = getattr(pe, k, None)
                    if isinstance(v, torch.Tensor):
                        print(f"  pe.{k}: Tensor shape={tuple(v.shape)} dtype={v.dtype} device={v.device}", flush=True)
                    else:
                        print(f"  pe.{k}: {type(v).__name__}", flush=True)
                plan = getattr(pe, "plan", None)
                print("  pe.plan type:", type(plan), flush=True)
                if plan is not None:
                    for k in ("quant_modes", "io_dtype", "activation", "w13_layout", "source_format", "discards_source_parameters"):
                        print(f"  plan.{k}: {getattr(plan, k, None)!r}", flush=True)
                print("  pe all attrs:", [k for k in dir(pe) if not k.startswith("_")], flush=True)
    print("layer has _b12x_prepared_experts:", hasattr(layer0, "_b12x_prepared_experts"), flush=True)
    if hasattr(layer0, "_b12x_prepared_experts"):
        lpe = layer0._b12x_prepared_experts
        print("  layer._b12x_prepared_experts type:", type(lpe), flush=True)

    # layer w13_weight / w2_weight after release
    print("=== layer w13/w2 (after release) ===", flush=True)
    for n in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        p = getattr(layer0, n, None)
        if isinstance(p, torch.Tensor):
            print(f"  layer0.{n}: {tuple(p.shape)} {p.dtype} numel={p.numel()}", flush=True)
        else:
            print(f"  layer0.{n}: {type(p).__name__}", flush=True)


if __name__ == "__main__":
    main()
