#!/usr/bin/env bash
# Patch the installed vllm dspark.py so `loaded_weight.shard_id` (a Tensor
# attribute) is read safely. The InstantTensor loader yields plain Tensors
# without a `.shard_id`, so the direct attribute access crashes with
# `AttributeError: 'Tensor' object has no attribute 'shard_id'`.
set -euo pipefail
DSPARK=/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/dspark.py
if ! grep -q 'getattr(loaded_weight, "shard_id", None)' "$DSPARK"; then
  sed -i 's/loaded_weight\.shard_id)/getattr(loaded_weight, "shard_id", None))/' "$DSPARK"
  echo "patched dspark.py"
else
  echo "already patched"
fi

# Patch o_proj.py to log the fp8_einsum input shapes when DEBUG_OPROJ=1.
OPROJ=/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/ops/o_proj.py
if ! grep -q 'DEBUG_OPROJ' "$OPROJ"; then
python3 - <<'PY'
p = "/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/ops/o_proj.py"
s = open(p).read()
old = '        fp8_einsum(\n            "bhr,hdr->bhd",'
new = ('        if __import__("os").environ.get("DEBUG_OPROJ"):\n'
       '            print(f"[OPROJ] o_proj_input={tuple(o_proj_input.shape)} '
       'o_scale={tuple(o_scale.shape)} weight={tuple(weight.shape)} '
       'weight_scale={tuple(weight_scale.shape)} recipe={einsum_recipe}", flush=True)\n'
       '        fp8_einsum(\n            "bhr,hdr->bhd",')
if old in s:
    s = s.replace(old, new, 1)
    open(p, "w").write(s)
    print("patched o_proj.py")
else:
    print("o_proj.py old not found")
PY
else
  echo "o_proj.py already patched"
fi

# Patch RMSNorm to use the nn.Parameter (not .data) so gradients can flow
# during training. vLLM's RMSNorm passes self.weight.data (detached), which
# breaks autograd for the trainable norm weights in the DSpark draft.
LN=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/layernorm.py
if ! grep -q 'self.weight if self.pass_weight' "$LN"; then
python3 - <<'PY'
p = "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/layernorm.py"
s = open(p).read()
for old, new in [
    ("self.weight.data if self.pass_weight else None",
     "self.weight if self.pass_weight else None"),
    ("self.weight.data if pass_weight else None",
     "self.weight if pass_weight else None"),
]:
    if old in s:
        s = s.replace(old, new)
        print("patched:", old)
    else:
        print("not found:", old)
open(p, "w").write(s)
PY
else
  echo "layernorm.py already patched"
fi

# Patch B12xExperts.process_weights_after_loading to save the original packed
# FP4 source weights (w13/w2 + block scales) BEFORE they are released. The
# release replaces layer.w13_weight etc. with empty (0,) tensors, so the torch
# FFN re-implementation needs this captured copy to dequantize experts.
B12X=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/b12x.py
if ! grep -q '_b12x_source_weights' "$B12X"; then
python3 - <<'PY'
p = "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/b12x.py"
s = open(p).read()
old = '        self._refresh_quant_config(layer)\n        prepared = self._prepare_experts('
new = ('        self._refresh_quant_config(layer)\n'
       '        layer._b12x_source_weights = (\n'
       '            layer.w13_weight,\n'
       '            layer.w2_weight,\n'
       '            layer.w13_weight_scale,\n'
       '            layer.w2_weight_scale,\n'
       '        )\n'
       '        prepared = self._prepare_experts(')
if old in s:
    s = s.replace(old, new, 1)
    open(p, "w").write(s)
    print("patched b12x.py source_weights")
else:
    print("b12x.py old not found")
PY
else
  echo "b12x.py already patched"
fi
