#!/usr/bin/env python3
"""Fall back to base_quantization_config for the non-routed quant delegate.

DeepSeek-V4 packs declare their block-FP8 attention/dense scales under
``quantization_config.base_quantization_config`` but omit
``non_routed_quantization``. The plugin's ``_non_routed_delegate`` only reads
the latter, so those layers load as unquantized bf16 (scales dropped) and the
output projection blows up. This makes ``from_config`` fall back to the base
config. Idempotent.
"""
import sys

MARKER = "EXL3_FP8_DELEGATE_FIX"

OLD = """        # __init__ swallows unknown kwargs; stash the delegation dict explicitly.
        inst.non_routed_quantization = config.get("non_routed_quantization")"""

NEW = """        # __init__ swallows unknown kwargs; stash the delegation dict explicitly.
        # EXL3_FP8_DELEGATE_FIX: packs that only declare base_quantization_config
        # (DeepSeek block-FP8 attention/dense weights) still need the fp8 delegate
        # so weight scales are applied; without it those weights load unscaled.
        _nrq = config.get("non_routed_quantization")
        if not (isinstance(_nrq, dict) and _nrq.get("quant_method")):
            _bqc = config.get("base_quantization_config")
            if isinstance(_bqc, dict) and _bqc.get("quant_method"):
                _nrq = _bqc
        inst.non_routed_quantization = _nrq"""


def main() -> int:
    path = sys.argv[1]
    src = open(path).read()
    if MARKER in src:
        print(f"already patched: {path}")
        return 0
    n = src.count(OLD)
    if n != 1:
        print(f"anchor count {n} != 1 in {path}", file=sys.stderr)
        return 1
    src = src.replace(OLD, NEW, 1)
    open(path, "w").write(src)
    print(f"patched: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
