#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Insert a KV-cache layout diagnostic dump into vllm/v1/worker/utils.py.

Gated by VLLM_DIAG_KV_LAYOUT=1. Prints, for every per-layer view:
  name, dtype, shape, strides, element_size, storage_offset, data_ptr,
  byte span within the backing buffer, and whether the backing bytes are zero.
Then detects pairwise overlaps and out-of-bounds spans within the buffer.

Idempotent: re-running on an already-patched file is a no-op.
"""
import sys
import pathlib

MARKER = "# [diag-kv-layout] BEGIN"
END_MARKER = "# [diag-kv-layout] END"

# NOTE: 4-space indentation -> runs once at the end of allocate_kv_cache(),
# NOT inside the per-tensor loop.
DUMP = r'''
    # [diag-kv-layout] BEGIN
    if os.getenv("VLLM_DIAG_KV_LAYOUT", "0") == "1":
        try:
            _dump_kv_layout(buf, kv_caches, kv_cache_config)
        except Exception as _e:  # never break startup
            import traceback as _tb
            print(f"[diag-kv-layout] dump failed: {_e}", file=sys.stderr)
            _tb.print_exc()
    # [diag-kv-layout] END
'''

HELPER = r'''
# [diag-kv-layout] BEGIN
def _dump_kv_layout(buf, kv_caches, kv_cache_config):
    import sys as _sys
    _p = lambda *a: print("[diag-kv-layout]", *a, file=_sys.stderr)
    _p("backing buf: nbytes=", buf.numel(), "dtype=", buf.dtype,
       "data_ptr=", buf.data_ptr())
    try:
        _bnz = int((buf != 0).sum().item())
        _p("backing buf nonzero count:", _bnz, "of", buf.numel(),
           "first16=", [int(x) for x in buf[:16].tolist()])
    except Exception as _e:
        _p("backing buf nonzero check failed:", _e)
    _p("num kv_cache_tensors:", len(kv_cache_config.kv_cache_tensors))
    for _t in kv_cache_config.kv_cache_tensors:
        _p("  tensor size=", _t.size, "offset=", _t.offset,
           "layer_stride=", _t.layer_stride, "block_stride=", _t.block_stride,
           "layers=", len(_t.layers))
    _p("num layer views:", len(kv_caches))
    _ranges = []
    for _name, _v in kv_caches.items():
        if not hasattr(_v, "numel"):
            _p("  ", _name, "-> non-tensor", type(_v))
            continue
        _es = _v.element_size()
        _so = _v.storage_offset()
        _span = 1
        for _s, _st in zip(_v.shape, _v.stride()):
            _span += (int(_s) - 1) * int(_st)
        _start = _so * _es
        _end = _start + _span * _es
        # sample the first 64 bytes of the view's backing storage to see
        # whether torch.zeros actually zeroed this range.
        _sample = "?"
        _nonzero = "?"
        try:
            _lo = _so
            _hi = min(_so + 16, buf.numel())
            _chunk = buf[_lo:_hi]
            _nz = int((_chunk != 0).sum().item())
            _nonzero = _nz
            _sample = [int(x) for x in _chunk[:8].tolist()]
        except Exception as _e:
            _sample = f"err:{_e}"
        _oob = " OUT-OF-BOUNDS" if _end > buf.numel() * _es else ""
        _p("  ", _name, "dtype=", _v.dtype, "shape=", tuple(_v.shape),
           "stride=", tuple(_v.stride()), "es=", _es,
           "storage_offset=", _so, "data_ptr=", _v.data_ptr(),
           "byte_range=[", _start, ",", _end, ") span=", _end - _start,
           "nonzero16=", _nonzero, "sample8=", _sample, _oob)
        _ranges.append((_name, _start, _end, _v))
    _p("overlap check over", len(_ranges), "views")
    for _i in range(len(_ranges)):
        _ni, _si, _ei, _vi = _ranges[_i]
        for _j in range(_i + 1, len(_ranges)):
            _nj, _sj, _ej, _vj = _ranges[_j]
            _lo = max(_si, _sj)
            _hi = min(_ei, _ej)
            if _lo < _hi:
                _p("  OVERLAP:", _ni, "and", _nj, "intersect [", _lo, ",", _hi,
                   ") =", _hi - _lo, "bytes")
    _p("done")
# [diag-kv-layout] END
'''


def main():
    path = pathlib.Path(sys.argv[1])
    src = path.read_text()
    if MARKER in src:
        print("[diag-kv-layout] already patched, skipping")
        return
    # 1) insert the helper right before "def allocate_kv_cache("
    anchor = "def allocate_kv_cache("
    idx = src.index(anchor)
    src = src[:idx] + HELPER + "\n\n" + src[idx:]
    # 2) insert the dump call right before "return kv_caches" in allocate_kv_cache
    start = src.index("def allocate_kv_cache(")
    ret = src.index("    return kv_caches", start)
    src = src[:ret] + DUMP + "\n" + src[ret:]
    # ensure os/sys imported at top of module
    if "\nimport os\n" not in src:
        n_math = src.count("import math\n")
        if n_math != 1:
            raise SystemExit(f"[diag-kv-layout] import math anchor count {n_math} != 1")
        src = src.replace("import math\n", "import math\nimport os\nimport sys\n", 1)
    elif "\nimport sys\n" not in src:
        n_os = src.count("import os\n")
        if n_os != 1:
            raise SystemExit(f"[diag-kv-layout] import os anchor count {n_os} != 1")
        src = src.replace("import os\n", "import os\nimport sys\n", 1)
    path.write_text(src)
    print("[diag-kv-layout] patched", path)


if __name__ == "__main__":
    main()
