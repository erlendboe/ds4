#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Instrument _run_compressed_mla in vllm/models/deepseek_v4/nvidia/b12x.py to
dump the exact 432-byte NVFP4 records the sparkinfer decode reads.

Gated by VLLM_DIAG_NVFP4_DECODE=1. For the first few decode slots it prints the
byte regions the decode math consumes:
  [0:256)   E2M1 packed NoPE data
  [256:288) E4M3 group-16 scales
  [288:304) 16-byte pad (must be zero)
  [304:432) BF16 RoPE tail

This distinguishes "writer wrote garbage" from "decode math misreads a correct
record": if the bytes look like a valid latent, the bug is in the decode kernel;
if they are all zero/NaN, the bug is in the compressor writer or the slot
mapping.

Idempotent: re-running on an already-patched file is a no-op.
"""
import sys
import pathlib

MARKER = "# [diag-nvfp4-decode] BEGIN"
END_MARKER = "# [diag-nvfp4-decode] END"

TARGET_REL = "models/deepseek_v4/nvidia/b12x.py"

# Insert right after the argument validation, before the actual decode call.
ANCHOR = "    _maybe_validate_compressed_mla_inputs(\n"

DUMP = r'''    # [diag-nvfp4-decode] BEGIN
    if __import__("os").getenv("VLLM_DIAG_NVFP4_DECODE", "0") == "1":
        if __import__("os").getenv("VLLM_DIAG_NVFP4_RAW", "0") == "1":
            _diag_nvfp4_dump(
                "decode", swa_k_cache, swa_indices, swa_page_size, mode
            )
    # [diag-nvfp4-decode] END
'''

HELPER = r'''
# [diag-nvfp4-decode] BEGIN
def _diag_nvfp4_dump(tag, k_cache, indices, page_size, mode):
    import sys as _sys
    import torch as _torch

    _p = lambda *a: print("[diag-nvfp4-decode]", *a, file=_sys.stderr)
    try:
        _p("tag=", tag, "mode=", mode, "k_cache.shape=", tuple(k_cache.shape),
           "dtype=", k_cache.dtype, "page_size=", page_size)
        if indices is None:
            _p("indices=None; nothing to dump")
            return
        _flat = indices.reshape(-1)
        # Pick the first few non-negative slots.
        _slots = [int(s) for s in _flat[:_flat.numel()].tolist() if int(s) >= 0][:4]
        _p("first valid slots=", _slots)
        _u8 = k_cache.view(_torch.uint8)
        _rec = 432
        for _slot in _slots:
            _page = _slot // page_size
            _off = (_slot % page_size) * _rec
            _row = _u8[_page]
            _bytes = _row[_off:_off + _rec].to(_torch.int16).cpu()
            _nz = int((_bytes != 0).sum().item())
            _p(f"slot={_slot} page={_page} off={_off} nonzero={_nz}/{_rec}")
            _p("  e2m1[0:16]=", _bytes[0:16].tolist())
            _p("  e2m1[240:256]=", _bytes[240:256].tolist())
            _p("  scale[256:288]=", _bytes[256:288].tolist())
            _p("  pad[288:304]=", _bytes[288:304].tolist())
            _p("  rope[304:320]=", _bytes[304:320].tolist())
            _p("  rope[416:432]=", _bytes[416:432].tolist())
    except Exception as _e:  # never break the forward
        import traceback as _tb
        _p("dump failed:", _e)
        _tb.print_exc()


def _diag_nvfp4_indexed(k_cache, indices, page_size, mode):
    """Dump the COMPRESSED (indexed) cache records the decode actually reads."""
    import sys as _sys
    import torch as _torch

    _p = lambda *a: print("[diag-idx-cache]", *a, file=_sys.stderr)

    def _e4m3(b):
        s = (b >> 7) & 1
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0xF and m == 0x7:
            return float("nan")
        v = (m / 8.0) * 2 ** (-6) if e == 0 else (1 + m / 8.0) * 2 ** (e - 7)
        return -v if s else v

    try:
        if k_cache is None or indices is None:
            _p("mode=", mode, "k_cache/indexed_indices is None")
            return
        _p("mode=", mode, "shape=", tuple(k_cache.shape), "dtype=",
           k_cache.dtype, "page_size=", page_size,
           "indices.shape=", tuple(indices.shape))
        _flat = indices.reshape(-1)
        _valid = _flat >= 0
        _n_valid = int(_valid.sum().item())
        if _n_valid > 0:
            _first = int(_valid.to(_torch.int8).argmax().item())
            _slots = [
                int(x) for x in _flat[_first:_first + 8].tolist() if int(x) >= 0
            ][:4]
        else:
            _slots = []
        _p(
            "first valid indexed slots=", _slots,
            "n_total=", int(_flat.numel()), "n_valid=", _n_valid,
        )
        _u8 = k_cache if k_cache.dtype == _torch.uint8 else k_cache.view(_torch.uint8)
        _u8 = _u8.contiguous().view(-1)
        _rec = 432
        for _slot in _slots:
            _page = _slot // page_size
            _base = _page * page_size * _rec + (_slot % page_size) * _rec
            if _base + _rec > _u8.numel():
                _p(f"slot={_slot} page={_page} OUT_OF_RANGE")
                continue
            _b = _u8[_base:_base + _rec].to(_torch.int16).cpu()
            _sc = [_e4m3(int(x)) for x in _b[256:288].tolist()]
            _fin = [x for x in _sc if x == x]
            _pad_nz = int((_b[288:304] != 0).sum().item())
            _p(
                f"slot={_slot} page={_page} pad_nz={_pad_nz}/16 "
                f"scale_absmax={round(max(abs(x) for x in _fin), 3) if _fin else None} "
                f"scale_min={round(min(_fin), 3) if _fin else None} "
                f"scale_max={round(max(_fin), 3) if _fin else None} "
                f"scale[:6]={[round(x, 3) for x in _sc[:6]]} "
                f"e2m1[0:16]={_b[0:16].tolist()}"
            )
    except Exception as _e:  # never break the forward
        import traceback as _tb
        _p("dump failed:", _e)
        _tb.print_exc()
# [diag-nvfp4-decode] END
'''


def find_target(root: pathlib.Path) -> pathlib.Path:
    cand = root / TARGET_REL
    if cand.is_file():
        return cand
    # Fall back to a search.
    for p in root.rglob("b12x.py"):
        if "deepseek_v4" in str(p) and "nvidia" in str(p):
            return p
    raise SystemExit(f"[diag-nvfp4-decode] target not found under {root}")


# Dispatcher-level dump: shows what the prefill (FlashInfer, mode=extend) and
# the decode (sparkinfer, mode=decode) actually read from the SWA cache.
DISPATCH_ANCHOR = '    if mode == "extend":\n        assert plan is not None\n'

DISPATCH_DUMP = r'''    # [diag-swa-read] BEGIN
    if (
        __import__("os").getenv("VLLM_DIAG_NVFP4_DECODE", "0") == "1"
        and not __import__("torch").cuda.is_current_stream_capturing()
    ):
        import sys as _sys_r

        _si = swa_indices.reshape(-1)
        _n = min(6, int(_si.numel()))
        _sl = swa_lens.reshape(-1)
        _ln = min(4, int(_sl.numel()))
        print(
            f"[diag-swa-read] mode={mode} swa_shape={tuple(swa_k_cache.shape)} "
            f"page={swa_page_size} idx[:6]={[int(x) for x in _si[:_n].tolist()]} "
            f"lens[:4]={[int(x) for x in _sl[:_ln].tolist()]} "
            f"indexed={None if indexed_k_cache is None else tuple(indexed_k_cache.shape)}",
            file=_sys_r.stderr,
        )
        if indexed_k_cache is not None:
            _diag_nvfp4_indexed(
                indexed_k_cache, indexed_indices, indexed_page_size, mode
            )
    # [diag-swa-read] END
'''


def main() -> None:
    root = pathlib.Path(sys.argv[1])
    target = find_target(root)
    src = target.read_text()

    changed = False
    if MARKER not in src:
        n_anchor = src.count(ANCHOR)
        if n_anchor != 1:
            raise SystemExit(
                f"[diag-nvfp4-decode] anchor count {n_anchor} != 1 in {target}: {ANCHOR!r}"
            )
        src = src.replace(ANCHOR, DUMP + ANCHOR, 1)
        changed = True

    if "# [diag-swa-read] BEGIN" not in src:
        n_disp = src.count(DISPATCH_ANCHOR)
        if n_disp != 1:
            raise SystemExit(
                f"[diag-nvfp4-decode] dispatcher anchor count {n_disp} != 1 in "
                f"{target}: {DISPATCH_ANCHOR!r}"
            )
        src = src.replace(DISPATCH_ANCHOR, DISPATCH_DUMP + DISPATCH_ANCHOR, 1)
        changed = True

    if "def _diag_nvfp4_dump(" not in src:
        src = src + "\n\n" + HELPER + "\n"
        changed = True

    if not changed:
        print(f"[diag-nvfp4-decode] already patched: {target}")
        return

    target.write_text(src)
    print(f"[diag-nvfp4-decode] patched {target}")


if __name__ == "__main__":
    main()
