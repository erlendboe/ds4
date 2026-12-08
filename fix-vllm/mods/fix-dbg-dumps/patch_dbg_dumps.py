#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Fix the two buggy [DBG-*] dumps baked into the base B12X image.

Both dumps read the WRONG cache location, so their output looked like live
data when it was actually uninitialized/empty memory:

* ``[DBG-comp]`` in ``fused_compress_quant_cache.py`` used ``s0 = valid[0]``
  (the *index* of the first valid slot in ``sm[:8]``) and read
  ``kv_cache[0, s0, :]``. The real slot value is ``sm_list[valid[0]]`` and the
  record lives at ``kv_cache[slot // shape[1], slot % shape[1], :]``. The old
  dump also printed floats (byte values) and no strides.

* ``[DBG-state2]`` in ``compressor.py`` computed ``blk = first_slot // block_size``
  and, when ``first_slot == -1``, fell back to ``sc2[0, 0, :8]`` while still
  reporting the whole tensor's absmax/mean as if it were the live record. It
  also never printed the state cache strides.

The fixed dumps use the true slot, print strides, and dump the raw uint8 bytes
of the same regions the sparkinfer decode diagnostic reads, so the writer and
decoder records can be compared byte-for-byte. Gated by the same
``not torch.cuda.is_current_stream_capturing()`` guard as before.

Idempotent: re-running on an already-patched file is a no-op.
"""
import sys
import pathlib

MARKER = "[fix-dbg-dumps]"

FUSED_REL = "models/deepseek_v4/common/ops/fused_compress_quant_cache.py"
COMP_REL = "models/deepseek_v4/compressor.py"

OLD_COMP = (
    "            # dump the first valid slot's cache record\n"
    "            valid = [i for i, x in enumerate(sm_list) if x >= 0]\n"
    '            dump = ""\n'
    "            if valid:\n"
    "                s0 = valid[0]\n"
    "                rec = kv_cache[0, s0, :].float()\n"
    "                dump = (\n"
    '                    f"rec[0:16]={[round(float(y),3) for y in rec[:16].tolist()]} "\n'
    '                    f"rec_absmax={rec.abs().max().item():.3f} rec_nan={torch.isnan(rec).sum().item()} "\n'
    '                    f"scale[256:288]={[round(float(y),3) for y in rec[256:288].tolist()]} "\n'
    '                    f"rope[304:320]={[round(float(y),3) for y in rec[304:320].tolist()]}"\n'
    "                )\n"
    "            print(\n"
    '                f"[DBG-comp] num_actual={num_actual} sm[:8]={sm_list} "\n'
    '                f"kv_cache.shape={tuple(kv_cache.shape)} {dump}",\n'
    "                file=sys.stderr,\n"
    "            )"
)

NEW_COMP = (
    "            # [fix-dbg-dumps] dump the first valid slot's cache record using the\n"
    "            # ACTUAL slot value (not its index in sm[:8]), with strides and raw\n"
    "            # uint8 bytes so it can be compared byte-for-byte with the decode dump.\n"
    "            valid = [i for i, x in enumerate(sm_list) if x >= 0]\n"
    '            dump = ""\n'
    "            if valid:\n"
    "                _slot = sm_list[valid[0]]\n"
    "                _bs = int(kv_cache.shape[1])\n"
    "                _blk = _slot // _bs\n"
    "                _pos = _slot % _bs\n"
    "                if _blk < kv_cache.shape[0]:\n"
    "                    _u8 = kv_cache[_blk, _pos, :].to(torch.int16).cpu()\n"
    "                    _nz = int((_u8 != 0).sum().item())\n"
    "                    dump = (\n"
    '                        f"slot={_slot} blk={_blk} pos={_pos} nz={_nz}/{_u8.numel()} "\n'
    '                        f"e2m1[0:16]={_u8[0:16].tolist()} "\n'
    '                        f"e2m1[240:256]={_u8[240:256].tolist()} "\n'
    '                        f"scale[256:288]={_u8[256:288].tolist()} "\n'
    '                        f"pad[288:304]={_u8[288:304].tolist()} "\n'
    '                        f"rope[304:320]={_u8[304:320].tolist()} "\n'
    '                        f"rope[416:432]={_u8[416:432].tolist()}"\n'
    "                    )\n"
    "                else:\n"
    '                    dump = f"slot={_slot} blk={_blk} OUT_OF_RANGE num_blocks={int(kv_cache.shape[0])}"\n'
    "            print(\n"
    '                f"[DBG-comp] num_actual={num_actual} sm[:8]={sm_list} "\n'
    '                f"kv_cache.shape={tuple(kv_cache.shape)} strides={tuple(kv_cache.stride())} "\n'
    '                f"k_cache_stride0={int(kv_cache.stride(0))} {dump}",\n'
    "                file=sys.stderr,\n"
    "            )"
)

OLD_STATE = (
    "        import sys\n"
    "        if not torch.cuda.is_current_stream_capturing():\n"
    "            sc2 = state_cache.float()\n"
    "            apef = self.ape.float()\n"
    "            # find first valid slot\n"
    "            first_slot = -1\n"
    "            for x in slot_mapping.tolist():\n"
    "                if x >= 0:\n"
    "                    first_slot = x\n"
    "                    break\n"
    "            blk = first_slot // block_size\n"
    "            pos = first_slot % block_size\n"
    "            sv = sc2[blk, pos, :8] if blk < sc2.shape[0] else sc2[0,0,:8]\n"
    "            print(\n"
    '                f"[DBG-state2] state_cache: shape={tuple(state_cache.shape)} "\n'
    '                f"stride0={int(state_cache.stride(0))} stride1={int(state_cache.stride(1))} "\n'
    '                f"absmax={sc2.abs().max().item():.3f} mean={sc2.mean().item():.3f} "\n'
    '                f"nan={torch.isnan(sc2).sum().item()} "\n'
    '                f"ape: shape={tuple(self.ape.shape)} absmax={apef.abs().max().item():.3f} "\n'
    '                f"mean={apef.mean().item():.3f} nan={torch.isnan(apef).sum().item()} "\n'
    '                f"ape[0][:4]={[round(float(y),3) for y in apef[0][:4].tolist()]} "\n'
    '                f"first_slot={first_slot} blk={blk} pos={pos} "\n'
    '                f"sc2[blk,pos,:8]={[round(float(y),3) for y in sv.tolist()]}",\n'
    "                file=sys.stderr,\n"
    "            )"
)

NEW_STATE = (
    "        import sys\n"
    "        if not torch.cuda.is_current_stream_capturing():\n"
    "            # [fix-dbg-dumps] skip the fake sc2[0,0] fallback when first_slot<0;\n"
    "            # print strides; only read the live record when a slot exists.\n"
    "            sc2 = state_cache.float()\n"
    "            apef = self.ape.float()\n"
    "            # find first valid slot\n"
    "            first_slot = -1\n"
    "            for x in slot_mapping.tolist():\n"
    "                if x >= 0:\n"
    "                    first_slot = x\n"
    "                    break\n"
    "            _base = (\n"
    '                f"[DBG-state2] state_cache: shape={tuple(state_cache.shape)} "\n'
    '                f"strides={tuple(state_cache.stride())} "\n'
    '                f"absmax={sc2.abs().max().item():.3f} "\n'
    '                f"mean={sc2.mean().item():.3f} "\n'
    '                f"nan={torch.isnan(sc2).sum().item()} "\n'
    '                f"ape: shape={tuple(self.ape.shape)} absmax={apef.abs().max().item():.3f} "\n'
    '                f"mean={apef.mean().item():.3f} nan={torch.isnan(apef).sum().item()} "\n'
    "            )\n"
    "            if first_slot < 0:\n"
    '                print(_base + "first_slot=-1 (skipped)", file=sys.stderr)\n'
    "            else:\n"
    "                blk = first_slot // block_size\n"
    "                pos = first_slot % block_size\n"
    "                sv = sc2[blk, pos, :8]\n"
    "                print(\n"
    '                    _base + f"first_slot={first_slot} blk={blk} pos={pos} "\n'
    '                    f"sc2[blk,pos,:8]={[round(float(y),3) for y in sv.tolist()]}",\n'
    "                    file=sys.stderr,\n"
    "                )"
)


# [diag-state-pool]: prove whether the compressor state cache and the KV cache
# share one pool storage, and which state blocks hold the 1.6e38 garbage.
OLD_POOL = "        kv_cache = k_cache_layer.kv_cache\n"

NEW_POOL = r'''        kv_cache = k_cache_layer.kv_cache
        # [diag-state-pool] BEGIN
        import os as _os_sp
        if (
            _os_sp.getenv("VLLM_DIAG_STATE_POOL", "0") == "1"
            and not torch.cuda.is_current_stream_capturing()
        ):
            _s = state_cache
            _k = kv_cache
            _sb = _s.untyped_storage().data_ptr()
            _kb = _k.untyped_storage().data_ptr()
            _soff = _s.data_ptr() - _sb
            _koff = _k.data_ptr() - _kb
            _sbytes = _s.numel() * _s.element_size()
            _kbytes = _k.numel() * _k.element_size()
            _sf = _s.float()
            _pb = [
                round(float(_sf[_b].abs().max().item()), 2)
                for _b in range(min(_sf.shape[0], 8))
            ]
            _bt = state_metadata.block_table
            if _bt is not None and _bt.numel():
                _btrow = [
                    int(_x) for _x in _bt[0, : min(8, _bt.shape[1])].tolist()
                ]
            else:
                _btrow = []
            _k0 = (
                _k.reshape(-1)[:16].to(torch.int16).tolist()
                if _k.numel()
                else []
            )
            print(
                f"[diag-state-pool] same_storage={_sb == _kb} "
                f"state_storage={_sb} state_off={_soff} state_bytes={_sbytes} "
                f"state_shape={tuple(_s.shape)} state_strides={tuple(_s.stride())} "
                f"state_per_block_absmax={_pb} "
                f"kv_storage={_kb} kv_off={_koff} kv_bytes={_kbytes} "
                f"kv_shape={tuple(_k.shape)} kv_strides={tuple(_k.stride())} "
                f"kv0={_k0} delta={_koff - _soff} "
                f"block_table[0,:8]={_btrow}",
                file=sys.stderr,
            )
        # [diag-state-pool] END
'''


# [diag-qrkv]: stage-by-stage dump inside DeepseekV4Attention.forward to find
# which stage turns a healthy layer input into NaN in the 432 path.
ATTN_REL = "models/deepseek_v4/attention.py"

OLD_ATTN = (
    "        qr_kv, kv_score, indexer_kv_score, indexer_weights = (\n"
    "            self._run_parallel_input_projections(hidden_states)\n"
    "        )\n"
    "        qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)\n"
    "\n"
    "        self._prepare_and_attn_fn(\n"
    "            hidden_states,\n"
    "            qr,\n"
    "            kv,\n"
    "            qr_scale,\n"
    "            kv_score,\n"
    "            indexer_kv_score,\n"
    "            indexer_weights,\n"
    "            positions,\n"
    "            o_padded,\n"
    "        )\n"
    "        o = o_padded[:, : self.n_local_heads, :]\n"
    "\n"
    "        # Inverse-RoPE + wo_a + wo_b output projection (platform-specific).\n"
    "        return self._o_proj(o, positions)"
)

NEW_ATTN = r'''        qr_kv, kv_score, indexer_kv_score, indexer_weights = (
            self._run_parallel_input_projections(hidden_states)
        )
        qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)
        # [diag-qrkv] BEGIN
        import os as _os_q
        import sys as _sys_q

        _diag_q = (
            _os_q.getenv("VLLM_DIAG_QRKV", "0") == "1"
            and not torch.cuda.is_current_stream_capturing()
        )

        def _st(_t):
            _f = _t.float()
            return (
                tuple(_t.shape),
                round(float(_f.abs().max().item()), 3),
                int(torch.isnan(_f).sum().item()),
            )

        if _diag_q:
            print(
                f"[diag-qrkv] hidden={_st(hidden_states)} qr_kv={_st(qr_kv)} "
                f"kv={_st(kv)} qr_kv0="
                f"{[round(float(x),3) for x in qr_kv.float()[0,:8].tolist()]}",
                file=_sys_q.stderr,
            )
        # [diag-qrkv] END

        self._prepare_and_attn_fn(
            hidden_states,
            qr,
            kv,
            qr_scale,
            kv_score,
            indexer_kv_score,
            indexer_weights,
            positions,
            o_padded,
        )
        o = o_padded[:, : self.n_local_heads, :]
        # [diag-qrkv] BEGIN
        if _diag_q:
            print(f"[diag-qrkv] o={_st(o)}", file=_sys_q.stderr)
        # [diag-qrkv] END

        # Inverse-RoPE + wo_a + wo_b output projection (platform-specific).
        _diag_out = self._o_proj(o, positions)
        # [diag-qrkv] BEGIN
        if _diag_q:
            print(f"[diag-qrkv] out={_st(_diag_out)}", file=_sys_q.stderr)
        # [diag-qrkv] END
        return _diag_out
'''


# [diag-comp-slots]: dump the compressor's state/compressed write slots and the
# KV write slots + block table, to compare the dummy vs the real prefill.
OLD_COMPSLOTS = (
    "        slot_mapping = state_metadata.slot_mapping\n"
    "        num_actual = slot_mapping.shape[0]\n"
)

NEW_COMPSLOTS = r'''        slot_mapping = state_metadata.slot_mapping
        num_actual = slot_mapping.shape[0]
        # [diag-comp-slots] BEGIN
        import os as _os_cs
        if (
            _os_cs.getenv("VLLM_DIAG_COMP_SLOTS", "0") == "1"
            and not torch.cuda.is_current_stream_capturing()
        ):
            import sys as _sys_cs

            _kc = attn_metadata.get(self.k_cache_prefix)
            _ksm = getattr(_kc, "slot_mapping", None) if _kc is not None else None
            _sm8 = [
                int(x)
                for x in slot_mapping[: min(8, int(slot_mapping.numel()))].tolist()
            ]
            _k8 = (
                [int(x) for x in _ksm[: min(8, int(_ksm.numel()))].tolist()]
                if _ksm is not None
                else None
            )
            _bt = state_metadata.block_table
            _btrow = (
                [int(x) for x in _bt[0, : min(8, int(_bt.shape[1]))].tolist()]
                if _bt is not None and _bt.numel()
                else []
            )
            print(
                f"[diag-comp-slots] head_dim={self.head_dim} cr={self.compress_ratio} "
                f"num_actual={num_actual} state_slots[:8]={_sm8} "
                f"kv_slots[:8]={_k8} block_table[0,:8]={_btrow}",
                file=_sys_cs.stderr,
            )
        # [diag-comp-slots] END
'''


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    """Replace ``old`` with ``new`` only when it appears exactly once.

    Broad ``replace`` calls silently hit the wrong site when an anchor is
    duplicated.  Assert an exact count so a re-based image fails loudly.
    """
    n = text.count(old)
    if n != 1:
        raise SystemExit(
            f"[fix-dbg-dumps] {label} anchor count {n} != 1"
        )
    return text.replace(old, new, 1)


def patch(root: pathlib.Path) -> None:
    fused = root / FUSED_REL
    comp = root / COMP_REL

    fs = fused.read_text()
    if MARKER not in fs:
        fused.write_text(_replace_once(fs, OLD_COMP, NEW_COMP, "[DBG-comp]"))
        print("[fix-dbg-dumps] patched [DBG-comp] in", fused)
    else:
        print("[fix-dbg-dumps] [DBG-comp] already patched")

    cs = comp.read_text()
    if MARKER not in cs:
        cs = _replace_once(cs, OLD_STATE, NEW_STATE, "[DBG-state2]")
        comp.write_text(cs)
        print("[fix-dbg-dumps] patched [DBG-state2] in", comp)
    else:
        print("[fix-dbg-dumps] [DBG-state2] already patched")

    cs = comp.read_text()
    if "[diag-state-pool] BEGIN" not in cs:
        comp.write_text(_replace_once(cs, OLD_POOL, NEW_POOL, "[diag-state-pool]"))
        print("[fix-dbg-dumps] added [diag-state-pool] in", comp)
    else:
        print("[fix-dbg-dumps] [diag-state-pool] already present")

    cs = comp.read_text()
    if "[diag-comp-slots] BEGIN" not in cs:
        comp.write_text(_replace_once(cs, OLD_COMPSLOTS, NEW_COMPSLOTS, "[diag-comp-slots]"))
        print("[fix-dbg-dumps] added [diag-comp-slots] in", comp)
    else:
        print("[fix-dbg-dumps] [diag-comp-slots] already present")

    attn = root / ATTN_REL
    as_ = attn.read_text()
    if "[diag-qrkv] BEGIN" not in as_:
        attn.write_text(_replace_once(as_, OLD_ATTN, NEW_ATTN, "[diag-qrkv]"))
        print("[fix-dbg-dumps] added [diag-qrkv] in", attn)
    else:
        print("[fix-dbg-dumps] [diag-qrkv] already present")


if __name__ == "__main__":
    patch(pathlib.Path(sys.argv[1]))
