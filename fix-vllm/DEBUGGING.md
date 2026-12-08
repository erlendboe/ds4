# Fault-finding the true-432 nvfp4 path

This document records **where the debug prints are**, **which mods write or
fix them**, and **how to reproduce the fault-finding build**. It is the
reference for the investigation into why the true 432-byte `nvfp4_ds_mla` KV
path produced NaN/gibberish while the padded 584-byte `fp8_ds_mla` path worked.

Production builds strip **all 27 `[DBG]` prints** (`fix-silence-dbg`).
Diagnostic-only mods (`fix-dbg-dumps`, `diag-kv-layout`, `diag-nvfp4-decode`)
are **not** in the production profile; they live in the `diag` profile.

---

## 1. The layered defect (what the prints revealed)

Three independent defects masked each other:

1. **SWA writer used the fp8 op for nvfp4.** `attention.py:_fused_qnorm_rope_kv_insert`
   picked `fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert` (fp8 UE8M0: 448
   fp8 + 8 scale + 128 bf16) whenever `cache_dtype == torch.uint8`, which is
   true for both `fp8_ds_mla` and `nvfp4_ds_mla`. So true-432 SWA records were
   written fp8 but read as nvfp4 → garbage. Fixed by `fix-nvfp4-swa-write`.
2. **DSpark draft context-KV insert bypassed the fix.** `dspark.py:_insert_context_kv`
   called the raw fp8 op directly. Patched by the same mod
   (`patch_dspark_nvfp4.py`).
3. **Prefill read a stale/dummy compressed slot (192).** The dummy profile
   (`_profile_deepseek_v4_attention`) runs a full-budget prefill against a
   temporary minimal cache; its compressor wrote garbage into slot 192, and the
   real prefill read that slot. Exposed by comparing the writer dump
   (`[DBG-comp]`) with the reader dump (`[DBG-idxcache]` / `[diag-idx-cache]`).

**Ruled out:** vLLM PR #54851 (capture bug) — true-432 with
`cudagraph_mode: NONE` still produced `carecarecare…`.

**Result:** `2+2=4`; the true-432 server now matches/beats the old stack on
decode (see `README.md`).

---

## 2. Debug print inventory (base image, 27 sites)

Baked into the base image `vllm-node-b12x-step6c`. Paths relative to
`/usr/local/lib/python3.12/dist-packages/`. `fix-silence-dbg` strips all 27.

### `vllm/models/deepseek_v4/compressor.py` (4)

| Lines | Tag | Gating | What it dumps |
|-------|-----|--------|----------------|
| 372–380 | `[DBG-wgate]` | `if not torch.cuda.is_current_stream_capturing():` | fused wkv/wgate weight + norm weight absmax/mean/nan |
| 398–405 | `[DBG-kvscore]` | `if not torch.cuda.is_current_stream_capturing():` | kv_score shape/absmax/mean/nan |
| 414–419 | `[DBG-state]` | `if not torch.cuda.is_current_stream_capturing():` | state_cache shape/absmax |
| 459–470 | `[DBG-state2]` | `if not torch.cuda.is_current_stream_capturing():` | state_cache + `ape` + `sc2[blk,pos,:8]` |

### `vllm/models/deepseek_v4/common/ops/fused_compress_quant_cache.py` (2)

| Lines | Tag | Gating | What it dumps |
|-------|-----|--------|----------------|
| 77–83 | `[DBG] compressor` | unconditional | head_dim, use_fp4_cache, cache shape/stride/dtype |
| 170–174 | `[DBG-comp]` | `if head_dim==512 and use_fp4_cache and num_actual>0:` + `if not ...capturing():` | num_actual, slot_mapping, cache strides, raw bytes |

### `vllm/models/deepseek_v4/attention.py` (2)

| Lines | Tag | Gating | What it dumps |
|-------|-----|--------|----------------|
| 789–794 | `[DBG-hs]` | `if not torch.cuda.is_current_stream_capturing():` | hidden_states in attention |
| 802–807 | `[DBG-kvs]` | `if not torch.cuda.is_current_stream_capturing():` | kv_score in attention |

### `vllm/models/deepseek_v4/nvidia/model.py` (5)

| Lines | Tag | Gating | What it dumps |
|-------|-----|--------|----------------|
| 1481–1485 | `[DBG-layx-pre]` | `if not torch.cuda.is_current_stream_capturing():` | hidden_states before attention |
| 1489–1493 | `[DBG-layx-post]` | `if not torch.cuda.is_current_stream_capturing():` | hidden_states after attention |
| 1664–1669 | `[DBG-emb]` | `if not torch.cuda.is_current_stream_capturing():` | embedding output |
| 1705–1709 | `[DBG-layer]` | `if not ...capturing() and torch.isnan(hidden_states).any():` | per-layer NaN location |
| 2118–2121 | `[DBG] logits top10` | `if hidden_states.shape[0] == 1:` | top-10 logits indices/values |

### `vllm/models/deepseek_v4/nvidia/b12x.py` (10)

| Lines | Tag | Gating | What it dumps |
|-------|-----|--------|----------------|
| 713–721 | `[DBG-idxcache]` | `if indexed_k_cache is not None:` | indexed cache shape/stride |
| 722–735 | `[DBG-q]` | unconditional | q shape/absmax |
| 741–747 | `[DBG-attnout-all]` | `if not torch.cuda.is_current_stream_capturing():` | attention output absmax |
| 750–754 | `[DBG-attnout]` | `if output.shape[0] == 1:` | head0 min/max |
| 1047–1053 | `[DBG] b12x mla` | `if indexed_cache is not None:` | indexed cache shape |
| 1339–1343 | `[DBG-oproj]` in o | `if not torch.cuda.is_current_stream_capturing():` | o_proj input |
| 1356–1360 | `[DBG-oproj]` out | `if not torch.cuda.is_current_stream_capturing():` | o_proj output |
| 1368–1374 | `[DBG-oproj-entry]` | `if _dbg:` | o_proj entry |
| 1388–1392 | `[DBG-oproj-bf16]` | `if _dbg:` | o_proj bf16 |
| 1406–1410 | `[DBG-oproj]` absmax | `if o.shape[0] == 1:` | o_proj absmax |

### `flashinfer/experimental/b12x/attention/_shared/mla/kernel.py` (1)

| Lines | Tag | Gating | What it dumps |
|-------|-----|--------|----------------|
| 2058–2063 | `[DBG] cache_block_stride` | `if cache.ndim >= 2:` | page_size, expected, stride, shape |

### `flashinfer/experimental/b12x/attention/_shared/mla/prefill.py` (1)

| Lines | Tag | Gating | What it dumps |
|-------|-----|--------|----------------|
| 78–83 | `[DBG] cache_block_stride` | `if cache.ndim >= 2:` | same, prefill path |

### `flashinfer/experimental/b12x/attention/_shared/mla/prefill_mg.py` (1)

| Lines | Tag | Gating | What it dumps |
|-------|-----|--------|----------------|
| 285–290 | `[DBG] cache_block_stride` | `if cache.ndim >= 2:` | same, multi-group prefill |

### `flashinfer/experimental/b12x/attention/compressed_sparse_mla/_preparation.py` (1)

| Lines | Tag | Gating | What it dumps |
|-------|-----|--------|----------------|
| 337–343 | `[DBG-prep]` | unconditional | cache_format, swa_cache_shape, page_size, nvfp4_dsv4 flag |

---

## 3. Diagnostic prints added by mods

Added by diagnostic mods, gated by `VLLM_DIAG_*` env vars. These are **not**
stripped by `fix-silence-dbg` (the stripper only removes `[DBG`, not `[diag`).

| Mod | Tag | Env gate | What it dumps |
|-----|-----|----------|----------------|
| `fix-dbg-dumps` | `[diag-state-pool]` | `VLLM_DIAG_STATE_POOL` | state/KV pool storage identity, strides, per-block absmax |
| `fix-dbg-dumps` | `[diag-qrkv]` | `VLLM_DIAG_QRKV` | qr_kv hidden NaN checks, attention output |
| `fix-dbg-dumps` | `[diag-comp-slots]` | `VLLM_DIAG_COMP_SLOTS` | compressor slot_mapping / block table |
| `diag-nvfp4-decode` | `[diag-nvfp4-decode]` | `VLLM_DIAG_NVFP4_DECODE` | raw SWA cache records |
| `diag-nvfp4-decode` | `[diag-idx-cache]` | `VLLM_DIAG_NVFP4_DECODE` | indexed (compressed) cache records |
| `diag-nvfp4-decode` | `[diag-swa-read]` | `VLLM_DIAG_NVFP4_DECODE` | dispatcher SWA read path |
| `diag-nvfp4-decode` | (heavy raw dump) | `VLLM_DIAG_NVFP4_RAW` | full uint8 record dump |
| `diag-kv-layout` | `[diag-kv-layout]` | `VLLM_DIAG_KV_LAYOUT` | KV cache layout / view detection |

`fix-dbg-dumps` also **fixes** the base `[DBG-comp]` and `[DBG-state2]` dumps
(the originals read the wrong slot: `sm[:8]` index instead of the real slot;
`sc2[0,0]` when `first_slot=-1`).

`fix-dbg-dump-compute` instead **removed** the dead `[DBG-comp]` block for the
production (`lean`/`fast`) profiles. `fix-silence-dbg` stripped its `print` but
left `rec = kv_cache[0, s0, :]`, which indexed dim 1 with `s0` (the position
0..7 in `sm[:8]`, not the slot value) of the `(pages, 2, 432)` compressed view
and raised `IndexError: index 2 is out of bounds for dimension 1 with size 2`
on a concurrent/mixed decode+prefill step. This only affected the step6c base;
the current `vllm-node-b12x:latest` base has no `[DBG-comp]` block, so the mod
is archived in `mods-unused/` and no longer applied. The `diag` profile keeps
`fix-dbg-dumps`, which reads the real slot
(`sm_list[valid[0]]`, `kv_cache[slot // bs, slot % bs, :]`).

---

## 4. Build profiles

`fix-silence-dbg` and `fix-dbg-dump-compute` are in the **`fast`** and
**`lean`** profiles (production). `fix-dbg-dumps` and `diag-kv-layout` are
**only** in the `diag` profile (which excludes `fix-dbg-dump-compute` so the
fixed dump survives).

| Profile | Contains | Prints |
|---------|----------|--------|
| `lean` (default) | production mods + `fix-silence-dbg` + `fix-dbg-dump-compute` | none |
| `fast` | fast mods + `fix-silence-dbg` + `fix-dbg-dump-compute` | none |
| `diag` | `lean` minus `fix-silence-dbg`, plus `fix-dbg-dumps`, `diag-kv-layout`, `diag-nvfp4-decode` | all `[DBG]` + `[diag]` |

### Rebuild production (quiet)

```bash
cd ~/Applications/ds4
RECIPE_NAME=dsv4-432.yaml ./start.sh --rebuild
```

### Reproduce the fault-finding build

```bash
cd ~/Applications/ds4
MOD_PROFILE=diag \
  OUT_IMAGE=vllm-node-dsv4-b12x-diag:latest \
  fix-vllm/scripts/build-dsv4-image.sh
```

Then run the diag recipe with the env gates on:

```bash
VLLM_DIAG_STATE_POOL=1 VLLM_DIAG_QRKV=1 VLLM_DIAG_COMP_SLOTS=1 \
VLLM_DIAG_NVFP4_DECODE=1 VLLM_DIAG_KV_LAYOUT=1 ./start.sh
```

The `[DBG]` prints are unconditional or gated by
`not torch.cuda.is_current_stream_capturing()`, so they appear during eager
priming/profile, not during cudagraph capture.

---

## 5. Byte layouts used during the hunt

```
fp8_ds_mla   (584 B): [0,448) fp8 latent  [448,456) 8 scales  [456,584) 128 bf16 rope
nvfp4_ds_mla (432 B): [0,256) E2M1        [256,288) 32 E4M3 group-16 scales
                      [288,304) 16 B pad  [304,432) 128 bf16 rope
```

The writer (`[DBG-comp]` / `fix-dbg-dumps`) and reader (`[DBG-idxcache]` /
`[diag-idx-cache]`) dumps are designed to be compared byte-for-byte on the same
slot.
