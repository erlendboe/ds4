# sparkinfer-moe-swap

Routes the ds4 routed-expert (MoE) path through the SparkInfer/FlashInfer
rank-sliced EXL3 trellis implementation and the b12x preparation/execution
stack, instead of the stock vLLM EXL3 path. Baked into the B12X image via
`fix-vllm/scripts/build-dsv4-image.sh` (sparkinfmoe profile).

This mod is the host for two fixes that are required to load and start the
ds4 model on the B12X stack. Both are idempotent and both are re-applied on
every rebuild; they are written to depend only on stable symbols so they
survive vLLM/b12x upgrades that keep those symbols.

## 1. Memory fix — release the rank-sliced trellis source after prepare

`exl3.py:_prepare_rank_sliced_weights` (~line 2069) prepares the b12x trellis
weights and then frees the rank-sliced source slabs:

```python
for name in ("w13_trellis", "w2_trellis"):
    param = getattr(layer, name)
    param.exl3_tensors.clear()
    param.exl3_backing = None
```

### Why

`fused_moe.prepare_weights` builds a **prepared expert package that owns its
own packed copy** of the trellis codes. The rank-sliced source slabs
(`w13_trellis`, `w2_trellis`, each `param.exl3_backing` with its
`param.exl3_tensors` views) are only needed to build that package. Keeping the
source backings alive would retain **two** copies of every trellis code for
every layer.

The ds4 model is MCG with **256 experts per layer** and 43 MoE layers
(15 K2 layers + 28 K3 layers). Per-layer trellis is ~1.5 GiB (K2) / ~2.25 GiB
(K3), for a whole-model trellis of ~85.5 GiB. Retaining the source slabs
doubles that and OOMs the server at load time:

- Before the fix: `prepare_weights` doubled memory per layer (measured
  +1.51 GiB per K2 layer at 256 experts).
- After the fix: `prepare_weights` adds ~0.01 GiB per layer (measured), and
  the model loads at **101.44 GiB with no OOM**.

### Safety

The scale slabs are intentionally **left in place**: they are tiny, and the
prepared output scales may alias the `w2_svh` backing. The trellis source is
freed only after `install_prepared_experts` has been called, and
`apply_rank_sliced` is bit-identical before/after freeing the backing (verified
max abs diff = 0.0 at the real 256-expert scale).

## 2. Monkey-patch — allow MCG K2 trellis weights through b12x gates

`exl3.py:_patch_b12x_mcg_k2()` (~line 277) bypasses two hard rejections in the
b12x `TrellisSource` / `MoEWeightPreparationPlan` constructors, which reject
MCG K2 (`MCG Trellis weights require trellis_bits>=3`) even though the
low-level `prepare_trellis256_moe_weights` supports K2-K6.

The ds4 checkpoint is MCG with uniform per-layer K2/K3, so both rejections are
bypassed by temporarily presenting the MCG K2 config as `lut_e4m3` (which both
constructors accept) during validation, then restoring the original MCG
codebook. Called from `_prepare_rank_sliced_weights` (~line 2073).

## 3. Monkey-patch — compile the b12x trellis-MoE unit directly

`exl3.py:_patch_b12x_moe_direct_prepare()` (~line 332) forces direct
compilation for the `fused_moe` preparation requests in
`b12x.preparation.session.PreparationJob._instantiate`, while leaving autotune
enabled for every other kernel.

### Why

The b12x trellis-MoE plan's `compile_fused_moe` factory does not declare every
CuTe program that priming the plan actually launches (the full-rotation
trellis primary kernels are attached only implicitly). With the default
`enable_b12x_autotune=True` the startup preparation therefore fails:

- **cold b12x cache:** `no-compilation phase encountered an unplanned CuTe
  program: moe.w4a16.fused_moe`
- **warm b12x cache:** `preparation used undeclared programs for
  fused_moe:.../m1` (the declared-program bookkeeping check)

Forcing direct compilation for the `fused_moe` requests — exactly what the
autotune-disabled warmup path does — lets the **very first run succeed** while
keeping `enable_b12x_autotune` at its default (enabled) for attention, GEMM,
and every other kernel.

### Implementation notes

- The patch is applied in `_prepare_rank_sliced_weights` (~line 2074), next to
  `_patch_b12x_mcg_k2()`, and is guarded by a module-level `_B12X_MOE_DIRECT_PATCHED`
  flag so it is idempotent.
- It only depends on the request `name` prefix (`fused_moe`) and the
  `PreparationJob._instantiate` signature, so it survives b12x upgrades that
  keep those stable.
- The direct-compile branch hands back an immutable `frozenset` for `expected`;
  the wrapper converts it to a `set` before calling `original`, and after the
  call updates `self._all_programs` with the extra kernels the direct compile
  warmed up beyond the declared compile plan, keeping the session ledger
  complete.

### Validation

- **Cold cache** (b12x cache moved aside), autotune on: the MoE kernel
  compiled from scratch (`36 -> 48` compilations), `Application startup
  complete`, and a chat completion returned the correct answer.
- **Warm cache**, autotune on: `Application startup complete`, correct answer.
- Both the "unplanned CuTe program" and "undeclared programs" errors are gone
  with autotune enabled, so the `--kernel-config '{"enable_b12x_autotune":
  false}'` workaround is no longer needed and the recipe leaves it unset.

## Rebuild

```bash
fix-vllm/scripts/build-dsv4-image.sh   # sparkinfmoe profile
```

Any change to `exl3.py` requires a rebuild; the mod is baked into
`vllm-node-dsv4-b12x-sparkinfmoe:latest`.
