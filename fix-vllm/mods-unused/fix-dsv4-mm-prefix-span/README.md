# DSV4 mm-prefix span derivation fix (V2 model runner)

**Ported from:** `oselivanov/ollie-gb10-serving-stacks/fixes/fix-dsv4-mm-prefix-span`
(ollie's "fixed vision / no looping" change).

## What it fixes

DeepSeek-V4-Flash-Vision-Exp serves with the V2 model runner enabled by default
on CUDA. `DefaultModelState.prepare_attn` derives the mm-prefix bidirectional
attention ranges through `compute_mm_prefix_ranges ->
PlaceholderRange.extract_embeds_range()`, which returns only the IMAGE-embed
runs (per-row-pair runs of the N-layout) — **not** the full sentinel block
`[pad + IMAGE_START ... IMAGE_END]`.

The DSL-specific span derivation (`mm_prefix_span_leading_pad_modulus=4` with a
position-dependent alignment pad, `mm_prefix_clamp_sliding_window=True`) was
implemented only for the V1 runner (`gpu_model_runner.py`). This mod ports that
logic into `attn_utils.compute_mm_prefix_ranges` and threads the two config
flags through `DefaultModelState.prepare_attn`, so Vision-Exp gets the correct
bidirectional prefix span over the whole sentinel block. Symptom without it:
image grounding is off / output can loop.

## When it applies / when it's a no-op

The `local-inference-lab/vllm` b12x fork **already contains this fix natively**
as of commit `f9dc27dde5` (2026-09-08, "Add DeepSeek V4 vision support and B12x
runtime fixes"), which is the fork the eugr `spark-vllm-b12x:latest` image is
built from. On such images this mod detects `span_leading_pad_modulus` is
already present in `attn_utils.py` and **skips silently** (exit 0).

It **applies** on older trees (e.g. the `a50ebee1d` / `0.1.dev20489+d20260904`
Sep-4 build) and on upstream `vllm-project/vllm` builds that predate the port —
exactly the tree ollie's stack patches.

## How to use

```yaml
# in the recipe's mods: list
mods:
  - mods/fix-dsv4-mm-prefix-span
```

or equivalently at launch:

```bash
./launch-cluster.sh ... --apply-mod mods/fix-dsv4-mm-prefix-span
```

Requires the `patch` binary in the image (eugr's b12x image ships it; other
eugr mods such as `fix-qwen3.5-autoround` already rely on it).

## Idempotency / failure mode

- Marker-detect native presence → skip.
- Else try to apply (patch forward) → apply.
- Else detect already-applied (patch reverse) → skip.
- Else exit 1 with a clear message (fail fast, never silently serve wrong ranges).
