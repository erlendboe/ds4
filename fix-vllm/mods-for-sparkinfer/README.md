# mods-for-sparkinfer

SparkInfer-prefill mods that are **no longer applied** after the attention
switched from the SparkInfer compressed-MLA kernel to the FlashInfer b12x
kernel. Kept for reference; not referenced by any build profile in
`scripts/build-dsv4-image.sh`.

## Contents

- `fix-sparkinfer-rope-delta` - fixes the dropped dual-cache `rope_delta` in the
  SparkInfer NVFP4 prefill (`sparkinfer/attention/_shared/mla/prefill_mg.py`).
  SparkInfer twin of FlashInfer's `fix-nvfp4-rope-delta`.
- `fix-sparkinfer-nvfp4-gather` - routes the DSV4 NVFP4 (432-byte) dual-cache
  prefill gather to the NVFP4-aware GLM gather in SparkInfer's `prefill_mg.py`.
  SparkInfer twin of FlashInfer's `fix-nvfp4-prefill-gather`.

## Why they are unused

The `port-sparkinfer-mla` mod (still in `mods/`) installs the `sparkinfer`
package, but the SparkInfer compressed-MLA **prefill** is no longer invoked:
`patch_b12x_flashinfer.py` (the renamed `patch_b12x_sparkinfer.py`) routes both
prefill and decode through the FlashInfer b12x kernel. The SparkInfer prefill
helpers it adds (`_run_compressed_mla`, `_reserve_sparkinfer_mla_prefill_scratch`)
are dead code. The FlashInfer b12x path has its own equivalents, still applied
in `mods/`: `fix-nvfp4-rope-delta` and `fix-nvfp4-prefill-gather`.

## Restore if ever needed

To re-apply these SparkInfer-prefill fixes, copy the two mod directories back
into `mods/` and add them to `SPARKINFER_MODS` in
`scripts/build-dsv4-image.sh` (they must run after `port-sparkinfer-mla`, which
installs the `sparkinfer` package they patch).
