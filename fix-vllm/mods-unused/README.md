# mods-unused

Mods that are **no-ops on the current base** (`vllm-node-b12x:latest`), or are
only relevant to the old `step6c` base / the non-B12X lane. None of these are in
any build profile in `scripts/build-dsv4-image.sh`; they are kept here for
reference and for anyone building on an older base.

They were moved out of `mods/` during the SparkInfer→FlashInfer b12x cleanup.
To restore one, move it back into `mods/` and add its name to the relevant
profile array (`BASE_MODS` / `LEAN_MODS` / `SPARKINFER_MODS` / `DIAG_MODS`) in
`scripts/build-dsv4-image.sh`.

| Mod | What it does | Why it's unused here |
|-----|--------------|----------------------|
| `fix-b12x-capture-debug` | Gates B12X `[DBG]` prints behind `VLLM_B12X_DEBUG=1` and guards the `.item()` prints that aborted FULL CUDA-graph capture (`cudaErrorStreamCaptureUnsupported`). | The current base's `b12x.py` has no `[DBG]` blocks and no `.item()` in the capture path (0 matches). Was needed on the `step6c` base. |
| `fix-dbg-dump-compute` | Removes the dead `[DBG-comp]` cache-read block that `fix-silence-dbg` leaves behind (it indexed `kv_cache[0, s0, :]` with the `sm[:8]` index, not the slot). | The current base has no `[DBG-comp]` block (0 matches). Was needed on the `step6c` base. |
| `fix-dsv4-mm-prefix-span` | Ports the V1 mm-prefix span derivation (`mm_prefix_span_leading_pad_modulus=4`, `mm_prefix_clamp_sliding_window`) into the V2 model runner. | The current base already has `mm_prefix_span_leading_pad_modulus` / `mm_prefix_clamp_sliding_window` in `gpu_model_runner.py`; the mod detects the equivalent and skips. |
| `fix-dspark-context-wkv-load` | Patches the DSpark draft-model `load_weights` to load the fused `context_wkv_proj` weight (single tensor, no per-shard `shard_id`). | The DSpark draft (`dspark-draft-k128-perstage`) loads and spec-decode works without it on this base. |
| `fix-silence-dbg` | AST-strips all `[DBG...]` `print()` statements from the DeepSeek-V4 and FlashInfer b12x trees. | The current base has **0** `[DBG]` prints in both roots, and no active mod injects any (the only leftover, a `[DBG-prep]` in `fix-dsv4-nvfp4-mla`, was removed). Build confirms `total stripped: 0`. Safety net only if the base ever regains `[DBG]` prints. |
| `install-torchcodec` | Installs `torchcodec==0.17.0`, an optional **video** decoder backend. | ds4 accepts **image only** (`--limit-mm-per-prompt {"image": 8}`); images use PIL. torchcodec is never invoked, there is no startup traceback on this stack, and it has no effect on throughput. (The mod's comment about a "faster image decoder" is stale for this vLLM; torchcodec is video-only here.) |
| `port-nvfp4-nonb12x` | Experimental: enables `nvfp4_ds_mla` in the non-B12X 0.34 FlashInfer path. | The B12X lane uses the native b12x nvfp4 path. Belongs with the old non-B12X lane (`mods-for-non-b12x/`). |
