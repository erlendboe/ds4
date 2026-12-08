# fix-vllm

New-stack runbook: eugr vLLM 0.34 + EXL3 + B12X + `nvfp4_ds_mla`. This directory
holds the mods, probes, diagnostics, install/build helpers, configs, results,
and logs needed to make that stack work.

## Current state (2026-11-28)

- **The new stack works end to end on the true 432-byte `nvfp4_ds_mla` path**
  and is the throughput default. Correctness is fixed (`2+2=4`).
- Defaults: `K128-PERSTAGE`, spec 5, adaptive verification off,
  context-derived KV (`KV_MODE=explicit`, 16 KiB/token), cudagraph sizes
  `1 2 4 8 16`.
- **The new stack now matches or beats the old stack on decode.** Measured
  same-day (2 runs each): new 432 stack **~41.9 decode tok/s / 11.2 steps/s**;
  old stack **~39.9 tok/s / 10.6 steps/s**.
- The only recipes kept are `dsv4-432.yaml` (production) and
  `dsv4-lowmem.yaml` (fallback); the temporary test recipes were removed.

## Layout

- `mods/` - idempotent vLLM patch mods baked into the B12X image.
  - `fix-nvfp4-swa-write` - **the correctness fix**: Triton nvfp4-432 SWA writer
    plus the DSpark draft `_insert_context_kv` patch. See "Correctness fix".
  - `fix-dbg-dumps` - fixes the `[DBG-comp]`/`[DBG-state2]` dumps and adds the
    `[diag-state-pool]`, `[diag-qrkv]`, `[diag-comp-slots]` diagnostics.
  - `fix-anthropic-parallel-tools` - fixes parallel tool calls on the Anthropic
    `/v1/messages` streaming adapter; the V4 parser streams all tool names
    before all arguments, so the stock adapter dropped every input but the last
    (`missing key ["filePath"]`/`["pattern"]`). The OpenAI
    `/v1/chat/completions` adapter is unaffected.
  - `diag-nvfp4-decode`, `diag-kv-layout`, `fix-nvfp4-prefill-gather` -
    diagnostic/verification mods used to localize the nvfp4 bug.
  - `port-sparkinfer-mla`, `sparkinfer-moe-swap` - port the
    sparkinfer MLA decode / MoE kernels into the B12X image.
    `sparkinfer-moe-swap/README.md` documents the trellis memory fix and the
    b12x MCG-K2 / direct-prepare monkey-patches.
    `port-sparkinfer-mla` now only installs the `sparkinfer` package (for the
    `sparkinfer-moe-swap` MoE); its `patch_b12x_flashinfer.py` routes prefill +
    decode to the FlashInfer b12x kernel (a no-op passthrough, since the base
    already routes there).
- `mods-for-non-b12x/` - self-contained snapshot of the old regular `vllm-node` 0.34 server: mods, install scripts, recipe, start script, and warmup.
- `mods-for-sparkinfer/` - SparkInfer-prefill mods no longer applied after the
  switch to FlashInfer b12x attention (`fix-sparkinfer-rope-delta`,
  `fix-sparkinfer-nvfp4-gather`). Kept for reference; not in any build profile.
- `mods-unused/` - mods that are no-ops on the current `vllm-node-b12x:latest`
  base (already fixed upstream, or only relevant to the step6c base / non-b12x
  lane): `fix-b12x-capture-debug`, `fix-dbg-dump-compute`,
  `fix-dsv4-mm-prefix-span`, `fix-dspark-context-wkv-load`,
  `fix-silence-dbg`, `install-torchcodec`, `port-nvfp4-nonb12x`. Kept for
  reference; not in any build profile. See `mods-unused/README.md`.

The active `mods/` and `scripts/` are now the **B12X** lane. The old
non-B12X lane is fully preserved under `mods-for-non-b12x/`.
- `probes/` - standalone probes and verify scripts (run inside the vLLM image).
  Some import `train_dspark_draft` from the sibling `drafter-training/scripts/`
  (not in this repo); if that dir is absent they exit with a clear message.
- `diag/` - forward-context diagnostic and its patcher.
- `scripts/` - install/build/prebuild helpers and legacy launchers.
- `results/` - probe outputs (regenerated on demand by the probes; currently
  empty).
- `logs/` - probe logs (regenerated on demand by the probes; currently empty).

## Results summary (new stack, spec 5, true 432 nvfp4)

Single benchmark run per task (8 tasks, 700 generated tokens each, T=0), not
3 runs/task. "coding" excludes German. The old stack was re-measured the same
day for a fair comparison.

| stack | mean tau | decode tok/s | steps/s |
|---|---:|---:|---:|
| **New 432 stack** (run 1 / run 2) | 3.74 / 3.72 | **41.55 / 41.47** | **11.17 / 11.20** |
| Old stack (run 1 / run 2) | 3.78 / 3.81 | 39.77 / 40.06 | 10.59 / 10.56 |

The new stack is **+4% decode** and **+5.8% steps/s** vs the old stack measured
today.

## Correctness fix (true 432-byte nvfp4)

The true 432-byte `nvfp4_ds_mla` path produced NaN/gibberish until the SWA
writer was fixed:

- **Root cause:** `attention.py:_fused_qnorm_rope_kv_insert` selected the fp8
  UE8M0 insert op for any `cache_dtype == torch.uint8`, so true-432 SWA records
  were written as fp8 (448+8+128) but read as nvfp4 (256+32+16+128). The
  compressed cache was written correctly by the compressor's Triton kernel.
- **Fix:** `mods/fix-nvfp4-swa-write` adds a Triton nvfp4-432 SWA writer
  (`nvfp4_swa_insert.py`) and branches to it for `nvfp4_ds_mla`; it also patches
  the DSpark draft's `_insert_context_kv` so the draft context KV is written
  nvfp4 instead of fp8. Without the draft patch, draft acceptance collapsed
  (tau ~1.0); with it, tau ~3.7.
- **Not the cause:** the FULL cudagraph capture bug (#54851) was ruled out by
  running true-432 with `cudagraph_mode: NONE` (still garbage).
- **Third defect:** the dummy profile's full-budget prefill wrote a garbage
  compressed record into slot 192, which the real prefill then read. The
  `[DBG-comp]` writer dump vs the `[diag-idx-cache]` reader dump exposed it.
- **Full investigation:** see `DEBUGGING.md` for the debug-print inventory, the
  diagnostic mods, and how to rebuild a diagnostic image (`MOD_PROFILE=diag`).

## Stack differences

| property | old stack (GaelicThunder) | new stack |
|---|---|---|
| container | `dsvision-spark` | `vllm_node` |
| engine / attention | sparkinfer + `nvfp4_ds_mla` | eugr vLLM 0.34 + B12X + `nvfp4_ds_mla` |
| indexer | `b12x` | `b12x` (same) |
| MoE backend | `B12xExperts` | `B12xExperts` (same) |
| spec length | 5 only | 5 |
| adaptive verification | skipped/unsupported | must be off; `true` fails |
| cudagraph capture sizes | `12` | `1 2 4 8 16` |
| default drafter | `K128-PERSTAGE` | `K128-PERSTAGE` |
| prefill / TTFT | ~1,024-1,039 tok/s long-context | ~1,555 tok/s |
| decode / steps (today) | ~39.9 tok/s / 10.6 steps/s | **~41.9 tok/s / 11.2 steps/s** |
| decode / steps (historical) | 46.39 tok/s / 12.17 steps/s | n/a |
| role | legacy throughput reference | **throughput default** |

## Prefill backend: FlashInfer b12x (current) vs SparkInfer (legacy)

The attention (both prefill and decode) now routes through the **FlashInfer
b12x** compressed-sparse-MLA kernel (`_run_compressed_sparse_mla_flashinfer`).
SparkInfer is deprecated; the `port-sparkinfer-mla` mod no longer ports the
SparkInfer MLA kernel — it only installs the `sparkinfer` package (needed by
`sparkinfer-moe-swap`) and installs a passthrough wrapper
(`patch_b12x_flashinfer.py`) that forwards the existing call sites to the
FlashInfer b12x kernel; the base already routes there and passes `plan`, so
the wrapper is a no-op and the SparkInfer helpers it adds are dead code.

The SparkInfer-prefill fixes (`fix-sparkinfer-rope-delta`,
`fix-sparkinfer-nvfp4-gather`) that used to be required for the SparkInfer
prefill path are now **unused** (the SparkInfer prefill is not invoked) and
have been moved to `mods-for-sparkinfer/`. The FlashInfer b12x path has its
own equivalents, still applied:

- `fix-nvfp4-rope-delta` — FlashInfer b12x prefill QK-RoPE fix.
- `fix-nvfp4-prefill-gather` — FlashInfer b12x NVFP4 prefill gather fix.

Verified on the true-432 path: text (`17+25` -> `42`), multi-tile prompt
(first eight primes), and vision (red circle -> "The image shows a red
circle."). Distinct-prompt prefill ~1,130-1,160 tok/s at ~19k tokens.

Rebuild after any change: `./start.sh --rebuild` (stop the server first).

To temporarily fall back to FlashInfer prefill, switch the
`mode == "extend"` branch of `patch_b12x_flashinfer.py` back to
`_run_compressed_sparse_mla_flashinfer(...)` and rebuild, or just run `orig.sh`.

## EXL3 MoE backend: ds41-style stock exllamav3 vs sparkinfer-moe-swap

Investigated (2026-12-08) whether the production `sparkinfer-moe-swap` (B12X
fused-MoE kernel) can be replaced with the ds41-style path: stock `vllm-exl3`
routing the routed experts through **exllamav3** (`Exl3MoEMethod` /
`fused_moe=exl3_moe`) with no MoE swap. Verdict: **feasible but ~30% slower at
long context — keep the sparkinfer-moe-swap.** Details:

**Static compatibility (OK).** The stock `vllm-exl3` 0.5.0 `Exl3Config.from_config`
parses the ds4 pack: `bits=2`, `codebook=mcg`, per-layer K3 overrides
(`layer_bits`, 28 layers), the sidecar `rank_sliced` metadata is read, and the
FP8 block-128 non-routed delegate is resolved by the baked-in
`EXL3_FP8_DELEGATE_FIX` fallback to `base_quantization_config` (no separate mod
needed). `deepseek_v41.exllamav3_fused_geometry_supported(4096, 2048) == True`.
At runtime: `EXL3 MCG trellis engaged ... fused_moe=exl3_moe`, per-layer K2/K3
applied, coherent output (`17*23 -> 391`).

**Two probe images** (see "Probe recipes" below):
- `MOD_PROFILE=lean` (`vllm-node-dsv4-b12x-lean`, **native b12x MLA** + stock
  exllamav3) — correct at short context, but **spec-decode acceptance collapses
  at long context**: 1.3% draft acceptance at ~122k (mean length 1.06) -> ~8.5
  tok/s. The collapse is the **native b12x MLA**, not the MoE. (ds41 uses block
  128; ds4 cannot — block 128 fails with `No common block size for 128`, and
  `--swa-block-size` is V4.1-only.)
- `MOD_PROFILE=sparkinfer` (`vllm-node-dsv4-b12x-sparkinfer`, **sparkinfer-mla**
  + stock exllamav3) — coherent and healthy acceptance at long context
  (48.7% at ~122k). This is the config to use if ever trying exllamav3 for ds4.

**End-to-end at ~122k context** (synthetic 122k-token prompt, sparkinfer-mla,
dspark spec 5, `MAX_NUM_SEQS=1`; 800-token generations, decode measured by
streaming TTFT/inter-token rate, 3 runs each):

| MoE backend | attention | acceptance | decode |
|---|---|---|---|
| sparkinfer-b12x (`sparkinfmoe`, production) | sparkinfer-mla | ~50% | **~27.5 tok/s** (25.7/30.7/26.0) |
| stock exllamav3 (`sparkinfer` profile) | sparkinfer-mla | ~49% | ~19.2 tok/s (18.2/22.6/16.7) |

At ~32k the two are near-equal (~20 vs ~21.5 tok/s); the gap opens at long
context. The purpose-built B12X fused-MoE kernel is ~1.3-1.4x faster than stock
exllamav3 on this workload even at equal acceptance.

**ds41 mods reviewed for long-context relevance** (all target
`deepseek_v4_1`, the V4.1 model, not ds4's `deepseek_v4`):
- `ds41-dummy-blocks` (per-KV-group dummy-profile blocks, prevents target/draft
  cache NaN) — already present here as `adapt-dummy-blocks-per-group`.
- `ds41-attn-decode-cap` (decode plan `1+spec` per seq) — already present in
  `deepseek_v4/nvidia/b12x.py`.
- `ds41-attn-mixed-batch` (decode step carrying prefill rows falls back to the
  extend plan) — V4.1 `compressed_sparse_mla` plan only; not applicable to V4.0.
- ds41 also builds a **custom exllamav3 ATS fork** (`ds41-exllamav3-ats`,
  `MOE_TILESIZE_K=16`, mixed-K, ATS) over PyPI 1.4.5. The ds4 pack declares it
  was built with `exllamav3 vcruz305-mixedk-0.0.43` (`revision 787d158…`); the
  lean/sparkinfer images use stock PyPI **1.4.5**. The ATS fork was **not**
  benchmarked on ds4 — a possible but unlikely-to-close-the-gap caveat.

**Benchmark gotcha:** ds4 chat responses put the generated text in
`message.reasoning` (not `message.reasoning_content`); reading the wrong field
makes long-context output look "empty" when it is actually coherent.

**Probe recipes / images created during this investigation** (kept for
reference; not production): `dsv4-exl3-probe.yaml`,
`dsv4-exl3-probe-at.yaml`, `dsv4-exl3-probe-b128.yaml` (all lean/native-b12x),
`dsv4-sparkinfer-probe.yaml`, `dsv4-sparkinfer-prod.yaml`; images
`vllm-node-dsv4-b12x-lean:latest` (pre-existing) and
`vllm-node-dsv4-b12x-sparkinfer:latest` (built here,
`MOD_PROFILE=sparkinfer`, `BASE_IMAGE=vllm-node-b12x:latest`).

## Main commands

### Install mods and build the image

```bash
# Install mods + recipe + launcher into the eugr checkout (B12X lane).
fix-vllm/scripts/install.sh ~/spark-vllm-docker

# Build the default production image (sparkinfmoe profile) from step6c.
# sparkinfmoe = sparkinfer compressed-MLA + sparkinfer-moe swap, the config the
# ds4 launcher (start.sh) serves by default.
fix-vllm/scripts/build-dsv4-image.sh

# Minimal subset (only the missing cudagraph guard + DSpark drafter mods).
MOD_PROFILE=lean fix-vllm/scripts/build-dsv4-image.sh

# NOTE: the "all-mods" approach (re-applying every EXL3 patch on top of the
# step6c base, which already contains them) does not work — target loading
# exceeds unified memory at ~88%. The lean/sparkinfmoe profiles skip the
# redundant re-application and are the supported builds.

# Apply recipe mods once into vllm-node (optional/legacy).
fix-vllm/scripts/prebuild-mods.sh [eugr-dir]

# Old non-B12X lane (preserved snapshot).
fix-vllm/mods-for-non-b12x/install-scripts/install.sh ~/spark-vllm-docker
```

### Start / stop

```bash

# Start the new stack (canonical launcher). The recipe defaults to dsv4-432.yaml.
cd ~/Applications/spark-vllm-docker
DRAFTER=K128-PERSTAGE DSPARK_TOKENS=5 CTX=262144 MAX_NUM_SEQS=2 \
  KV_CACHE_MEMORY_BYTES=4831838208 RAMWATCH_FLOOR_MB=500 \
  setsid nohup ./start-dsv4.sh > /tmp/start_new.log 2>&1 < /dev/null &

# Wait for health.
curl -sf http://127.0.0.1:8000/v1/models

# Stop when done.
docker stop -t 8 vllm_node
docker rm -f vllm_node
```

`ds4/start.sh` is a copy of the canonical launcher. The top-level `./start.sh`
also starts the new stack. `scripts/start_test.sh` and
`scripts/start_test_alt.sh` are legacy foreground launchers kept for reference;
prefer the canonical launcher. The legacy shim
`fix-vllm/scripts/switch-to-new.sh --no-spec` maps `--no-spec` to
`SPEC_METHOD=none` and then runs `../../start.sh`.

### Benchmark

```bash
# Saved A/B run; stops/starts vllm_node automatically. Stop the old stack first.
cd ~/Applications/ds4/drafter-training
scripts/ab_candidate.sh K128-PERSTAGE new_perstage 3

# Or run one benchmark against an already-running server.
python3 scripts/bench_code_german.py > results/benchmarks/bench_<tag>_r1.txt
python3 scripts/summarize_bench.py <tag>
```

### Probes and diagnostics

Probes expect the ds4 tree mounted at `/ds4` and the model at
`/models/dsv4-vision`. Examples:

```bash
fix-vllm/probes/verify_save.sh
fix-vllm/diag/run_diag.sh
```

Probes import `train_dspark_draft` from `drafter-training/scripts/` via a
relative path, so they work from a checkout without extra `PYTHONPATH`.

## Memory and coexistence

Unified memory is ~121 GiB. The old stack uses ~107 GiB and the new stack
~110 GiB, so they cannot run at the same time. Stop the old stack first; the
new-stack launcher does not stop it for you.

## Known failures / blockers

- The historical full-mod image OOMs at ~88% target load because the EXL3
  patches are re-applied on top of step6c. Use the default sparkinfmoe profile
  (or lean for the minimal subset).
- B12X FULL cudagraph capture previously failed inside unguarded debug `.item()`
  calls. `fix-b12x-capture-debug` fixed this on the step6c base; the current
  `vllm-node-b12x:latest` base has no such prints, so the mod is archived in
  `mods-unused/`.
- Speculative startup is memory-tight on 121 GiB unified memory. Use K96 or
  K64 for headroom; K128 leaves very little KV/activation space.
- `enable_adaptive_verification: true` fails on the B12X stack with
  `KernelResolutionFrozenError` (AOT-compiled kernels are frozen, then adaptive
  verification tries to JIT a GEMM). Leave adaptive verification off; the old
  stack skipped it too.
- The old stack cannot run spec 4; it requires `num_speculative_tokens >=
  dspark_block_size` (5). Spec 5 is used on both stacks.
- The torch profiler crashes this server: a profiled request takes ~150 s and
  trips the launcher's health check, which kills the cluster. Do not use
  `--profiler-config` for benchmarking here.
- True 432-byte nvfp4 was broken until the SWA writer fix (see "Correctness
  fix"); without it the server returns NaN/gibberish.
- **Parallel tool calls on the Anthropic `/v1/messages` endpoint** lost every
  `input` but the last (`missing key ["filePath"]`/`["pattern"]`). The V4 parser
  streams all tool-call *names* first and all *arguments* after, and the stock
  adapter keeps a single active content block, closing each `tool_use` when the
  next name arrives. Fixed by `fix-anthropic-parallel-tools` (buffer per index,
  emit each block with its full `input_json_delta`, `stop_reason=tool_use`). The
  OpenAI `/v1/chat/completions` adapter is `index`-keyed and was never affected.
- **The `[DBG-comp]` dump crashes on concurrent requests** with
  `IndexError: index 2 is out of bounds for dimension 1 with size 2` in
  `fused_compress_quant_cache.py::compress_norm_rope_store_triton`. `s0 =
  valid[0]` is the position (0..7) of the first non-negative entry in `sm[:8]`,
  not the slot value, and the code read `kv_cache[0, s0, :]` (block 0, dim1 =
  `s0`); a two-request mixed decode+prefill step can put the first valid slot at
  index 2 while the compressed cache view is `(6, 2, 432)`. This is
  **diagnostic-only** — the fused compress/norm/rope/quant KV write already ran;
  `fix-silence-dbg` stripped the `print` but left the dead computation. Fixed by
  `fix-dbg-dump-compute` on the step6c base; the current base has no `[DBG-comp]`
  block, so the mod is archived in `mods-unused/`.
- **Swapping the B12X fused-MoE for stock exllamav3 is ~30% slower at long
  context** (~19 vs ~27.5 tok/s at ~122k) and, on the native-b12x-MLA `lean`
  image, collapses spec acceptance (1.3% at ~122k). Keep `sparkinfer-moe-swap`
  (production) or `sparkinfer-mla` if ever using exllamav3. See "EXL3 MoE
  backend" above.
- ds4 cannot use block size 128 (`No common block size for 128`) and
  `--swa-block-size` is rejected (V4.1-only); the ds41 `BLOCK_SIZE=128`
  guidance does not apply here.

## Results and logs

- `results/` - probe outputs (regenerated on demand by the probes; currently
  empty).
- `logs/` - probe logs (regenerated on demand by the probes; currently empty).
- Benchmark results and server logs live in `../drafter-training/results/` and
  `../drafter-training/logs/`.

## Read more

- `DEBUGGING.md` - fault-finding process: debug-print inventory, diagnostic
  mods, and how to rebuild with `MOD_PROFILE=diag`.
