# erlendboe ds4

Serves **DeepSeek-V4-Flash-Vision-Exp** on one DGX Spark (GB10, 128 GiB unified
memory) using a **standard modern eugr / local-inference-lab B12X vLLM** stack.
Text + images + speculative decoding, 262,144-token context, CUDA graphs on.

## What is on offer

- **Model — GaelicThunder Kalibrated Vision Exp.** The
  [DeepSeek-V4-Flash-Vision-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp)
  (305B MoE, uncensored variant, abliterated by drowzeys) in EXL3: all **256
  routed experts**, 2-bit trellis with **22 calibrated 3-bit layers** (28 of
  43), ~106 GB. It is the vcruz305 MixedK pack with 22 expert layers re-quantized
  at a calibrated 3-bit, and is published by GaelicThunder as a ready-to-serve
  download:
  [`GaelicThunder/DeepSeek-V4-Flash-Vision-Exp-ablit-EXL3-Kalibrated`](https://huggingface.co/GaelicThunder/DeepSeek-V4-Flash-Vision-Exp-ablit-EXL3-Kalibrated)
  (public, not gated). It keeps **90 % of the original model's token
  probability** (prose 87 · math 99.8 · code 92) — the first single-Spark pack
  of this model that improves on the 2-bit one in every domain.
- **Drafters — the new per-stage DSpark drafters.** `K128-PERSTAGE`,
  `K96-PERSTAGE` and `K64-PERSTAGE` are built from the target's own MTP layers
  with per-stage top-K expert selection. The original stack only had a **K64**
  drafter; this stack ships a significantly improved K64 plus K96 and K128 to choose
  from. See "The new drafters" below.
- **Stack — standard modern eugr vLLM.** The
  [eugr / spark-vllm-docker](https://github.com/eugr/spark-vllm-docker)
  **B12X** image (`vllm-node-b12x:latest`, built with
  `build-and-copy.sh --exp-b12x`).  It uses
  the local-inference-lab B12X vLLM fork + FlashInfer b12x attention/MoE,
  `--load-format instanttensor`, true 432-byte `nvfp4_ds_mla` KV, and CUDA
  graphs (PIECEWISE + FULL). The ds4-specific fixes are layered on via
  `fix-vllm/` (see below).

## Measured (on one GB10)

- **Context:** 262,144 tokens; KV cache sized from available RAM (default
  ~4.4 GiB at CTX×2, `KV_MODE=explicit`).
- **Decode:** new 432 stack **~41.9 tok/s / 11.2 verify-steps/s** (spec 5,
  true 432) — matches or beats the GaelicThunder stack measured the same day
  (~39.9 tok/s / 10.6 steps/s). 
- **Prefill/TTFT:** ~1,555 tok/s long-context (vs ~1,024-1,039 legacy).
- **Quality:** MMLU-Pro 63.2 % (251 items; ±1 item noise), perplexity 4.487 on
  8 fixed passages, 90 % token-probability retention (see above).
- **Images:** 1-3 per prompt verified (correct per-image descriptions, no
  engine errors).

## The new drafters

The original stack (the legacy GaelicThunder recipe) only had a **K64**
drafter. This stack ships a **much better K64**, and also **K96** and **K128**
to choose from — all built by the per-stage method below and available from
[erlendboe/DeepSeek-V4-Flash-Vision-Exp-ablit-EXL3-Kalibrated-perstage](https://huggingface.co/erlendboe/DeepSeek-V4-Flash-Vision-Exp-ablit-EXL3-Kalibrated-perstage).

**How they were made.** Each drafter is built from the target model's own MTP
layers:

1. Probe target-MTP gate routing on 153 capture rows + 19 on-policy rows
   (`probe_mtp_counts.py`).
2. Pick a **per-stage top-K expert set directly from target-MTP routing** —
   each MTP stage (0/1/2) gets its own ranked list
   (`draft_plan_perstage128.json`). This per-stage selection is the main win;
   the top-K is chosen from target-MTP routing rather than a K64-anchor top-up.
3. Build the candidate and merge the experts onto the K64-orig non-expert base
   (`build_dspark_draft_per_stage.py` + `merge_k64_experts.py`).
4. Smoke-load, then benchmark.

Options tried and rejected: gate calibration (no-op), expert-set merging by
RRF (no gain), narrow LoRA and broad LoRA (proxy KL improved but serving
regressed), and Scope A dense (same). Shared experts and `mtp.0.main_proj` are
already exact target-MTP copies, so no change was needed there.

**Characteristics (measured, T=0, 700 generated tokens, 8 tasks; "mean" is
over all 8 tasks, "coding" excludes German).** `alpha` is accepted draft
tokens / proposed draft tokens; `tau` is accepted tokens per verify step;
`steps/s` is verify steps per second; `decode` is generated tokens per second.

| drafter | mean alpha | coding | German | tau | decode tok/s | steps/s |
|---|---|---|---:|---:|---:|---:|---:|
| **K128-PERSTAGE** | **.563** | **.602** | .285 | **3.813** | **46.39** | **12.17** |
| **K96-PERSTAGE** | **.547** | **.583** | **.295** | **3.736** | **45.12** | **12.09** |
| **K64-PERSTAGE** | **.531** | **.566** | **.285** | **3.655** | **44.32** | **12.14** |
| K64 (original) | .390 | .414 | .218 | 2.948 | 34.38 | 11.68 |

Gains vs the original K64 drafter (`dspark-draft-k64-orig`): K128 **+17.3
alpha / +18.8 coding / +6.7 German**; K96 **+15.7 / +16.9 / +7.7**; K64
**+14.1 / +15.2 / +6.7**. Gains vs each drafter's own shared-set baseline:
K128 **+5.8 / +6.6 / −0.9**; K96 **+7.2 / +7.6 / +4.3**; K64 **+9.3 / +9.0 /
+11.8**.

All three are format-compatible and load on both the legacy and new stacks.
The K96/K64 winners use the same per-stage top-K plan as K128. The K128 stage
loses 0.9 German alpha on the legacy stack (coding-first decision).

## Repo layout

- `fix-vllm/` - needed to make the new eugr/vLLM stack work
  (28 active mods).

The canonical new-stack launcher stays at the top level:

- `install.sh` - **start here**. Downloads the model (the DSpark drafters +
  the target pack `tp1/`) from Hugging Face and points `start.sh` at it.
  Usage: `./install.sh [MODEL_DIR] [--full|--drafters-only]`. It also locates
  the `spark-vllm-docker` directory (for `RUN_RECIPE`) unless
  `SPARK_VLLM_DOCKER_DIR` is set. The target pack is the public GaelicThunder
  repo; the per-stage drafters are the erlendboe repo. If the model is already
  present it prints "model already downloaded" and exits.
- `start.sh` - launch the new stack (recipe + pre-baked image). Key options:
  - `--rebuild` / `--force-rebuild` / `--clean-base` - rebuild the image even
    if it already exists.
  - `--kv-cache-memory-bytes N` - override the auto-sized KV cache (bytes).
  - `--max-num-seqs N` - override concurrent sequences (default: 2).
  - `-h, --help` - show help.
  - Environment overrides: `CTX` (default 262144), `DRAFTER`
    (`K128-PERSTAGE` default | `K96-PERSTAGE` | `K64-PERSTAGE`),
    `SPEC_METHOD` (`dspark` default | `suffix_gpu` | `none`),
    `MAX_NUM_SEQS`, `KV_MODE` (`explicit` default | `gpu`), `KV_CACHE_MEMORY_BYTES`,
    `KV_FIXED_OVERHEAD_BYTES`, `KV_BYTES_PER_TOKEN`, `MODEL_BYTES`,
    `IMAGE_NAME`, `BASE_IMAGE`, `MOD_PROFILE`, `INTERNET`, `RAMWATCH`,
    `WARMUP_LONG_PREFILL`.
- `dsv4-432.yaml` - recipe used by `start.sh`.
- `warmup_long_prefill.sh` - long-prefill warmup started by `start.sh`.


## Recipes

Two recipes are available:

- `dsv4-432.yaml` - **production**: true 432-byte `nvfp4_ds_mla` KV, spec 5,
  `K128-PERSTAGE`. This is what `start.sh` launches by default.
- `dsv4-lowmem.yaml` - **fallback**: lower-memory `fp8_ds_mla` path, slow, only
  for when the nvfp4 path cannot run.


## Read more

The full study behind the Kalibrated pack (experts-vs-bits accounting,
retention method, why these layers) is in
[`../DeepSeek-V4-Flash-Vision-One-DGX-Spark/docs/KALIBRATED.md`](../DeepSeek-V4-Flash-Vision-One-DGX-Spark/docs/KALIBRATED.md).
The legacy recipe that this stack replaces is the
[GaelicThunder/DeepSeek-V4-Flash-Vision-One-DGX-Spark](https://github.com/GaelicThunder/DeepSeek-V4-Flash-Vision-One-DGX-Spark)
repository (local checkout: `../DeepSeek-V4-Flash-Vision-One-DGX-Spark`).
