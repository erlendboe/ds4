# vllm-exl3 plugin

**Required for loading EXL3 (ExLlamaV3 trellis) quantized models in vLLM.**

## What it provides

The plugin integrates EXL3 quantization into vLLM's model loading and inference
path. Without it, vLLM cannot load trellis-quantized weights.

## Version note

**Do not use v0.3.1** — it has an import bug (a module docstring sits above
`from __future__ import annotations`). Use **v0.3.0** or **main** instead [citation:2].

## Prerequisites

- PyTorch with CUDA support
- ExLlamaV3 extension headers
- CUDA toolkit (`nvcc` on PATH)
- `setuptools >= 77`, `wheel`, build tools

## aarch64 (DGX Spark) note

Upstream ExLlamaV3 requires patching on aarch64 to stub x86 CPU pause intrinsics
and AVX paths before the native extension can build [citation:2]. The `run.sh`
checks for and applies these patches if present.

## Usage

```yaml
mods:
  - mods/vllm-exl3-plugin
```

Override the version:
```bash
EXL3_VERSION=v0.3.0 ./install.sh ...
```

#Verification
```bash
python -c "import torch, vllm_exl3_c; print(vllm_exl3_c.P2B_MOE_ABI_VERSION)"
```

