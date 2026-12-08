#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Patch vLLM's _restrict_instanttensor_to_selected_ranges to derive the
per-file tensor order from InstantTensor's own metadata instead of
safetensors.offset_keys().

safetensors.offset_keys() reorders zero-size tensors that share the same
byte offset, while InstantTensor's ordered_tensor_metadatas keeps the
stable header order. The vLLM order check compares these two and fails
when a checkpoint contains such zero-size placeholders (e.g. the DSpark
draft model's empty routed-expert weights).
"""
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/usr/local/lib/python3.12/dist-packages")


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    target = root / "vllm" / "model_executor" / "model_loader" / "weight_utils.py"
    if not target.exists():
        print(f"weight_utils.py not found at {target}", file=sys.stderr)
        return 1

    text = target.read_text()

    old = (
        "    for filename in filenames:\n"
        "        filename_abs = os.path.abspath(filename)\n"
        "        with safe_open(filename, framework=\"pt\") as physical_file:\n"
        "            physical_names = list(physical_file.offset_keys())\n"
        "        tensor_count = len(physical_names)\n"
        "        file_metadata = metadata[metadata_pos : metadata_pos + tensor_count]\n"
        "        file_offsets = offsets[offset_pos : offset_pos + tensor_count + 1]\n"
        "        if len(file_metadata) != tensor_count or len(file_offsets) != tensor_count + 1:\n"
        "            raise RuntimeError(\n"
        "                \"InstantTensor metadata/offset count does not match safetensors \"\n"
        "                f\"header for {filename}\"\n"
        "            )\n"
        "        if [name for name, _ in file_metadata] != physical_names:\n"
        "            raise RuntimeError(\n"
        "                \"InstantTensor tensor order does not match safetensors offset order \"\n"
        "                f\"for {filename}\"\n"
        "            )\n"
    )
    new = (
        "    for file_index, filename in enumerate(filenames):\n"
        "        filename_abs = os.path.abspath(filename)\n"
        "        tensor_count = sum(1 for f_idx, _ in offsets if f_idx == file_index) - 1\n"
        "        file_metadata = metadata[metadata_pos : metadata_pos + tensor_count]\n"
        "        file_offsets = offsets[offset_pos : offset_pos + tensor_count + 1]\n"
        "        if len(file_metadata) != tensor_count or len(file_offsets) != tensor_count + 1:\n"
        "            raise RuntimeError(\n"
        "                \"InstantTensor metadata/offset count does not match safetensors \"\n"
        "                f\"header for {filename}\"\n"
        "            )\n"
        "        physical_names = [name for name, _ in file_metadata]\n"
    )

    keep_old = (
        "        instant_open.tensor_offsets = selected_offsets\n"
        "        instant_open.tensor_sizes = selected_sizes\n"
        "        instant_open.total_tensor_size = sum(selected_sizes)\n"
        "        instant_open._determine_buffer_size(None)\n"
    )
    keep_new = (
        "        instant_open.tensor_offsets = selected_offsets\n"
        "        instant_open.tensor_sizes = selected_sizes\n"
        "        instant_open.total_tensor_size = sum(selected_sizes)\n"
        "        instant_open.tensor_keep = [True] * len(selected_metadata)\n"
        "        instant_open._determine_buffer_size(None)\n"
    )

    if new not in text:
        if old not in text:
            print("anchor block not found", file=sys.stderr)
            return 1
        text = text.replace(old, new, 1)
        print("Patched order-check to use InstantTensor metadata order")
    else:
        print("order-check already patched")

    if keep_new not in text:
        if keep_old not in text:
            print("tensor_keep anchor not found", file=sys.stderr)
            return 1
        text = text.replace(keep_old, keep_new, 1)
        print("Patched tensor_keep to match selected tensors")
    else:
        print("tensor_keep already patched")

    target.write_text(text)

    for pyc in (target.parent).glob("__pycache__/*"):
        pyc.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
