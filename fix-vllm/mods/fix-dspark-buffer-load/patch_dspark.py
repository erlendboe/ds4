#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Patch the DSpark draft model load_weights to load non-parameter tensors.

The DSpark/MTP load_weights builds params_dict from named_parameters()
only, which excludes registered buffers and any tensors set during
post-loading (e.g. ``weight_scale_inv`` on fused_wqa_wkv). Include
named_buffers() and fall back to setting the tensor on the module via
get_submodule when the name is not a parameter.
"""
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/usr/local/lib/python3.12/dist-packages")

OLD_PARAMS = (
    "        params_dict = dict(self.named_parameters())\n"
    "        loaded_params: set[str] = set()\n"
)
NEW_PARAMS = (
    "        params_dict = dict(self.named_parameters())\n"
    "        params_dict.update(dict(self.named_buffers()))\n"
    "        loaded_params: set[str] = set()\n"
)

OLD_EXPERT_LOAD = (
    "                    name_mapped = name.replace(weight_name, param_name)\n"
    "                    param = params_dict[name_mapped]\n"
)
NEW_EXPERT_LOAD = (
    "                    name_mapped = name.replace(weight_name, param_name)\n"
    "                    if name_mapped not in params_dict:\n"
    "                        continue\n"
    "                    param = params_dict[name_mapped]\n"
)

OLD_EXPERT_LOAD_MTP = (
    "                        name_mapped = name.replace(weight_name, param_name)\n"
    "                        param = params_dict[name_mapped]\n"
)
NEW_EXPERT_LOAD_MTP = (
    "                        name_mapped = name.replace(weight_name, param_name)\n"
    "                        if name_mapped not in params_dict:\n"
    "                            continue\n"
    "                        param = params_dict[name_mapped]\n"
)

OLD_PARAM_LOAD = (
    "                param = params_dict[name]\n"
    "                weight_loader = getattr(param, \"weight_loader\", default_weight_loader)\n"
    "                weight_loader(param, loaded_weight)\n"
    "                loaded_params.add(name)\n"
)
NEW_PARAM_LOAD = (
    "                if name in params_dict:\n"
    "                    param = params_dict[name]\n"
    "                    weight_loader = getattr(param, \"weight_loader\", default_weight_loader)\n"
    "                    weight_loader(param, loaded_weight)\n"
    "                else:\n"
    "                    module = self.get_submodule(\".\".join(name.split(\".\")[:-1]))\n"
    "                    setattr(module, name.split(\".\")[-1], loaded_weight)\n"
    "                loaded_params.add(name)\n"
)

OLD_PARAM_LOAD_MTP = (
    "                    param = params_dict[name]\n"
    "                    weight_loader = getattr(\n"
    "                        param, \"weight_loader\", default_weight_loader\n"
    "                    )\n"
    "                    weight_loader(param, loaded_weight)\n"
    "                    loaded_params.add(name)\n"
    "                    continue\n"
)
NEW_PARAM_LOAD_MTP = (
    "                    if name in params_dict:\n"
    "                        param = params_dict[name]\n"
    "                        weight_loader = getattr(\n"
    "                            param, \"weight_loader\", default_weight_loader\n"
    "                        )\n"
    "                        weight_loader(param, loaded_weight)\n"
    "                    else:\n"
    "                        module = self.get_submodule(\".\".join(name.split(\".\")[:-1]))\n"
    "                        setattr(module, name.split(\".\")[-1], loaded_weight)\n"
    "                    loaded_params.add(name)\n"
    "                    continue\n"
)


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    files = [
        root / "vllm" / "models" / "deepseek_v4" / "nvidia" / "dspark.py",
        root / "vllm" / "models" / "deepseek_v4" / "nvidia" / "mtp.py",
    ]
    patched = 0
    for target in files:
        if not target.exists():
            print(f"{target} not found - skipping", file=sys.stderr)
            continue
        text = target.read_text()
        changed = False
        if NEW_PARAMS not in text:
            n_params = text.count(OLD_PARAMS)
            if n_params != 1:
                print(f"{target.name}: params anchor count {n_params} != 1", file=sys.stderr)
                continue
            text = text.replace(OLD_PARAMS, NEW_PARAMS, 1)
            print(f"{target.name}: patched params_dict to include buffers")
            changed = True
        else:
            print(f"{target.name}: params_dict already patched")
        if NEW_EXPERT_LOAD not in text:
            n_el = text.count(OLD_EXPERT_LOAD)
            n_el_mtp = text.count(OLD_EXPERT_LOAD_MTP)
            if n_el == 1:
                text = text.replace(OLD_EXPERT_LOAD, NEW_EXPERT_LOAD, 1)
                print(f"{target.name}: patched expert-load skip")
                changed = True
            elif n_el_mtp == 1:
                text = text.replace(OLD_EXPERT_LOAD_MTP, NEW_EXPERT_LOAD_MTP, 1)
                print(f"{target.name}: patched expert-load-mtp skip")
                changed = True
            else:
                print(
                    f"{target.name}: expert-load anchor count {n_el}/{n_el_mtp} != 1",
                    file=sys.stderr,
                )
                continue
        else:
            print(f"{target.name}: expert-load already patched")
        if NEW_PARAM_LOAD not in text and NEW_PARAM_LOAD_MTP not in text:
            n_pl = text.count(OLD_PARAM_LOAD)
            n_pl_mtp = text.count(OLD_PARAM_LOAD_MTP)
            if n_pl == 1:
                text = text.replace(OLD_PARAM_LOAD, NEW_PARAM_LOAD, 1)
                print(f"{target.name}: patched param-load fallback")
                changed = True
            elif n_pl_mtp == 1:
                text = text.replace(OLD_PARAM_LOAD_MTP, NEW_PARAM_LOAD_MTP, 1)
                print(f"{target.name}: patched param-load-mtp fallback")
                changed = True
            else:
                print(
                    f"{target.name}: param-load anchor count {n_pl}/{n_pl_mtp} != 1",
                    file=sys.stderr,
                )
                continue
        else:
            print(f"{target.name}: param-load already patched")
        if changed:
            target.write_text(text)
            for pyc in target.parent.glob("__pycache__/*"):
                pyc.unlink(missing_ok=True)
        patched += 1
    return 0 if patched else 1


if __name__ == "__main__":
    sys.exit(main())
