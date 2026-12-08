#!/usr/bin/env python3
"""Initialize EXL3 MoE codebook markers so empty experts pass the check.

Draft models (e.g. DSpark k96) ship MTP layers whose routed experts have no
weights: the checkpoint only carries zero-size w13/w2_weight_scale
placeholders hol, so the EXL3 w13_mcg / w2_mcg codebook markers are never
loaded and stay 0. process_weights_after_loading then raises
"EXL3 w2: an expert tensor has no codebook marker (mcg or mul1 never loaded)".

Initialize the mcg markers with MCG_MARKER_SIGNED_INT32 at create_weights so
every expert carries one marker; real checkpoints overwrite them on load.
"""
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/usr/local/lib/python3.12/dist-packages")

OLD_MCG = (
    "        w13_mcg = Parameter(\n"
    "            torch.zeros(num_experts, 2, 1, dtype=torch.int32),\n"
    "            requires_grad=False,\n"
    "        )\n"
)
NEW_MCG = (
    "        w13_mcg = Parameter(\n"
    "            torch.full((num_experts, 2, 1), MCG_MARKER_SIGNED_INT32, dtype=torch.int32),\n"
    "            requires_grad=False,\n"
    "        )\n"
)

OLD_W2_MCG = (
    "        w2_mcg = Parameter(\n"
    "            torch.zeros(num_experts, 1, dtype=torch.int32),\n"
    "            requires_grad=False,\n"
    "        )\n"
)
NEW_W2_MCG = (
    "        w2_mcg = Parameter(\n"
    "            torch.full((num_experts, 1), MCG_MARKER_SIGNED_INT32, dtype=torch.int32),\n"
    "            requires_grad=False,\n"
    "        )\n"
)


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    target = root / "vllm_exl3" / "exl3.py"
    if not target.exists():
        print(f"{target} not found - skipping", file=sys.stderr)
        return 1
    text = target.read_text()
    changed = False
    if NEW_MCG not in text:
        n_mcg = text.count(OLD_MCG)
        if n_mcg != 1:
            print(f"{target.name}: w13_mcg anchor count {n_mcg} != 1", file=sys.stderr)
            return 1
        text = text.replace(OLD_MCG, NEW_MCG, 1)
        print(f"{target.name}: patched w13_mcg init")
        changed = True
    else:
        print(f"{target.name}: w13_mcg already patched")
    if NEW_W2_MCG not in text:
        n_w2 = text.count(OLD_W2_MCG)
        if n_w2 != 1:
            print(f"{target.name}: w2_mcg anchor count {n_w2} != 1", file=sys.stderr)
            return 1
        text = text.replace(OLD_W2_MCG, NEW_W2_MCG, 1)
        print(f"{target.name}: patched w2_mcg init")
        changed = True
    else:
        print(f"{target.name}: w2_mcg already patched")
    if changed:
        target.write_text(text)
        for pyc in target.parent.glob("__pycache__/*"):
            pyc.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
