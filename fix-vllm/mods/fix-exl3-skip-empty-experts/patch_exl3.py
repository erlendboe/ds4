#!/usr/bin/env python3
"""Skip empty MoE experts in EXL3 process_weights_after_loading.

Draft models (e.g. DSpark k96) ship MTP layers whose routed experts are
mostly empty: the checkpoint only carries weights for a handful of experts
(e.g. experts 92-95) plus zero-size routed_experts placeholders. The EXL3
create_weights allocates one trellis slot per logical expert, so most slots
stay empty and process_weights_after_loading raises

  "EXL3 mixed-K load incomplete for local expert 0: gate=(0,) up=(0,) down=(0,)"

Skip empty expert slots instead of failing so the loaded experts are built.
"""
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/usr/local/lib/python3.12/dist-packages")

OLD = (
    "            if (ut.numel() == 0 or dt.numel() == 0) or (\n"
    "                not gateless and gt.numel() == 0\n"
    "            ):\n"
    "                raise RuntimeError(\n"
    "                    f\"EXL3 mixed-K load incomplete for local expert {e}: \"\n"
    "                    f\"gate={tuple(gt.shape)} up={tuple(ut.shape)} down={tuple(dt.shape)}\"\n"
    "                )\n"
)
NEW = (
    "            if (ut.numel() == 0 or dt.numel() == 0) or (\n"
    "                not gateless and gt.numel() == 0\n"
    "            ):\n"
    "                # Empty expert slot (draft MTP layers): skip, the\n"
    "                # loaded experts are built below.\n"
    "                continue\n"
)


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    target = root / "vllm_exl3" / "exl3.py"
    if not target.exists():
        print(f"{target} not found - skipping", file=sys.stderr)
        return 1
    text = target.read_text()
    if NEW in text:
        print(f"{target.name}: already patched")
        return 0
    n = text.count(OLD)
    if n != 1:
        print(f"{target.name}: anchor count {n} != 1", file=sys.stderr)
        return 1
    text = text.replace(OLD, NEW, 1)
    target.write_text(text)
    for pyc in target.parent.glob("__pycache__/*"):
        pyc.unlink(missing_ok=True)
    print(f"{target.name}: patched skip-empty-experts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
