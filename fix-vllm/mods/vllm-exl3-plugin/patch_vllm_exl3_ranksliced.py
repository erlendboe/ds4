#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Patch the installed vllm_exl3/exl3.py to add rank-sliced weight-name
normalization (normalize_rank_sliced_weight_name) plus the sidecar reader.

This mirrors the behaviour that the vllm-servetest:mods image ships: the
`main` branch of vllm-exl3 lacks the method, so DeepSeek-V4 EXL3 checkpoints
that store per-TP-rank payloads as ``*.rank<N>.<field>`` never map onto the
routed-expert params (w2_mcg / w13_trellis ...), leaving the codebook markers
zero and tripping the "no codebook marker" guard.

Idempotent: if the method is already present, does nothing.

Usage: patch_vllm_exl3_ranksliced.py [path/to/exl3.py]
"""

import os
import sys

if len(sys.argv) > 1:
    EXL3_PATH = sys.argv[1]
else:
    try:
        import vllm_exl3
        EXL3_PATH = os.path.join(os.path.dirname(vllm_exl3.__file__), "exl3.py")
    except Exception:
        EXL3_PATH = os.path.join(os.getcwd(), "exl3.py")

if not os.path.isfile(EXL3_PATH):
    print("patch_vllm_exl3_ranksliced: ERROR: exl3.py not found", file=sys.stderr)
    sys.exit(1)

src = open(EXL3_PATH).read()

if "normalize_rank_sliced_weight_name" in src:
    print("patch_vllm_exl3_ranksliced: already patched - skipping")
    sys.exit(0)

# --- 1. Add the rank-sliced regex at module level (after `import re`) -------
regex_block = (
    'import re\n'
    '\n'
    '_RANK_SLICED_WEIGHT_RE = re.compile(\n'
    '    r"^(?P<prefix>.+)\\.rank(?P<rank>\\d+)\\.(?P<field>trellis|suh|svh|mcg|mul1)$"\n'
    ')\n'
)
assert "import re\n" in src, "module-level `import re` anchor not found"
src = src.replace("import re\n", regex_block, 1)

# --- 2. Add the sidecar rank_sliced reader after _read_sidecar_tensor_storage
sidecar_reader = '''
def _read_sidecar_rank_sliced() -> Any:
    """The rank_sliced metadata from the pack's sidecar quantization_config.json."""
    env = os.environ.get("VLLM_EXL3_MODEL_DIR", "")
    if not env:
        return None
    path = os.path.join(env, "quantization_config.json")
    try:
        if not os.path.isfile(path):
            return None
        with open(path) as f:
            data = json.load(f)
    except Exception:
        return None
    rs = data.get("rank_sliced")
    return rs if isinstance(rs, dict) and rs else None


'''
anchor_sidecar = "def _read_sidecar_tensor_storage() -> Any:"
assert anchor_sidecar in src, "sidecar tensor_storage anchor not found"
src = src.replace(anchor_sidecar, sidecar_reader + anchor_sidecar, 1)

# --- 3. Add rank_sliced_metadata to Exl3Config.__init__ ---------------------
init_anchor = "        self.raw_config = dict(kwargs)"
assert init_anchor in src, "raw_config anchor not found"
init_rank = (
    "        raw_rank_sliced = kwargs.get(\"rank_sliced\")\n"
    "        self.rank_sliced_metadata = dict(raw_rank_sliced) if raw_rank_sliced else None\n"
)
src = src.replace(init_anchor, init_rank + init_anchor, 1)

# --- 4. Add normalize_rank_sliced_weight_name before _mtp_expert_method -----
norm_method = '''
    def normalize_rank_sliced_weight_name(self, name: str) -> str | None:
        """Drop non-local TP payloads and remove the serialized rank segment."""
        if self.rank_sliced_metadata is None:
            return name
        match = _RANK_SLICED_WEIGHT_RE.match(name)
        if match is None:
            return name
        from vllm.distributed import get_tensor_model_parallel_rank
        if int(match.group("rank")) != get_tensor_model_parallel_rank():
            return None
        return f"{match.group("prefix")}.{match.group("field")}"

'''
anchor_mtp = "    def _mtp_expert_method(self, layer, prefix):"
assert anchor_mtp in src, "_mtp_expert_method anchor not found"
src = src.replace(anchor_mtp, norm_method + anchor_mtp, 1)

# --- 5. Add the sidecar fallback in from_config -----------------------------
post_anchor = "        # __init__ swallows unknown kwargs; stash the delegation dict explicitly."
assert post_anchor in src, "from_config post-cls anchor not found"
fc_fallback = (
    "        # rank_sliced metadata often lives only in the sidecar\n"
    "        # quantization_config.json (the embedded card omits it); fall back to\n"
    "        # that file so TP-rank slicing / marker normalization works.\n"
    "        if inst.rank_sliced_metadata is None:\n"
    "            rs = _read_sidecar_rank_sliced()\n"
    "            if rs:\n"
    "                inst.rank_sliced_metadata = dict(rs)\n"
)
src = src.replace(post_anchor, fc_fallback + post_anchor, 1)

# --- 6. Prescan must find rank-sliced trellis keys --------------------------
# The arena prescan looks for `layers.N.ffn.experts.E.<proj>.trellis`, but
# TP-coalesced packs store `...<proj>.rank<r>.trellis`. Without a match the
# prescan returns None, so no arena plan is built and every trellis load falls
# back to slow host staging (the "EXL3 trellis staging fallback" spam).
prescan_anchor = (
    "            shard = None\n"
    "            for _p in prefixes:\n"
    "                for raw_prefix in raw_prefixes:\n"
    "                    for ckpt_name in ckpt_cands:\n"
    "                        key = f\"{raw_prefix}{_p}{global_e}.{ckpt_name}.trellis\"\n"
    "                        shard = weight_map.get(key)\n"
    "                        if shard is not None:\n"
    "                            break\n"
    "                    if shard is not None:\n"
    "                        break\n"
    "                if shard is not None:\n"
    "                    break\n"
    "            if shard is None:\n"
    "                return None  # incomplete map; fall back to stage-pack\n"
)
assert prescan_anchor in src, "prescan key-lookup anchor not found"
prescan_fix = (
    "            shard = None\n"
    "            for _p in prefixes:\n"
    "                for raw_prefix in raw_prefixes:\n"
    "                    for ckpt_name in ckpt_cands:\n"
    "                        key = f\"{raw_prefix}{_p}{global_e}.{ckpt_name}.trellis\"\n"
    "                        shard = weight_map.get(key)\n"
    "                        if shard is not None:\n"
    "                            break\n"
    "                        # Rank-sliced (TP-coalesced) packs store per-rank payloads\n"
    "                        # as `*.rank<N>.trellis`; try the local rank segment so the\n"
    "                        # arena prescan can find the shapes and enable direct-fill.\n"
    "                        for _r in range(0, 8):\n"
    "                            key = f\"{raw_prefix}{_p}{global_e}.{ckpt_name}.rank{_r}.trellis\"\n"
    "                            shard = weight_map.get(key)\n"
    "                            if shard is not None:\n"
    "                                break\n"
    "                        if shard is not None:\n"
    "                            break\n"
    "                    if shard is not None:\n"
    "                        break\n"
    "                if shard is not None:\n"
    "                    break\n"
    "            if shard is None:\n"
    "                return None  # incomplete map; fall back to stage-pack\n"
)
src = src.replace(prescan_anchor, prescan_fix, 1)

open(EXL3_PATH, "w").write(src)
print(f"patch_vllm_exl3_ranksliced: patched {EXL3_PATH}")
