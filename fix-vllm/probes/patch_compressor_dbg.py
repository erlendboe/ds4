p = "/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/compressor.py"
s = open(p).read()
old = """        compress_norm_rope_store_fn(
            state_cache=state_cache,"""
new = """        print(
            f"[compressor-dbg] num_actual={num_actual} "
            f"state_cache={tuple(state_cache.shape)} "
            f"slot_mapping={tuple(slot_mapping.shape)} "
            f"block_table={tuple(block_table.shape)} "
            f"block_size={block_size} state_width={state_width} "
            f"head_dim={self.head_dim} compress_ratio={self.compress_ratio} "
            f"overlap={self.overlap}", flush=True
        )
        compress_norm_rope_store_fn(
            state_cache=state_cache,"""
assert old in s, "old not found"
open(p, "w").write(s.replace(old, new, 1))
print("patched compressor.py dbg")
