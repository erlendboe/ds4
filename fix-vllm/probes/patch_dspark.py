p = "/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/dspark.py"
s = open(p).read()
old = "param.weight_loader(param, loaded_weight, loaded_weight.shard_id)"
new = "param.weight_loader(param, loaded_weight, getattr(loaded_weight, 'shard_id', None))"
assert old in s, "old not found"
open(p, "w").write(s.replace(old, new, 1))
print("patched dspark.py shard_id")
