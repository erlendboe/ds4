import sys
sys.path.insert(0, "/mods")
import torch
torch.cuda.set_device(0)
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.benchmarks.lib.utils import default_vllm_config
init_distributed_environment(world_size=1, rank=0, distributed_init_method='env://', backend='nccl')
with default_vllm_config():
    initialize_model_parallel(tensor_model_parallel_size=1)
from vllm.v1.worker.workspace import init_workspace_manager
init_workspace_manager(device=torch.device("cuda"))
from safetensors import safe_open
import exl3
from exl3 import Exl3MoEMethod, Exl3MoEParameter, _patch_b12x_mcg_k2, _load_b12x_fused_moe, _load_b12x_moe_backend
_patch_b12x_mcg_k2()
fused_moe = _load_b12x_fused_moe()
B12xExperts, MoEPrepareAndFinalizeNoDPEPModular, FusedMoEKernel = _load_b12x_moe_backend()

p = '/models/tp1/exl3-layer-002-tp1-rank0.safetensors'
E = 64; hidden_size = 4096; intermediate_size = 2048; bits = 2
hidden_tiles = hidden_size // 16; I_tiles = intermediate_size // 16
with safe_open(p, framework='pt') as h:
    w13 = torch.empty((2, E, hidden_tiles, I_tiles, 16*bits), dtype=torch.int16, device='cuda')
    w2 = torch.empty((E, I_tiles, hidden_tiles, 16*bits), dtype=torch.int16, device='cuda')
    gate_suh = torch.empty((E, hidden_size), dtype=torch.float16, device='cuda')
    up_suh = torch.empty((E, hidden_size), dtype=torch.float16, device='cuda')
    gate_svh = torch.empty((E, intermediate_size), dtype=torch.float16, device='cuda')
    up_svh = torch.empty((E, intermediate_size), dtype=torch.float16, device='cuda')
    down_suh = torch.empty((E, intermediate_size), dtype=torch.float16, device='cuda')
    down_svh = torch.empty((E, hidden_size), dtype=torch.float16, device='cuda')
    for e in range(E):
        w13[0,e] = h.get_tensor(f'layers.2.ffn.experts.{e}.w1.rank0.trellis')
        w13[1,e] = h.get_tensor(f'layers.2.ffn.experts.{e}.w3.rank0.trellis')
        w2[e] = h.get_tensor(f'layers.2.ffn.experts.{e}.w2.rank0.trellis')
        gate_suh[e] = h.get_tensor(f'layers.2.ffn.experts.{e}.w1.rank0.suh')
        up_suh[e] = h.get_tensor(f'layers.2.ffn.experts.{e}.w3.rank0.suh')
        gate_svh[e] = h.get_tensor(f'layers.2.ffn.experts.{e}.w1.rank0.svh')
        up_svh[e] = h.get_tensor(f'layers.2.ffn.experts.{e}.w3.rank0.svh')
        down_suh[e] = h.get_tensor(f'layers.2.ffn.experts.{e}.w2.rank0.suh')
        down_svh[e] = h.get_tensor(f'layers.2.ffn.experts.{e}.w2.rank0.svh')

def make_param(name, backing, tensors):
    p = Exl3MoEParameter(weight_loader=None, num_experts=E, shard_ids=('w1','w3') if 'w13' in name else ('w2',), preallocate=True)
    p.exl3_backing = backing
    p.exl3_tensors = tensors
    return p

w13_trellis_backing = w13
w13_trellis_tensors = {(e, 'w1'): w13[0,e] for e in range(E)}
w13_trellis_tensors.update({(e, 'w3'): w13[1,e] for e in range(E)})
w13_suh_backing = torch.stack((gate_suh, up_suh), dim=0)
w13_suh_tensors = {(e, 'w1'): w13_suh_backing[0,e] for e in range(E)}
w13_suh_tensors.update({(e, 'w3'): w13_suh_backing[1,e] for e in range(E)})
w13_svh_backing = torch.stack((gate_svh, up_svh), dim=0)
w13_svh_tensors = {(e, 'w1'): w13_svh_backing[0,e] for e in range(E)}
w13_svh_tensors.update({(e, 'w3'): w13_svh_backing[1,e] for e in range(E)})
w2_trellis_backing = w2
w2_trellis_tensors = {(e, 'w2'): w2[e] for e in range(E)}
w2_suh_backing = down_suh
w2_suh_tensors = {(e, 'w2'): down_suh[e] for e in range(E)}
w2_svh_backing = down_svh
w2_svh_tensors = {(e, 'w2'): down_svh[e] for e in range(E)}
w13_mcg_backing = torch.zeros((E,), dtype=torch.int32, device='cuda')
w13_mcg_tensors = {(e, 'w1'): torch.tensor(-877912083, dtype=torch.int32, device='cuda') for e in range(E)}
w13_mcg_tensors.update({(e, 'w3'): torch.tensor(-877912083, dtype=torch.int32, device='cuda') for e in range(E)})
w2_mcg_backing = torch.zeros((E,), dtype=torch.int32, device='cuda')
w2_mcg_tensors = {(e, 'w2'): torch.tensor(-877912083, dtype=torch.int32, device='cuda') for e in range(E)}

class MockLayer:
    def __init__(self):
        self.local_num_experts = E; self.global_num_experts = E
        self.exl3_hidden_size = hidden_size
        self.exl3_intermediate_size_per_partition = intermediate_size
        self.exl3_params_dtype = torch.bfloat16
        self.exl3_layer_bitrates = (bits,)
        self.exl3_mixed_bitrate = False
        self.w13_trellis = make_param('w13_trellis', w13_trellis_backing, w13_trellis_tensors)
        self.w2_trellis = make_param('w2_trellis', w2_trellis_backing, w2_trellis_tensors)
        self.w13_suh = make_param('w13_suh', w13_suh_backing, w13_suh_tensors)
        self.w13_svh = make_param('w13_svh', w13_svh_backing, w13_svh_tensors)
        self.w2_suh = make_param('w2_suh', w2_suh_backing, w2_suh_tensors)
        self.w2_svh = make_param('w2_svh', w2_svh_backing, w2_svh_tensors)
        self.w13_mcg = make_param('w13_mcg', w13_mcg_backing, w13_mcg_tensors)
        self.w2_mcg = make_param('w2_mcg', w2_mcg_backing, w2_mcg_tensors)
        self.activation = exl3.MoEActivation.SILU
        self.apply_router_weight_on_input = False
        self.expert_map = None
        self.layer_name = 'mock.layer.2'

layer = MockLayer()
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig, FusedMoEQuantConfig, FusedMoEQuantDesc,
    FusedMoEParallelConfig, MoEActivation, RoutingMethodType,
)
parallel = FusedMoEParallelConfig(tp_size=1, pcp_size=1, dp_size=1, ep_size=1, tp_rank=0, pcp_rank=0, dp_rank=0, ep_rank=0, sp_size=1, use_ep=False, all2all_backend='none', enable_eplb=False)
moe_config = FusedMoEConfig(num_experts=E, experts_per_token=8, hidden_dim=hidden_size, intermediate_size=intermediate_size, num_local_experts=E, num_logical_experts=E, activation=MoEActivation.SILU, device='cuda', routing_method=RoutingMethodType.Default, moe_parallel_config=parallel, in_dtype=torch.bfloat16, swiglu_limit=10.0)
method = Exl3MoEMethod.__new__(Exl3MoEMethod)
method.moe = moe_config
method.moe_quant_config = None
method.moe_kernel = None
from exl3 import Exl3Config
qc = Exl3Config.__new__(Exl3Config)
qc.rank_sliced_metadata = {'tp': 1, 'experts_per_layer': E}
method.quant_config = qc

def gpu_mem():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / 1024**3

m0 = gpu_mem()
method._prepare_rank_sliced_weights(layer)
torch.cuda.synchronize()
m1 = gpu_mem()
print(f"GPU mem before prepare: {m0:.2f} GiB")
print(f"GPU mem after prepare:  {m1:.2f} GiB")
print(f"delta: {m1-m0:.2f} GiB")
print("prepared type:", type(layer.exl3_trellis_weights).__name__)
print("_impl:", type(layer.exl3_trellis_weights._impl).__name__)
