import torch
import numpy as np
from dataclasses import dataclass, asdict
from typing import List
from .config import SearchSpaceConfig

@dataclass(frozen=True)
class KernelConfig:
    BLOCK_M: int
    BLOCK_N: int
    BLOCK_K: int
    num_warps: int
    num_stages: int
    split_k: int
    group_size_m: int

    def to_dict(self):
        return asdict(self)

class SearchSpace:
    def __init__(self, config: SearchSpaceConfig):
        self.params = {
            'BLOCK_M': config.BLOCK_M,
            'BLOCK_N': config.BLOCK_N,
            'BLOCK_K': config.BLOCK_K,
            'num_warps': config.num_warps,
            'num_stages': config.num_stages,
            'split_k': config.split_k,
            'group_size_m': config.group_size_m
        }
        self.param_names = list(self.params.keys())
        self.param_sizes = [len(opts) for opts in self.params.values()]
        self.lookup_tables = None 

    def get_total_size(self):
        return np.prod(self.param_sizes)

    def to_gpu_lookup(self, device):
        """Creates lookup tensors for fast GPU batch decoding."""
        self.lookup_tables = []
        for name in self.param_names:
            t = torch.tensor(self.params[name], dtype=torch.float32, device=device)
            self.lookup_tables.append(t)

    def decode_tensor_batch(self, indices_batch: torch.Tensor):
        if self.lookup_tables is None:
            self.to_gpu_lookup(indices_batch.device)
            
        decoded_parts = []
        for i in range(len(self.param_names)):
            vals = self.lookup_tables[i][indices_batch[:, i].long()]
            decoded_parts.append(vals.unsqueeze(1))
        return torch.cat(decoded_parts, dim=1)

    def index_to_config(self, indices: List[int]) -> KernelConfig:
        return KernelConfig(
            BLOCK_M=self.params['BLOCK_M'][indices[0]],
            BLOCK_N=self.params['BLOCK_N'][indices[1]],
            BLOCK_K=self.params['BLOCK_K'][indices[2]],
            num_warps=self.params['num_warps'][indices[3]],
            num_stages=self.params['num_stages'][indices[4]],
            split_k=self.params['split_k'][indices[5]],
            group_size_m=self.params['group_size_m'][indices[6]]
        )

class ConstraintValidator:
    def __init__(self, device_idx: int = 0):
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(device_idx)
            self.name = props.name
            
            if hasattr(props, 'shared_memory_per_block'):
                 self.max_shared_mem = props.shared_memory_per_block
            elif hasattr(props, 'max_shared_memory_per_block'):
                 self.max_shared_mem = props.max_shared_memory_per_block
            else:
                self.max_shared_mem = 64 * 1024 
            
            self.max_threads_per_block = getattr(props, 'max_threads_per_block', 1024)
        else:
            self.max_shared_mem = 64 * 1024
            self.max_threads_per_block = 1024
            self.name = "CPU"

    def validate(self, cfg: KernelConfig) -> bool:
        total_threads = cfg.num_warps * 32
        if total_threads > self.max_threads_per_block: return False

        bytes_per_elem = 2 
        sram_usage = (cfg.BLOCK_M * cfg.BLOCK_K + cfg.BLOCK_N * cfg.BLOCK_K) * bytes_per_elem * cfg.num_stages
        
        if sram_usage + 4096 > self.max_shared_mem: return False
        
        if cfg.BLOCK_M % 32 != 0 or cfg.BLOCK_N % 32 != 0: return False
        
        # Split-K constraint (avoid tiny tiles with high split)
        if cfg.split_k > 1 and cfg.BLOCK_K < 64: return False
             
        return True