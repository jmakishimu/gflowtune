from dataclasses import dataclass, field
from typing import List
import os
from pathlib import Path

@dataclass
class SearchSpaceConfig:
    # 1. Block Sizes (Matrix Tiling)
    BLOCK_M: List[int] = field(default_factory=lambda: [16, 32, 64, 128, 256])
    BLOCK_N: List[int] = field(default_factory=lambda: [16, 32, 64, 128, 256])
    BLOCK_K: List[int] = field(default_factory=lambda: [32, 64, 128, 256]) 
    
    # 2. Parallelism Control
    num_warps: List[int] = field(default_factory=lambda: [2, 4, 8, 16]) 
    num_stages: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])
    
    # 3. Advanced Optimizations (The "Scientific" expansion)
    # Split-K: Critical for long-context decoding or small batch sizes
    split_k: List[int] = field(default_factory=lambda: [1, 2, 4, 8])
    # Group Size (Swizzle): Improves L2 Cache hit rate by grouping memory accesses
    group_size_m: List[int] = field(default_factory=lambda: [1, 8, 16, 32])

@dataclass
class ExperimentConfig:
    debug_mode: bool = False
    seed: int = 42
    output_dir: str = str(Path("/mnt/d/research/gflowtune_repo/data"))
    
    # Active Learning
    n_rounds: int = 15          
    samples_per_round: int = 50 
    gfn_epochs_per_round: int = 200
    proxy_epochs_per_round: int = 100
    
    # GFlowNet
    lr_policy: float = 1e-3
    lr_z: float = 1e-2
    hidden_dim: int = 512       
    num_layers: int = 4
    beta: float = 32.0
    
    # Workload
    M: int = 4096
    N: int = 4096
    K: int = 4096

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)