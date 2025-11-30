import torch
import numpy as np
import random

def set_seed(seed: int = 42):
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def get_gpu_memory_info():
    """Returns (free_mem_mb, total_mem_mb) for device 0."""
    if not torch.cuda.is_available():
        return 0, 0
    
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(0)
    return free / (1024**2), total / (1024**2)

def print_gpu_status():
    if torch.cuda.is_available():
        free, total = get_gpu_memory_info()
        print(f"   [GPU] {torch.cuda.get_device_name(0)}")
        print(f"   [MEM] Free: {free:.0f}MB / Total: {total:.0f}MB")
    else:
        print("   [GPU] Not available (Running on CPU)")