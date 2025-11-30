import pytest
import torch
import pandas as pd
import numpy as np
import logging

# Adjust imports to match your project structure
# Assuming running from root directory
from src.gflowtune.config import SearchSpaceConfig
from src.gflowtune.environment import SearchSpace, ConstraintValidator, KernelConfig
from src.gflowtune.kernel import TritonOracle
from src.gflowtune.proxy import ProxyModel

# Setup logging so you can see what's happening
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_search_space():
    print("Testing Search Space...", end=" ")
    cfg = SearchSpaceConfig()
    space = SearchSpace(cfg)
    
    # Check if space is populated
    assert space.get_total_size() > 100
    
    # Test index conversion
    # Create an index list of 0s with length equal to number of params
    idxs = [0] * len(space.param_sizes) 
    kernel_cfg = space.index_to_config(idxs)
    
    # Verify mapping
    assert kernel_cfg.BLOCK_M == cfg.BLOCK_M[0]
    print("✅ Passed")

def test_constraints():
    print("Testing Constraints...", end=" ")
    validator = ConstraintValidator()
    
    # 1. Test a valid config (standard small tile)
    valid_cfg = KernelConfig(BLOCK_M=32, BLOCK_N=32, BLOCK_K=32, 
                             num_warps=4, num_stages=2, split_k=1, group_size_m=1)
    if not validator.validate(valid_cfg):
        print(f"\n❌ Valid config was rejected: {valid_cfg}")
        raise AssertionError("Valid config rejected")

    # 2. Test an invalid config (Too many threads)
    # 64 warps * 32 threads = 2048 threads (Max is usually 1024)
    invalid_cfg = KernelConfig(BLOCK_M=32, BLOCK_N=32, BLOCK_K=32, 
                               num_warps=64, num_stages=2, split_k=1, group_size_m=1)
    if validator.validate(invalid_cfg):
        print(f"\n❌ Invalid config was accepted: {invalid_cfg}")
        raise AssertionError("Invalid config accepted")
        
    print("✅ Passed")

def test_oracle_api():
    print("Testing Oracle API (Fixing 'float' error)...", end=" ")
    # Initialize without arguments (matches your new kernel.py)
    oracle = TritonOracle()
    
    # Force CPU mode for testing if no GPU is available to prevent crash
    if not torch.cuda.is_available():
        oracle.device = torch.device('cpu')

    cfg = KernelConfig(BLOCK_M=32, BLOCK_N=32, BLOCK_K=32, 
                       num_warps=4, num_stages=2, split_k=1, group_size_m=1)
    
    # API CHECK: benchmark now requires M, N, K
    # This is where the "float is not subscriptable" error was happening
    res = oracle.benchmark(cfg, M=128, N=128, K=128)
    
    assert 'latency' in res, "Result missing latency"
    assert 'success' in res, "Result missing success flag"
    
    if not torch.cuda.is_available():
        assert res['latency'] == 100.0
        
    print("✅ Passed")

def test_proxy_training():
    print("Testing Proxy Model Training...", end=" ")
    # Use CPU to keep test fast/compatible
    proxy = ProxyModel(device='cpu')
    
    # Generate dummy data matching schema
    data = []
    for _ in range(10):
        data.append({
            'M': 128, 'N': 128, 'K': 128,
            'BLOCK_M': 32, 'BLOCK_N': 32, 'BLOCK_K': 32,
            'num_warps': 4, 'num_stages': 2, 'split_k': 1, 'group_size_m': 1,
            'latency': float(np.random.uniform(10, 100)),
            'memory': 50.0,
            'success': True
        })
    df = pd.DataFrame(data)
    
    # Test Fit (Should run without error)
    proxy.fit(df, epochs=1)
    assert proxy.is_fitted, "Proxy did not mark itself as fitted"
    
    # Test Predict
    config_t = torch.randn(5, 7) # 7 kernel params
    context_t = torch.randn(5, 3) # 3 context params
    preds = proxy.predict_tensor(config_t, context_t)
    
    assert preds.shape == (5, 2), f"Prediction shape mismatch: {preds.shape}"
    print("✅ Passed")

if __name__ == "__main__":
    print("========================================")
    print("   Running Component Tests Manually")
    print("========================================")
    
    try:
        test_search_space()
        test_constraints()
        test_oracle_api()
        test_proxy_training()
        print("\n🎉 ALL TESTS PASSED! You are ready to run main.py.")
    except Exception as e:
        print(f"\n\n💥 TEST FAILED: {e}")
        import traceback
        traceback.print_exc()