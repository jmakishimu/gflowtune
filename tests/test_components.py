import pytest
from src.gflowtune.config import SearchSpaceConfig
from src.gflowtune.environment import SearchSpace, ConstraintValidator
from src.gflowtune.kernel import TritonOracle

def test_search_space():
    cfg = SearchSpaceConfig()
    space = SearchSpace(cfg)
    assert space.get_total_size() > 100
    
    # Test random index conversion
    idxs = [0, 0, 0, 0, 0]
    kernel_cfg = space.index_to_config(idxs)
    assert kernel_cfg.BLOCK_M == cfg.BLOCK_M[0]

def test_constraints():
    validator = ConstraintValidator()
    cfg = SearchSpaceConfig()
    space = SearchSpace(cfg)
    
    # Create an obviously massive config
    bad_cfg = space.index_to_config([4, 4, 2, 2, 4]) # Max values roughly
    # Modify manually to break constraints
    # (Unit testing logic depends on ConstraintValidator details)
    pass

def test_oracle():
    # Only run if cuda available or mock it
    oracle = TritonOracle(M=128, N=128, K=128)
    cfg = SearchSpace(SearchSpaceConfig()).index_to_config([0,0,0,0,0])
    res = oracle.benchmark(cfg)
    assert 'latency' in res