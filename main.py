import argparse
import pandas as pd
import numpy as np
import os
import shutil
from datetime import datetime
from tqdm import tqdm
from src.gflowtune.config import ExperimentConfig, SearchSpaceConfig
from src.gflowtune.environment import SearchSpace, ConstraintValidator
from src.gflowtune.kernel import TritonOracle
from src.gflowtune.proxy import ProxyModel
from src.gflowtune.gflownet import GFlowNetPolicy
from src.gflowtune.trainer import GFlowTrainer
from src.gflowtune.utils import set_seed, print_gpu_status

def verify_buffer_compatibility(buffer_path, param_names):
    """
    Checks if the existing CSV has the correct columns for the new search space.
    If not, archives the old file and returns None (forcing a fresh start).
    """
    if not os.path.exists(buffer_path):
        return None
    
    try:
        df = pd.read_csv(buffer_path)
        # Check if all new parameters exist in the CSV
        missing_cols = [col for col in param_names if col not in df.columns]
        
        if missing_cols:
            print(f"   ⚠️  Schema Mismatch! Old buffer is missing: {missing_cols}")
            print(f"   ⚠️  The search space changed. Archiving old buffer...")
            
            # Archive old file
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_path = f"{buffer_path}.{timestamp}.bak"
            shutil.move(buffer_path, archive_path)
            print(f"   📦 Archived to: {archive_path}")
            return None
            
        return df
    except Exception as e:
        print(f"   ⚠️  Error reading buffer: {e}. Starting fresh.")
        return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--output", type=str, default=None) 
    args = parser.parse_args()

    # 1. Setup
    print(f"🚀 Starting GFlowTune on {os.uname().nodename}")
    
    exp_config = ExperimentConfig(debug_mode=args.debug)
    if args.output:
        exp_config.output_dir = args.output
    os.makedirs(exp_config.output_dir, exist_ok=True)
    print(f"   📂 Storage: {exp_config.output_dir}")

    set_seed(exp_config.seed)
    print_gpu_status()
    
    ss_config = SearchSpaceConfig()
    search_space = SearchSpace(ss_config)
    validator = ConstraintValidator()
    
    # Initialize Oracle
    # NOTE: On CPU-only machines, this will run in mock mode
    oracle = TritonOracle(M=exp_config.M, N=exp_config.N, K=exp_config.K)
    
    print(f"   Search Space Size: {search_space.get_total_size():,}")
    print(f"   Parameters: {search_space.param_names}")

    if args.debug:
        print("   ⚠️ DEBUG MODE ENABLED")
        exp_config.n_rounds = 2
        exp_config.samples_per_round = 5
        exp_config.gfn_epochs_per_round = 10

    # 2. Components
    proxy = ProxyModel()
    policy = GFlowNetPolicy(search_space)
    trainer = GFlowTrainer(policy, search_space, exp_config)
    
    # 3. Replay Buffer Management
    buffer_path = os.path.join(exp_config.output_dir, "replay_buffer.csv")
    replay_buffer = verify_buffer_compatibility(buffer_path, search_space.param_names)
    
    if replay_buffer is None:
        print("   🆕 Initializing new Replay Buffer...")
        initial_data = []
        attempts = 0
        target_init = 10 if args.debug else 50
        
        pbar = tqdm(total=target_init, desc="   Warmup Sampling")
        while len(initial_data) < target_init:
            # Random sampling
            idxs = [np.random.randint(0, s) for s in search_space.param_sizes]
            cfg = search_space.index_to_config(idxs)
            
            if validator.validate(cfg):
                res = oracle.benchmark(cfg)
                row = cfg.to_dict()
                row.update(res)
                initial_data.append(row)
                pbar.update(1)
            
            attempts += 1
            if attempts > 5000: break
        pbar.close()
        
        replay_buffer = pd.DataFrame(initial_data)
        replay_buffer.to_csv(buffer_path, index=False)
    else:
        print(f"   🔄 Loaded existing buffer: {len(replay_buffer)} samples")

    # 4. Active Learning Loop
    for r in range(exp_config.n_rounds):
        print(f"\n=== Round {r+1}/{exp_config.n_rounds} ===")
        
        print("   Updating Proxy...")
        proxy.fit(replay_buffer, epochs=exp_config.proxy_epochs_per_round)
        
        print("   Training GFlowNet...")
        pbar = tqdm(range(exp_config.gfn_epochs_per_round), desc="   GFN Training")
        for _ in pbar:
            loss, reward = trainer.train_step(proxy)
            pbar.set_description(f"L={loss:.4f} R={reward:.4f}")
            
        print("   Sampling Candidates...")
        candidates = trainer.sample(n_samples=exp_config.samples_per_round * 2)
        
        print("   Benchmarking (Oracle)...")
        new_rows = []
        for cfg in candidates:
            if len(new_rows) >= exp_config.samples_per_round: break
            
            if validator.validate(cfg):
                res = oracle.benchmark(cfg)
                if res['success']:
                    row = cfg.to_dict()
                    row.update(res)
                    new_rows.append(row)
        
        if new_rows:
            new_df = pd.DataFrame(new_rows)
            replay_buffer = pd.concat([replay_buffer, new_df], ignore_index=True)
            
            # Print best
            best_lat = replay_buffer['latency'].min()
            print(f"   ✅ Best Latency so far: {best_lat:.4f} ms")
            
            # Save Checkpoint
            replay_buffer.to_csv(buffer_path, index=False)

if __name__ == "__main__":
    main()