import argparse
import pandas as pd
import numpy as np
import os
import shutil
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from tqdm import tqdm
from src.gflowtune.config import ExperimentConfig, SearchSpaceConfig
from src.gflowtune.environment import SearchSpace, ConstraintValidator
from src.gflowtune.kernel import TritonOracle
from src.gflowtune.proxy import ProxyModel
from src.gflowtune.gflownet import GFlowNetPolicy
from src.gflowtune.trainer import GFlowTrainer
from src.gflowtune.utils import set_seed, print_gpu_status

def plot_pareto(df, title, filename):
    """Generates a Pareto frontier plot of Latency vs Memory."""
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # Filter insane outliers for cleaner plots
    if len(df) > 0:
        quantile_cutoff = df['latency'].quantile(0.95)
        df_plot = df[df['latency'] < quantile_cutoff]
    else:
        df_plot = df

    sns.scatterplot(
        data=df_plot, 
        x='memory', 
        y='latency', 
        hue='method', 
        style='method', 
        alpha=0.7,
        s=100
    )
    plt.title(title)
    plt.xlabel("Memory Score (Proxy)")
    plt.ylabel("Latency (ms)")
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"   📊 Pareto plot saved to {filename}")

def verify_buffer_compatibility(buffer_path, param_names):
    if not os.path.exists(buffer_path):
        return None
    try:
        df = pd.read_csv(buffer_path)
        missing_cols = [col for col in param_names if col not in df.columns]
        if missing_cols:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.move(buffer_path, f"{buffer_path}.{timestamp}.bak")
            return None
        return df
    except Exception:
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

    set_seed(exp_config.seed)
    print_gpu_status()
    
    ss_config = SearchSpaceConfig()
    search_space = SearchSpace(ss_config)
    validator = ConstraintValidator()
    oracle = TritonOracle()
    
    print(f"   Search Space Size: {search_space.get_total_size():,}")

    if args.debug:
        exp_config.n_rounds = 2
        exp_config.samples_per_round = 5
        exp_config.gfn_epochs_per_round = 10

    # 2. Components
    proxy = ProxyModel()
    policy = GFlowNetPolicy(search_space)
    trainer = GFlowTrainer(policy, search_space, exp_config)
    
    # 3. Replay Buffer
    buffer_path = os.path.join(exp_config.output_dir, "replay_buffer.csv")
    replay_buffer = verify_buffer_compatibility(buffer_path, search_space.param_names)
    
    if replay_buffer is None:
        print("   🆕 Initializing new Replay Buffer...")
        initial_data = []
        target_init = 10 if args.debug else 50
        init_M, init_N, init_K = exp_config.M, exp_config.N, exp_config.K
        
        pbar = tqdm(total=target_init, desc="   Warmup Sampling")
        attempts = 0
        while len(initial_data) < target_init and attempts < 5000:
            idxs = [np.random.randint(0, s) for s in search_space.param_sizes]
            cfg = search_space.index_to_config(idxs)
            
            if validator.validate(cfg):
                res = oracle.benchmark(cfg, M=init_M, N=init_N, K=init_K)
                if res['success']:
                    row = cfg.to_dict()
                    row.update(res)
                    row.update({'M': init_M, 'N': init_N, 'K': init_K, 'method': 'Random-Warmup'})
                    initial_data.append(row)
                    pbar.update(1)
            attempts += 1
        pbar.close()
        
        replay_buffer = pd.DataFrame(initial_data)
        replay_buffer.to_csv(buffer_path, index=False)
    else:
        print(f"   🔄 Loaded existing buffer: {len(replay_buffer)} samples")

    # 4. Active Learning Loop
    for r in range(exp_config.n_rounds):
        print(f"\n=== Round {r+1}/{exp_config.n_rounds} ===")
        
        proxy.fit(replay_buffer, epochs=exp_config.proxy_epochs_per_round)
        
        # Train GFN
        pbar = tqdm(range(exp_config.gfn_epochs_per_round), desc="   GFN Training", leave=False)
        for _ in pbar:
            loss, reward = trainer.train_step(proxy)
            pbar.set_description(f"L={loss:.4f} R={reward:.4f}")
            
        # Sample
        candidates, contexts = trainer.sample(n_samples=exp_config.samples_per_round * 2)
        
        # Benchmark
        new_rows = []
        for i, cfg in enumerate(candidates):
            if len(new_rows) >= exp_config.samples_per_round: break
            
            m, n, k = int(contexts[i][0]), int(contexts[i][1]), int(contexts[i][2])
            
            if validator.validate(cfg):
                res = oracle.benchmark(cfg, M=m, N=n, K=k)
                if res['success']:
                    row = cfg.to_dict()
                    row.update(res)
                    row.update({'M': m, 'N': n, 'K': k, 'method': 'GFlowNet'})
                    new_rows.append(row)
        
        if new_rows:
            new_df = pd.DataFrame(new_rows)
            replay_buffer = pd.concat([replay_buffer, new_df], ignore_index=True)
            print(f"   ✅ Best Latency: {replay_buffer['latency'].min():.4f} ms")
            replay_buffer.to_csv(buffer_path, index=False)
        else:
            print(f"   ⚠️ No valid kernels found this round.")

    # 5. Scientific Validation: Generalization Test
    print("\n🧪 Running Generalization Test (Unseen Shapes)...")
    test_shapes = [
        (1024, 1024, 1024), 
        (4096, 4096, 4096), 
        (8192, 4096, 1024), 
        (128, 8192, 128)
    ]
    
    test_results = []
    
    for (m, n, k) in test_shapes:
        print(f"   Checking Shape M={m}, N={n}, K={k}...")
        
        # A. GFN Prediction
        gfn_cfgs, _ = trainer.sample(n_samples=20, fixed_context=(m, n, k))
        valid_gfn = 0
        for cfg in gfn_cfgs:
            if valid_gfn >= 3: break
            if validator.validate(cfg):
                res = oracle.benchmark(cfg, m, n, k)
                if res['success']:
                    row = cfg.to_dict()
                    row.update(res)
                    row.update({'M':m, 'N':n, 'K':k, 'method': 'GFN-Inference'})
                    test_results.append(row)
                    valid_gfn += 1

        # B. Random Search Baseline
        valid_rnd = 0
        attempts = 0
        while valid_rnd < 3 and attempts < 100:
             idxs = [np.random.randint(0, s) for s in search_space.param_sizes]
             cfg = search_space.index_to_config(idxs)
             if validator.validate(cfg):
                res = oracle.benchmark(cfg, m, n, k)
                if res['success']:
                    row = cfg.to_dict()
                    row.update(res)
                    row.update({'M':m, 'N':n, 'K':k, 'method': 'Random-Baseline'})
                    test_results.append(row)
                    valid_rnd += 1
             attempts += 1
    
    if test_results:
        final_df = pd.concat([replay_buffer, pd.DataFrame(test_results)], ignore_index=True)
        final_df.to_csv(os.path.join(exp_config.output_dir, "final_scientific_results.csv"), index=False)
        plot_pareto(final_df, "GFlowNet Results (with Generalization)", os.path.join(exp_config.output_dir, "pareto.png"))
        print(f"\n✅ Experiment Complete. Results saved to {exp_config.output_dir}")
    else:
        print("\n⚠️ No test results generated.")

if __name__ == "__main__":
    main()