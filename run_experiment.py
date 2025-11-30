import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import torch
from tqdm import tqdm, trange
from src.gflowtune.config import ExperimentConfig, SearchSpaceConfig
from src.gflowtune.environment import SearchSpace, ConstraintValidator
from src.gflowtune.kernel import TritonOracle
from src.gflowtune.proxy import ProxyModel
from src.gflowtune.gflownet import GFlowNetPolicy
from src.gflowtune.trainer import GFlowTrainer
from src.gflowtune.utils import set_seed, print_gpu_status

def plot_pareto(df, title, filename):
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # Filter insane outliers
    df_plot = df[df['latency'] < df['latency'].quantile(0.95)]
    
    sns.scatterplot(
        data=df_plot, 
        x='memory', 
        y='latency', 
        hue='method', 
        style='method', 
        alpha=0.7,
        size='M' if 'M' in df_plot.columns else None
    )
    plt.title(title)
    plt.xlabel("Memory Score (Proxy)")
    plt.ylabel("Latency (ms)")
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def run_experiment():
    # 1. Setup
    print("🚀 Initializing Scientific GFlowTune (Amortized Mode)...")
    config = ExperimentConfig()
    ss_config = SearchSpaceConfig()
    search_space = SearchSpace(ss_config)
    validator = ConstraintValidator()
    oracle = TritonOracle() # Stateless Oracle
    
    set_seed(config.seed)
    print_gpu_status()
    print(f"   Configs: {search_space.get_total_size():,} possible kernels per context.")
    print(f"   Context Range: {config.min_dim} to {config.max_dim}")

    # 2. Components
    proxy = ProxyModel()
    policy = GFlowNetPolicy(search_space)
    trainer = GFlowTrainer(policy, search_space, config)
    
    # 3. Data Storage
    buffer_path = os.path.join(config.output_dir, "replay_buffer.csv")
    if os.path.exists(buffer_path):
        replay_buffer = pd.read_csv(buffer_path)
        print(f"   🔄 Loaded {len(replay_buffer)} existing samples.")
    else:
        replay_buffer = pd.DataFrame()
        print("   🆕 Starting fresh buffer.")

    # 4. Amortized Active Learning Loop
    # We use a progress bar for Rounds
    round_pbar = trange(config.n_rounds, desc="Experiment Rounds", unit="rnd")
    
    for r in round_pbar:
        # --- A. Fit Proxy ---
        if len(replay_buffer) > 50:
            proxy.fit(replay_buffer, epochs=config.proxy_epochs_per_round)
        
        # --- B. Train GFlowNet (The Agent) ---
        # The agent learns to map (M,N,K) -> Optimal Params
        loss_hist = []
        reward_hist = []
        
        # Inner loop for GFN epochs
        epoch_pbar = tqdm(range(config.gfn_epochs_per_round), desc=f"Training GFN (R{r+1})", leave=False)
        for _ in epoch_pbar:
            l, rew = trainer.train_step(proxy)
            loss_hist.append(l)
            reward_hist.append(rew)
            epoch_pbar.set_postfix({'Loss': f"{l:.2f}", 'Rwd': f"{rew:.2f}"})
        
        # --- C. Exploration (Sampling) ---
        # We sample random contexts to explore the space
        candidates, contexts = trainer.sample(n_samples=config.samples_per_round * 2)
        
        # --- D. Oracle Validation (Ground Truth) ---
        new_rows = []
        valid_count = 0
        
        # Tqdm for benchmarking
        bench_pbar = tqdm(zip(candidates, contexts), total=len(candidates), desc="Benchmarking", leave=False)
        for cfg, (m, n, k) in bench_pbar:
            if len(new_rows) >= config.samples_per_round: break
            
            m, n, k = int(m), int(n), int(k)
            
            if validator.validate(cfg):
                res = oracle.benchmark(cfg, M=m, N=n, K=k)
                row = cfg.to_dict()
                row.update(res)
                row['M'], row['N'], row['K'] = m, n, k
                row['round'] = r + 1
                row['method'] = 'GFlowNet'
                new_rows.append(row)
                valid_count += 1
        
        if new_rows:
            new_df = pd.DataFrame(new_rows)
            replay_buffer = pd.concat([replay_buffer, new_df], ignore_index=True)
            replay_buffer.to_csv(buffer_path, index=False)
            
            # Round Summary
            avg_lat = new_df['latency'].mean()
            round_pbar.set_postfix({'AvgLat': f"{avg_lat:.2f}ms", 'Samples': len(replay_buffer)})
    
    # 5. Scientific Validation: Generalization Test
    print("\n🧪 Running Generalization Test (Unseen Shapes)...")
    test_shapes = [
        (1024, 1024, 1024), 
        (4096, 4096, 4096), 
        (8192, 4096, 1024), # Weird shape (LLM projection)
        (128, 8192, 128)    # Weird shape (Attention head projection)
    ]
    
    test_results = []
    
    for (m, n, k) in test_shapes:
        print(f"   Checking Shape M={m}, N={n}, K={k}...")
        
        # A. GFN Prediction (Instant Inference)
        gfn_cfgs, _ = trainer.sample(n_samples=10, fixed_context=(m, n, k))
        # Take the best predicted by proxy? Or just first valid? 
        # Let's bench top 3 GFN proposals
        for i, cfg in enumerate(gfn_cfgs[:3]):
            if validator.validate(cfg):
                res = oracle.benchmark(cfg, m, n, k)
                row = cfg.to_dict()
                row.update(res)
                row.update({'M':m, 'N':n, 'K':k, 'method': 'GFN-Inference'})
                test_results.append(row)

        # B. Random Search Baseline (Equal Budget: 10 samples)
        for _ in range(10):
             idxs = [np.random.randint(0, s) for s in search_space.param_sizes]
             cfg = search_space.index_to_config(idxs)
             if validator.validate(cfg):
                res = oracle.benchmark(cfg, m, n, k)
                row = cfg.to_dict()
                row.update(res)
                row.update({'M':m, 'N':n, 'K':k, 'method': 'Random-Baseline'})
                test_results.append(row)
    
    final_df = pd.concat([replay_buffer, pd.DataFrame(test_results)], ignore_index=True)
    final_df.to_csv(os.path.join(config.output_dir, "final_scientific_results.csv"), index=False)
    
    plot_pareto(final_df, "GFlowNet Amortized Tuning Results", os.path.join(config.output_dir, "pareto.png"))
    print(f"\n✅ Experiment Complete. Results saved to {config.output_dir}")

if __name__ == "__main__":
    run_experiment()