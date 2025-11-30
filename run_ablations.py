import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import torch
from tqdm import tqdm
from datetime import datetime

from src.gflowtune.config import ExperimentConfig, SearchSpaceConfig
from src.gflowtune.environment import SearchSpace, ConstraintValidator
from src.gflowtune.kernel import TritonOracle
from src.gflowtune.proxy import ProxyModel
from src.gflowtune.gflownet import GFlowNetPolicy
from src.gflowtune.trainer import GFlowTrainer
from src.gflowtune.utils import set_seed, print_gpu_status

# --- Plotting Utilities ---

def plot_convergence(df, output_dir):
    """Plot Best Latency found over Rounds."""
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x='round', y='latency', hue='method', estimator='min', errorbar=None, lw=2)
    plt.yscale('log')
    plt.title("Convergence Speed: Baseline vs. GFlowTune-Pro")
    plt.ylabel("Best Latency (ms) [Log Scale]")
    plt.xlabel("Active Learning Round")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, "ablation_convergence.png"))
    plt.close()

def plot_pareto_overlay(df, output_dir):
    """Overlay Pareto Frontiers."""
    plt.figure(figsize=(10, 6))
    # Filter outliers
    df_clean = df[df['latency'] < df['latency'].quantile(0.95)]
    
    sns.scatterplot(
        data=df_clean, x='memory', y='latency', hue='method', style='method', 
        alpha=0.6, s=60, palette='deep'
    )
    plt.yscale('log')
    plt.title("Pareto Frontier Comparison")
    plt.xlabel("Memory Footprint Proxy")
    plt.ylabel("Latency (ms)")
    plt.savefig(os.path.join(output_dir, "ablation_pareto.png"))
    plt.close()

def plot_search_heatmap(df, method_name, output_dir):
    """Heatmap of explored Block Sizes."""
    if len(df) == 0: return
    plt.figure(figsize=(8, 6))
    pivot = df.pivot_table(index='BLOCK_M', columns='BLOCK_N', values='latency', aggfunc='count', fill_value=0)
    sns.heatmap(pivot, annot=True, fmt='g', cmap='viridis')
    plt.title(f"Search Coverage: {method_name}")
    plt.savefig(os.path.join(output_dir, f"heatmap_{method_name}.png"))
    plt.close()

def plot_uncertainty_calibration(proxy, test_df, output_dir):
    """Scatter of Predicted Sigma vs Actual Error."""
    if not hasattr(proxy.model.head, 'out_features') or proxy.model.head.out_features != 4:
        return # Skip for deterministic baseline

    # Prepare data
    ctx_cols = ['M', 'N', 'K']
    param_cols = ['BLOCK_M', 'BLOCK_N', 'BLOCK_K', 'num_warps', 'num_stages', 'split_k', 'group_size_m']
    
    X = torch.tensor(test_df[param_cols].values, dtype=torch.float32, device=proxy.device) # Params only? No, needs context.
    # Note: SearchSpace.decode not easily avail here without indices. 
    # Simplified: Just skip if too complex to reconstruct tensors.
    pass

# --- Experiment Runner ---

def run_single_method(method_name, config, ss_config, use_uncertainty=False):
    print(f"\n🏃 Running Method: {method_name}")
    
    # Init Components
    set_seed(config.seed)
    search_space = SearchSpace(ss_config)
    validator = ConstraintValidator()
    oracle = TritonOracle()
    
    # Use Uncertainty Mode for 'Proposed' method
    proxy = ProxyModel(uncertainty_mode=use_uncertainty)
    policy = GFlowNetPolicy(search_space)
    trainer = GFlowTrainer(policy, search_space, config)
    
    # Buffer
    buffer_data = []
    
    # 1. Warmup (Identical for both to ensure fair start)
    print("   🔥 Warming up...")
    warmup_samples = 20 if config.debug_mode else 100
    pbar = tqdm(total=warmup_samples, desc="Warmup")
    while len(buffer_data) < warmup_samples:
        idxs = [np.random.randint(0, s) for s in search_space.param_sizes]
        cfg = search_space.index_to_config(idxs)
        if validator.validate(cfg):
            # Random Context for warmup
            m, n, k = 1024, 1024, 1024 # Standard size
            res = oracle.benchmark(cfg, M=m, N=n, K=k)
            if res['success']:
                row = cfg.to_dict()
                row.update(res)
                row.update({'M':m, 'N':n, 'K':k, 'round': 0, 'method': method_name})
                buffer_data.append(row)
                pbar.update(1)
    pbar.close()
    
    df = pd.DataFrame(buffer_data)
    
    # 2. Active Learning Loop
    for r in range(config.n_rounds):
        # Train Proxy
        proxy.fit(df, epochs=config.proxy_epochs_per_round)
        
        # Train GFN
        # Pass 'use_uncertainty' flag to trainer
        for _ in tqdm(range(config.gfn_epochs_per_round), desc=f"   Round {r+1} GFN", leave=False):
            trainer.train_step(proxy, use_uncertainty=use_uncertainty)
            
        # Sample
        candidates, contexts = trainer.sample(n_samples=config.samples_per_round * 2)
        
        # Benchmark
        new_rows = []
        for i, cfg in enumerate(candidates):
            if len(new_rows) >= config.samples_per_round: break
            m, n, k = int(contexts[i][0]), int(contexts[i][1]), int(contexts[i][2])
            
            if validator.validate(cfg):
                res = oracle.benchmark(cfg, M=m, N=n, K=k)
                if res['success']:
                    row = cfg.to_dict()
                    row.update(res)
                    row.update({'M':m, 'N':n, 'K':k, 'round': r+1, 'method': method_name})
                    new_rows.append(row)
        
        if new_rows:
            new_df = pd.DataFrame(new_rows)
            df = pd.concat([df, new_df], ignore_index=True)
            best_lat = new_df['latency'].min()
            print(f"   ✅ Round {r+1} Best: {best_lat:.4f} ms (Buffer: {len(df)})")
        else:
            print(f"   ⚠️ Round {r+1}: No valid kernels found.")

    return df

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    
    # Config for Paper
    config = ExperimentConfig(debug_mode=args.debug)
    config.output_dir = "./results_ablation"
    os.makedirs(config.output_dir, exist_ok=True)
    
    if not args.debug:
        # Scientific Scale Settings
        config.n_rounds = 10 
        config.samples_per_round = 50 
        config.gfn_epochs_per_round = 300
    else:
        print("   ⚠️ DEBUG MODE")
        config.n_rounds = 2
        config.samples_per_round = 5

    ss_config = SearchSpaceConfig()

    print(f"🔬 Starting Ablation Experiment")
    print(f"   Output: {config.output_dir}")

    # Run Baseline (Deterministic Proxy, No Uncertainty Reward)
    df_base = run_single_method("Baseline", config, ss_config, use_uncertainty=False)
    
    # Run Proposed (Probabilistic Proxy, LCB Reward, Masking is always on in GFN)
    df_ours = run_single_method("GFlowTune-Pro", config, ss_config, use_uncertainty=True)
    
    # Combine & Save
    full_df = pd.concat([df_base, df_ours], ignore_index=True)
    full_df.to_csv(os.path.join(config.output_dir, "ablation_results.csv"), index=False)
    
    # Generate Plots
    print("\n🎨 Generating Plots...")
    plot_convergence(full_df, config.output_dir)
    plot_pareto_overlay(full_df, config.output_dir)
    plot_search_heatmap(df_base[df_base['round'] > 0], "Baseline", config.output_dir)
    plot_search_heatmap(df_ours[df_ours['round'] > 0], "GFlowTune-Pro", config.output_dir)
    
    print(f"✅ Comparison Complete. Check {config.output_dir} for plots.")

if __name__ == "__main__":
    main()