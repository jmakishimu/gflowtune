import torch
import torch.nn as nn
import torch.nn.functional as F
from .environment import SearchSpace


class GFlowNetPolicy(nn.Module):
    def __init__(self, search_space: SearchSpace, hidden_dim=512, num_layers=4):
        super().__init__()
        self.search_space = search_space
        self.state_dim = sum(search_space.param_sizes) + len(search_space.param_sizes)
        self.num_params = len(search_space.param_sizes)
        
        # Condition Dim: 2 (Reward Weights) + 3 (Context: M, N, K) = 5
        self.cond_dim = 5 
        
        # Backbone
        layers = [nn.Linear(self.state_dim + self.cond_dim, hidden_dim)]
        for _ in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.LeakyReLU())
        self.backbone = nn.Sequential(*layers)
        
        # Heads
        self.heads = nn.ModuleList([
            nn.Linear(hidden_dim, size) for size in search_space.param_sizes
        ])
        
        # Learnable Log Z
        # We make Z dependent on condition (Context) because Partition Function changes with difficulty (Matrix Size)
        self.z_head = nn.Sequential(
            nn.Linear(self.cond_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def encode_state_batch(self, current_indices: torch.Tensor, step: int, batch_size: int):
        device = current_indices.device
        features = []
        for i, size in enumerate(self.search_space.param_sizes):
            oh = torch.zeros((batch_size, size), device=device)
            if i < current_indices.shape[1]:
                idx = current_indices[:, i].unsqueeze(1)
                oh.scatter_(1, idx, 1.0)
            features.append(oh)
            
        step_oh = torch.zeros((batch_size, self.num_params), device=device)
        if step < self.num_params:
            step_oh[:, step] = 1.0
            
        state_vec = torch.cat(features + [step_oh], dim=1)
        return state_vec

    def forward_policy(self, state_batch, cond_batch, step):
        inp = torch.cat([state_batch, cond_batch], dim=1)
        feat = self.backbone(inp)
        logits = self.heads[step](feat)
        return logits
    
    def forward_log_z(self, cond_batch):
        return self.z_head(cond_batch)

def scalarize_reward(latency, memory, weights, beta=32.0):
    """
    Multi-objective reward.
    Latency and Memory should be minimized.
    Reward = exp(-beta * (w1 * lat + w2 * mem))
    """
    # Normalize roughly to [0, 1] range based on expectations
    norm_lat = latency / 100.0 
    norm_mem = memory / 50.0 
    
    loss = weights[0] * norm_lat + weights[1] * norm_mem
    reward = torch.exp(-beta * loss)
    return reward.item()