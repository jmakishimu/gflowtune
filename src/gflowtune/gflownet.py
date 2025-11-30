import torch
import torch.nn as nn
import torch.nn.functional as F
from .environment import SearchSpace
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from .environment import SearchSpace
from typing import List

class GFlowNetPolicy(nn.Module):
    def __init__(self, search_space: SearchSpace, hidden_dim=512, num_layers=4):
        super().__init__()
        self.search_space = search_space
        # State dim: sum of param sizes (one-hot) + num_params (step index)
        self.state_dim = sum(search_space.param_sizes) + len(search_space.param_sizes)
        self.num_params = len(search_space.param_sizes)
        self.cond_dim = 2 
        
        # Backbone
        layers = [nn.Linear(self.state_dim + self.cond_dim, hidden_dim)]
        for _ in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        self.backbone = nn.Sequential(*layers)
        
        # Heads
        self.heads = nn.ModuleList([
            nn.Linear(hidden_dim, size) for size in search_space.param_sizes
        ])
        
        # Learnable Log Z (Flow normalization constant)
        self.log_z = nn.Parameter(torch.ones(1) * 5.0)

    def encode_state_batch(self, current_indices: torch.Tensor, step: int, batch_size: int):
        """
        Efficient batch encoding on GPU.
        
        Args:
            current_indices: [Batch, current_step] containing indices of choices made so far.
            step: The current generation step (0 to num_params-1).
            batch_size: Size of the batch.
            
        Returns:
            state_vec: [Batch, state_dim] One-hot encoded state tensor.
        """
        device = current_indices.device
        
        # 1. One-hot encode choices made so far
        features = []
        for i, size in enumerate(self.search_space.param_sizes):
            oh = torch.zeros((batch_size, size), device=device)
            
            # If we have already made a choice for parameter 'i' (it's in current_indices)
            if i < current_indices.shape[1]:
                # Scatter 1s at the chosen indices
                # current_indices[:, i] has shape [Batch], unsqueeze to [Batch, 1]
                idx = current_indices[:, i].unsqueeze(1)
                oh.scatter_(1, idx, 1.0)
            
            features.append(oh)
            
        # 2. Step encoding (One-hot for the current step index)
        step_oh = torch.zeros((batch_size, self.num_params), device=device)
        if step < self.num_params:
            step_oh[:, step] = 1.0
            
        # Concatenate all features
        state_vec = torch.cat(features + [step_oh], dim=1)
        return state_vec

    def forward_policy(self, state_batch, cond_batch, step):
        """
        Forward pass to get logits for the current step.
        """
        inp = torch.cat([state_batch, cond_batch], dim=1)
        feat = self.backbone(inp)
        logits = self.heads[step](feat)
        return logits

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