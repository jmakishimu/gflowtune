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
        
        # Condition: [w_lat, w_mem, m_norm, n_norm, k_norm]
        self.cond_dim = 5 
        
        # Backbone
        layers = [nn.Linear(self.state_dim + self.cond_dim, hidden_dim)]
        for _ in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.LeakyReLU())
        self.backbone = nn.Sequential(*layers)
        
        self.heads = nn.ModuleList([
            nn.Linear(hidden_dim, size) for size in search_space.param_sizes
        ])
        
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
            
        return torch.cat(features + [step_oh], dim=1)

    def get_mask(self, current_indices, step, device):
        """
        Heuristic Action Masking to avoid OOM or Invalid Kernels.
        Indices map: 0:BM, 1:BN, 2:BK, 3:Warps, 4:Stages, 5:SplitK, 6:Group
        """
        batch_size = current_indices.shape[0]
        vocab_size = self.search_space.param_sizes[step]
        mask = torch.zeros((batch_size, vocab_size), device=device, dtype=torch.bool) # False = Valid
        
        # Example Logic: Prevent Block_N > 128 if Block_M is already 256 to save SRAM
        # Note: True masking requires access to context (M,N,K) which is hard-coded here for simplicity
        # or we accept minor invalid samples and rely on validator.
        
        # Constraint: Split-K (step 5) > 1 requires BLOCK_K (step 2) >= 64
        if step == 5: 
            block_k_idx = current_indices[:, 2]
            # Assumes search_space.params['BLOCK_K'] = [32, 64, 128, ...]
            # If idx 0 corresponds to 32, we mask SplitK > 1
            # (Requires SearchSpace knowledge, strictly coupled)
            is_small_k = (block_k_idx == 0) # BLOCK_K=32
            # Mask all split_k > 1 (assume index 0 is split_k=1)
            mask[is_small_k, 1:] = True 

        return mask

    def forward_policy(self, state_batch, cond_batch, step, current_indices=None):
        inp = torch.cat([state_batch, cond_batch], dim=1)
        feat = self.backbone(inp)
        logits = self.heads[step](feat)
        
        if current_indices is not None:
            mask = self.get_mask(current_indices, step, state_batch.device)
            logits = logits.masked_fill(mask, -1e9)
            
        return logits
    
    def forward_log_z(self, cond_batch):
        return self.z_head(cond_batch)