import torch
import torch.nn.functional as F
import numpy as np
from .gflownet import GFlowNetPolicy
from .environment import ConstraintValidator
from .config import ExperimentConfig

def scalarize_reward_tensor(preds_t, weights_t, beta=32.0):
    # Normalized reward calculation
    # We expect Latency ~ 10-100ms, Memory ~ 100MB
    norm_preds = preds_t / torch.tensor([100.0, 100.0], device=preds_t.device)
    loss = (weights_t * norm_preds).sum(dim=1)
    return torch.exp(-beta * loss)

class GFlowTrainer:
    def __init__(self, policy: GFlowNetPolicy, search_space, config: ExperimentConfig):
        self.policy = policy
        self.search_space = search_space
        self.config = config
        self.opt = torch.optim.Adam([
            {'params': policy.backbone.parameters(), 'lr': config.lr_policy},
            {'params': policy.heads.parameters(), 'lr': config.lr_policy},
            {'params': policy.z_head.parameters(), 'lr': config.lr_z}
        ])
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.policy.to(self.device)

    def train_step(self, proxy_model, batch_size=128):
        self.policy.train()
        self.opt.zero_grad()
        
        # 1. Sample Conditions
        # Weights (Pareto Preference)
        weights = np.random.dirichlet([1.0, 1.0], size=batch_size)
        weights_t = torch.tensor(weights, dtype=torch.float32, device=self.device)
        
        # Context (M, N, K)
        # Sample log-uniformly to cover scales
        min_dim, max_dim = self.config.min_dim, self.config.max_dim
        dims = np.exp(np.random.uniform(np.log(min_dim), np.log(max_dim), size=(batch_size, 3)))
        # Quantize to multiples of 32 (standard in GPUs)
        dims = (np.round(dims / 32) * 32).astype(np.float32)
        context_t = torch.tensor(dims, dtype=torch.float32, device=self.device)
        
        # Normalize context for Neural Net: [0, 1] range relative to max_dim
        context_norm = context_t / max_dim
        
        # Full Condition Vector: [w1, w2, m_norm, n_norm, k_norm]
        cond_batch = torch.cat([weights_t, context_norm], dim=1)
        
        # 2. Sample Trajectories
        log_prob_sum = torch.zeros(batch_size, device=self.device)
        actions_per_step = []
        current_indices = torch.zeros((batch_size, 0), dtype=torch.long, device=self.device)
        
        for step in range(self.policy.num_params):
            states = self.policy.encode_state_batch(current_indices, step, batch_size)
            logits = self.policy.forward_policy(states, cond_batch, step)
            probs = F.softmax(logits, dim=1)
            cats = torch.distributions.Categorical(probs)
            actions = cats.sample()
            log_prob_sum += cats.log_prob(actions)
            actions_per_step.append(actions)
            current_indices = torch.stack(actions_per_step, dim=1)
        
        # 3. Decode & Proxy Predict
        config_values_t = self.search_space.decode_tensor_batch(current_indices)
        preds_t = proxy_model.predict_tensor(config_values_t, context_t)
        
        # 4. Reward & Loss
        rewards_t = scalarize_reward_tensor(preds_t, weights_t, self.config.beta)
        log_z = self.policy.forward_log_z(cond_batch).squeeze()
        
        # Trajectory Balance Loss
        loss = (log_z + log_prob_sum - torch.log(rewards_t + 1e-8)).pow(2).mean()
        
        loss.backward()
        self.opt.step()
        
        return loss.item(), rewards_t.mean().item()

    def sample(self, n_samples=10, fixed_context=None):
        self.policy.eval()
        configs = []
        contexts_list = []
        
        with torch.no_grad():
            weights_t = torch.ones((n_samples, 2), device=self.device) * 0.5
            
            if fixed_context is not None:
                # Use specific M, N, K for all samples
                c_val = np.array(fixed_context)
                dims = np.tile(c_val, (n_samples, 1))
            else:
                # Random context
                min_dim, max_dim = self.config.min_dim, self.config.max_dim
                dims = np.exp(np.random.uniform(np.log(min_dim), np.log(max_dim), size=(n_samples, 3)))
                dims = (np.round(dims / 32) * 32)
                
            context_t = torch.tensor(dims, dtype=torch.float32, device=self.device)
            context_norm = context_t / self.config.max_dim
            cond_batch = torch.cat([weights_t, context_norm], dim=1)
            
            actions_per_step = []
            current_indices = torch.zeros((n_samples, 0), dtype=torch.long, device=self.device)
            
            for step in range(self.policy.num_params):
                states = self.policy.encode_state_batch(current_indices, step, n_samples)
                logits = self.policy.forward_policy(states, cond_batch, step)
                probs = F.softmax(logits, dim=1)
                actions = torch.multinomial(probs, 1).squeeze()
                actions_per_step.append(actions)
                current_indices = torch.stack(actions_per_step, dim=1)
            
            indices_cpu = current_indices.cpu().numpy().tolist()
            dims_cpu = context_t.cpu().numpy().tolist()
            
            for i, idxs in enumerate(indices_cpu):
                configs.append(self.search_space.index_to_config(idxs))
                contexts_list.append(dims_cpu[i])
                
        return configs, contexts_list