import torch
import torch.nn.functional as F
import numpy as np
import logging
from .gflownet import GFlowNetPolicy
from .environment import ConstraintValidator
from .config import ExperimentConfig

# Setup logging
logger = logging.getLogger(__name__)

def scalarize_reward_uncertainty(mu, sigma, weights, beta=32.0, kappa=0.0):
    # Optimistic Score (Lower is better)
    optimistic_score = mu - (kappa * sigma)
    
    # Normalize
    norm_score = optimistic_score / torch.tensor([100.0, 100.0], device=mu.device)
    
    # Weighted Sum
    loss = (weights * norm_score).sum(dim=1)
    
    # FIX 4: Clamp the exponent to avoid overflow (exp(85) approx 8e36, fits in float32)
    # If -beta * loss is > 85, reward becomes inf.
    exponent = -beta * loss
    exponent = torch.clamp(exponent, max=80.0)
    
    return torch.exp(exponent)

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

    def train_step(self, proxy_model, batch_size=128, use_uncertainty=False):
        self.policy.train()
        self.opt.zero_grad()
        
        # 1. Sample Conditions
        weights = np.random.dirichlet([1.0, 1.0], size=batch_size)
        weights_t = torch.tensor(weights, dtype=torch.float32, device=self.device)
        
        min_dim, max_dim = self.config.min_dim, self.config.max_dim
        dims = np.exp(np.random.uniform(np.log(min_dim), np.log(max_dim), size=(batch_size, 3)))
        dims = (np.round(dims / 32) * 32).astype(np.float32)
        context_t = torch.tensor(dims, dtype=torch.float32, device=self.device)
        context_norm = context_t / max_dim
        cond_batch = torch.cat([weights_t, context_norm], dim=1)
        
        # 2. Sample Trajectories
        log_prob_sum = torch.zeros(batch_size, device=self.device)
        actions_per_step = []
        current_indices = torch.zeros((batch_size, 0), dtype=torch.long, device=self.device)
        
        try:
            for step in range(self.policy.num_params):
                states = self.policy.encode_state_batch(current_indices, step, batch_size)
                logits = self.policy.forward_policy(states, cond_batch, step, current_indices)
                
                # FIX 5: Check for NaNs in logits before they hit softmax
                if torch.isnan(logits).any():
                    # If we find NaNs here, the model is already corrupted, 
                    # but we can try to recover or just break to avoid crashing
                    logger.warning(f"NaNs detected in logits at step {step}. Skipping batch.")
                    return 0.0, 0.0

                probs = F.softmax(logits, dim=1)
                
                # Check for NaNs in probs
                if torch.isnan(probs).any():
                     logger.warning(f"NaNs detected in probs at step {step}. Skipping batch.")
                     return 0.0, 0.0

                cats = torch.distributions.Categorical(probs)
                actions = cats.sample()
                log_prob_sum += cats.log_prob(actions)
                actions_per_step.append(actions)
                current_indices = torch.stack(actions_per_step, dim=1)
        except ValueError as e:
            # Catch the specific Categorical error
            logger.error(f"Sampling error: {e}")
            return 0.0, 0.0
        
        # 3. Reward
        config_values_t = self.search_space.decode_tensor_batch(current_indices)
        mu_t, sigma_t = proxy_model.predict_with_uncertainty(config_values_t, context_t)
        
        kappa = 1.0 if use_uncertainty else 0.0
        rewards_t = scalarize_reward_uncertainty(mu_t, sigma_t, weights_t, self.config.beta, kappa=kappa)
        
        # 4. Loss
        log_z = self.policy.forward_log_z(cond_batch).squeeze()
        
        # Trajectory Balance Loss
        loss = (log_z + log_prob_sum - torch.log(rewards_t + 1e-8)).pow(2).mean()
        
        # FIX 6: Safety check before optimization step
        if torch.isnan(loss) or torch.isinf(loss):
            logger.warning("Loss is NaN/Inf. Skipping optimization step to preserve weights.")
            return 0.0, rewards_t.mean().item()

        loss.backward()
        
        # FIX 7: Gradient Clipping
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        
        self.opt.step()
        
        return loss.item(), rewards_t.mean().item()

    def sample(self, n_samples=10, fixed_context=None):
        self.policy.eval()
        configs = []
        contexts_list = []
        
        with torch.no_grad():
            weights_t = torch.ones((n_samples, 2), device=self.device) * 0.5
            
            if fixed_context is not None:
                dims = np.tile(fixed_context, (n_samples, 1))
            else:
                dims = np.exp(np.random.uniform(np.log(self.config.min_dim), np.log(self.config.max_dim), size=(n_samples, 3)))
                dims = (np.round(dims / 32) * 32)
                
            context_t = torch.tensor(dims, dtype=torch.float32, device=self.device)
            context_norm = context_t / self.config.max_dim
            cond_batch = torch.cat([weights_t, context_norm], dim=1)
            
            actions_per_step = []
            current_indices = torch.zeros((n_samples, 0), dtype=torch.long, device=self.device)
            
            for step in range(self.policy.num_params):
                states = self.policy.encode_state_batch(current_indices, step, n_samples)
                logits = self.policy.forward_policy(states, cond_batch, step, current_indices)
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