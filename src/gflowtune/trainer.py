import torch
import torch.nn.functional as F
import numpy as np
from .gflownet import GFlowNetPolicy
from .environment import ConstraintValidator
from .config import ExperimentConfig

def scalarize_reward_tensor(preds_t, weights_t, beta=32.0):
    """
    Tensor-native reward calculation.
    preds_t: [Batch, 2] (Latency, Memory)
    weights_t: [Batch, 2]
    """
    # Normalize Latency ~ 100ms, Memory ~ 50MB
    norm_preds = preds_t / torch.tensor([100.0, 50.0], device=preds_t.device)
    loss = (weights_t * norm_preds).sum(dim=1)
    return torch.exp(-beta * loss)

class GFlowTrainer:
    def __init__(self, policy: GFlowNetPolicy, search_space, config: ExperimentConfig):
        self.policy = policy
        self.search_space = search_space
        self.validator = ConstraintValidator()
        self.config = config
        self.opt = torch.optim.Adam([
            {'params': policy.backbone.parameters(), 'lr': config.lr_policy},
            {'params': policy.heads.parameters(), 'lr': config.lr_policy},
            {'params': [policy.log_z], 'lr': config.lr_z}
        ])
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.policy.to(self.device)

    def train_step(self, proxy_model, batch_size=64):
        self.policy.train()
        self.opt.zero_grad()
        
        # 1. Sample Weights (Move to GPU immediately)
        weights = np.random.dirichlet([1.0, 1.0], size=batch_size)
        weights_t = torch.tensor(weights, dtype=torch.float32, device=self.device)
        
        # 2. Sample Trajectories
        log_prob_sum = torch.zeros(batch_size, device=self.device)
        actions_per_step = []
        current_indices = torch.zeros((batch_size, 0), dtype=torch.long, device=self.device)
        
        for step in range(self.policy.num_params):
            states = self.policy.encode_state_batch(current_indices, step, batch_size)
            logits = self.policy.forward_policy(states, weights_t, step)
            probs = F.softmax(logits, dim=1)
            cats = torch.distributions.Categorical(probs)
            actions = cats.sample()
            log_prob_sum += cats.log_prob(actions)
            actions_per_step.append(actions)
            current_indices = torch.stack(actions_per_step, dim=1)
        
        # 3. Decode & Predict (Pure GPU)
        config_values_t = self.search_space.decode_tensor_batch(current_indices)
        preds_t = proxy_model.predict_tensor(config_values_t)
        
        # 4. Reward & Loss (Pure GPU)
        rewards_t = scalarize_reward_tensor(preds_t, weights_t, self.config.beta)
        loss = (self.policy.log_z + log_prob_sum - torch.log(rewards_t + 1e-8)).pow(2).mean()
        
        loss.backward()
        self.opt.step()
        
        return loss.item(), rewards_t.mean().item()

    def sample(self, n_samples=10):
        self.policy.eval()
        configs = []
        with torch.no_grad():
            weights_t = torch.ones((n_samples, 2), device=self.device) * 0.5
            actions_per_step = []
            current_indices = torch.zeros((n_samples, 0), dtype=torch.long, device=self.device)
            
            for step in range(self.policy.num_params):
                states = self.policy.encode_state_batch(current_indices, step, n_samples)
                logits = self.policy.forward_policy(states, weights_t, step)
                probs = F.softmax(logits, dim=1)
                actions = torch.multinomial(probs, 1).squeeze()
                actions_per_step.append(actions)
                current_indices = torch.stack(actions_per_step, dim=1)
            
            indices_cpu = current_indices.cpu().numpy().tolist()
            for idxs in indices_cpu:
                configs.append(self.search_space.index_to_config(idxs))
        return configs