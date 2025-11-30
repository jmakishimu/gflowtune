import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np

class ProbabilisticMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, output_dim=4):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )
        self.head = nn.Linear(hidden_dim, output_dim) 
        
    def forward(self, x):
        feat = self.backbone(x)
        return self.head(feat)

class ProxyModel:
    def __init__(self, device='cuda', uncertainty_mode=False):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.uncertainty_mode = uncertainty_mode
        self.input_dim = 10
        out_dim = 4 if uncertainty_mode else 2
        
        self.model = ProbabilisticMLP(input_dim=self.input_dim, output_dim=out_dim).to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-3)
        self.is_fitted = False

        self.mean_x = None; self.std_x = None
        self.mean_y = None; self.std_y = None

    def _normalize(self, x, mean, std):
        return (x - mean) / (std + 1e-6)

    def _denormalize(self, y, mean, std):
        return y * (std + 1e-6) + mean

    def fit(self, df: pd.DataFrame, epochs=200):
        df_clean = df[df['success'] == True].copy()
        if len(df_clean) < 10: return 
        
        context_cols = ['M', 'N', 'K']
        param_cols = ['BLOCK_M', 'BLOCK_N', 'BLOCK_K', 'num_warps', 'num_stages', 'split_k', 'group_size_m']
        
        X_numpy = df_clean[param_cols + context_cols].values.astype(np.float32)
        y_raw = df_clean[['latency', 'memory']].values.astype(np.float32)
        y_numpy = np.log1p(y_raw)
        
        X = torch.tensor(X_numpy, device=self.device)
        y = torch.tensor(y_numpy, device=self.device)
        
        self.mean_x = X.mean(dim=0); self.std_x = X.std(dim=0)
        self.mean_y = y.mean(dim=0); self.std_y = y.std(dim=0)
        
        X_norm = self._normalize(X, self.mean_x, self.std_x)
        y_norm = self._normalize(y, self.mean_y, self.std_y)
        
        self.model.train()
        for _ in range(epochs):
            self.optimizer.zero_grad()
            out = self.model(X_norm)
            
            if self.uncertainty_mode:
                mu = out[:, [0, 2]]
                log_var = out[:, [1, 3]]
                # FIX 1: Clamp log_var to prevent numerical instability during training
                log_var = torch.clamp(log_var, min=-10.0, max=10.0)
                precision = torch.exp(-log_var)
                loss = torch.mean(0.5 * (log_var + (y_norm - mu)**2 * precision))
            else:
                loss = nn.functional.mse_loss(out, y_norm)

            loss.backward()
            # FIX 2: Clip Gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
        self.is_fitted = True

    def predict_with_uncertainty(self, config_tensor, context_tensor):
        if not self.is_fitted:
            batch = config_tensor.shape[0]
            return (torch.ones(batch, 2, device=self.device) * 10, 
                    torch.ones(batch, 2, device=self.device) * 5)
        
        self.model.eval()
        with torch.no_grad():
            x_in = torch.cat([config_tensor, context_tensor], dim=1)
            x_norm = self._normalize(x_in, self.mean_x, self.std_x)
            out = self.model(x_norm)
            
            if self.uncertainty_mode:
                mu_norm = out[:, [0, 2]]
                log_var_norm = out[:, [1, 3]]
                # FIX 3: Clamp log_var during inference to prevent exploding sigma
                log_var_norm = torch.clamp(log_var_norm, max=5.0) 
                sigma_norm = torch.exp(0.5 * log_var_norm)
            else:
                mu_norm = out
                sigma_norm = torch.zeros_like(mu_norm)
            
            mu_log = self._denormalize(mu_norm, self.mean_y, self.std_y)
            mu = torch.expm1(mu_log)
            
            sigma_log = sigma_norm * self.std_y
            sigma = mu * sigma_log 
            
            return mu, sigma