import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(), # Swish is often better for regression
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2)  # [Latency, Memory]
        )
        
    def forward(self, x):
        return self.net(x)

class ProxyModel:
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # INPUTS: 7 Kernel Params + 3 Context Params (M, N, K) = 10
        self.input_dim = 7 + 3 
        self.model = MLP(input_dim=self.input_dim, hidden_dim=512).to(self.device)
        
        self.optimizer = optim.AdamW(self.model.parameters(), lr=5e-4, weight_decay=1e-3)
        self.criterion = nn.MSELoss()
        
        self.mean_x = None; self.std_x = None
        self.mean_y = None; self.std_y = None
        self.is_fitted = False

    def _normalize(self, x, mean, std):
        return (x - mean) / (std + 1e-6)

    def _denormalize(self, y, mean, std):
        return y * (std + 1e-6) + mean

    def fit(self, df: pd.DataFrame, epochs=200):
        df_clean = df[df['success'] == True].copy()
        if len(df_clean) < 10: return 
        
        # Context + Params
        context_cols = ['M', 'N', 'K']
        param_cols = ['BLOCK_M', 'BLOCK_N', 'BLOCK_K', 'num_warps', 'num_stages', 'split_k', 'group_size_m']
        
        X_numpy = df_clean[param_cols + context_cols].values.astype(np.float32)
        
        # Log-transform targets to handle large dynamic range (0.1ms to 100ms)
        # This makes training much more stable for latency
        y_raw = df_clean[['latency', 'memory']].values.astype(np.float32)
        y_numpy = np.log1p(y_raw)
        
        X = torch.tensor(X_numpy, device=self.device)
        y = torch.tensor(y_numpy, device=self.device)
        
        # Update stats
        self.mean_x = X.mean(dim=0); self.std_x = X.std(dim=0)
        self.mean_y = y.mean(dim=0); self.std_y = y.std(dim=0)
        
        X_norm = self._normalize(X, self.mean_x, self.std_x)
        y_norm = self._normalize(y, self.mean_y, self.std_y)
        
        self.model.train()
        for _ in range(epochs):
            self.optimizer.zero_grad()
            preds = self.model(X_norm)
            loss = self.criterion(preds, y_norm)
            loss.backward()
            self.optimizer.step()
        self.is_fitted = True

    def predict_tensor(self, config_tensor: torch.Tensor, context_tensor: torch.Tensor):
        """
        config_tensor: [Batch, 7]
        context_tensor: [Batch, 3] (M, N, K)
        """
        if not self.is_fitted:
            # Return random high values if not fitted
            return torch.rand((config_tensor.shape[0], 2), device=self.device) * 10.0
        
        self.model.eval()
        with torch.no_grad():
            x_in = torch.cat([config_tensor, context_tensor], dim=1)
            x_norm = self._normalize(x_in, self.mean_x, self.std_x)
            
            preds_norm = self.model(x_norm)
            preds_log = self._denormalize(preds_norm, self.mean_y, self.std_y)
            
            # Inverse Log transform
            preds = torch.expm1(preds_log)
            return torch.clamp(preds, min=0.01)