import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)  # [Latency, Memory]
        )
        
    def forward(self, x):
        return self.net(x)

class ProxyModel:
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        # 7 inputs: BM, BN, BK, Warps, Stages, SplitK, GroupSize
        self.model = MLP(input_dim=7, hidden_dim=256).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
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
        
        cols = ['BLOCK_M', 'BLOCK_N', 'BLOCK_K', 'num_warps', 'num_stages', 'split_k', 'group_size_m']
        X_numpy = df_clean[cols].values.astype(np.float32)
        y_numpy = df_clean[['latency', 'memory']].values.astype(np.float32)
        
        X = torch.tensor(X_numpy, device=self.device)
        y = torch.tensor(y_numpy, device=self.device)
        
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

    def predict_tensor(self, x_tensor: torch.Tensor):
        """Input: GPU Tensor [Batch, 7]. Output: GPU Tensor [Batch, 2]"""
        if not self.is_fitted:
            return torch.rand((x_tensor.shape[0], 2), device=self.device) * 100
        
        self.model.eval()
        with torch.no_grad():
            X_norm = self._normalize(x_tensor, self.mean_x, self.std_x)
            preds_norm = self.model(X_norm)
            preds = self._denormalize(preds_norm, self.mean_y, self.std_y)
            return torch.clamp(preds, min=0.1)

    def predict(self, configs_df: pd.DataFrame):
        cols = ['BLOCK_M', 'BLOCK_N', 'BLOCK_K', 'num_warps', 'num_stages', 'split_k', 'group_size_m']
        X_numpy = configs_df[cols].values.astype(np.float32)
        X = torch.tensor(X_numpy, device=self.device)
        return self.predict_tensor(X).cpu().numpy()