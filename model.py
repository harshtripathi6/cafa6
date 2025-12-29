import torch
import torch.nn as nn
from torch.utils.data import Dataset
import numpy as np

class ProteinDataset(Dataset):
    def __init__(self, embed_path, label_path=None, train_indices=None):
        """
        mmap_mode='r' allows us to train on datasets larger than RAM.
        Standard dataset for inference or single-task training.
        """
        self.embeddings = np.load(embed_path, mmap_mode='r')
        
        if label_path:
            self.labels = np.load(label_path, mmap_mode='r')
        else:
            self.labels = None

        # If train_indices is provided, we only use those rows
        self.indices = train_indices if train_indices is not None else np.arange(len(self.embeddings))

    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        x = torch.from_numpy(np.array(self.embeddings[real_idx])).float()
        
        if self.labels is not None:
            y = torch.from_numpy(np.array(self.labels[real_idx])).float()
            return x, y
        else:
            return x
    

class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim)
        )
        self.relu = nn.ReLU()
        
    def forward(self, x):
        return self.relu(x + self.net(x))

class MultiHeadResMLP(nn.Module):
    def __init__(self, input_dim, num_classes_mf, num_classes_bp, num_classes_cc, hidden_dim=1024, num_blocks=3):
        super().__init__()
        
        # Shared Trunk
        self.entry = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Residual Blocks
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, hidden_dim) for _ in range(num_blocks)]
        )
        
        # Specific Heads
        self.head_mf = nn.Linear(hidden_dim, num_classes_mf)
        self.head_bp = nn.Linear(hidden_dim, num_classes_bp)
        self.head_cc = nn.Linear(hidden_dim, num_classes_cc)

        # --- CRITICAL FIX: Custom Initialization ---
        self._init_weights()

    def _init_weights(self):
        # 1. Initialize hidden layers with Kaiming Normal
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        # 2. Initialize Output Heads with Negative Bias
        # sigmoid(-5.0) ~= 0.0067. This aligns the initial predictions 
        # with the sparse nature of GO terms (most are 0).
        nn.init.constant_(self.head_mf.bias, -5.0)
        nn.init.constant_(self.head_bp.bias, -5.0)
        nn.init.constant_(self.head_cc.bias, -5.0)

    def forward(self, x):
        x = self.entry(x)
        x = self.blocks(x)
        
        # Return raw logits for all 3
        return self.head_mf(x), self.head_bp(x), self.head_cc(x)