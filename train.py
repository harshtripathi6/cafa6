import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit # Using this for clusters
import numpy as np
import pickle
from tqdm import tqdm

from model import MultiHeadResMLP, ProteinDataset
from loss import AsymmetricLoss
from metrics import load_ia_weights, compute_fmax

# CONFIG
BATCH_SIZE = 256
EPOCHS = 20
LR = 1e-4
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# Load Datasets (Using same embed file, but different label files for heads)
    # We need a custom Dataset that returns (Embed, LabelMF, LabelBP, LabelCC)
class MultiTaskDataset(torch.utils.data.Dataset):
    def __init__(self, idxs):
        self.idxs = idxs
        self.emb = np.load('train_embeds.npy', mmap_mode='r')
        self.l_mf = np.load('train_labels_MF.npy', mmap_mode='r')
        self.l_bp = np.load('train_labels_BP.npy', mmap_mode='r')
        self.l_cc = np.load('train_labels_CC.npy', mmap_mode='r')
    def __len__(self): return len(self.idxs)
    def __getitem__(self, i):
        real_i = self.idxs[i]
        
        # Concat Embedding + Tax
        #emb_vec = self.emb[real_i] # 1280
        #tax_vec = self.tax[real_i] # 51
        #combined = np.concatenate([emb_vec, tax_vec], axis=-1)
        
        return (
            torch.from_numpy(self.emb[real_i]).float(),
            torch.from_numpy(self.l_mf[real_i]).float(),
            torch.from_numpy(self.l_bp[real_i]).float(),
            torch.from_numpy(self.l_cc[real_i]).float()
        )

def train():
    # 1. Load Data
    print("Loading data maps...")
    with open('processed_ontology.pkl', 'rb') as f:
        onto = pickle.load(f)
    
    # Load Weights for Metrics
    ia_weights = load_ia_weights('IA.tsv', onto['term_to_idx'])
    ia_weights = {k: v.to(DEVICE) for k,v in ia_weights.items()}
    
    # Load Indices and Clusters
    train_clusters = np.load('train_clusters.npy')
    num_samples = len(train_clusters)
    indices = np.arange(num_samples)
    
    # 2. Clustered Split (Stratified by cluster)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    train_idx, val_idx = next(gss.split(indices, groups=train_clusters))
    
    print(f"Train samples: {len(train_idx)}, Val samples: {len(val_idx)}")

    train_ds = MultiTaskDataset(train_idx)
    val_ds = MultiTaskDataset(val_idx)
    #train_ds = MultiTaskDataset(train_idx, tax_path='train_tax_features.npy')
    #val_ds = MultiTaskDataset(val_idx, tax_path='train_tax_features.npy')
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    # 3. Model
    dims = {
        'MF': len(onto['term_to_idx']['MF']),
        'BP': len(onto['term_to_idx']['BP']),
        'CC': len(onto['term_to_idx']['CC'])
    }
    INPUT_DIM = 1280
    model = MultiHeadResMLP(INPUT_DIM, dims['MF'], dims['BP'], dims['CC']).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    
    criterion = AsymmetricLoss(gamma_neg=2, gamma_pos=1, clip=0.05)
    
    best_avg_fmax = 0.0
    
    # 4. Loop
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for x, y_mf, y_bp, y_cc in tqdm(train_loader, desc=f"Ep {epoch}"):
            x = x.to(DEVICE)
            y_mf, y_bp, y_cc = y_mf.to(DEVICE), y_bp.to(DEVICE), y_cc.to(DEVICE)
            
            optimizer.zero_grad()
            out_mf, out_bp, out_cc = model(x)
            
            loss = criterion(out_mf, y_mf) + criterion(out_bp, y_bp) + criterion(out_cc, y_cc)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        # Validation Step
        model.eval()
        
        # We need to collect all logits to compute Fmax over the whole set
        # (Fmax is not batch-decomposable exactly, best to do on full set or large chunks)
        # For speed, we'll do it on batches and average, or collect. 
        # Let's collect for accuracy.
        
        all_logits = {'MF':[], 'BP':[], 'CC':[]}
        all_targets = {'MF':[], 'BP':[], 'CC':[]}
        
        with torch.no_grad():
            for x, y_mf, y_bp, y_cc in val_loader:
                x = x.to(DEVICE)
                out_mf, out_bp, out_cc = model(x)
                
                all_logits['MF'].append(out_mf)
                all_logits['BP'].append(out_bp)
                all_logits['CC'].append(out_cc)
                
                all_targets['MF'].append(y_mf.to(DEVICE))
                all_targets['BP'].append(y_bp.to(DEVICE))
                all_targets['CC'].append(y_cc.to(DEVICE))

        # Concatenate
        for ns in ['MF', 'BP', 'CC']:
            all_logits[ns] = torch.cat(all_logits[ns])
            all_targets[ns] = torch.cat(all_targets[ns])
        
        # Compute Weighted Fmax
        # We check thresholds [0.1, 0.2, ... 0.5] to save time
        check_thresholds = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
        
        fmax_mf = compute_fmax(all_logits['MF'], all_targets['MF'], ia_weights['MF'], check_thresholds)
        fmax_bp = compute_fmax(all_logits['BP'], all_targets['BP'], ia_weights['BP'], check_thresholds)
        fmax_cc = compute_fmax(all_logits['CC'], all_targets['CC'], ia_weights['CC'], check_thresholds)
        
        avg_fmax = (fmax_mf + fmax_bp + fmax_cc) / 3
        print(f"Epoch {epoch}: Loss {total_loss/len(train_loader):.4f} | Fmax: MF {fmax_mf:.3f} BP {fmax_bp:.3f} CC {fmax_cc:.3f} | Avg {avg_fmax:.3f}")
        
        if avg_fmax > best_avg_fmax:
            best_avg_fmax = avg_fmax
            torch.save(model.state_dict(), "best_model_multihead.pth")
            print(">>> Saved Best Model")

if __name__ == "__main__":
    train()