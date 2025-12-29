import torch
from torch.utils.data import DataLoader
import numpy as np
import pickle
from tqdm import tqdm
import pandas as pd

from model import MultiHeadResMLP
from metrics import load_ia_weights

# CONFIG
BATCH_SIZE = 512 # Inference is lighter
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu" # or "cuda"

def apply_propagation(logits, term_ancestors, term_to_idx, idx_to_term, ns_terms):
    """
    Propagate scores from children to parents.
    Strategy: Filter low scores -> For remaining, update ancestors.
    """
    probs = torch.sigmoid(logits).cpu().numpy()
    num_samples = probs.shape[0]
    
    # We will process sample by sample (parallelization is hard with variable ancestors)
    # To speed up, we only propagate terms > 0.01 (below that, it doesn't impact F1 much)
    
    propagated_probs = np.zeros_like(probs)
    
    # Create fast lookup for this namespace
    ns_indices = set(term_to_idx.values())
    
    for i in range(num_samples):
        # 1. Get indices where prob > 0.01
        active_indices = np.where(probs[i] > 0.01)[0]
        
        # Initialize with raw probs
        sample_probs = probs[i].copy()
        
        # 2. Propagate
        # We iterate over active terms. For each, we boost its ancestors.
        for child_idx in active_indices:
            child_prob = sample_probs[child_idx]
            term = idx_to_term[child_idx]
            
            # Get ancestors
            if term in term_ancestors:
                for ancestor in term_ancestors[term]:
                    if ancestor in term_to_idx:
                        anc_idx = term_to_idx[ancestor]
                        # Max rule
                        sample_probs[anc_idx] = max(sample_probs[anc_idx], child_prob)
        
        propagated_probs[i] = sample_probs
        
    return propagated_probs

def optimize():
    print("Loading resources...")
    with open('processed_ontology.pkl', 'rb') as f:
        onto = pickle.load(f)
    
    # Load Validation Data (Needs cluster split logic again to be consistent)
    print("Reconstructing Validation Split...")
    train_clusters = np.load('train_clusters.npy')
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    indices = np.arange(len(train_clusters))
    _, val_idx = next(gss.split(indices, groups=train_clusters))
    
    # Validation Dataset
    # Define simple dataset here to avoid import issues if not in package
    class ValDataset(torch.utils.data.Dataset):
        def __init__(self, idxs):
            self.emb = np.load('train_embeds.npy', mmap_mode='r')
            self.l_mf = np.load('train_labels_MF.npy', mmap_mode='r')
            self.l_bp = np.load('train_labels_BP.npy', mmap_mode='r')
            self.l_cc = np.load('train_labels_CC.npy', mmap_mode='r')
            self.idxs = idxs
        def __len__(self): return len(self.idxs)
        def __getitem__(self, i):
            real_i = self.idxs[i]
            return (torch.from_numpy(self.emb[real_i]).float(),
                    torch.from_numpy(self.l_mf[real_i]).float(),
                    torch.from_numpy(self.l_bp[real_i]).float(),
                    torch.from_numpy(self.l_cc[real_i]).float())

    val_loader = DataLoader(ValDataset(val_idx), batch_size=BATCH_SIZE, shuffle=False)
    
    # Load Model
    dims = {ns: len(onto['term_to_idx'][ns]) for ns in ['MF', 'BP', 'CC']}
    model = MultiHeadResMLP(1280, dims['MF'], dims['BP'], dims['CC']).to(DEVICE)
    model.load_state_dict(torch.load("best_model_multihead.pth", map_location=DEVICE))
    model.eval()
    
    # Load IA Weights
    ia_weights = load_ia_weights('IA.tsv', onto['term_to_idx'])
    
    # Collect Predictions
    print("Running Inference on Validation Set...")
    all_preds = {'MF': [], 'BP': [], 'CC': []}
    all_targets = {'MF': [], 'BP': [], 'CC': []}
    
    with torch.no_grad():
        for x, y_mf, y_bp, y_cc in tqdm(val_loader):
            x = x.to(DEVICE)
            o_mf, o_bp, o_cc = model(x)
            
            all_preds['MF'].append(o_mf.cpu()) # Keep logits
            all_preds['BP'].append(o_bp.cpu())
            all_preds['CC'].append(o_cc.cpu())
            
            all_targets['MF'].append(y_mf)
            all_targets['BP'].append(y_bp)
            all_targets['CC'].append(y_cc)

    # Grid Search
    best_thresholds = {}
    
    for ns in ['MF', 'BP', 'CC']:
        print(f"\n--- Optimizing {ns} ---")
        logits = torch.cat(all_preds[ns])
        targets = torch.cat(all_targets[ns]).numpy()
        weights = ia_weights[ns].numpy()
        
        term_to_idx = onto['term_to_idx'][ns]
        idx_to_term = {v: k for k, v in term_to_idx.items()}
        
        # 1. Apply Propagation (Slow step, but necessary for correct threshold)
        print("Propagating probabilities (Consistency Step)...")
        # For speed in optimization, we might use a subset if this is too slow
        # But for 8k val samples, it should be fine (<2 mins)
        props = apply_propagation(logits, onto['term_ancestors'], term_to_idx, idx_to_term, None)
        
        # 2. Search Thresholds
        best_f1 = -1
        best_tau = 0.0
        
        # Search range
        thresholds = np.arange(0.1, 0.51, 0.02)
        
        for tau in thresholds:
            # Vectorized F1
            pred_bin = (props >= tau).astype(int)
            
            # Weighted F1
            tp = (pred_bin * targets * weights).sum(axis=1)
            pred_sum = (pred_bin * weights).sum(axis=1)
            true_sum = (targets * weights).sum(axis=1)
            
            p = tp / (pred_sum + 1e-9)
            r = tp / (true_sum + 1e-9)
            f1 = 2*p*r / (p+r + 1e-9)
            avg_f1 = np.mean(f1)
            
            if avg_f1 > best_f1:
                best_f1 = avg_f1
                best_tau = tau
        
        print(f"Best {ns}: Threshold={best_tau:.3f}, F1={best_f1:.4f}")
        best_thresholds[ns] = best_tau

    # Save thresholds
    np.save('best_thresholds.npy', best_thresholds)

if __name__ == "__main__":
    optimize()
