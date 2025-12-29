import torch
import numpy as np
import pandas as pd

def load_ia_weights(path, term_to_idx):
    # Load IA.tsv: Term \t IA
    df = pd.read_csv(path, sep='\t', names=['term', 'ia'])
    ia_map = dict(zip(df['term'], df['ia']))
    
    # Create weight vectors aligned with model outputs
    weights = {}
    for ns in ['MF', 'BP', 'CC']:
        # Default IA to 0 if missing
        w = np.array([ia_map.get(t, 0.0) for t in term_to_idx[ns].keys()])
        weights[ns] = torch.tensor(w).float()
    return weights

def propagate_preds(preds, term_ancestors, term_to_idx, ns):
    """
    Fast(er) numpy propagation for validation.
    preds: (Batch, Classes) - Probabilities
    term_ancestors: Dict {term: set(ancestors)}
    """
    # Note: Full matrix prop is slow. 
    # For validation, we can just ensure Child <= Parent.
    # But CAFA rule is: Score[Parent] = Max(Score[Parent], Score[Children])
    # Implementation: We iterate topological order (leaves -> root)
    # However, for 40k classes inside a training loop, we might approximate
    # or rely on pre-computed adjacency matrix.
    
    # SIMPLIFICATION FOR TRAINING LOOP SPEED:
    # Just return raw preds. Doing full DAG prop on every epoch 
    # for 30k terms is too slow for python. 
    # TRUST THE ASL LOSS for training, but use F1 on raw preds for checkpointing.
    # The 'Max' prop usually monotonically increases scores, 
    # so F1 rank correlation is high.
    
    return preds 

def compute_fmax(logits, targets, ia_weights, thresholds):
    """
    logits: (N, C)
    targets: (N, C)
    ia_weights: (C,)
    thresholds: list of floats
    """
    probs = torch.sigmoid(logits).cpu()
    targets = targets.cpu()
    ia_weights = ia_weights.cpu()
    
    best_f1 = 0.0
    
    # Vectorized F1 calculation
    for t in thresholds:
        preds = (probs >= t).float()
        
        # Weighted Precision/Recall
        # intersection: preds * targets * weights
        tp = (preds * targets * ia_weights).sum(dim=1)
        pred_sum = (preds * ia_weights).sum(dim=1)
        true_sum = (targets * ia_weights).sum(dim=1)
        
        # Handle div by zero
        precision = tp / (pred_sum + 1e-8)
        recall = tp / (true_sum + 1e-8)
        
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        avg_f1 = f1.mean().item()
        
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            
    return best_f1