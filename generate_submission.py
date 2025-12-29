
import torch
import numpy as np
import pickle
import pandas as pd
from tqdm import tqdm
from model import MultiHeadResMLP

# CONFIG
BATCH_SIZE = 256
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MAX_TERMS_PER_PROTEIN = 1500

def generate():
    print("Loading resources...")
    with open('processed_ontology.pkl', 'rb') as f:
        onto = pickle.load(f)
        
    # Load Thresholds
    try:
        thresholds = np.load('best_thresholds.npy', allow_pickle=True).item()
        print(f"Loaded thresholds: {thresholds}")
    except:
        print("Thresholds not found, using defaults.")
        thresholds = {'MF': 0.2, 'BP': 0.3, 'CC': 0.3}

    # Load Test Data
    print("Loading Test Embeddings...")
    test_embeds = np.load('test_embeds.npy', mmap_mode='r')
    test_ids = np.load('test_ids.npy') # Raw FASTA headers

    # NEW: Load Test Taxonomy
    print("Loading Test Taxonomy...")
    test_tax = np.load('test_tax_features.npy', mmap_mode='r')
    
    # Load Model
    dims = {ns: len(onto['term_to_idx'][ns]) for ns in ['MF', 'BP', 'CC']}
    INPUT_DIM = 1280 + 51
    model = MultiHeadResMLP(INPUT_DIM, dims['MF'], dims['BP'], dims['CC']).to(DEVICE)
    model.load_state_dict(torch.load("best_model_multihead.pth", map_location=DEVICE))
    model.eval()
    
    # Open Submission File
    out_file = open('submission.tsv', 'w')
    
    # Process in Batches
    num_samples = len(test_ids)
    
    print(f"Generating predictions for {num_samples} proteins...")
    
    for i in tqdm(range(0, num_samples, BATCH_SIZE)):
        # 1. Prepare Batch
        #batch_embeds = torch.from_numpy(test_embeds[i:i+BATCH_SIZE]).float().to(DEVICE)
        #batch_ids = test_ids[i:i+BATCH_SIZE]
        b_emb = test_embeds[i:i+BATCH_SIZE]
        b_tax = test_tax[i:i+BATCH_SIZE]

        b_input = np.concatenate([b_emb, b_tax], axis=-1)
        batch_input = torch.from_numpy(b_input).float().to(DEVICE)
        
        # 2. Model Inference
        with torch.no_grad():
            logits_mf, logits_bp, logits_cc = model(batch_input)
            
            # Sigmoid
            probs_mf = torch.sigmoid(logits_mf).cpu().numpy()
            probs_bp = torch.sigmoid(logits_bp).cpu().numpy()
            probs_cc = torch.sigmoid(logits_cc).cpu().numpy()
            
        # 3. Process each protein in batch
        for j in range(len(batch_ids)):
            prot_id_full = batch_ids[j]
            # Clean ID (remove sp|...|)
            if '|' in prot_id_full:
                clean_id = prot_id_full.split('|')[1]
            else:
                clean_id = prot_id_full
                
            predictions = [] # List of (GO_ID, Score)
            
            # --- Per Ontology Processing ---
            for ns, probs, term_dict in [
                ('MF', probs_mf[j], onto['term_to_idx']['MF']),
                ('BP', probs_bp[j], onto['term_to_idx']['BP']),
                ('CC', probs_cc[j], onto['term_to_idx']['CC'])
            ]:
                idx_to_term = {v: k for k, v in term_dict.items()}
                tau = thresholds[ns]
                
                # A. Optimization: Only propagate if raw score > low_cutoff
                # The rule is Max(Children). If all children < tau and parent < tau, parent stays < tau.
                # To be safe, we use tau - 0.1 or fixed 0.01 as prop base.
                active_indices = np.where(probs > 0.01)[0]
                
                # B. Propagate
                # Copy raw scores to a map for easy updates
                current_scores = {idx_to_term[idx]: float(probs[idx]) for idx in active_indices}
                
                # We need to ensure we visit children before parents.
                # Since we don't have topological sort handy per sample, we iterate raw terms
                # and push max up. This handles 1-level. For full chain, we rely on the fact
                # that term_ancestors includes *all* ancestors.
                
                final_scores = {}
                
                for term, score in current_scores.items():
                    # Add self
                    if term not in final_scores: final_scores[term] = score
                    else: final_scores[term] = max(final_scores[term], score)
                    
                    # Update ancestors
                    if term in onto['term_ancestors']:
                        for anc in onto['term_ancestors'][term]:
                            # Only if ancestor is in this sub-ontology
                            if anc in term_dict:
                                anc_score = final_scores.get(anc, 0.0)
                                final_scores[anc] = max(anc_score, score)
                
                # C. Filter and Collect
                for term, score in final_scores.items():
                    if score >= tau:
                        predictions.append((term, score))

            # 4. Final Constraints
            # Max 1500 terms
            if len(predictions) > MAX_TERMS_PER_PROTEIN:
                predictions.sort(key=lambda x: x[1], reverse=True)
                predictions = predictions[:MAX_TERMS_PER_PROTEIN]
                
            # 5. Write to file
            for term, score in predictions:
                # Format: P9WHI7 <tab> GO:0009274 <tab> 0.931
                # Round to 3 decimals
                out_file.write(f"{clean_id}\t{term}\t{score:.3f}\n")
                
    out_file.close()
    print("Submission generation complete: submission.tsv")

if __name__ == "__main__":
    generate()
