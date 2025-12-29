import pandas as pd
from tqdm import tqdm

def ensemble():
    # Config
    WEIGHT_DL = 0.5
    WEIGHT_BLAST = 0.5
    
    print("Loading DL predictions...")
    # Use pandas for speed, but chunks if file is huge
    # submission.tsv (DL)
    dl_preds = {}
    with open('submission.tsv', 'r') as f:
        for line in tqdm(f):
            p, t, s = line.strip().split('\t')
            s = float(s)
            if p not in dl_preds: dl_preds[p] = {}
            dl_preds[p][t] = s
            
    print("Loading BLAST predictions...")
    blast_preds = {}
    try:
        with open('submission_blast.tsv', 'r') as f:
            for line in tqdm(f):
                p, t, s = line.strip().split('\t')
                s = float(s)
                if p not in blast_preds: blast_preds[p] = {}
                blast_preds[p][t] = s
    except FileNotFoundError:
        print("Blast predictions not found! Run blast step.")
        return

    print("Blending...")
    all_proteins = set(dl_preds.keys()) | set(blast_preds.keys())
    
    out_file = open('submission_ensemble.tsv', 'w')
    
    for pid in tqdm(all_proteins):
        terms_dl = dl_preds.get(pid, {})
        terms_blast = blast_preds.get(pid, {})
        
        all_terms = set(terms_dl.keys()) | set(terms_blast.keys())
        final_scores = []
        
        for term in all_terms:
            s_dl = terms_dl.get(term, 0.0)
            s_blast = terms_blast.get(term, 0.0)
            
            # Simple weighted average
            score = (s_dl * WEIGHT_DL) + (s_blast * WEIGHT_BLAST)
            
            if score > 0.01: # Filter tiny scores
                final_scores.append((term, score))
        
        # Sort and limit
        final_scores.sort(key=lambda x: x[1], reverse=True)
        final_scores = final_scores[:1500]
        
        for t, s in final_scores:
            out_file.write(f"{pid}\t{t}\t{s:.3f}\n")
            
    out_file.close()
    print("Ensemble saved to submission_ensemble.tsv")

if __name__ == "__main__":
    ensemble()