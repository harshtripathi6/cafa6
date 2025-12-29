import pandas as pd
import numpy as np
import pickle
from tqdm import tqdm

def generate_blast_preds():
    print("Loading resources...")
    # Load Ontology
    with open('processed_ontology.pkl', 'rb') as f:
        onto = pickle.load(f)
    term_ancestors = onto['term_ancestors']
    
    # Load Train Annotations
    # We need a map: ProteinID -> Set of GO Terms
    print("Loading training annotations...")
    df_terms = pd.read_csv('Train/train_terms.tsv', sep='\t')
    train_annots = {}
    
    # Group by protein
    grouped = df_terms.groupby(df_terms.columns[0])
    for pid, group in tqdm(grouped):
        # We must propagate these annotations up to root
        raw_terms = set(group.iloc[:, 1].values)
        prop_terms = set()
        for t in raw_terms:
            if t in term_ancestors:
                prop_terms.update(term_ancestors[t])
        train_annots[pid] = prop_terms

    print("Processing Diamond matches...")
    # matches.tsv columns: qseqid, sseqid, bitscore, pident
    # Note: Diamond might output 'sp|P12345|...' or just 'P12345' depending on FASTA
    # We need to handle ID cleaning.
    
    matches = pd.read_csv('matches.tsv', sep='\t', names=['query', 'target', 'bitscore', 'pident'])
    
    # Clean IDs function
    def clean_id(x):
        return x.split('|')[1] if '|' in str(x) else str(x)
        
    # Dict to store final scores: preds[query_id][go_term] = max_score
    preds = {}
    
    # Iterate through matches
    # We normalize bitscores per query to get a probability-like score
    # Formula: Score = Sum(Target_Has_Term * Bitscore) / Sum(Total_Bitscores)
    # Simplified KNN approach: Just take the max similarity for each term.
    
    # Group by Query
    for query, group in tqdm(matches.groupby('query')):
        q_clean = clean_id(query)
        if q_clean not in preds:
            preds[q_clean] = {}
            
        # Normalize bitscores for this query so the best hit is 1.0
        max_bit = group['bitscore'].max()
        
        for _, row in group.iterrows():
            t_clean = clean_id(row['target'])
            score = row['bitscore'] / max_bit # 0.0 to 1.0
            
            # If target has annotations, transfer them
            if t_clean in train_annots:
                for term in train_annots[t_clean]:
                    # We take the Maximum score found for this term across all hits
                    current = preds[q_clean].get(term, 0.0)
                    preds[q_clean][term] = max(current, score)
    
    # Write output
    print("Writing BLAST predictions...")
    with open('submission_blast.tsv', 'w') as f:
        for pid, term_scores in preds.items():
            # Sort and clip to top 1500
            sorted_terms = sorted(term_scores.items(), key=lambda x: x[1], reverse=True)[:1500]
            for term, score in sorted_terms:
                f.write(f"{pid}\t{term}\t{score:.3f}\n")

if __name__ == "__main__":
    generate_blast_preds()