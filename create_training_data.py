import pandas as pd
import numpy as np
import pickle

def get_accession(fasta_id):
    # Converts 'sp|P9WHI7|RECN_MYCT' -> 'P9WHI7'
    # Also handles cases that might just be 'P9WHI7'
    parts = fasta_id.split('|')
    if len(parts) >= 2:
        return parts[1]
    return fasta_id

def create_training_data():
    # Load processed ontology
    print("Loading ontology structures...")
    with open('processed_ontology.pkl', 'rb') as f:
        onto_data = pickle.load(f)
    
    term_to_idx = onto_data['term_to_idx']
    term_ancestors = onto_data['term_ancestors']
    
    # Load Training Embeddings IDs
    print("Loading embedding IDs...")
    train_ids = np.load('train_ids.npy', allow_pickle=True)
    
    # --- FIX: Parse Accession IDs for Mapping ---
    # We create a map using the CLEAN ID (P9WHI7) pointing to the ROW INDEX
    id_to_row = {}
    for i, full_id in enumerate(train_ids):
        clean_id = get_accession(str(full_id))
        id_to_row[clean_id] = i
        
    print(f"Mapped {len(id_to_row)} sequences. Example: {list(id_to_row.keys())[0]}")
    
    # Load Raw Labels
    print("Loading raw annotations...")
    # Assuming the file has a header. If not, add header=None.
    # PDF implies standard format, likely with header or columns are standard.
    try:
        df_terms = pd.read_csv('Train/train_terms.tsv', sep='\t')
    except:
        print("Warning: Check delimiter or file path.")
        return

    # Initialize Label Matrices
    labels = {
        'MF': np.zeros((len(train_ids), len(term_to_idx['MF'])), dtype=np.int8),
        'BP': np.zeros((len(train_ids), len(term_to_idx['BP'])), dtype=np.int8),
        'CC': np.zeros((len(train_ids), len(term_to_idx['CC'])), dtype=np.int8)
    }
    
    print("Grouping terms by protein...")
    # Group by the first column (Protein ID)
    grouped = df_terms.groupby(df_terms.columns[0]) 
    
    print("Propagating labels...")
    count = 0
    match_count = 0
    
    for prot_id, group in grouped:
        # prot_id from TSV is already 'P9WHI7'
        if prot_id not in id_to_row:
            continue 
            
        match_count += 1
        row_idx = id_to_row[prot_id]
        
        # Get terms (2nd column)
        raw_terms = group.iloc[:, 1].values
        
        # Propagate
        all_annotated_terms = set()
        for t in raw_terms:
            if t in term_ancestors:
                all_annotated_terms.update(term_ancestors[t])
        
        # Fill Matrix
        for t in all_annotated_terms:
            for ns in ['MF', 'BP', 'CC']:
                if t in term_to_idx[ns]:
                    col_idx = term_to_idx[ns][t]
                    labels[ns][row_idx, col_idx] = 1
        
        count += 1
        if count % 10000 == 0:
            print(f"Processed {count} proteins...")

    print(f"Total Proteins in TSV: {len(grouped)}")
    print(f"Total Matched with Embeddings: {match_count}")
    
    if match_count == 0:
        print("ERROR: NO IDs MATCHED! Check get_accession logic.")
        return

    # Save
    for ns in ['MF', 'BP', 'CC']:
        save_path = f"train_labels_{ns}.npy"
        np.save(save_path, labels[ns])
        print(f"Saved {ns} labels: shape {labels[ns].shape}, Non-zeros: {labels[ns].sum()}")

if __name__ == "__main__":
    create_training_data()