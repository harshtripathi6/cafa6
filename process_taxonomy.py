import pandas as pd
import numpy as np

def process_taxonomy():
    print("Processing Taxonomy...")
    # Load IDs
    train_ids = np.load('train_ids.npy', allow_pickle=True)
    test_ids = np.load('test_ids.npy', allow_pickle=True)
    
    # Load Tax Data
    # train_taxonomy.tsv: [EntryID, TaxID]
    df_train = pd.read_csv('Train/train_taxonomy.tsv', sep='\t')
    # testsuperset-taxon-list.tsv: [EntryID, TaxID]
    df_test = pd.read_csv('Test/testsuperset-taxon-list.tsv', sep='\t')
    
    # Clean ID Maps
    def clean(x): return x.split('|')[1] if '|' in str(x) else str(x)
    
    train_map = dict(zip(df_train.iloc[:,0], df_train.iloc[:,1]))
    test_map = dict(zip(df_test.iloc[:,0], df_test.iloc[:,1]))
    
    # Determine Top Taxa
    all_taxa = pd.concat([df_train.iloc[:,1], df_test.iloc[:,1]])
    top_taxa = all_taxa.value_counts().head(50).index.tolist()
    tax_to_idx = {tax: i for i, tax in enumerate(top_taxa)}
    print(f"Top 5 taxa: {top_taxa[:5]}")
    
    def get_feature(pid, lookup):
        clean_pid = clean(pid)
        tax = lookup.get(clean_pid, -1)
        # Create one-hot
        vec = np.zeros(len(top_taxa) + 1) # +1 for "Other"
        if tax in tax_to_idx:
            vec[tax_to_idx[tax]] = 1
        else:
            vec[-1] = 1 # Other
        return vec

    # Generate Arrays
    print("Generating Train Features...")
    train_feats = np.array([get_feature(i, train_map) for i in train_ids])
    np.save('train_tax_features.npy', train_feats)
    
    print("Generating Test Features...")
    test_feats = np.array([get_feature(i, test_map) for i in test_ids])
    np.save('test_tax_features.npy', test_feats)

if __name__ == "__main__":
    process_taxonomy()