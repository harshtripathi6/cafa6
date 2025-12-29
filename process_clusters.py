import pandas as pd
import numpy as np
from Bio import SeqIO

def process_clusters():
    # 1. Map Protein ID -> Cluster ID
    cluster_df = pd.read_csv('clusterRes_cluster.tsv', sep='\t', names=['representative', 'member'])
    # Create a mapping: Member -> Rep (Rep acts as Cluster ID)
    mem_to_cluster = dict(zip(cluster_df['member'], cluster_df['representative']))
    
    # 2. Align with your existing Embeddings
    # Load the IDs used in your embeddings
    train_ids = np.load('train_ids.npy', allow_pickle=True)
    
    cluster_ids = []
    missing_count = 0
    
    # If a protein wasn't clustered (singleton), it is its own cluster
    for pid in train_ids:
        if pid in mem_to_cluster:
            cluster_ids.append(mem_to_cluster[pid])
        else:
            cluster_ids.append(pid)
            missing_count += 1
            
    # Convert string cluster IDs to Integers for easier splitting
    unique_clusters = list(set(cluster_ids))
    cluster_map = {c: i for i, c in enumerate(unique_clusters)}
    int_cluster_ids = np.array([cluster_map[c] for c in cluster_ids])
    
    np.save('train_clusters.npy', int_cluster_ids)
    print(f"Saved cluster IDs for {len(int_cluster_ids)} proteins. {len(unique_clusters)} unique clusters.")

if __name__ == "__main__":
    process_clusters()