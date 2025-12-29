import torch
from transformers import AutoTokenizer, AutoModel
from Bio import SeqIO
import numpy as np
import tqdm

# Setup
MODEL_NAME = "facebook/esm2_t33_650M_UR50D" # Change to t12_35M if low on VRAM
BATCH_SIZE = 16 # Adjust based on VRAM
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

PATHS = {
    'train': '/Users/harshtripathi/Projects/CAFA6/Train/train_sequences.fasta',
    'test': '/Users/harshtripathi/Projects/CAFA6/Test/testsuperset.fasta'
}

def generate_embeddings(fasta_path, save_name):
    print(f"Loading model: {MODEL_NAME} on {DEVICE}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()

    # Read Sequences
    print(f"Parsing {fasta_path}...")
    ids = []
    seqs = []
    for record in SeqIO.parse(fasta_path, "fasta"):
        ids.append(str(record.id))
        # ESM has a context limit (usually 1024). Truncate if necessary.
        seqs.append(str(record.seq)[:1022]) 

    embeddings = []
    
    print(f"Inference on {len(seqs)} sequences...")
    with torch.no_grad():
        for i in tqdm.tqdm(range(0, len(seqs), BATCH_SIZE)):
            batch_seqs = seqs[i : i + BATCH_SIZE]
            
            # Tokenize
            inputs = tokenizer(batch_seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            
            # Forward Pass
            outputs = model(**inputs)
            
            # Get Mean Pooling (exclude padding)
            # outputs.last_hidden_state shape: (batch, seq_len, dim)
            attention_mask = inputs['attention_mask']
            last_hidden_state = outputs.last_hidden_state
            
            # Mask padding tokens
            masked_embeddings = last_hidden_state * attention_mask.unsqueeze(-1)
            sum_embeddings = masked_embeddings.sum(dim=1)
            counts = attention_mask.sum(dim=1).unsqueeze(-1)
            
            mean_embeddings = sum_embeddings / counts
            embeddings.append(mean_embeddings.cpu().numpy())

    # Concatenate
    full_embeddings = np.concatenate(embeddings, axis=0)
    
    # Save
    np.save(f"{save_name}_ids.npy", np.array(ids))
    np.save(f"{save_name}_embeds.npy", full_embeddings)
    print(f"Saved {full_embeddings.shape} embeddings to {save_name}_embeds.npy")

if __name__ == "__main__":
    # Generate for Train
    generate_embeddings(PATHS['train'], "train")
    # Generate for Test
    generate_embeddings(PATHS['test'], "test")