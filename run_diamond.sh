#!/bin/bash

# 1. Build Database from Training Sequences
echo "Building Diamond Database..."
diamond makedb --in Train/train_sequences.fasta -d train_data

# 2. Run Search (Test vs Train)
# -k 25: Keep top 25 hits
# --sensitive: Better accuracy for distant homologs
echo "Running BlastP (Test vs Train)..."
diamond blastp \
    -d train_data.dmnd \
    -q Test/testsuperset.fasta \
    --out matches.tsv \
    --outfmt 6 qseqid sseqid bitscore pident \
    --sensitive \
    -k 25

echo "Diamond search finished. Output: matches.tsv"