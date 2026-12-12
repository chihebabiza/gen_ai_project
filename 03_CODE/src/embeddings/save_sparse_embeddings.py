
"""Generate and save BGE-M3 sparse lexical vectors for Arabic Quran verses."""

import json
import numpy as np
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel

# Project paths
root = Path(__file__).parent.parent.parent

dataset_path = root / "05_DATASETS" / "quran_multilingual.json"
output_dir = root / "05_DATASETS" / "bge_m3"

output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "arabic_sparse_embeddings.npz"

# Load Quran dataset
print("Loading Quran dataset...")

with open(dataset_path, encoding="utf-8") as f:
    dataset = json.load(f)

arabic_verses = [v["arabic"] for v in dataset]

# Load BGE-M3
print("Loading BGE-M3...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

# Encode all Arabic verses
print("\nGenerating sparse verse representations...")

verse_output = model.encode(
    arabic_verses,
    batch_size=32,
    return_dense=False,
    return_sparse=True,
    return_colbert_vecs=False
)

verse_weights = verse_output["lexical_weights"]

# Save sparse representations
print("\nSaving sparse embeddings...")

token_ids = []
token_weights = []
offsets = [0]

for weights in verse_weights:
    for token, weight in weights.items():
        token_ids.append(int(token))
        token_weights.append(float(weight))

    offsets.append(len(token_ids))

np.savez_compressed(
    output_path,
    token_ids=np.array(token_ids, dtype=np.int32),
    token_weights=np.array(token_weights, dtype=np.float32),
    offsets=np.array(offsets, dtype=np.int64)
)

print("\n========== SAVING COMPLETE ==========")
print(f"Verses saved: {len(verse_weights)}")
print(f"Total sparse entries: {len(token_ids)}")
print(f"Output: {output_path}")
