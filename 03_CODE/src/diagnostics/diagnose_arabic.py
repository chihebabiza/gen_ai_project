
import json
import numpy as np
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel

root = Path(__file__).parent.parent.parent

with open(root / "05_DATASETS/quran_multilingual.json",
          encoding="utf-8") as f:
    dataset = json.load(f)

embeddings = np.load(
    root / "05_DATASETS/bge_m3/arabic_embeddings.npy"
)

model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)

# Find verse 2:153
index = next(
    i for i, verse in enumerate(dataset)
    if verse["surah_id"] == 2 and verse["ayah_id"] == 153
)

verse_text = dataset[index]["arabic"]

print("Dataset index:", index)
print("Verse reference: 2:153")
print("Verse text:", verse_text)

# Generate a fresh embedding from exactly the same text
output = model.encode(
    [verse_text],
    return_dense=True,
    return_sparse=False,
    return_colbert_vecs=False
)

fresh_vector = output["dense_vecs"][0]
stored_vector = embeddings[index]

similarity = np.dot(fresh_vector, stored_vector) / (
    np.linalg.norm(fresh_vector) * np.linalg.norm(stored_vector)
)

print("\nStored vs fresh embedding similarity:", similarity)

# Search using the exact verse text
scores = embeddings @ fresh_vector
ranked = np.argsort(scores)[::-1]

print("\nTop 5 results using the exact verse text:")

for rank, i in enumerate(ranked[:5], start=1):
    verse = dataset[i]
    print(
        f"{rank}. {verse['surah_id']}:{verse['ayah_id']} "
        f"| Score: {scores[i]:.4f}"
    )
