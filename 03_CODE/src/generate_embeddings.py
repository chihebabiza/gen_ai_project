
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# 1. Locate the project folders
project_root = Path(__file__).parent.parent.parent

dataset_path = project_root / "05_DATASETS" / "quran_chunks.json"
output_path = project_root / "05_DATASETS" / "quran_embeddings.npy"

# 2. Load Quran chunks
with open(dataset_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Total verses:", len(chunks))

# 3. Load our embedding model
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# 4. Extract verse texts
texts = [chunk["text"] for chunk in chunks]

# 5. Generate embeddings
embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

# 6. Save embeddings
np.save(output_path, embeddings)

print("\nEmbeddings generated successfully!")
print("Embedding shape:", embeddings.shape)
print("Saved to:", output_path)
