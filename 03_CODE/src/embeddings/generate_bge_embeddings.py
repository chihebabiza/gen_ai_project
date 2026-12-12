
"""Generate dense BGE-M3 vectors for each language in the Quran corpus."""

import json
import numpy as np
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel

# 1. Project paths
project_root = Path(__file__).parent.parent.parent

dataset_path = project_root / "05_DATASETS" / "quran_multilingual.json"
output_dir = project_root / "05_DATASETS" / "bge_m3"

output_dir.mkdir(parents=True, exist_ok=True)

# 2. Load unified Quran dataset
with open(dataset_path, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("Total verses:", len(dataset))

# 3. Load BGE-M3
print("\nLoading BGE-M3...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

# 4. Generate embeddings for each language
languages = ["arabic", "english", "french"]

for language in languages:

    print(f"\nGenerating {language} embeddings...")

    texts = [
        verse[language]
        for verse in dataset
    ]

    output = model.encode(
        texts,
        batch_size=8,
        max_length=512,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False
    )

    embeddings = np.asarray(
        output["dense_vecs"],
        dtype=np.float32
    )

    # 5. Save embeddings
    output_path = output_dir / f"{language}_embeddings.npy"

    np.save(output_path, embeddings)

    print("Shape:", embeddings.shape)
    print("Saved:", output_path)

print("\nAll language embeddings generated successfully!")
