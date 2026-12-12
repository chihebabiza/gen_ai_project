
"""Check dense embedding alignment, vector norms, and selected verse indices."""

import json
import numpy as np
from pathlib import Path

root = Path(__file__).parent.parent.parent

# Load dataset
with open(
    root / "05_DATASETS" / "quran_multilingual.json",
    encoding="utf-8"
) as f:
    dataset = json.load(f)

# Load Arabic embeddings
embeddings = np.load(
    root / "05_DATASETS" / "bge_m3" /
    "arabic_embeddings.npy"
)

print("Dataset verses:", len(dataset))
print("Embedding shape:", embeddings.shape)
print("Embedding dtype:", embeddings.dtype)

# Check alignment
assert len(dataset) == embeddings.shape[0]

# Check vector norms
norms = np.linalg.norm(embeddings, axis=1)

print("\n========== EMBEDDING DIAGNOSTICS ==========")
print("Minimum norm:", norms.min())
print("Maximum norm:", norms.max())
print("Mean norm:", norms.mean())

# Check important verse indices
targets = [(2, 153), (2, 155), (3, 200), (16, 127), (70, 5)]

print("\n========== TARGET VERSE INDICES ==========")

for surah, ayah in targets:

    index = next(
        i for i, verse in enumerate(dataset)
        if verse["surah_id"] == surah
        and verse["ayah_id"] == ayah
    )

    print(
        f"{surah}:{ayah} "
        f"| Index: {index} "
        f"| Norm: {norms[index]:.6f}"
    )

print("\nAll checks completed.")
