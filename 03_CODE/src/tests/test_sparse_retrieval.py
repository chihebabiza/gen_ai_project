
import json
import numpy as np
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel

# Load Quran dataset
root = Path(__file__).parent.parent.parent

with open(
    root / "05_DATASETS" / "quran_multilingual.json",
    encoding="utf-8"
) as f:
    dataset = json.load(f)

arabic_verses = [v["arabic"] for v in dataset]

# Load BGE-M3
print("Loading BGE-M3...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

# Encode question
question = "ماذا يقول القرآن عن الصبر"

query_output = model.encode(
    [question],
    return_dense=False,
    return_sparse=True,
    return_colbert_vecs=False
)

query_weights = query_output["lexical_weights"][0]

# Encode all Quran verses
print("\nGenerating sparse verse representations...")

verse_output = model.encode(
    arabic_verses,
    batch_size=32,
    return_dense=False,
    return_sparse=True,
    return_colbert_vecs=False
)

verse_weights = verse_output["lexical_weights"]

# Calculate sparse similarity
scores = []

for weights in verse_weights:

    score = sum(
        float(weight) * float(weights.get(token, 0.0))
        for token, weight in query_weights.items()
    )

    scores.append(score)

scores = np.array(scores)

# Retrieve top 10
top_indices = np.argsort(scores)[::-1][:10]

print("\n========== TOP 10 SPARSE RESULTS ==========")

for rank, index in enumerate(top_indices, start=1):

    verse = dataset[index]

    print(
        f"\nRank: {rank}"
        f"\nReference: {verse['surah_id']}:{verse['ayah_id']}"
        f"\nSparse score: {scores[index]:.6f}"
        f"\nArabic: {verse['arabic']}"
    )

# Check important patience verses
targets = [(2, 153), (2, 155), (3, 200), (16, 127), (70, 5)]

print("\n========== PATIENCE VERSE RANKS ==========")

ranked_indices = np.argsort(scores)[::-1]

for surah, ayah in targets:

    for index, verse in enumerate(dataset):

        if verse["surah_id"] == surah and verse["ayah_id"] == ayah:

            rank = np.where(ranked_indices == index)[0][0] + 1

            print(
                f"{surah}:{ayah} "
                f"| Rank: {rank} "
                f"| Score: {scores[index]:.6f}"
            )

            break
