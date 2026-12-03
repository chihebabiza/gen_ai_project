
import json
import numpy as np
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

root = Path(__file__).resolve().parents[3]

dataset_path = root / "05_DATASETS" / "quran_multilingual.json"
dense_path = root / "05_DATASETS" / "bge_m3" / "arabic_embeddings.npy"
sparse_path = root / "05_DATASETS" / "bge_m3" / "arabic_sparse_embeddings.npz"

# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

print("Loading Quran dataset...")

with open(dataset_path, encoding="utf-8") as f:
    dataset = json.load(f)

dense_embeddings = np.load(dense_path)

saved = np.load(sparse_path)

token_ids = saved["token_ids"]
token_weights = saved["token_weights"]
offsets = saved["offsets"]

assert len(dataset) == len(dense_embeddings)
assert len(dataset) == len(offsets) - 1

print("Verses loaded:", len(dataset))

# --------------------------------------------------
# 3. Load BGE-M3
# --------------------------------------------------

print("\nLoading BGE-M3...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

# --------------------------------------------------
# 4. Encode question
# --------------------------------------------------

question = "ماذا يقول القرآن عن الصبر"

print("\nQuestion:", question)

output = model.encode(
    [question],
    return_dense=True,
    return_sparse=True,
    return_colbert_vecs=False
)

# Inspect Arabic sparse tokens
tokenizer = model.tokenizer
target_index = next(
    i for i, verse in enumerate(dataset)
    if verse["surah_id"] == 70
    and verse["ayah_id"] == 5
)

actual_verse = dataset[target_index]["arabic"]

print("\n========== ACTUAL DATASET VERSE ==========")
print("Arabic text:", actual_verse)
print("Tokens:", tokenizer.tokenize(actual_verse))

query_tokens = tokenizer.tokenize(question)
verse_text = "فَاصْبِرْ صَبْرًا جَمِيلًا"
verse_tokens = tokenizer.tokenize(verse_text)

print("\n========== TOKENIZATION DIAGNOSTIC ==========")
print("Query tokens:")
print(query_tokens)

print("\nVerse 70:5 tokens:")
print(verse_tokens)

query_dense = output["dense_vecs"][0]
query_dense = query_dense / np.linalg.norm(query_dense)

query_sparse = output["lexical_weights"][0]

# --------------------------------------------------
# 5. Dense retrieval
# --------------------------------------------------

print("\nCalculating dense similarities...")

dense_scores = dense_embeddings @ query_dense

dense_ranking = np.argsort(dense_scores)[::-1]

# --------------------------------------------------
# 6. Sparse retrieval
# --------------------------------------------------

print("Calculating sparse similarities...")

sparse_scores = np.zeros(len(dataset), dtype=np.float32)

for i in range(len(dataset)):

    start = offsets[i]
    end = offsets[i + 1]

    verse_ids = token_ids[start:end]
    verse_weights = token_weights[start:end]

    score = 0.0

    for token, weight in query_sparse.items():

        matches = np.where(verse_ids == int(token))[0]

        if len(matches) > 0:
            score += float(weight) * float(
                verse_weights[matches[0]]
            )

    sparse_scores[i] = score

sparse_ranking = np.argsort(sparse_scores)[::-1]


# --------------------------------------------------
# 7. Corrected Reciprocal Rank Fusion
# --------------------------------------------------

print("Calculating corrected RRF rankings...")

k = 60
retrieval_k = 1500

rrf_scores = np.zeros(len(dataset), dtype=np.float64)

# Keep only the top 500 dense results
dense_candidates = dense_ranking[:retrieval_k]

# Keep only positive sparse matches, up to 500
sparse_candidates = sparse_ranking[
    sparse_scores[sparse_ranking] > 0
][:retrieval_k]
# Diagnostic: check whether verse 70:5 enters the candidate pool
target_index = next(
    i for i, verse in enumerate(dataset)
    if verse["surah_id"] == 70 and verse["ayah_id"] == 5
)

print("\n========== CANDIDATE DIAGNOSTIC ==========")

print("70:5 sparse score:", sparse_scores[target_index])
print(
    "70:5 sparse candidate position:",
    np.where(sparse_candidates == target_index)[0]
)

print(
    "70:5 in dense candidates:",
    target_index in dense_candidates
)

print(
    "70:5 in sparse candidates:",
    target_index in sparse_candidates
)

# Weighted Reciprocal Rank Fusion

dense_weight = 0.7
sparse_weight = 0.3

for rank, index in enumerate(dense_candidates, start=1):
    rrf_scores[index] += dense_weight / (k + rank)

for rank, index in enumerate(sparse_candidates, start=1):
    rrf_scores[index] += sparse_weight / (k + rank)

# Only verses actually retrieved by at least one system
rrf_candidates = np.flatnonzero(rrf_scores > 0)

rrf_ranking = rrf_candidates[
    np.argsort(rrf_scores[rrf_candidates])[::-1]
]

rrf_rank_map = {
    int(index): rank
    for rank, index in enumerate(rrf_ranking, start=1)
}



# --------------------------------------------------
# 8. Evaluation
# --------------------------------------------------

targets = [(2, 153), (2, 155), (3, 200), (16, 127), (70, 5)]

print("\n========== PATIENCE VERSE EVALUATION ==========")

for method, ranking in [
    ("DENSE", dense_ranking),
    ("SPARSE", sparse_ranking),
    ("HYBRID RRF", rrf_ranking)
]:

    ranks = {
        int(index): rank
        for rank, index in enumerate(ranking, start=1)
    }

    print(f"\n--- {method} ---")

    for surah, ayah in targets:

        index = next(
            i for i, verse in enumerate(dataset)
            if verse["surah_id"] == surah
            and verse["ayah_id"] == ayah
        )

        rank = ranks.get(index)

        if rank is None:
            print(f"{surah}:{ayah} | Not retrieved")
        else:
            print(
                f"{surah}:{ayah} "
                f"| Rank: {rank}"
            )

# --------------------------------------------------
# 9. Top 10 results
# --------------------------------------------------

for method, ranking in [
    ("DENSE", dense_ranking),
    ("SPARSE", sparse_ranking),
    ("HYBRID RRF", rrf_ranking)
]:

    print(f"\n========== TOP 10: {method} ==========")

    for rank, index in enumerate(ranking[:10], start=1):

        verse = dataset[index]

        print(
            f"{rank}. {verse['surah_id']}:{verse['ayah_id']}"
            f" | Score: {rrf_scores[index]:.6f}"
            if method == "HYBRID RRF"
            else f"{rank}. {verse['surah_id']}:{verse['ayah_id']}"
        )

