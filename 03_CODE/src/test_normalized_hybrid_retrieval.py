
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from FlagEmbedding import BGEM3FlagModel


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT / "05_DATASETS" / "quran_multilingual.json"
)

EMBEDDINGS_DIR = (
    PROJECT_ROOT / "05_DATASETS" / "bge_m3"
)

DENSE_PATH = EMBEDDINGS_DIR / "arabic_embeddings.npy"

NORMALIZED_SPARSE_PATH = (
    EMBEDDINGS_DIR / "arabic_sparse_embeddings_normalized.npz"
)


# ============================================================
# 2. EXPERIMENT SETTINGS
# ============================================================

QUESTION = "ماذا يقول القرآن عن الصبر"

TARGET_VERSES = [
    (2, 153),
    (2, 155),
    (3, 200),
    (16, 127),
    (70, 5),
]

TOP_K = 10

# RRF parameters
RRF_K = 60

DENSE_WEIGHT = 0.7
SPARSE_WEIGHT = 0.3

# Number of candidates considered from each retrieval method.
RETRIEVAL_K = 1500


# ============================================================
# 3. ARABIC NORMALIZATION
# ============================================================

def normalize_arabic(text):

    text = unicodedata.normalize("NFD", text)

    text = "".join(
        char
        for char in text
        if unicodedata.category(char) != "Mn"
    )

    text = text.replace("ـ", "")

    text = re.sub(r"[أإآٱ]", "ا", text)

    text = text.replace("ى", "ي")

    return unicodedata.normalize("NFC", text)


# ============================================================
# 4. LOAD DATASET
# ============================================================

print("Loading Quran dataset...")

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print(f"Verses loaded: {len(dataset)}")


# ============================================================
# 5. LOAD DENSE EMBEDDINGS
# ============================================================

print("\nLoading dense Arabic embeddings...")

dense_embeddings = np.load(DENSE_PATH)

print("Dense embeddings shape:", dense_embeddings.shape)

assert dense_embeddings.shape[0] == len(dataset), (
    "Dense embedding count does not match dataset."
)


# ============================================================
# 6. LOAD NORMALIZED SPARSE EMBEDDINGS
# ============================================================

print("\nLoading normalized sparse embeddings...")

archive = np.load(NORMALIZED_SPARSE_PATH)

token_ids = archive["token_ids"]
token_weights = archive["token_weights"]
offsets = archive["offsets"]

assert len(offsets) == len(dataset) + 1
assert offsets[0] == 0
assert offsets[-1] == len(token_ids)
assert len(token_ids) == len(token_weights)

print("Normalized sparse embeddings loaded.")
print("Sparse entries:", len(token_ids))


# ============================================================
# 7. LOAD BGE-M3
# ============================================================

print("\nLoading BGE-M3...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

print("BGE-M3 loaded.")


# ============================================================
# 8. ENCODE QUESTION
# ============================================================

print("\nOriginal question:")
print(QUESTION)

normalized_question = normalize_arabic(QUESTION)

print("\nNormalized question:")
print(normalized_question)


print("\nEncoding dense query...")

dense_output = model.encode(
    [QUESTION],
    return_dense=True,
    return_sparse=False,
    return_colbert_vecs=False,
)

query_dense = dense_output["dense_vecs"][0]

query_dense = query_dense / (
    np.linalg.norm(query_dense) + 1e-12
)


print("Encoding normalized sparse query...")

sparse_output = model.encode(
    [normalized_question],
    return_dense=False,
    return_sparse=True,
    return_colbert_vecs=False,
)

query_sparse = sparse_output["lexical_weights"][0]

query_sparse = {
    int(token_id): float(weight)
    for token_id, weight in query_sparse.items()
}


# ============================================================
# 9. DENSE RETRIEVAL
# ============================================================

print("\nCalculating dense similarity...")

# The stored dense vectors were previously verified
# to be normalized. Dot product therefore gives cosine
# similarity.

dense_scores = dense_embeddings @ query_dense

dense_ranking = np.argsort(dense_scores)[::-1]

print("Dense retrieval completed.")


# ============================================================
# 10. NORMALIZED SPARSE RETRIEVAL
# ============================================================

print("\nCalculating normalized sparse similarity...")

sparse_scores = np.zeros(
    len(dataset),
    dtype=np.float32
)

for verse_index in range(len(dataset)):

    start = int(offsets[verse_index])
    end = int(offsets[verse_index + 1])

    verse_ids = token_ids[start:end]
    verse_weights = token_weights[start:end]

    score = 0.0

    for token_id, verse_weight in zip(
        verse_ids,
        verse_weights
    ):

        token_id = int(token_id)

        if token_id in query_sparse:

            score += (
                query_sparse[token_id]
                * float(verse_weight)
            )

    sparse_scores[verse_index] = score


# Exclude verses without a positive sparse score.
sparse_candidates = np.flatnonzero(sparse_scores > 0)

sparse_ranking = sparse_candidates[
    np.argsort(sparse_scores[sparse_candidates])[::-1]
]

print("Normalized sparse retrieval completed.")
print("Positive sparse matches:", len(sparse_ranking))


# ============================================================
# 11. RECIPROCAL RANK FUSION (RRF)
# ============================================================

print("\nCalculating hybrid RRF scores...")

rrf_scores = np.zeros(
    len(dataset),
    dtype=np.float64
)

dense_candidates = dense_ranking[:RETRIEVAL_K]

sparse_candidates = sparse_ranking[:RETRIEVAL_K]


# Dense contribution
for rank, index in enumerate(
    dense_candidates,
    start=1
):

    rrf_scores[index] += (
        DENSE_WEIGHT / (RRF_K + rank)
    )


# Sparse contribution
for rank, index in enumerate(
    sparse_candidates,
    start=1
):

    rrf_scores[index] += (
        SPARSE_WEIGHT / (RRF_K + rank)
    )


# Only include verses retrieved by at least one method.
hybrid_candidates = np.flatnonzero(rrf_scores > 0)

hybrid_ranking = hybrid_candidates[
    np.argsort(rrf_scores[hybrid_candidates])[::-1]
]

print("Hybrid retrieval completed.")


# ============================================================
# 12. DISPLAY TOP RESULTS
# ============================================================

def display_results(title, scores, ranking, score_name):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    for rank, index in enumerate(
        ranking[:TOP_K],
        start=1
    ):

        verse = dataset[int(index)]

        reference = (
            f"{verse['surah_id']}:{verse['ayah_id']}"
        )

        print(
            f"\nRank {rank} | "
            f"Verse {reference} | "
            f"{score_name}: {scores[index]:.6f}"
        )

        print(verse["arabic"])


display_results(
    "DENSE RETRIEVAL — TOP 10",
    dense_scores,
    dense_ranking,
    "Dense score",
)


display_results(
    "NORMALIZED SPARSE RETRIEVAL — TOP 10",
    sparse_scores,
    sparse_ranking,
    "Sparse score",
)


display_results(
    "HYBRID RETRIEVAL — TOP 10",
    rrf_scores,
    hybrid_ranking,
    "RRF score",
)


# ============================================================
# 13. TARGET VERSE RANK COMPARISON
# ============================================================

def build_rank_lookup(ranking):

    return {
        int(index): rank
        for rank, index in enumerate(
            ranking,
            start=1
        )
    }


dense_rank_lookup = build_rank_lookup(dense_ranking)

sparse_rank_lookup = build_rank_lookup(sparse_ranking)

hybrid_rank_lookup = build_rank_lookup(hybrid_ranking)


print("\n" + "=" * 90)
print("TARGET VERSE RANK COMPARISON")
print("=" * 90)

print(
    f"{'Verse':<12}"
    f"{'Dense Rank':<15}"
    f"{'Sparse Rank':<17}"
    f"{'Hybrid Rank':<15}"
)

print("-" * 59)


for surah_id, ayah_id in TARGET_VERSES:

    index = next(
        (
            i
            for i, verse in enumerate(dataset)
            if verse["surah_id"] == surah_id
            and verse["ayah_id"] == ayah_id
        ),
        None,
    )

    if index is None:
        print(f"{surah_id}:{ayah_id} NOT FOUND")
        continue

    dense_rank = dense_rank_lookup.get(index)

    sparse_rank = sparse_rank_lookup.get(index)

    hybrid_rank = hybrid_rank_lookup.get(index)

    dense_text = str(dense_rank) if dense_rank else "Not found"
    sparse_text = str(sparse_rank) if sparse_rank else "Not found"
    hybrid_text = str(hybrid_rank) if hybrid_rank else "Not found"

    print(
        f"{surah_id}:{ayah_id:<8}"
        f"{dense_text:<15}"
        f"{sparse_text:<17}"
        f"{hybrid_text:<15}"
    )


# ============================================================
# 14. SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("EXPERIMENT SUMMARY")
print("=" * 75)

print("Question:", QUESTION)

print("Dense candidates:", len(dense_candidates))

print("Sparse candidates:", len(sparse_candidates))

print("Hybrid candidates:", len(hybrid_candidates))

print("Dense weight:", DENSE_WEIGHT)

print("Sparse weight:", SPARSE_WEIGHT)

print("RRF k:", RRF_K)

print("Candidate limit:", RETRIEVAL_K)

print("\nComparison completed successfully.")
