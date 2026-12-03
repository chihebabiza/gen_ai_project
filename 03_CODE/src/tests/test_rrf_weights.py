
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

SPARSE_PATH = (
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
RRF_K = 60
RETRIEVAL_K = 1500

WEIGHT_CONFIGURATIONS = [
    (0.9, 0.1),
    (0.7, 0.3),
    (0.5, 0.5),
    (0.3, 0.7),
    (0.1, 0.9),
]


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

print("Verses:", len(dataset))


# ============================================================
# 5. LOAD DENSE EMBEDDINGS
# ============================================================

print("\nLoading dense embeddings...")

dense_embeddings = np.load(DENSE_PATH)

assert dense_embeddings.shape[0] == len(dataset)

print("Dense shape:", dense_embeddings.shape)


# ============================================================
# 6. LOAD NORMALIZED SPARSE EMBEDDINGS
# ============================================================

print("\nLoading normalized sparse embeddings...")

archive = np.load(SPARSE_PATH)

token_ids = archive["token_ids"]
token_weights = archive["token_weights"]
offsets = archive["offsets"]

assert len(token_ids) == len(token_weights)
assert len(offsets) == len(dataset) + 1
assert offsets[0] == 0
assert offsets[-1] == len(token_ids)

print("Sparse entries:", len(token_ids))


# ============================================================
# 7. LOAD BGE-M3
# ============================================================

print("\nLoading BGE-M3...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

print("Model loaded.")


# ============================================================
# 8. ENCODE QUERY
# ============================================================

normalized_question = normalize_arabic(QUESTION)

print("\nOriginal question:", QUESTION)
print("Normalized question:", normalized_question)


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

query_sparse = {
    int(token_id): float(weight)
    for token_id, weight
    in sparse_output["lexical_weights"][0].items()
}


# ============================================================
# 9. DENSE RETRIEVAL
# ============================================================

print("\nCalculating dense scores...")

dense_scores = dense_embeddings @ query_dense

dense_ranking = np.argsort(dense_scores)[::-1]

dense_candidates = dense_ranking[:RETRIEVAL_K]

print("Dense candidates:", len(dense_candidates))


# ============================================================
# 10. NORMALIZED SPARSE RETRIEVAL
# ============================================================

print("\nCalculating normalized sparse scores...")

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


sparse_candidates_all = np.flatnonzero(sparse_scores > 0)

sparse_ranking = sparse_candidates_all[
    np.argsort(sparse_scores[sparse_candidates_all])[::-1]
]

sparse_candidates = sparse_ranking[:RETRIEVAL_K]

print("Positive sparse matches:", len(sparse_ranking))
print("Sparse candidates:", len(sparse_candidates))


# ============================================================
# 11. FIND TARGET VERSE INDICES
# ============================================================

target_indices = {}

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
        raise ValueError(
            f"Target verse {surah_id}:{ayah_id} not found."
        )

    target_indices[f"{surah_id}:{ayah_id}"] = index


# ============================================================
# 12. PREPARE INDIVIDUAL RANKINGS
# ============================================================

dense_rank_lookup = {
    int(index): rank
    for rank, index in enumerate(dense_ranking, start=1)
}

sparse_rank_lookup = {
    int(index): rank
    for rank, index in enumerate(sparse_ranking, start=1)
}


# ============================================================
# 13. TEST EACH RRF CONFIGURATION
# ============================================================

results = {}

for dense_weight, sparse_weight in WEIGHT_CONFIGURATIONS:

    print("\n" + "=" * 80)

    print(
        f"RRF EXPERIMENT: "
        f"Dense={dense_weight:.1f}, "
        f"Sparse={sparse_weight:.1f}"
    )

    print("=" * 80)

    rrf_scores = np.zeros(
        len(dataset),
        dtype=np.float64
    )

    # Dense contribution
    for rank, index in enumerate(
        dense_candidates,
        start=1
    ):

        rrf_scores[index] += (
            dense_weight / (RRF_K + rank)
        )

    # Sparse contribution
    for rank, index in enumerate(
        sparse_candidates,
        start=1
    ):

        rrf_scores[index] += (
            sparse_weight / (RRF_K + rank)
        )

    hybrid_candidates = np.flatnonzero(rrf_scores > 0)

    hybrid_ranking = hybrid_candidates[
        np.argsort(rrf_scores[hybrid_candidates])[::-1]
    ]

    hybrid_rank_lookup = {
        int(index): rank
        for rank, index in enumerate(
            hybrid_ranking,
            start=1
        )
    }

    results[(dense_weight, sparse_weight)] = {
        "scores": rrf_scores,
        "ranking": hybrid_ranking,
        "rank_lookup": hybrid_rank_lookup,
    }

    # --------------------------------------------------------
    # TOP 10
    # --------------------------------------------------------

    print("\nTOP 10 HYBRID RESULTS")

    for rank, index in enumerate(
        hybrid_ranking[:TOP_K],
        start=1
    ):

        verse = dataset[int(index)]

        reference = (
            f"{verse['surah_id']}:{verse['ayah_id']}"
        )

        print(
            f"\nRank {rank} | "
            f"Verse {reference} | "
            f"RRF score: {rrf_scores[index]:.6f}"
        )

        print(verse["arabic"])

    # --------------------------------------------------------
    # TARGET VERSES
    # --------------------------------------------------------

    print("\nTARGET VERSE RANKS")

    for reference, index in target_indices.items():

        rank = hybrid_rank_lookup.get(index)

        print(
            f"{reference:<10} "
            f"Dense: {dense_rank_lookup.get(index, 'N/A'):<8} "
            f"Sparse: {sparse_rank_lookup.get(index, 'N/A'):<8} "
            f"Hybrid: {rank if rank is not None else 'Not retrieved'}"
        )


# ============================================================
# 14. FINAL COMPARISON TABLE
# ============================================================

print("\n" + "=" * 90)
print("FINAL RRF WEIGHT COMPARISON")
print("=" * 90)

header = f"{'Verse':<12}"

for dense_weight, sparse_weight in WEIGHT_CONFIGURATIONS:

    header += (
        f"{dense_weight:.1f}/{sparse_weight:.1f}".center(15)
    )

print(header)
print("-" * 87)


for reference, index in target_indices.items():

    row = f"{reference:<12}"

    for configuration in WEIGHT_CONFIGURATIONS:

        rank = results[configuration]["rank_lookup"].get(index)

        rank_text = str(rank) if rank is not None else "Not retrieved"

        row += rank_text.center(15)

    print(row)


# ============================================================
# 15. TOP 10 OVERLAP AND COVERAGE
# ============================================================

print("\n" + "=" * 90)
print("TARGET VERSE COVERAGE IN TOP 10")
print("=" * 90)

for configuration in WEIGHT_CONFIGURATIONS:

    ranking = results[configuration]["ranking"]

    top_ten = set(int(i) for i in ranking[:TOP_K])

    found = [
        reference
        for reference, index in target_indices.items()
        if index in top_ten
    ]

    print(
        f"Dense/Sparse {configuration[0]:.1f}/{configuration[1]:.1f}: "
        f"{len(found)}/5 targets in top 10"
    )

    if found:
        print("  Found:", ", ".join(found))


print("\nAll RRF weight experiments completed successfully.")
