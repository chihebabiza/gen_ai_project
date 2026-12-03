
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

ORIGINAL_SPARSE_PATH = (
    EMBEDDINGS_DIR / "arabic_sparse_embeddings.npz"
)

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


# ============================================================
# 3. ARABIC NORMALIZATION
# ============================================================

def normalize_arabic(text):
    """
    Normalize Arabic text by:
    - Removing diacritics.
    - Removing Tatweel.
    - Standardizing Alef variants.
    - Converting Alef Maqsura to Yeh.
    """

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
# 5. LOAD SPARSE EMBEDDING ARCHIVES
# ============================================================

print("\nLoading original sparse embeddings...")

original_archive = np.load(ORIGINAL_SPARSE_PATH)

original_token_ids = original_archive["token_ids"]
original_token_weights = original_archive["token_weights"]
original_offsets = original_archive["offsets"]

print("Original sparse embeddings loaded.")


print("\nLoading normalized sparse embeddings...")

normalized_archive = np.load(NORMALIZED_SPARSE_PATH)

normalized_token_ids = normalized_archive["token_ids"]
normalized_token_weights = normalized_archive["token_weights"]
normalized_offsets = normalized_archive["offsets"]

print("Normalized sparse embeddings loaded.")


# ============================================================
# 6. VERIFY ARCHIVE ALIGNMENT
# ============================================================

def verify_archive(name, token_ids, token_weights, offsets):

    assert len(token_ids) == len(token_weights), (
        f"{name}: token IDs and weights have different lengths."
    )

    assert len(offsets) == len(dataset) + 1, (
        f"{name}: incorrect number of offsets."
    )

    assert offsets[0] == 0, (
        f"{name}: first offset must be zero."
    )

    assert offsets[-1] == len(token_ids), (
        f"{name}: last offset does not match token count."
    )

    print(f"{name}: verification passed.")


verify_archive(
    "Original archive",
    original_token_ids,
    original_token_weights,
    original_offsets,
)

verify_archive(
    "Normalized archive",
    normalized_token_ids,
    normalized_token_weights,
    normalized_offsets,
)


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
# 8. ENCODE ORIGINAL AND NORMALIZED QUERIES
# ============================================================

normalized_question = normalize_arabic(QUESTION)

print("\nOriginal question:")
print(QUESTION)

print("\nNormalized question:")
print(normalized_question)


print("\nEncoding original query...")

original_output = model.encode(
    [QUESTION],
    return_dense=False,
    return_sparse=True,
    return_colbert_vecs=False,
)

original_query_weights = original_output["lexical_weights"][0]


print("Encoding normalized query...")

normalized_output = model.encode(
    [normalized_question],
    return_dense=False,
    return_sparse=True,
    return_colbert_vecs=False,
)

normalized_query_weights = normalized_output["lexical_weights"][0]


# Convert token IDs and weights to regular Python types.

original_query_weights = {
    int(token_id): float(weight)
    for token_id, weight in original_query_weights.items()
}

normalized_query_weights = {
    int(token_id): float(weight)
    for token_id, weight in normalized_query_weights.items()
}


# ============================================================
# 9. CALCULATE SPARSE SIMILARITY
# ============================================================

def calculate_sparse_scores(
    query_weights,
    token_ids,
    token_weights,
    offsets,
):
    """
    Calculate sparse similarity using the weighted
    overlap between query and verse token IDs.

    Only shared token IDs contribute to the score.
    """

    scores = np.zeros(len(dataset), dtype=np.float32)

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

            if token_id in query_weights:

                score += (
                    query_weights[token_id]
                    * float(verse_weight)
                )

        scores[verse_index] = score

    return scores


print("\nCalculating original sparse scores...")

original_scores = calculate_sparse_scores(
    original_query_weights,
    original_token_ids,
    original_token_weights,
    original_offsets,
)


print("Calculating normalized sparse scores...")

normalized_scores = calculate_sparse_scores(
    normalized_query_weights,
    normalized_token_ids,
    normalized_token_weights,
    normalized_offsets,
)


# ============================================================
# 10. BUILD RANKINGS
# ============================================================

def build_positive_ranking(scores):

    """
    Rank only verses with positive scores.

    Zero-score verses are excluded because they have
    no matching sparse tokens with the query.
    """

    candidates = np.flatnonzero(scores > 0)

    ranking = candidates[
        np.argsort(scores[candidates])[::-1]
    ]

    return ranking


original_ranking = build_positive_ranking(original_scores)

normalized_ranking = build_positive_ranking(normalized_scores)


# Build a dictionary for quick rank lookup.

def build_rank_lookup(ranking):

    return {
        int(index): rank
        for rank, index in enumerate(ranking, start=1)
    }


original_rank_lookup = build_rank_lookup(original_ranking)

normalized_rank_lookup = build_rank_lookup(normalized_ranking)


# ============================================================
# 11. DISPLAY TOP RESULTS
# ============================================================

def display_top_results(title, scores, ranking):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    for rank, index in enumerate(ranking[:TOP_K], start=1):

        verse = dataset[int(index)]

        reference = (
            f"{verse['surah_id']}:{verse['ayah_id']}"
        )

        print(
            f"\nRank {rank} | "
            f"Verse {reference} | "
            f"Score: {scores[index]:.6f}"
        )

        print(verse["arabic"])


display_top_results(
    "ORIGINAL SPARSE RETRIEVAL — TOP 10",
    original_scores,
    original_ranking,
)


display_top_results(
    "NORMALIZED SPARSE RETRIEVAL — TOP 10",
    normalized_scores,
    normalized_ranking,
)


# ============================================================
# 12. COMPARE TARGET VERSES
# ============================================================

print("\n" + "=" * 75)
print("TARGET VERSE COMPARISON")
print("=" * 75)

print(
    f"{'Verse':<12}"
    f"{'Original Score':<20}"
    f"{'Original Rank':<17}"
    f"{'Normalized Score':<20}"
    f"{'Normalized Rank':<17}"
)

print("-" * 86)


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

    original_score = float(original_scores[index])
    normalized_score = float(normalized_scores[index])

    original_rank = original_rank_lookup.get(index)
    normalized_rank = normalized_rank_lookup.get(index)

    original_rank_text = (
        str(original_rank)
        if original_rank is not None
        else "No positive match"
    )

    normalized_rank_text = (
        str(normalized_rank)
        if normalized_rank is not None
        else "No positive match"
    )

    print(
        f"{surah_id}:{ayah_id:<8}"
        f"{original_score:<20.6f}"
        f"{original_rank_text:<17}"
        f"{normalized_score:<20.6f}"
        f"{normalized_rank_text:<17}"
    )


# ============================================================
# 13. SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("EXPERIMENT SUMMARY")
print("=" * 65)

print(
    f"Original verses with positive scores: "
    f"{len(original_ranking)}"
)

print(
    f"Normalized verses with positive scores: "
    f"{len(normalized_ranking)}"
)

print(
    f"Original query token count: "
    f"{len(original_query_weights)}"
)

print(
    f"Normalized query token count: "
    f"{len(normalized_query_weights)}"
)

print("\nComparison completed successfully.")
