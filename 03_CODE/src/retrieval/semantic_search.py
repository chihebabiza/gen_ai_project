
"""Provide a command-line dense semantic search over Quran verse embeddings."""

import json
import numpy as np
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

project_root = Path(__file__).parent.parent.parent

dataset_path = project_root / "05_DATASETS" / "quran_multilingual.json"
embeddings_dir = project_root / "05_DATASETS" / "bge_m3"


# --------------------------------------------------
# 2. Load Quran dataset
# --------------------------------------------------

print("Loading Quran dataset...")

with open(dataset_path, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("Verses loaded:", len(dataset))


# --------------------------------------------------
# 3. Load embeddings
# --------------------------------------------------

print("\nLoading embeddings...")

embeddings = {
    "arabic": np.load(embeddings_dir / "arabic_embeddings.npy"),
    "english": np.load(embeddings_dir / "english_embeddings.npy"),
    "french": np.load(embeddings_dir / "french_embeddings.npy")
}

for language, vectors in embeddings.items():
    print(language, "shape:", vectors.shape)

    if vectors.shape[0] != len(dataset):
        raise ValueError(
            f"Embedding count mismatch for {language}"
        )


# --------------------------------------------------
# 4. Load BGE-M3
# --------------------------------------------------

print("\nLoading BGE-M3...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

print("Model loaded!")


# --------------------------------------------------
# 5. Semantic search function
# --------------------------------------------------

def semantic_search(question, language, top_k=5):
    """Return the top matching verse indices and cosine similarity scores.

    Args:
        question: Query text to encode with BGE-M3.
        language: Corpus language key used to select verse embeddings.
        top_k: Maximum number of ranked results to return.

    Returns:
        A list of ``(dataset_index, similarity)`` pairs in descending order.
    """

    # Convert question into embedding
    output = model.encode(
        [question],
        batch_size=1,
        max_length=512,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False
    )

    query_vector = output["dense_vecs"][0]

    # Normalize query vector
    query_vector = query_vector / np.linalg.norm(query_vector)

    # Select embeddings for requested language
    language_embeddings = embeddings[language]

    # Normalize verse embeddings
    norms = np.linalg.norm(
        language_embeddings,
        axis=1,
        keepdims=True
    )

    normalized_embeddings = (
        language_embeddings / np.maximum(norms, 1e-12)
    )

    # Calculate cosine similarity
    scores = normalized_embeddings @ query_vector

    # Get top K results
    top_indices = np.argsort(scores)[-top_k:][::-1]

    return [
        (int(index), float(scores[index]))
        for index in top_indices
    ]


# --------------------------------------------------
# 6. Interactive search
# --------------------------------------------------

print("\n" + "=" * 55)
print("QURAN SEMANTIC SEARCH")
print("=" * 55)

print("Choose language:")
print("1 - Arabic")
print("2 - English")
print("3 - French")

choice = input("\nYour choice: ").strip()

language_map = {
    "1": "arabic",
    "2": "english",
    "3": "french"
}

if choice not in language_map:
    raise ValueError("Invalid language choice.")

language = language_map[choice]

question = input("\nEnter your question: ").strip()

if not question:
    raise ValueError("Question cannot be empty.")

results = semantic_search(
    question=question,
    language=language,
    top_k=5
)


# --------------------------------------------------
# 7. Display results
# --------------------------------------------------

print("\n" + "=" * 55)
print("TOP 5 RETRIEVED VERSES")
print("=" * 55)

for rank, (index, score) in enumerate(results, start=1):

    verse = dataset[index]

    print(f"\nRank: {rank}")
    print(
        f"Reference: "
        f"{verse['surah_id']}:{verse['ayah_id']}"
    )
    print(f"Similarity: {score:.4f}")

    print("\nArabic:")
    print(verse["arabic"])

    print("\nEnglish:")
    print(verse["english"])

    print("\nFrench:")
    print(verse["french"])

    print("-" * 55)
