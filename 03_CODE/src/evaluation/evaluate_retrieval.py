
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from FlagEmbedding import BGEM3FlagModel


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = ROOT / "05_DATASETS" / "quran_multilingual.json"
BENCHMARK_PATH = ROOT / "03_CODE" / "src" / "retrieval_benchmark.json"

EMBEDDINGS_DIR = ROOT / "05_DATASETS" / "bge_m3"

DENSE_FILES = {
    "arabic": EMBEDDINGS_DIR / "arabic_embeddings.npy",
    "english": EMBEDDINGS_DIR / "english_embeddings.npy",
    "french": EMBEDDINGS_DIR / "french_embeddings.npy",
}

ARABIC_SPARSE_PATH = (
    EMBEDDINGS_DIR / "arabic_sparse_embeddings_normalized.npz"
)

MODEL_NAME = "BAAI/bge-m3"

TOP_K = 10
RRF_K = 60
RETRIEVAL_K = 1500

DENSE_WEIGHT = 0.7
SPARSE_WEIGHT = 0.3


# ============================================================
# 2. ARABIC NORMALIZATION
# ============================================================

def normalize_arabic(text):
    text = unicodedata.normalize("NFD", text)

    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Mn"
    )

    text = text.replace("ـ", "")
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي")

    return unicodedata.normalize("NFC", text)


# ============================================================
# 3. LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING PROJECT DATA")
print("=" * 70)

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

with open(BENCHMARK_PATH, "r", encoding="utf-8") as file:
    benchmark = json.load(file)

questions = benchmark["questions"]

print(f"Quran verses: {len(dataset)}")
print(f"Benchmark questions: {len(questions)}")


# Build reference-to-index mapping.
reference_to_index = {}

for index, verse in enumerate(dataset):
    reference = f"{verse['surah_id']}:{verse['ayah_id']}"
    reference_to_index[reference] = index


# ============================================================
# 4. LOAD DENSE EMBEDDINGS
# ============================================================

print("\nLoading dense embeddings...")

dense_embeddings = {}

for language, path in DENSE_FILES.items():
    print(f"Loading {language}: {path.name}")

    dense_embeddings[language] = np.load(path)

    if dense_embeddings[language].shape[0] != len(dataset):
        raise ValueError(
            f"Dense embedding count mismatch for {language}"
        )

    print("Shape:", dense_embeddings[language].shape)


# ============================================================
# 5. LOAD ARABIC SPARSE EMBEDDINGS
# ============================================================

print("\nLoading normalized Arabic sparse embeddings...")

sparse_archive = np.load(ARABIC_SPARSE_PATH)

sparse_token_ids = sparse_archive["token_ids"]
sparse_token_weights = sparse_archive["token_weights"]
sparse_offsets = sparse_archive["offsets"]

if len(sparse_offsets) != len(dataset) + 1:
    raise ValueError("Sparse embedding count mismatch.")

print("Sparse entries:", len(sparse_token_ids))
print("Sparse verses:", len(sparse_offsets) - 1)


# ============================================================
# 6. LOAD BGE-M3 MODEL
# ============================================================

print("\nLoading BGE-M3 model...")

model = BGEM3FlagModel(
    MODEL_NAME,
    use_fp16=False
)

print("Model loaded successfully.")


# ============================================================
# 7. DENSE RETRIEVAL
# ============================================================

def dense_retrieval(question, language):

    output = model.encode(
        [question],
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False
    )

    query_vector = output["dense_vecs"][0]

    query_norm = np.linalg.norm(query_vector)

    if query_norm > 0:
        query_vector = query_vector / query_norm

    scores = dense_embeddings[language] @ query_vector

    ranking = np.argsort(scores)[::-1]

    return ranking


# ============================================================
# 8. SPARSE RETRIEVAL
# ============================================================

def sparse_retrieval(question):

    normalized_question = normalize_arabic(question)

    output = model.encode(
        [normalized_question],
        return_dense=False,
        return_sparse=True,
        return_colbert_vecs=False
    )

    query_weights = output["lexical_weights"][0]

    query_weights = {
        int(token_id): float(weight)
        for token_id, weight in query_weights.items()
    }

    scores = np.zeros(len(dataset), dtype=np.float32)

    for index in range(len(dataset)):

        start = sparse_offsets[index]
        end = sparse_offsets[index + 1]

        verse_ids = sparse_token_ids[start:end]
        verse_weights = sparse_token_weights[start:end]

        score = 0.0

        for token_id, verse_weight in zip(
            verse_ids,
            verse_weights
        ):

            query_weight = query_weights.get(int(token_id), 0.0)

            score += query_weight * float(verse_weight)

        scores[index] = score

    positive_indices = np.flatnonzero(scores > 0)

    ranking = positive_indices[
        np.argsort(scores[positive_indices])[::-1]
    ]

    return ranking


# ============================================================
# 9. HYBRID RETRIEVAL USING WEIGHTED RRF
# ============================================================

def hybrid_retrieval(dense_ranking, sparse_ranking):

    rrf_scores = np.zeros(len(dataset), dtype=np.float64)

    dense_candidates = dense_ranking[:RETRIEVAL_K]
    sparse_candidates = sparse_ranking[:RETRIEVAL_K]

    for rank, index in enumerate(dense_candidates, start=1):

        rrf_scores[index] += (
            DENSE_WEIGHT / (RRF_K + rank)
        )

    for rank, index in enumerate(sparse_candidates, start=1):

        rrf_scores[index] += (
            SPARSE_WEIGHT / (RRF_K + rank)
        )

    candidates = np.flatnonzero(rrf_scores > 0)

    ranking = candidates[
        np.argsort(rrf_scores[candidates])[::-1]
    ]

    return ranking


# ============================================================
# 10. EVALUATION METRICS
# ============================================================

def calculate_metrics(ranking, relevant_references):

    relevant_indices = {
        reference_to_index[reference]
        for reference in relevant_references
        if reference in reference_to_index
    }

    top_results = ranking[:TOP_K]

    retrieved_relevant = [
        index for index in top_results
        if index in relevant_indices
    ]

    hits = len(retrieved_relevant)

    recall = hits / len(relevant_indices) if relevant_indices else 0

    precision = hits / TOP_K

    reciprocal_rank = 0.0

    for rank, index in enumerate(top_results, start=1):

        if index in relevant_indices:
            reciprocal_rank = 1.0 / rank
            break

    return {
        "recall": recall,
        "precision": precision,
        "mrr": reciprocal_rank,
        "hits": hits
    }


# ============================================================
# DISPLAY TOP RETRIEVED REFERENCES
# ============================================================

def display_top_results(method, ranking, relevant_references):

    print(f"\n--- TOP 10: {method} ---")

    for rank, index in enumerate(ranking[:TOP_K], start=1):

        verse = dataset[index]

        reference = (
            f"{verse['surah_id']}:{verse['ayah_id']}"
        )

        if reference in relevant_references:
            status = "[RELEVANT]"
        else:
            status = "[NOT LABELLED]"

        print(
            f"{rank:2}. {reference:<8} {status}"
        )



# ============================================================
# 11. EVALUATE ALL QUESTIONS
# ============================================================

results = {
    "dense": [],
    "sparse_arabic": [],
    "hybrid_arabic": []
}

print("\n" + "=" * 70)
print("RUNNING RETRIEVAL BENCHMARK")
print("=" * 70)

for question_number, item in enumerate(questions, start=1):

    language = item["language"]
    question = item["question"]
    relevant = item["relevant_verses"]

    print(
        f"\n[{question_number}/{len(questions)}] "
        f"{item['id']} | {language} | {item['topic']}"
    )

    print("Question:", question)

    # Dense retrieval for all languages.
    dense_ranking = dense_retrieval(question, language)
    display_top_results(
    "DENSE",
    dense_ranking,
    relevant
)

    dense_metrics = calculate_metrics(
        dense_ranking,
        relevant
    )

    results["dense"].append({
        "id": item["id"],
        "language": language,
        **dense_metrics
    })

    print(
        f"Dense: Recall={dense_metrics['recall']:.3f}, "
        f"Precision={dense_metrics['precision']:.3f}, "
        f"MRR={dense_metrics['mrr']:.3f}"
    )

    # Sparse and hybrid retrieval only for Arabic.
    if language == "arabic":

        sparse_ranking = sparse_retrieval(question)
        display_top_results(
    "SPARSE",
    sparse_ranking,
    relevant
)

        sparse_metrics = calculate_metrics(
            sparse_ranking,
            relevant
        )

        results["sparse_arabic"].append({
            "id": item["id"],
            "language": language,
            **sparse_metrics
        })

        print(
            f"Sparse: Recall={sparse_metrics['recall']:.3f}, "
            f"Precision={sparse_metrics['precision']:.3f}, "
            f"MRR={sparse_metrics['mrr']:.3f}"
        )

        hybrid_ranking = hybrid_retrieval(
            dense_ranking,
            sparse_ranking
        )
        display_top_results(
    "HYBRID",
    hybrid_ranking,
    relevant
)

        hybrid_metrics = calculate_metrics(
            hybrid_ranking,
            relevant
        )

        results["hybrid_arabic"].append({
            "id": item["id"],
            "language": language,
            **hybrid_metrics
        })

        print(
            f"Hybrid: Recall={hybrid_metrics['recall']:.3f}, "
            f"Precision={hybrid_metrics['precision']:.3f}, "
            f"MRR={hybrid_metrics['mrr']:.3f}"
        )


# ============================================================
# 12. CALCULATE AVERAGE METRICS
# ============================================================

def average_metrics(entries):

    if not entries:
        return None

    return {
        metric: float(
            np.mean([entry[metric] for entry in entries])
        )
        for metric in ["recall", "precision", "mrr"]
    }


print("\n" + "=" * 70)
print("FINAL BENCHMARK RESULTS")
print("=" * 70)

for method, entries in results.items():

    if not entries:
        continue

    averages = average_metrics(entries)

    print(f"\n{method.upper()} ({len(entries)} questions)")

    print(f"Average Recall@{TOP_K}:    {averages['recall']:.4f}")
    print(f"Average Precision@{TOP_K}: {averages['precision']:.4f}")
    print(f"Average MRR@{TOP_K}:       {averages['mrr']:.4f}")


# ============================================================
# 13. DENSE RESULTS BY LANGUAGE
# ============================================================

print("\n" + "=" * 70)
print("DENSE RETRIEVAL BY LANGUAGE")
print("=" * 70)

for language in ["arabic", "english", "french"]:

    language_results = [
        entry for entry in results["dense"]
        if entry["language"] == language
    ]

    averages = average_metrics(language_results)

    print(f"\n{language.upper()}")

    print(f"Recall@{TOP_K}:    {averages['recall']:.4f}")
    print(f"Precision@{TOP_K}: {averages['precision']:.4f}")
    print(f"MRR@{TOP_K}:       {averages['mrr']:.4f}")


# ============================================================
# 14. SAVE RESULTS
# ============================================================

output_path = ROOT / "05_DATASETS" / "retrieval_benchmark_results.json"

final_output = {
    "configuration": {
        "top_k": TOP_K,
        "rrf_k": RRF_K,
        "retrieval_k": RETRIEVAL_K,
        "dense_weight": DENSE_WEIGHT,
        "sparse_weight": SPARSE_WEIGHT
    },
    "results": results,
    "averages": {
        method: average_metrics(entries)
        for method, entries in results.items()
    }
}

with open(output_path, "w", encoding="utf-8") as file:

    json.dump(
        final_output,
        file,
        ensure_ascii=False,
        indent=4
    )

print("\nResults saved to:")
print(output_path)

print("\nBenchmark completed successfully!")
