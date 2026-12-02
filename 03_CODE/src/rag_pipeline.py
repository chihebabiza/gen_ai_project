
import json
import numpy as np
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel
import ollama


# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_root = Path(__file__).parent.parent.parent

dataset_path = project_root / "05_DATASETS" / "quran_multilingual.json"
embeddings_dir = project_root / "05_DATASETS" / "bge_m3"


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading Quran dataset...")

with open(dataset_path, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("Loaded", len(dataset), "verses.")


# ==========================================
# 3. LOAD EMBEDDINGS
# ==========================================

print("Loading embeddings...")

embeddings = {
    "arabic": np.load(embeddings_dir / "arabic_embeddings.npy"),
    "english": np.load(embeddings_dir / "english_embeddings.npy"),
    "french": np.load(embeddings_dir / "french_embeddings.npy")
}

# Normalize embeddings once, when the application starts.
normalized_embeddings = {}

for language, vectors in embeddings.items():
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized_embeddings[language] = (
        vectors / np.maximum(norms, 1e-12)
    )


# ==========================================
# 4. LOAD BGE-M3
# ==========================================

print("Loading BGE-M3...")

embedding_model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

print("BGE-M3 loaded!")


# ==========================================
# 5. RETRIEVAL FUNCTION
# ==========================================

def retrieve_verses(question, language, top_k=5):

    output = embedding_model.encode(
        [question],
        batch_size=1,
        max_length=512,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False
    )

    query_vector = output["dense_vecs"][0]

    query_vector = query_vector / max(
        np.linalg.norm(query_vector), 1e-12
    )

    scores = normalized_embeddings[language] @ query_vector

    top_indices = np.argsort(scores)[-top_k:][::-1]

    results = []

    for index in top_indices:
        results.append({
            "surah_id": dataset[index]["surah_id"],
            "ayah_id": dataset[index]["ayah_id"],
            "arabic": dataset[index]["arabic"],
            "english": dataset[index]["english"],
            "french": dataset[index]["french"],
            "score": float(scores[index])
        })

    return results


# ==========================================
# 6. BUILD CONTEXT
# ==========================================

def build_context(verses, language):

    context = ""

    for verse in verses:

        reference = (
            f"{verse['surah_id']}:{verse['ayah_id']}"
        )

        context += f"\nReference: {reference}\n"

        if language == "arabic":
            context += f"Arabic: {verse['arabic']}\n"

        elif language == "english":
            context += f"English: {verse['english']}\n"

        elif language == "french":
            context += f"French: {verse['french']}\n"

        context += "\n"

    return context


# ==========================================
# 7. GENERATE ANSWER
# ==========================================

def generate_answer(question, context, language):

    language_names = {
        "arabic": "Arabic",
        "english": "English",
        "french": "French"
    }

    answer_language = language_names[language]

    prompt = f"""
You are a Quran question-answering assistant.

Your task is to answer the user's question using ONLY
the Quran verses provided in the context.

STRICT RULES:

1. Answer in {answer_language}.
2. Use only information supported by the provided verses.
3. Never invent Quran verses or references.
4. Cite the reference of every verse you use.
5. Do not present personal opinions as Quranic teachings.
6. If the provided verses do not contain enough information,
   clearly say that the available verses are insufficient.
7. Do not invent religious rulings or fatwas.
8. Distinguish between the Quran's wording and your explanation.

USER QUESTION:
{question}

RETRIEVED QURAN VERSES:
{context}

Write a clear, concise answer with Quran references.
"""

    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0.1
        }
    )

    return response["message"]["content"]


# ==========================================
# 8. MAIN APPLICATION
# ==========================================

if __name__ == "__main__":

    print("\n====================================")
    print("MULTILINGUAL QURAN RAG SYSTEM")
    print("====================================")

    print("\nChoose your language:")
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

    question = input("\nAsk your Quran question: ").strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    print("\nRetrieving relevant Quran verses...")

    verses = retrieve_verses(question, language)

    context = build_context(verses, language)

    print("\nGenerating answer with Qwen2.5 3B...")

    answer = generate_answer(question, context, language)

    print("\n====================================")
    print("GENERATED ANSWER")
    print("====================================")

    print(answer)

    print("\n====================================")
    print("RETRIEVED VERSES")
    print("====================================")

    for verse in verses:
        print(
            f"{verse['surah_id']}:{verse['ayah_id']} "
            f"(score: {verse['score']:.4f})"
        )
