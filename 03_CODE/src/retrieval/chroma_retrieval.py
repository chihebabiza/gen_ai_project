
"""Retrieve Quran verses from language-specific dense ChromaDB collections."""

import chromadb
from FlagEmbedding import BGEM3FlagModel
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_root = Path(__file__).parent.parent.parent

database_dir = project_root / "05_DATASETS" / "chroma_db"


# ==========================================
# 2. LOAD BGE-M3 MODEL
# ==========================================

print("Loading BGE-M3 model...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

print("BGE-M3 loaded successfully.")


# ==========================================
# 3. CONNECT TO CHROMADB
# ==========================================

client = chromadb.PersistentClient(
    path=str(database_dir)
)

print("Connected to ChromaDB.")


# ==========================================
# 4. RETRIEVAL FUNCTION
# ==========================================

def retrieve_verses(question, language="english", top_k=5):
    """Embed a question and return the nearest verses for one language.

    Args:
        question: Query text in the selected language.
        language: One of ``arabic``, ``english``, or ``french``.
        top_k: Maximum number of verses to return.

    Returns:
        Verse records containing reference, text, and cosine distance.

    Raises:
        ValueError: If ``language`` is not supported.
    """

    valid_languages = ["arabic", "english", "french"]

    if language not in valid_languages:
        raise ValueError(
            "Language must be arabic, english, or french."
        )

    collection = client.get_collection(
        name=f"quran_{language}"
    )

    # Convert the question into an embedding
    output = model.encode(
        [question],
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False
    )

    query_embedding = output["dense_vecs"][0].tolist()

    # Search for the most relevant verses
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    # Display results
    retrieved_verses = []

    for i in range(len(results["ids"][0])):

        metadata = results["metadatas"][0][i]

        verse = {
            "surah_id": metadata["surah_id"],
            "ayah_id": metadata["ayah_id"],
            "text": results["documents"][0][i],
            "distance": results["distances"][0][i]
        }

        retrieved_verses.append(verse)

    return retrieved_verses


# ==========================================
# 5. TEST THE RETRIEVAL SYSTEM
# ==========================================

if __name__ == "__main__":

    question = input("Enter your question: ")

    print("Question representation:", repr(question))
    print("Question length:", len(question))
    language = input(
        "Choose language (arabic/english/french): "
    ).strip().lower()

    results = retrieve_verses(
        question=question,
        language=language,
        top_k=5
    )

    print("\n========== RETRIEVED VERSES ==========")

    for verse in results:

        print(
            f"\nReference: "
            f"{verse['surah_id']}:{verse['ayah_id']}"
        )

        print("Text:", verse["text"])

        print("Distance:", round(verse["distance"], 4))

    print("\nRetrieval completed successfully!")
