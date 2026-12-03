
from pathlib import Path

from langchain_chroma import Chroma

from embeddings.bge_embeddings import BGEM3Embeddings

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATABASE_DIR = PROJECT_ROOT / "05_DATASETS" / "chroma_db"


# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

embeddings = BGEM3Embeddings()


# ==========================================
# 3. CONNECT TO EXISTING CHROMA COLLECTIONS
# ==========================================

vector_stores = {}

for language in ["english", "french"]:

    vector_stores[language] = Chroma(
        collection_name=f"quran_{language}",
        embedding_function=embeddings,
        persist_directory=str(DATABASE_DIR)
    )

    print(f"Connected to quran_{language}")


# ==========================================
# 4. RETRIEVAL FUNCTION
# ==========================================

def retrieve_verses(question, language="english", top_k=5):

    if language not in vector_stores:
        raise ValueError(
            "Language must be english or french."
        )

    vector_store = vector_stores[language]

    results = vector_store.similarity_search_with_score(
        question,
        k=top_k
    )

    verses = []

    for document, distance in results:

        verses.append({
            "surah_id": document.metadata["surah_id"],
            "ayah_id": document.metadata["ayah_id"],
            "text": document.page_content,
            "distance": float(distance)
        })

    return verses


# ==========================================
# 5. TEST
# ==========================================

if __name__ == "__main__":

    language = input(
        "Choose language (english/french): "
    ).strip().lower()

    question = input("Enter your question: ").strip()

    verses = retrieve_verses(
        question=question,
        language=language,
        top_k=5
    )

    print("\n========== LANGCHAIN RETRIEVAL ==========")

    for verse in verses:

        print(
            f"\nReference: "
            f"{verse['surah_id']}:{verse['ayah_id']}"
        )

        print("Text:", verse["text"])

        print("Distance:", round(verse["distance"], 4))

    print("\nRetrieval completed successfully!")
