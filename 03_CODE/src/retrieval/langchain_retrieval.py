from pathlib import Path

from langchain_chroma import Chroma

from dataset_tools.quran_metadata import load_quran_corpus
from embeddings.bge_embeddings import BGEM3Embeddings
from retrieval.arabic_hybrid import ArabicHybridRetriever

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATABASE_DIR = PROJECT_ROOT / "05_DATASETS" / "chroma_db"

SUPPORTED_LANGUAGES = ("arabic", "english", "french")

embeddings = BGEM3Embeddings()
_, _VERSES_BY_REF = load_quran_corpus()

vector_stores = {}
for lang in ("english", "french"):
    vector_stores[lang] = Chroma(
        collection_name=f"quran_{lang}",
        embedding_function=embeddings,
        persist_directory=str(DATABASE_DIR),
    )
    print(f"Connected to quran_{lang}")

_arabic_retriever = None


def get_arabic_retriever() -> ArabicHybridRetriever:
    """Lazy-initialize the 3-way Arabic hybrid retriever sharing the cached BGE-M3 model."""
    global _arabic_retriever
    if _arabic_retriever is None:
        _arabic_retriever = ArabicHybridRetriever()
        print("Initialized Arabic 3-way hybrid retriever (Dense + Normalized Sparse + BM25)")
    return _arabic_retriever


def retrieve_verses(question: str, language: str = "english", top_k: int = 5) -> list[dict]:
    """Retrieve top-k Quran verses for Arabic (3-way hybrid) or English/French (Chroma dense)."""
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError("Language must be arabic, english, or french.")

    if language == "arabic":
        return get_arabic_retriever().retrieve(question, top_k=top_k)

    vector_store = vector_stores[language]
    results = vector_store.similarity_search_with_score(question, k=top_k)

    verses = []
    for document, distance in results:
        sid = document.metadata["surah_id"]
        aid = document.metadata["ayah_id"]
        ref = f"{sid}:{aid}"
        full = _VERSES_BY_REF.get(ref, {})
        sim = max(0.0, min(1.0, 1.0 - float(distance)))

        verses.append({
            "surah_id": sid,
            "ayah_id": aid,
            "ref": ref,
            "surah_name_ar": full.get("surah_name_ar", f"سورة {sid}"),
            "surah_name_lat": full.get("surah_name_lat", f"Surah {sid}"),
            "text": document.page_content,
            "arabic": full.get("arabic", ""),
            "english": full.get("english", ""),
            "french": full.get("french", ""),
            "score": round(sim, 4),
            "distance": round(float(distance), 4),
        })

    return verses


if __name__ == "__main__":
    lang = input("Choose language (arabic/english/french): ").strip().lower()
    q = input("Enter your question: ").strip()

    for verse in retrieve_verses(question=q, language=lang, top_k=5):
        print(f"\nReference: {verse['ref']} ({verse['surah_name_lat']})")
        print("Text:", verse["text"])
        print("Score:", verse["score"], "| Distance:", verse["distance"])
