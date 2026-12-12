"""Route multilingual Quran searches to the appropriate hybrid retriever."""

from pathlib import Path

from langchain_chroma import Chroma

from dataset_tools.quran_metadata import load_quran_corpus
from embeddings.bge_embeddings import BGEM3Embeddings
from retrieval.arabic_hybrid import ArabicHybridRetriever
from retrieval.latin_bm25 import LatinBM25Index, clean_latin_query

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATABASE_DIR = PROJECT_ROOT / "05_DATASETS" / "chroma_db"

SUPPORTED_LANGUAGES = ("arabic", "english", "french")

embeddings = BGEM3Embeddings()
_DATASET, _VERSES_BY_REF = load_quran_corpus()
_REF_TO_INDEX = {
    f"{v['surah_id']}:{v['ayah_id']}": idx
    for idx, v in enumerate(_DATASET)
}

vector_stores = {}
bm25_indices = {}
for lang in ("english", "french"):
    vector_stores[lang] = Chroma(
        collection_name=f"quran_{lang}",
        embedding_function=embeddings,
        persist_directory=str(DATABASE_DIR),
    )
    bm25_indices[lang] = LatinBM25Index(lang)
    print(f"Connected to quran_{lang} (Dense + BM25 RRF)")

_arabic_retriever = None


def get_arabic_retriever() -> ArabicHybridRetriever:
    """Return the shared Arabic hybrid retriever, creating it on first use."""
    global _arabic_retriever
    if _arabic_retriever is None:
        _arabic_retriever = ArabicHybridRetriever()
        print("Initialized Arabic 3-way hybrid retriever (Dense + Normalized Sparse + BM25)")
    return _arabic_retriever


def retrieve_verses(question: str, language: str = "english", top_k: int = 5) -> list[dict]:
    """Retrieve the highest-ranked Quran verses for a supported language.

    Arabic uses dense, sparse, and BM25 rankings fused with RRF. English and
    French use dense ChromaDB search and BM25 rankings fused with RRF.

    Args:
        question: Query text in the selected language.
        language: Canonical language name.
        top_k: Number of verse records to return.

    Raises:
        ValueError: If ``top_k`` is not positive or the language is unsupported.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError("Language must be arabic, english, or french.")

    if language == "arabic":
        return get_arabic_retriever().retrieve(question, top_k=top_k)

    # Clean boilerplate words ("Quran", "Coran", "verses", etc.) before Chroma dense search
    cleaned_q = clean_latin_query(question, language)
    dense_results = vector_stores[language].similarity_search_with_score(cleaned_q, k=40)
    bm25_ranked = bm25_indices[language].rank(question, top_n=100)

    rrf_k = 60
    dense_w, bm25_w = 0.55, 0.45
    rrf_scores = {}

    for rank, (doc, _dist) in enumerate(dense_results, start=1):
        ref = f"{doc.metadata['surah_id']}:{doc.metadata['ayah_id']}"
        idx = _REF_TO_INDEX.get(ref)
        if idx is not None:
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + dense_w / (rrf_k + rank)

    for rank, idx in enumerate(bm25_ranked, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + bm25_w / (rrf_k + rank)

    sorted_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:top_k]
    max_rrf = (dense_w + bm25_w) / (rrf_k + 1)

    verses = []
    for idx in sorted_indices:
        full = _DATASET[idx]
        sid = full["surah_id"]
        aid = full["ayah_id"]
        ref = f"{sid}:{aid}"
        norm_score = min(0.99, rrf_scores[idx] / max_rrf)

        verses.append({
            "surah_id": sid,
            "ayah_id": aid,
            "ref": ref,
            "surah_name_ar": full.get("surah_name_ar", f"سورة {sid}"),
            "surah_name_lat": full.get("surah_name_lat", f"Surah {sid}"),
            "text": full[language],
            "arabic": full.get("arabic", ""),
            "english": full.get("english", ""),
            "french": full.get("french", ""),
            "score": round(float(norm_score), 4),
            "distance": round(float(1.0 - norm_score), 4),
        })

    return verses


if __name__ == "__main__":
    lang = input("Choose language (arabic/english/french): ").strip().lower()
    q = input("Enter your question: ").strip()

    for verse in retrieve_verses(question=q, language=lang, top_k=5):
        print(f"\nReference: {verse['ref']} ({verse['surah_name_lat']})")
        print("Text:", verse["text"])
        print("Score:", verse["score"], "| Distance:", verse["distance"])
