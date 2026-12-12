"""Implement Arabic Quran retrieval using dense, sparse, and BM25 ranking."""

import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from dataset_tools.quran_metadata import load_quran_corpus
from embeddings.bge_embeddings import get_bge_m3_model

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EMBEDDINGS_DIR = PROJECT_ROOT / "05_DATASETS" / "bge_m3"
DENSE_PATH = EMBEDDINGS_DIR / "arabic_embeddings.npy"
SPARSE_PATH = EMBEDDINGS_DIR / "arabic_sparse_embeddings_normalized.npz"

STOPWORDS_AR = {
    "ما", "ماذا", "هي", "هو", "هم", "هل", "كيف", "اين", "متي", "لماذا", "كم", "اي",
    "في", "من", "عن", "الي", "علي", "مع", "بن", "او", "و", "ثم", "ان", "لا", "لم", "لن",
    "القران", "قران", "الكريم", "الله", "ايه", "ايات", "سوره", "يقول", "ذكر", "ذكرت",
    "تقول", "جاء", "ورد", "اهميه", "حكم", "معني", "تفسير", "التي", "الذي", "الذين",
    "اللتي", "ماهو", "ماهي", "حديث", "احاديث", "النبي", "الرسول", "قال", "حول", "شان",
}


def normalize_arabic(text: str) -> str:
    """Normalize Arabic text by removing diacritics, tatweel, punctuation, and standardizing letters."""
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("ـ", "")
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")
    text = re.sub(r"[^\u0621-\u064A0-9\s]", " ", text)
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def light_stem_arabic(word: str) -> str:
    """Lightweight Arabic prefix/suffix stemmer for morphological recall across Quranic inflections."""
    for pref in ("وبال", "فبال", "وكال", "ولل", "فلل", "بال", "وال", "فال", "كال", "لل", "ال"):
        if word.startswith(pref) and len(word) - len(pref) >= 3:
            word = word[len(pref):]
            break
    else:
        if word and word[0] in ("و", "ف", "ب", "ك", "ل") and len(word) >= 4:
            word = word[1:]

    for suf in ("ات", "ون", "ين", "ان", "هم", "هن", "كم", "كن", "نا", "ها", "وا", "ه", "ي"):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            word = word[:-len(suf)]
            break

    return word


def tokenize_arabic_bm25(text: str, filter_stopwords: bool = False) -> list[str]:
    """Normalize, optionally filter question/corpus stopwords, and light-stem Arabic tokens."""
    norm = normalize_arabic(text)
    tokens = []
    for tok in norm.split():
        if filter_stopwords and (
            tok in STOPWORDS_AR or (tok.startswith("ال") and tok[2:] in STOPWORDS_AR)
        ):
            continue
        stem = light_stem_arabic(tok)
        if filter_stopwords and stem in STOPWORDS_AR:
            continue
        tokens.append(stem)
    return tokens


def clean_arabic_query(text: str) -> str:
    """Strip Arabic stopwords while keeping content words for dense/sparse query encoding."""
    norm = normalize_arabic(text)
    kept = [
        tok for tok in norm.split()
        if tok not in STOPWORDS_AR and not (tok.startswith("ال") and tok[2:] in STOPWORDS_AR)
    ]
    return " ".join(kept) if kept else norm


class ArabicHybridRetriever:
    """Fuse three Arabic Quran retrieval signals using reciprocal rank fusion.

    The retriever combines dense BGE-M3 vectors, normalized sparse lexical
    vectors, and a light-stemmed BM25 index.
    """

    def __init__(
        self,
        dense_weight: float = 0.25,
        sparse_weight: float = 0.35,
        bm25_weight: float = 0.40,
        rrf_k: int = 60,
        candidate_k: int = 1000,
    ):
        """Load retrieval artifacts and build the in-memory BM25 index.

        Args:
            dense_weight: RRF weight for dense ranking.
            sparse_weight: RRF weight for sparse ranking.
            bm25_weight: RRF weight for BM25 ranking.
            rrf_k: Reciprocal-rank fusion smoothing constant.
            candidate_k: Maximum candidates retained from each ranking.
        """
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

        self.dataset, _ = load_quran_corpus()
        self.num_docs = len(self.dataset)
        self.model = get_bge_m3_model()

        # 1. Load normalized dense Arabic embeddings (shape: 6236 x 1024)
        self.dense_embeddings = np.load(DENSE_PATH)
        if self.dense_embeddings.shape[0] != self.num_docs:
            raise ValueError("Arabic dense embedding count does not match Quran dataset.")

        # 2. Load normalized Arabic sparse embeddings into a fast CSR matrix
        archive = np.load(SPARSE_PATH)
        token_ids = archive["token_ids"]
        token_weights = archive["token_weights"]
        offsets = archive["offsets"]
        if len(offsets) != self.num_docs + 1:
            raise ValueError("Arabic sparse embedding offsets do not match Quran dataset.")

        self.vocab_size = int(token_ids.max()) + 1 if len(token_ids) else 1
        self.sparse_matrix = csr_matrix(
            (token_weights.astype(np.float32), token_ids.astype(np.int32), offsets.astype(np.int64)),
            shape=(self.num_docs, self.vocab_size),
        )

        # 3. Build inverted BM25 index over light-stemmed normalized Arabic verses
        self._build_bm25_index()

    def _build_bm25_index(self, k1: float = 1.5, b: float = 0.75):
        """Build postings, document lengths, and IDF values for Quran verses."""
        self.bm25_k1 = k1
        self.bm25_b = b
        postings = defaultdict(list)
        doc_lens = np.zeros(self.num_docs, dtype=np.float32)

        for idx, verse in enumerate(self.dataset):
            toks = tokenize_arabic_bm25(verse["arabic"], filter_stopwords=False)
            doc_lens[idx] = len(toks)
            for term, tf in Counter(toks).items():
                postings[term].append((idx, tf))

        self.doc_lens = doc_lens
        self.avgdl = float(doc_lens.mean()) if self.num_docs else 1.0
        self.postings = dict(postings)
        self.idf = {
            term: math.log((self.num_docs - len(plist) + 0.5) / (len(plist) + 0.5) + 1.0)
            for term, plist in postings.items()
        }

    def _bm25_scores(self, query: str) -> np.ndarray:
        """Score every indexed verse against a normalized Arabic query."""
        qtoks = tokenize_arabic_bm25(query, filter_stopwords=True)
        if not qtoks:
            qtoks = tokenize_arabic_bm25(query, filter_stopwords=False)

        scores = np.zeros(self.num_docs, dtype=np.float32)
        for qt in set(qtoks):
            plist = self.postings.get(qt)
            if not plist:
                continue
            w_idf = self.idf[qt]
            for idx, tf in plist:
                dl = self.doc_lens[idx]
                denom = tf + self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * dl / self.avgdl)
                scores[idx] += w_idf * (tf * (self.bm25_k1 + 1.0)) / denom
        return scores

    def retrieve(self, question: str, top_k: int = 5) -> list[dict]:
        """Return the top verses after fusing dense, sparse, and BM25 rankings.

        Each result includes verse references, Arabic and translated text, and
        normalized relevance and distance scores.
        """
        cleaned_query = clean_arabic_query(question)

        # Encode cleaned Arabic query once for both dense and sparse heads
        encoded = self.model.encode(
            [cleaned_query],
            batch_size=1,
            max_length=512,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )

        query_dense = encoded["dense_vecs"][0]
        norm = np.linalg.norm(query_dense)
        if norm > 0:
            query_dense = query_dense / norm

        dense_scores = self.dense_embeddings @ query_dense
        dense_ranking = np.argsort(dense_scores)[::-1][: self.candidate_k]

        # Sparse CSR dot product
        lexical = encoded["lexical_weights"][0]
        q_indices = []
        q_vals = []
        for tid, weight in lexical.items():
            tid_int = int(tid)
            if 0 <= tid_int < self.vocab_size:
                q_indices.append(tid_int)
                q_vals.append(float(weight))

        if q_indices:
            q_vec = csr_matrix(
                (np.array(q_vals, dtype=np.float32), (np.array(q_indices, dtype=np.int32), np.zeros(len(q_indices), dtype=np.int32))),
                shape=(self.vocab_size, 1),
            )
            sparse_scores = (self.sparse_matrix @ q_vec).toarray().ravel()
        else:
            sparse_scores = np.zeros(self.num_docs, dtype=np.float32)

        sparse_pos = np.flatnonzero(sparse_scores > 0)
        sparse_ranking = sparse_pos[np.argsort(sparse_scores[sparse_pos])[::-1]][: self.candidate_k]

        # Arabic light-stemmed BM25
        bm25_scores = self._bm25_scores(question)
        bm25_pos = np.flatnonzero(bm25_scores > 0)
        bm25_ranking = bm25_pos[np.argsort(bm25_scores[bm25_pos])[::-1]][: self.candidate_k]

        # 3-way Reciprocal Rank Fusion
        rrf_scores = np.zeros(self.num_docs, dtype=np.float64)
        for rank, idx in enumerate(dense_ranking, start=1):
            rrf_scores[idx] += self.dense_weight / (self.rrf_k + rank)
        for rank, idx in enumerate(sparse_ranking, start=1):
            rrf_scores[idx] += self.sparse_weight / (self.rrf_k + rank)
        for rank, idx in enumerate(bm25_ranking, start=1):
            rrf_scores[idx] += self.bm25_weight / (self.rrf_k + rank)

        top_indices = np.argsort(rrf_scores)[::-1][:top_k]
        max_possible_rrf = (self.dense_weight + self.sparse_weight + self.bm25_weight) / (self.rrf_k + 1)

        results = []
        for idx in top_indices:
            verse = self.dataset[int(idx)]
            norm_score = float(min(0.99, rrf_scores[int(idx)] / max_possible_rrf))
            results.append({
                "surah_id": verse["surah_id"],
                "ayah_id": verse["ayah_id"],
                "ref": f"{verse['surah_id']}:{verse['ayah_id']}",
                "surah_name_ar": verse["surah_name_ar"],
                "surah_name_lat": verse["surah_name_lat"],
                "text": verse["arabic"],
                "arabic": verse["arabic"],
                "english": verse["english"],
                "french": verse["french"],
                "score": round(norm_score, 4),
                "distance": round(1.0 - norm_score, 4),
            })

        return results
