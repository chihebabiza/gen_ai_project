"""Provide boilerplate-aware BM25 ranking for English and French Quran text."""

import math
import re
from collections import Counter, defaultdict

import numpy as np

from dataset_tools.quran_metadata import load_quran_corpus

STOPWORDS_EN = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "does", "do", "did", "is", "are", "was", "were", "be", "been", "being",
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "about", "from", "by", "as", "into", "through", "during",
    "quran", "koran", "verse", "verses", "surah", "ayah", "say", "says",
    "said", "mention", "mentions", "mentioned", "speak", "speaks", "tell",
    "importance", "important", "god", "allah", "lord",
}

STOPWORDS_FR = {
    "que", "quoi", "quel", "quels", "quelle", "quelles", "qui", "ou", "où",
    "quand", "comment", "pourquoi", "est", "sont", "fait", "dit", "parle",
    "parlent", "mentionne", "mentionnent", "le", "la", "les", "un", "une",
    "des", "du", "de", "d", "l", "au", "aux", "et", "ou", "en", "dans",
    "sur", "pour", "par", "avec", "sans", "sujet", "propos", "coran",
    "verset", "versets", "sourate", "importance", "dieu", "allah", "seigneur",
}


def clean_latin_query(text: str, language: str) -> str:
    """Remove boilerplate question/corpus words so dense & BM25 focus on topic terms."""
    stops = STOPWORDS_EN if language == "english" else STOPWORDS_FR
    tokens = re.findall(r"[a-zA-ZÀ-ÿ0-9']+", text.lower())
    # Split French elisions like l'importance or d'allah
    expanded = []
    for tok in tokens:
        for part in tok.split("'"):
            if part:
                expanded.append(part)
    kept = [t for t in expanded if t not in stops and len(t) > 1]
    return " ".join(kept) if kept else text


def _stem_latin(word: str) -> str:
    """Remove one supported English or French suffix when a stem remains."""
    for suf in ("ements", "ement", "ations", "ation", "ments", "ment", "ences", "ence", "ances", "ance", "ies", "ing", "ed", "es", "s"):
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[: -len(suf)]
    return word


def _tokenize_latin_bm25(text: str, language: str, filter_stops: bool = False) -> list[str]:
    """Tokenize and lightly stem Latin-script text for BM25 indexing or search."""
    stops = STOPWORDS_EN if language == "english" else STOPWORDS_FR
    raw = re.findall(r"[a-zA-ZÀ-ÿ0-9]+", text.lower())
    out = []
    for tok in raw:
        if filter_stops and tok in stops:
            continue
        if len(tok) <= 1:
            continue
        out.append(_stem_latin(tok))
    return out


class LatinBM25Index:
    """Build and query an inverted BM25 index over one Quran translation."""

    def __init__(self, language: str, k1: float = 1.5, b: float = 0.75):
        """Index all corpus verses for the selected language.

        Args:
            language: Dataset field to index, normally ``english`` or ``french``.
            k1: BM25 term-frequency saturation parameter.
            b: BM25 document-length normalization parameter.
        """
        self.language = language
        self.k1 = k1
        self.b = b
        self.dataset, _ = load_quran_corpus()
        self.num_docs = len(self.dataset)

        postings = defaultdict(list)
        doc_lens = np.zeros(self.num_docs, dtype=np.float32)

        for idx, verse in enumerate(self.dataset):
            toks = _tokenize_latin_bm25(verse[language], language, filter_stops=False)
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

    def rank(self, query: str, top_n: int = 200) -> list[int]:
        """Return verse dataset indices ranked by BM25 score.

        Stopwords are removed when possible; if that leaves no query tokens,
        the query is tokenized again without stopword filtering.
        """
        qtoks = _tokenize_latin_bm25(query, self.language, filter_stops=True)
        if not qtoks:
            qtoks = _tokenize_latin_bm25(query, self.language, filter_stops=False)

        scores = np.zeros(self.num_docs, dtype=np.float32)
        for qt in set(qtoks):
            plist = self.postings.get(qt)
            if not plist:
                continue
            w_idf = self.idf[qt]
            for idx, tf in plist:
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[idx] += w_idf * (tf * (self.k1 + 1.0)) / denom

        pos = np.flatnonzero(scores > 0)
        if len(pos) == 0:
            return []
        ranked = pos[np.argsort(scores[pos])[::-1]][:top_n]
        return [int(i) for i in ranked]
