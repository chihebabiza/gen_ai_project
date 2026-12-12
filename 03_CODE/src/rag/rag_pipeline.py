"""Generate citation-grounded Quran answers from retrieved verse passages."""

import re
import time
import unicodedata

from langchain_ollama import ChatOllama
from retrieval.langchain_retrieval import retrieve_verses

# ==========================================
# 1. CONFIGURATION
# ==========================================

LANG_CODE_TO_NAME = {
    "ar": "arabic",
    "en": "english",
    "fr": "french",
    "arabic": "arabic",
    "english": "english",
    "french": "french",
}

NOT_FOUND_MESSAGE = "Not found in the provided text."

ERROR_MESSAGES = {
    "arabic": "حدث خطأ تقني أثناء معالجة سؤالك. يُرجى المحاولة مرة أخرى.",
    "english": "A technical error occurred while processing your question. Please try again.",
    "french": "Une erreur technique s'est produite lors du traitement de votre question. Veuillez réessayer.",
}

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

ANSWER_PROMPT = """You are a respectful assistant. Answer ONLY using the verses below.
Cite the exact verse number (surah : ayah) . Do not interpret.
If the answer is not in the verses, say: "Not found in the provided text."

Verses :
{verses}

Question: {question}

Answer (with verse numbers):"""


# ==========================================
# 2. INITIALIZE LOCAL LLM
# ==========================================

print("Initializing Qwen2.5 3B through LangChain...")

answer_llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0.0,
    num_predict=1024,
)

# Retained for compatibility with diagnostics/tests importing `llm`
llm = answer_llm

print("Qwen2.5 3B initialized successfully.")


# ==========================================
# 3. GUARDRAILS & HELPERS
# ==========================================

def normalize_language(language: str) -> str:
    """Convert a supported language code or name to its canonical name.

    An empty or missing value defaults to English.

    Raises:
        ValueError: If the value is not Arabic, English, or French.
    """
    if language is None or language == "":
        key = "english"
    elif isinstance(language, str):
        key = language.strip().lower()
    else:
        raise ValueError(
            "Unsupported language. Choose arabic, english, or french."
        )

    if key not in LANG_CODE_TO_NAME:
        raise ValueError(
            "Unsupported language. Choose arabic, english, or french."
        )

    return LANG_CODE_TO_NAME[key]


def _strip_arabic_diacritics(text: str) -> str:
    """Remove Arabic combining marks while preserving normalized text."""
    t = unicodedata.normalize("NFD", text)
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", t)


def build_context(verses: list[dict], language: str = "english") -> str:
    """Format retrieved verses as labeled context for the answer model.

    Arabic text has its diacritics removed before it is sent to the model.
    """
    context_parts = []
    for verse in verses:
        reference = f"{verse['surah_id']}:{verse['ayah_id']}"
        txt = verse["text"]
        if language == "arabic":
            txt = _strip_arabic_diacritics(txt)
        context_parts.append(f"[{reference}] {txt}")
    return "\n".join(context_parts)


def extract_references(text: str) -> list[str]:
    """Extract unique, in-range ``surah:ayah`` references from model text."""
    if not isinstance(text, str) or not text:
        return []

    normalized = text.translate(_ARABIC_DIGITS)
    matches = re.findall(
        r"(?<!\d)(\d{1,3})\s*:\s*(\d{1,3})(?!\d)",
        normalized,
    )

    seen = []
    for surah, ayah in matches:
        surah_id = int(surah)
        ayah_id = int(ayah)

        if not (1 <= surah_id <= 114):
            continue

        if not (1 <= ayah_id <= 286):
            continue

        ref = f"{surah_id}:{ayah_id}"
        if ref not in seen:
            seen.append(ref)

    return seen


def validate_references(answer: str, verses: list[dict], require_citation: bool = True) -> bool:
    """Check that every answer reference belongs to the retrieved verse set.

    Args:
        answer: Text produced by the answer model.
        verses: Retrieved verse records that define the allowed references.
        require_citation: Whether the answer must include at least one reference.

    Returns:
        ``True`` only when the citation requirement is satisfied and all
        extracted references are in the retrieved set.
    """
    allowed_references = {
        f"{verse['surah_id']}:{verse['ayah_id']}"
        for verse in verses
    }
    generated_references = extract_references(answer)

    if require_citation and not generated_references:
        return False

    for ref in generated_references:
        if ref not in allowed_references:
            print(f"WARNING: Invalid reference detected: {ref}")
            return False

    return True


# ==========================================
# 4. GENERATE GROUNDED ANSWER
# ==========================================

def generate_answer(question: str, context: str) -> str:
    """Ask the local answer model to answer using only the supplied context."""
    prompt = ANSWER_PROMPT.format(verses=context, question=question)
    response = answer_llm.invoke(prompt)
    return response.content.strip()


def format_cited_verses(verses: list[dict]) -> str:
    """Render cited verse records as ``[surah:ayah] text`` lines."""
    return "\n".join(
        f"[{verse['surah_id']}:{verse['ayah_id']}] {verse['text']}"
        for verse in verses
    )

# ==========================================
# 5. STRUCTURED RAG PIPELINE (FOR API & UI)
# ==========================================

def _format_citation(verse: dict) -> dict:
    """Convert an internal verse record to the citation object returned by the API."""
    ref = f"{verse['surah_id']}:{verse['ayah_id']}"
    surah_ar = verse.get("surah_name_ar", f"سورة {verse['surah_id']}")
    surah_lat = verse.get("surah_name_lat", f"Surah {verse['surah_id']}")
    return {
        "ref": ref,
        "source": "quran",
        "label": {
            "ar": f"{surah_ar} {ref}",
            "en": f"{surah_lat} {ref}",
            "fr": f"{surah_lat} {ref}",
        },
        "arabic": verse.get("arabic", ""),
        "translation": {
            "en": verse.get("english", ""),
            "fr": verse.get("french", ""),
        },
        "narrator": None,
        "score": float(verse.get("score", 0.0)),
        "distance": float(verse.get("distance", 1.0)),
        "verified": True,
    }


def answer_question_structured(question: str, language: str = "english", top_k: int = 5) -> dict:
    """Run retrieval, answer generation, citation validation, and formatting.

    Invalid or unsupported questions are returned as refusals. Retrieval and
    generation failures are returned with ``status="error"``; successful
    answers contain citations hydrated from retrieved Quran records.

    Args:
        question: User's question, limited to 2,000 characters.
        language: Supported language code or canonical language name.
        top_k: Maximum number of verses to retrieve.

    Returns:
        A JSON-ready mapping with status, answer, latency, citations, and
        retrieved references.
    """
    t0 = time.perf_counter()
    lang = normalize_language(language)

    if not isinstance(question, str) or not question.strip():
        return {
            "status": "refused",
            "refusal_type": "not_found",
            "answer": NOT_FOUND_MESSAGE,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": [],
        }
    if len(question) > 2000:
        return {
            "status": "refused",
            "refusal_type": "not_found",
            "answer": NOT_FOUND_MESSAGE,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": [],
        }

    # 1. Retrieve top-k Quran verses
    try:
        verses = retrieve_verses(
            question=question,
            language=lang,
            top_k=top_k,
        )
        retrieved_refs = [
            f"{v['surah_id']}:{v['ayah_id']}" for v in verses
        ]
    except Exception:
        return {
            "status": "error",
            "refusal_type": None,
            "answer": ERROR_MESSAGES[lang],
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": [],
        }

    # 2. Let the model decide whether the retrieved verses answer the question
    try:
        context = build_context(verses, language=lang)
        answer = generate_answer(question=question, context=context)
    except Exception:
        return {
            "status": "error",
            "refusal_type": None,
            "answer": ERROR_MESSAGES[lang],
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": retrieved_refs,
        }

    if answer == NOT_FOUND_MESSAGE:
        return {
            "status": "refused",
            "refusal_type": "not_found",
            "answer": answer,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": retrieved_refs,
        }

    # Keep model citations within the retrieved records.
    if not validate_references(answer, verses):
        return {
            "status": "refused",
            "refusal_type": "not_found",
            "answer": NOT_FOUND_MESSAGE,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": retrieved_refs,
        }

    cited_refs = extract_references(answer)
    verses_by_ref = {
        f"{verse['surah_id']}:{verse['ayah_id']}": verse
        for verse in verses
    }
    cited_verses = [verses_by_ref[ref] for ref in cited_refs]

    # Fail safely if the model did not provide a valid citation
    if not cited_verses:
        return {
            "status": "refused",
            "refusal_type": "not_found",
            "answer": NOT_FOUND_MESSAGE,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": retrieved_refs,
        }

    answer = format_cited_verses(cited_verses)
    citations = [_format_citation(v) for v in cited_verses]

    return {
        "status": "answered",
        "refusal_type": None,
        "answer": answer,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
        "citations": citations,
        "retrieved_refs": retrieved_refs,
    }
