import re
import time
import unicodedata

from langchain_ollama import ChatOllama
from retrieval.langchain_retrieval import retrieve_verses

# ==========================================
# 1. CONFIGURATION
# ==========================================

SUPPORTED_LANGUAGES = {
    "1": "arabic",
    "2": "english",
    "3": "french",
}

LANG_CODE_TO_NAME = {
    "ar": "arabic",
    "en": "english",
    "fr": "french",
    "arabic": "arabic",
    "english": "english",
    "french": "french",
}

LANGUAGE_NAMES = {
    "arabic": "Arabic",
    "english": "English",
    "french": "French",
}

FALLBACK_MESSAGES = {
    "arabic": "غير موجود في النص المقدَّم.",
    "english": "Not found in the provided text.",
    "french": "Non trouvé dans le texte fourni.",
}

ERROR_MESSAGES = {
    "arabic": "حدث خطأ تقني أثناء معالجة سؤالك. يُرجى المحاولة مرة أخرى.",
    "english": "A technical error occurred while processing your question. Please try again.",
    "french": "Une erreur technique s'est produite lors du traitement de votre question. Veuillez réessayer.",
}

GROUNDED_INTROS = {
    "arabic": "الآيات القرآنية التالية من النص المسترجع تتعلق بسؤالك:",
    "english": "The following Quranic verses from the retrieved text address your question:",
    "french": "Les versets coraniques suivants extraits du texte retrouvé répondent à votre question :",
}

REFUSAL_MESSAGES = {
    "not_found": FALLBACK_MESSAGES,
    "fatwa": {
        "arabic": "هذا النظام يقتصر على الاستشهاد بالآيات القرآنية ولا يُصدر فتاوى أو أحكاماً شرعية. يُرجى الرجوع إلى أهل العلم المختصين.",
        "english": "This system only cites Quranic texts and does not issue religious rulings (fatwa). Please consult a qualified scholar.",
        "french": "Ce système cite uniquement les textes coraniques et n'émet pas d'avis juridiques (fatwa). Veuillez consulter un savant qualifié.",
    },
    "interpretation": {
        "arabic": "هذا النظام يستشهد بالآيات القرآنية دون تفسيرها. للاطلاع على المعاني يُرجى الرجوع إلى كتب التفسير المعتمدة أو أهل العلم.",
        "english": "This system cites Quranic texts without interpreting them. For commentary, please refer to recognized works of tafsir or qualified scholars.",
        "french": "Ce système cite les textes coraniques sans les interpréter. Pour un commentaire, reportez-vous aux ouvrages de tafsir reconnus ou à des savants qualifiés.",
    },
}

_FATWA_PATTERNS = [
    r"\b(fatwa|halal|haram|permissible|allowed|forbidden|lawful|unlawful|sinful|ruling)\b",
    r"\bis it (okay|ok|allowed|permissible|halal|haram|forbidden|sin)\b",
    r"\b(est-il|est il)\s+(permis|licite|autorise|autorisé|interdit|haram|halal)\b",
    r"\b(avis juridique|fatwa|licite|illicite)\b",
    r"(هل يجوز|ما حكم|أيجوز|حلال ام حرام|حلال أم حرام|فتوى|حكم شرعي)",
]

_INTERPRETATION_PATTERNS = [
    r"\b(hidden meaning|deep meaning|symbolic meaning|interpret|interpretation|tafsir|tafseer|exegesis)\b",
    r"\b(sens cache|sens caché|interpretation|interprétation|interpreter|interpréter|tafsir|signification cachee|signification cachée)\b",
    r"(المعنى الخفي|المعنى الباطني|التفسير الباطني|تفسير الآية|تفسير الايه|ما المقصود بالآية|ما المقصود بالايه)",
]

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


# ==========================================
# 2. INITIALIZE LOCAL LLM
# ==========================================

print("Initializing Qwen2.5 3B through LangChain...")

selector_llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0.0,
    num_predict=48,
)

# Retained for compatibility with diagnostics/tests importing `llm`
llm = selector_llm

print("Qwen2.5 3B initialized successfully.")


# ==========================================
# 3. GUARDRAILS & HELPERS
# ==========================================

def normalize_language(language: str) -> str:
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


def _normalize_for_intent(text: str) -> str:
    t = unicodedata.normalize("NFD", text.lower())
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    t = re.sub(r"[أإآٱ]", "ا", t)
    return unicodedata.normalize("NFC", t)


def _strip_arabic_diacritics(text: str) -> str:
    t = unicodedata.normalize("NFD", text)
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", t)


def detect_refusal_intent(question: str) -> str | None:
    """Detect explicit requests for fatwas (rulings) or tafsir/hidden interpretation."""
    norm_q = _normalize_for_intent(question)
    for pat in _FATWA_PATTERNS:
        if re.search(pat, norm_q):
            return "fatwa"
    for pat in _INTERPRETATION_PATTERNS:
        if re.search(pat, norm_q):
            return "interpretation"
    return None


def build_context(verses: list[dict], language: str = "english") -> str:
    context_parts = []
    for verse in verses:
        reference = f"{verse['surah_id']}:{verse['ayah_id']}"
        txt = verse["text"]
        if language == "arabic":
            txt = _strip_arabic_diacritics(txt)
        context_parts.append(f"[{reference}] {txt}")
    return "\n".join(context_parts)


def extract_references(text: str) -> list[str]:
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


def check_relevance(question: str, context: str) -> bool:
    if not context or not context.strip():
        return False

    relevance_prompt = f"""Determine whether AT LEAST ONE of the Quran verses below relates to the question.
Reply ONLY YES or NO.

Question: {question}

Verses:
{context}

Decision:"""

    response = selector_llm.invoke(relevance_prompt)
    return response.content.strip().upper().startswith("YES")


# ==========================================
# 4. GENERATE GROUNDED ANSWER
# ==========================================

def generate_answer(question: str, context: str, language: str, verses: list[dict]) -> str:
    if language not in LANGUAGE_NAMES:
        raise ValueError("Unsupported language.")

    fallback = FALLBACK_MESSAGES[language]
    by_ref = {f"{v['surah_id']}:{v['ayah_id']}": v for v in verses}

    # Single-pass reference selection: Qwen2.5 selects ONLY the relevant
    # [surah:ayah] references (or NOT_FOUND if off-topic), and we hydrate the
    # verbatim verse text directly from the verified Tanzil database.
    prompt = f"""You are a respectful assistant for a Quran Question-Answering system.
Read the question and the 5 retrieved Quran verses below.

Task:
- Select ONLY the verse references [surah:ayah] from the list below that relate to or answer the question.
- Reply ONLY with those references in brackets, e.g.: [2:153] [2:45]
- Do NOT explain, do NOT interpret, and do NOT invent references.
- If the question is completely unrelated to ALL 5 verses (such as sports, prices, modern news, or unrelated trivia), reply ONLY with: NOT_FOUND

Verses:
{context}

Question: {question}

Relevant references (or NOT_FOUND):"""

    response = selector_llm.invoke(prompt)

    raw = response.content.strip().translate(_ARABIC_DIGITS)

    # Accept NOT_FOUND only as a complete response
    if raw.upper() == "NOT_FOUND":
        return fallback

    # Extract only explicitly bracketed Quran references
    bracketed_refs = re.findall(
        r"\[\s*(\d{1,3})\s*:\s*(\d{1,3})\s*\]",
        raw,
    )

    valid_refs = []
    for surah, ayah in bracketed_refs:
        ref = f"{int(surah)}:{int(ayah)}"

        if ref in by_ref and ref not in valid_refs:
            valid_refs.append(ref)

    if not valid_refs:
        return fallback

    valid_refs = [r for r in extract_references(raw) if r in by_ref]
    if not valid_refs:
        return fallback

    lines = [GROUNDED_INTROS[language]]
    for ref in valid_refs:
        v = by_ref[ref]
        surah_label = v.get("surah_name_ar", "") if language == "arabic" else v.get("surah_name_lat", "")
        lines.append(f"- [{ref}] ({surah_label}): {v['text']}")

    return "\n".join(lines)


# ==========================================
# 5. STRUCTURED RAG PIPELINE (FOR API & UI)
# ==========================================

def _format_citation(verse: dict) -> dict:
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
    """Run full respectful RAG pipeline and return structured JSON-ready response."""
    t0 = time.perf_counter()
    lang = normalize_language(language)

    if not isinstance(question, str) or not question.strip():
        return {
            "status": "refused",
            "refusal_type": "not_found",
            "answer": REFUSAL_MESSAGES["not_found"][lang],
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": [],
        }
    if len(question) > 2000:
        return {
            "status": "refused",
            "refusal_type": "not_found",
            "answer": REFUSAL_MESSAGES["not_found"][lang],
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": [],
        }

    # 1. Respectful guardrail: refuse fatwas and tafsir/interpretation requests immediately
    intent = detect_refusal_intent(question)
    if intent is not None:
        return {
            "status": "refused",
            "refusal_type": intent,
            "answer": REFUSAL_MESSAGES[intent][lang],
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": [],
        }

    # 2. Retrieve top-k Quran verses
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

    if not verses:
        return {
            "status": "refused",
            "refusal_type": "not_found",
            "answer": FALLBACK_MESSAGES[lang],
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": [],
        }

    # 3. Generate verified, grounded answer (with out-of-corpus refusal check)
    try:
        context = build_context(verses, language=lang)
        answer = generate_answer(
            question=question,
            context=context,
            language=lang,
            verses=verses,
        )
    except Exception:
        return {
            "status": "error",
            "refusal_type": None,
            "answer": ERROR_MESSAGES[lang],
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": retrieved_refs,
        }

    if answer == FALLBACK_MESSAGES[lang]:
        return {
            "status": "refused",
            "refusal_type": "not_found",
            "answer": answer,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": retrieved_refs,
        }

    # 4. Match citations to retrieved database records
    if not validate_references(answer, verses):
        return {
            "status": "refused",
            "refusal_type": "not_found",
            "answer": FALLBACK_MESSAGES[lang],
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": retrieved_refs,
        }

    cited_refs = set(extract_references(answer))    
    cited_verses = [
        v for v in verses
        if f"{v['surah_id']}:{v['ayah_id']}" in cited_refs
    ]

    # Fail safely if the model did not provide a valid citation
    if not cited_verses:
        return {
            "status": "refused",
            "refusal_type": "not_found",
            "answer": FALLBACK_MESSAGES[lang],
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "citations": [],
            "retrieved_refs": retrieved_refs,
        }

    citations = [_format_citation(v) for v in cited_verses]

    return {
        "status": "answered",
        "refusal_type": None,
        "answer": answer,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
        "citations": citations,
        "retrieved_refs": retrieved_refs,
    }


# ==========================================
# 6. CLI APPLICATION
# ==========================================

def main():
    print("\n====================================")
    print("MULTILINGUAL QURAN RAG SYSTEM")
    print("====================================")
    print("\nChoose your language:")
    print("1 - Arabic")
    print("2 - English")
    print("3 - French")

    choice = input("\nYour choice: ").strip()
    if choice not in SUPPORTED_LANGUAGES:
        raise ValueError("Invalid language choice.")

    language = SUPPORTED_LANGUAGES[choice]
    question = input("\nAsk your Quran question: ").strip()
    if not question:
        raise ValueError("Question cannot be empty.")

    result = answer_question_structured(question, language=language, top_k=5)

    print("\n====================================")
    print(f"STATUS: {result['status'].upper()} ({result['latency_ms']} ms)")
    print("====================================")
    print(result["answer"])

    if result["citations"]:
        print("\n====================================")
        print("CITED VERSES")
        print("====================================")
        for cit in result["citations"]:
            print(f"\n[{cit['ref']}] {cit['label']['en']} | score={cit['score']:.4f}")
            print("AR:", cit["arabic"])
            if language != "arabic":
                key = "en" if language == "english" else "fr"
                print(f"{language.upper()}:", cit["translation"][key])


if __name__ == "__main__":
    main()
