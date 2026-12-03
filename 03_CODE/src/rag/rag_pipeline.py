
import re

from langchain_ollama import ChatOllama
from retrieval.langchain_retrieval import retrieve_verses

# ==========================================
# 1. CONFIGURATION
# ==========================================

SUPPORTED_LANGUAGES = {
    "1": "english",
    "2": "french"
}

LANGUAGE_NAMES = {
    "english": "English",
    "french": "French"
}

FALLBACK_MESSAGES = {
    "english": "Not found in the provided text.",
    "french": "Non trouvé dans le texte fourni."
}


# ==========================================
# 2. INITIALIZE LOCAL LLM
# ==========================================

print("Initializing Qwen2.5 3B through LangChain...")

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0.1
)

print("Qwen2.5 3B initialized successfully.")


# ==========================================
# 3. BUILD QURAN CONTEXT
# ==========================================

def build_context(verses):

    context_parts = []

    for verse in verses:

        reference = (
            f"{verse['surah_id']}:{verse['ayah_id']}"
        )

        context_parts.append(
            f"Reference: {reference}\n"
            f"Quran translation: {verse['text']}"
        )

    return "\n\n".join(context_parts)


# ==========================================
# 4. VALIDATE QURAN REFERENCES
# ==========================================

def validate_references(answer, verses):

    allowed_references = {
        f"{verse['surah_id']}:{verse['ayah_id']}"
        for verse in verses
    }

    generated_references = re.findall(
        r'\b(\d{1,3})\s*:\s*(\d{1,3})\b',
        answer
    )

    for surah, ayah in generated_references:

        reference = f"{int(surah)}:{int(ayah)}"

        if reference not in allowed_references:

            print(
                f"WARNING: Invalid reference detected: {reference}"
            )

            return False

    return True


def check_relevance(question, context):
    if not context or not context.strip():
        return False

    relevance_prompt = f"""
You are a strict relevance checker for a Quran question-answering system.

Determine whether the provided Quran verses contain information
that directly helps answer the question.

Rules:
- Return YES only if the verses contain information relevant
  to answering the question.
- Return NO if the question is unrelated to the Quran verses.
- Do not answer the question.
- Do not provide explanations.
- Return exactly YES or NO.

Question:
{question}

Retrieved Quran verses:
{context}

Decision:
"""

    response = llm.invoke(relevance_prompt)

    decision = response.content.strip().upper()

    return decision == "YES"


# ==========================================
# 5. GENERATE GROUNDED ANSWER
# ==========================================

def generate_answer(question, context, language, verses):

    if language not in LANGUAGE_NAMES:
        raise ValueError("Unsupported language.")

    # Teacher's original prompt.
    prompt = f"""
You are a respectful assistant.

Answer ONLY using the verses below.
Cite the exact verse number (surah : ayah).
Do not interpret.

Verses:
{context}

Question: {question}

Answer (with verse numbers):
"""

    response = llm.invoke(prompt)

    answer = response.content.strip()

    # Validate generated references.
    if not validate_references(answer, verses):

        print("Invalid Quran reference detected.")

        return FALLBACK_MESSAGES[language]

    return answer


# ==========================================
# 6. MAIN APPLICATION
# ==========================================

def main():

    print("\n====================================")
    print("MULTILINGUAL QURAN RAG SYSTEM")
    print("====================================")

    print("\nChoose your language:")
    print("1 - English")
    print("2 - French")

    choice = input("\nYour choice: ").strip()

    if choice not in SUPPORTED_LANGUAGES:
        raise ValueError("Invalid language choice.")

    language = SUPPORTED_LANGUAGES[choice]

    question = input("\nAsk your Quran question: ").strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    print("\nRetrieving relevant Quran verses...")

    verses = retrieve_verses(
        question=question,
        language=language,
        top_k=5
    )

    if not verses:
        print("No Quran verses were retrieved.")
        print(FALLBACK_MESSAGES[language])
        return


    context = build_context(verses)

    print("\nChecking whether the retrieved verses are relevant...")

    if not check_relevance(question, context):

        print("\n====================================")
        print("ANSWER")
        print("====================================")

        print(FALLBACK_MESSAGES[language])
        return

    print("\nGenerating answer with Qwen2.5 3B...")


    answer = generate_answer(
        question=question,
        context=context,
        language=language,
        verses=verses
    )

    print("\n====================================")
    print("GENERATED ANSWER")
    print("====================================")

    print(answer)

    print("\n====================================")
    print("RETRIEVED VERSES")
    print("====================================")

    for verse in verses:

        print(
            f"\n{verse['surah_id']}:{verse['ayah_id']} "
            f"(distance: {verse['distance']:.4f})"
        )

        print(verse["text"])


# ==========================================
# 7. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
