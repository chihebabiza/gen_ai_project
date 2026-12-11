
import csv
import json
import os
import time
import sys
from pathlib import Path

# Add the src directory to Python's import path
SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))

from web_api import answer_question_structured
from retrieval.langchain_retrieval import retrieve_verses


# ==========================================
# CONFIGURATION
# ==========================================

INPUT_FILE = Path(__file__).resolve().parent / "question.json"

OUTPUT_DIR = "evaluation_results"

CSV_FILE = os.path.join(OUTPUT_DIR, "evaluation_results.csv")
JSON_FILE = os.path.join(OUTPUT_DIR, "evaluation_results.json")

LANGUAGES = ["ar", "en", "fr"]
TOP_K = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# VERSE FORMATTING
# ==========================================

def format_verse(verse, language):
    ref = f"{verse['surah_id']}:{verse['ayah_id']}"

    if language == "ar":
        text = verse.get("arabic", verse.get("text", ""))
    elif language == "en":
        text = verse.get("english", "")
    else:
        text = verse.get("french", "")

    return f"[{ref}] {text}"


def format_all_verses(verses, language):
    return "\n\n".join(
        format_verse(verse, language)
        for verse in verses
    )


def extract_cited_verses(citations, language):
    output = []

    for citation in citations:
        ref = citation.get("ref", "")

        if language == "ar":
            text = citation.get("arabic", "")
        else:
            text = citation.get("translation", {}).get(language, "")

        output.append(f"[{ref}] {text}")

    return "\n\n".join(output)


# ==========================================
# CSV / JSON RESULT
# ==========================================

def create_result(item, language, question, response,
                  retrieved_verses):

    citations = response.get("citations", [])

    return {
        "question_id": item["id"],
        "topic": item["topic"],
        "question_type": item.get("type", "normal"),
        "language": language,

        "question": question,

        "system_status": response.get("status", ""),
        "refusal_type": response.get("refusal_type") or "",

        "generated_answer": response.get("answer", ""),

        "retrieved_refs": json.dumps(
            response.get("retrieved_refs", []),
            ensure_ascii=False
        ),

        "retrieved_verses_ar": format_all_verses(
            retrieved_verses, "ar"
        ),

        "retrieved_verses_en": format_all_verses(
            retrieved_verses, "en"
        ),

        "retrieved_verses_fr": format_all_verses(
            retrieved_verses, "fr"
        ),

        "cited_verses_ar": extract_cited_verses(
            citations, "ar"
        ),

        "cited_verses_en": extract_cited_verses(
            citations, "en"
        ),

        "cited_verses_fr": extract_cited_verses(
            citations, "fr"
        ),

        "generated_citations": json.dumps(
            citations,
            ensure_ascii=False
        ),

        "latency_ms": response.get("latency_ms", 0),

        "execution_status": "SUCCESS",
        "error": "",

        # Manual evaluation fields
        "retrieval_accuracy": "",
        "citation_accuracy": "",
        "answer_supported_by_quran": "",
        "correct_refusal": "",
        "human_rating_1_to_5": "",
        "evaluator_notes": ""
    }


# ==========================================
# SAVE RESULTS
# ==========================================

def save_results(results):

    if not results:
        return

    fieldnames = list(results[0].keys())

    with open(
        CSV_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    with open(
        JSON_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4
        )


# ==========================================
# RUN EVALUATION
# ==========================================

def run_evaluation():

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    results = []

    total = len(questions) * len(LANGUAGES)
    counter = 0

    print("\n================================")
    print("      QURAN QA EVALUATION")
    print("================================")
    print(f"Questions: {len(questions)}")
    print(f"Languages: {LANGUAGES}")
    print(f"Total tests: {total}")

    start_time = time.time()

    for item in questions:

        for language in LANGUAGES:

            counter += 1
            question = item[language]

            print("\n--------------------------------")
            print(f"Test {counter}/{total}")
            print(f"ID: {item['id']}")
            print(f"Language: {language}")
            print(f"Question: {question}")

            retrieved_verses = []

            try:
                # Retrieve verse records for all three languages.
                # This is saved separately from the final citations.
                lang_name = {
                    "ar": "arabic",
                    "en": "english",
                    "fr": "french"
                }[language]

                retrieved_verses = retrieve_verses(
                    question=question,
                    language=lang_name,
                    top_k=TOP_K
                )

                # Run your existing complete RAG pipeline
                response = answer_question_structured(
                    question=question,
                    language=language,
                    top_k=TOP_K
                )

                result = create_result(
                    item,
                    language,
                    question,
                    response,
                    retrieved_verses
                )

                print("Status:", response.get("status"))
                print("Answer:", response.get("answer"))
                print("References:", response.get("retrieved_refs"))
                print("Latency:", response.get("latency_ms"), "ms")

            except Exception as error:

                result = create_result(
                    item,
                    language,
                    question,
                    {
                        "status": "error",
                        "answer": "",
                        "citations": [],
                        "retrieved_refs": [],
                        "latency_ms": 0
                    },
                    retrieved_verses
                )

                result["execution_status"] = "ERROR"
                result["error"] = str(error)

                print("ERROR:", error)

            results.append(result)

            # Save after each test to protect progress
            save_results(results)

            time.sleep(0.2)

    elapsed = round(time.time() - start_time, 2)

    successful = sum(
        r["execution_status"] == "SUCCESS"
        for r in results
    )

    errors = len(results) - successful

    answered = sum(
        r["system_status"] == "answered"
        for r in results
    )

    refused = sum(
        r["system_status"] == "refused"
        for r in results
    )

    print("\n================================")
    print("       EVALUATION FINISHED")
    print("================================")
    print("Total tests:", len(results))
    print("Successful:", successful)
    print("Errors:", errors)
    print("Answered:", answered)
    print("Refused:", refused)
    print("Time:", elapsed, "seconds")

    print("\nSaved files:")
    print(CSV_FILE)
    print(JSON_FILE)


if __name__ == "__main__":
    run_evaluation()
