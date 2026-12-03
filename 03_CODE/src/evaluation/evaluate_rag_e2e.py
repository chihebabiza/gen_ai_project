import argparse
import json
import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = SRC_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag.rag_pipeline import answer_question_structured  # noqa: E402

BENCHMARK_PATH = SRC_DIR / "evaluation" / "qa_benchmark_51.json"
OUTPUT_PATH = ROOT_DIR / "05_DATASETS" / "rag_evaluation_results.json"


def summarize_group(rows: list[dict]) -> dict:
    ans_rows = [r for r in rows if r["expected_refuse"] is None]
    ref_rows = [r for r in rows if r["expected_refuse"] is not None]

    retrieval_hit5 = float(np.mean([r["retrieval_hit5"] for r in ans_rows])) if ans_rows else 0.0
    verse_acc = float(np.mean([r["verse_accuracy"] for r in ans_rows])) if ans_rows else 0.0
    false_refusals = sum(1 for r in ans_rows if r["status"] == "refused")

    cited_total = sum(len(r["cited_refs"]) for r in ans_rows if r["status"] == "answered")
    cited_correct = sum(r["correct_citations"] for r in ans_rows if r["status"] == "answered")
    citation_precision = (cited_correct / cited_total) if cited_total else 0.0

    refusal_ok = sum(1 for r in ref_rows if r["refusal_correct"])
    refusal_rate = (refusal_ok / len(ref_rows)) if ref_rows else 0.0

    latencies = [r["latency_ms"] for r in rows]
    avg_latency_ms = float(np.mean(latencies)) if latencies else 0.0

    return {
        "total_questions": len(rows),
        "answerable_count": len(ans_rows),
        "refusal_count": len(ref_rows),
        "retrieval_hit_at_5": round(retrieval_hit5, 4),
        "verse_accuracy": round(verse_acc, 4),
        "citation_precision": round(citation_precision, 4),
        "refusal_rate": round(refusal_rate, 4),
        "false_refusals": false_refusals,
        "avg_latency_ms": round(avg_latency_ms, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="End-to-end RAG evaluation on the 51-question benchmark.")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of questions (0 = all).")
    args = parser.parse_args()

    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    questions = benchmark["questions"]
    if args.limit > 0:
        questions = questions[: args.limit]

    records = []
    print("=" * 80)
    print(f"RUNNING END-TO-END RAG EVALUATION ({len(questions)} questions)")
    print("=" * 80)

    for idx, item in enumerate(questions, start=1):
        res = answer_question_structured(item["question"], language=item["language"], top_k=5)
        expected_set = set(item["relevant_verses"])
        cited_refs = [c["ref"] for c in res["citations"]]
        retrieved_refs = res["retrieved_refs"]

        if item["refuse"] is None:
            retrieval_hit5 = 1.0 if any(r in expected_set for r in retrieved_refs) else 0.0
            correct_cits = sum(1 for r in cited_refs if r in expected_set)
            verse_acc = 1.0 if (res["status"] == "answered" and correct_cits > 0) else 0.0
            refusal_correct = None
        else:
            retrieval_hit5 = None
            correct_cits = 0
            verse_acc = None
            refusal_correct = (res["status"] == "refused")

        rec = {
            "id": item["id"],
            "language": item["language"],
            "topic": item["topic"],
            "question": item["question"],
            "expected_refuse": item["refuse"],
            "expected_verses": item["relevant_verses"],
            "status": res["status"],
            "refusal_type": res["refusal_type"],
            "retrieved_refs": retrieved_refs,
            "cited_refs": cited_refs,
            "retrieval_hit5": retrieval_hit5,
            "correct_citations": correct_cits,
            "verse_accuracy": verse_acc,
            "refusal_correct": refusal_correct,
            "latency_ms": res["latency_ms"],
            "answer": res["answer"],
        }
        records.append(rec)

        tag = (
            f"REF={'OK' if refusal_correct else 'FAIL'} ({res['refusal_type']})"
            if item["refuse"]
            else f"HIT5={int(retrieval_hit5)} ACC={int(verse_acc)} CITS={cited_refs}"
        )
        print(f"[{idx:02d}/{len(questions)}] {item['id']} ({item['language']}) -> {tag} [{res['latency_ms']}ms]")

    overall = summarize_group(records)
    by_lang = {
        lang: summarize_group([r for r in records if r["language"] == lang])
        for lang in ("arabic", "english", "french")
    }

    print("\n" + "=" * 80)
    print("END-TO-END RAG EVALUATION SUMMARY")
    print("=" * 80)
    print("OVERALL:", overall)
    for lang, stats in by_lang.items():
        print(f"{lang.upper():<8}:", stats)

    output = {
        "benchmark": BENCHMARK_PATH.name,
        "overall": overall,
        "by_language": by_lang,
        "records": records,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nSaved full E2E results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
