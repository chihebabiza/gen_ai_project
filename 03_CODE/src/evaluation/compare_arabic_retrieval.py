
import json
from statistics import mean

RESULTS_PATH = "05_DATASETS/retrieval_benchmark_results.json"

ARABIC_QUESTIONS = ["AR_01", "AR_02", "AR_03"]

with open(RESULTS_PATH, "r", encoding="utf-8") as file:
    results = json.load(file)

methods = {
    "Dense": results["results"]["dense"],
    "Sparse": results["results"]["sparse_arabic"],
    "Hybrid": results["results"]["hybrid_arabic"],
}

print("=" * 75)
print("FAIR ARABIC RETRIEVAL COMPARISON")
print("=" * 75)

for method_name, method_results in methods.items():

    arabic_results = [
        item for item in method_results
        if item["id"] in ARABIC_QUESTIONS
    ]

    print(f"\n{method_name.upper()}")

    for item in arabic_results:
        print(
            f"{item['id']}: "
            f"Recall={item['recall']:.4f}, "
            f"Precision={item['precision']:.4f}, "
            f"MRR={item['mrr']:.4f}"
        )

    print("-" * 50)

    print(
        f"Average Recall@10: "
        f"{mean(x['recall'] for x in arabic_results):.4f}"
    )
    print(
        f"Average Precision@10: "
        f"{mean(x['precision'] for x in arabic_results):.4f}"
    )
    print(
        f"Average MRR@10: "
        f"{mean(x['mrr'] for x in arabic_results):.4f}"
    )

print("\nComparison completed.")
