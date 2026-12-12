
import pandas as pd

# ==============================
# 1. Load dataset
# ==============================

INPUT_FILE = "evaluation_results.csv"
OUTPUT_FILE = "language_metrics.csv"

df = pd.read_csv(INPUT_FILE)

# Normalize values
df["Language"] = df["Language"].str.lower().str.strip()

df["Expected Refusal"] = (
    df["Expected Refusal"].astype(str).str.lower() == "yes"
)

df["System Refused"] = (
    df["System Refused"].astype(str).str.lower() == "yes"
)

# Ensure numeric columns
numeric_cols = [
    "Total Retrieved Verses",
    "Relevant Retrieved Verses",
    "Correct Citations",
    "Latency (ms)"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

# ==============================
# 2. Calculate metrics
# ==============================

results = []

for language in ["ar", "en", "fr"]:

    lang_df = df[df["Language"] == language]

    # Questions expected to be answered
    answerable = lang_df[
        lang_df["Expected Refusal"] == False
    ]

    # Questions expected to be refused
    refusal_questions = lang_df[
        lang_df["Expected Refusal"] == True
    ]

    # Hit@5: at least one relevant verse retrieved
    hit_at_5 = (
        (answerable["Relevant Retrieved Verses"] > 0).sum()
        / len(answerable)
        if len(answerable) > 0 else 0
    )

    # Verse Accuracy
    total_retrieved = answerable[
        "Total Retrieved Verses"
    ].sum()

    total_relevant = answerable[
        "Relevant Retrieved Verses"
    ].sum()

    verse_accuracy = (
        total_relevant / total_retrieved
        if total_retrieved > 0 else 0
    )

    # Citation Precision
    total_citations = answerable[
        "Total Retrieved Verses"
    ].sum()

    correct_citations = answerable[
        "Correct Citations"
    ].sum()

    citation_precision = (
        correct_citations / total_citations
        if total_citations > 0 else 0
    )

    # Refusal Rate: correctly refused / expected refusals
    refusal_rate = (
        refusal_questions["Refusal Correct"].astype(str)
        .str.lower().eq("yes").sum()
        / len(refusal_questions)
        if len(refusal_questions) > 0 else 0
    )

    # Average latency
    avg_latency = lang_df["Latency (ms)"].mean()

    results.append({
        "Language": language.upper(),
        "Hit@5": hit_at_5 * 100,
        "Verse Accuracy": verse_accuracy * 100,
        "Citation Precision": citation_precision * 100,
        "Refusal Rate": refusal_rate * 100,
        "Avg Latency (ms)": avg_latency
    })

# ==============================
# 3. Display results
# ==============================

results_df = pd.DataFrame(results)

# Round values
results_df = results_df.round(2)

print("\n===== EVALUATION RESULTS BY LANGUAGE =====\n")
print(results_df.to_string(index=False))

# ==============================
# 4. Export results
# ==============================

results_df.to_csv(OUTPUT_FILE, index=False)

print(f"\nResults saved to: {OUTPUT_FILE}")
