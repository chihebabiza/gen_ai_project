
import json
import re
import unicodedata
from pathlib import Path

from FlagEmbedding import BGEM3FlagModel


# --------------------------------------------------
# 1. Arabic normalization
# --------------------------------------------------

def normalize_arabic(text):
    text = "".join(
        char
        for char in text
        if unicodedata.category(char) != "Mn"
    )

    text = text.replace("ـ", "")
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي")

    return text


# --------------------------------------------------
# 2. Load Quran dataset
# --------------------------------------------------

project_root = Path(__file__).resolve().parents[3]

dataset_path = (
    project_root
    / "05_DATASETS"
    / "quran_multilingual.json"
)

with open(dataset_path, "r", encoding="utf-8") as f:
    quran = json.load(f)


target_refs = [
    (2, 153),
    (2, 155),
    (3, 200),
    (16, 127),
    (70, 5),
]

selected_verses = [
    verse
    for verse in quran
    if (verse["surah_id"], verse["ayah_id"])
    in target_refs
]

selected_verses.sort(
    key=lambda verse: target_refs.index(
        (verse["surah_id"], verse["ayah_id"])
    )
)


# --------------------------------------------------
# 3. Define original and expanded queries
# --------------------------------------------------

original_query = normalize_arabic(
    "ماذا يقول القرآن عن الصبر"
)

expanded_query = normalize_arabic(
    "الصبر الصابرين الصابرون "
    "اصبروا صابروا واصبر فاصبر "
    "صبرا صبرك"
)

queries = [
    ("Original query", original_query),
    ("Expanded query", expanded_query),
]


# --------------------------------------------------
# 4. Load BGE-M3
# --------------------------------------------------

print("Loading BGE-M3...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)


# --------------------------------------------------
# 5. Encode queries and five verses
# --------------------------------------------------

verse_texts = [
    normalize_arabic(verse["arabic"])
    for verse in selected_verses
]

all_texts = [
    query_text for _, query_text in queries
] + verse_texts

output = model.encode(
    all_texts,
    return_dense=False,
    return_sparse=True,
    return_colbert_vecs=False
)

sparse_vectors = output["lexical_weights"]

query_vectors = sparse_vectors[:len(queries)]
verse_vectors = sparse_vectors[len(queries):]


# --------------------------------------------------
# 6. Compare scores
# --------------------------------------------------

print("\n========== QUERY EXPANSION COMPARISON ==========")

for query_info, query_weights in zip(
    queries,
    query_vectors
):
    query_name, query_text = query_info

    print(f"\n\n{query_name}")
    print("Query:", query_text)

    results = []

    for verse, verse_weights in zip(
        selected_verses,
        verse_vectors
    ):
        common_tokens = (
            set(query_weights)
            & set(verse_weights)
        )

        score = sum(
            float(query_weights[token])
            * float(verse_weights[token])
            for token in common_tokens
        )

        ref = (
            f'{verse["surah_id"]}:'
            f'{verse["ayah_id"]}'
        )

        results.append((ref, score))

    results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    for rank, (ref, score) in enumerate(
        results,
        start=1
    ):
        print(
            f"Rank {rank} | Verse {ref} "
            f"| Score {score:.6f}"
        )
