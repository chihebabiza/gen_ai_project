
import json
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel

# --------------------------------------------------
# 1. Load the Quran dataset
# --------------------------------------------------

project_root = Path(__file__).resolve().parents[2]
dataset_path = project_root / "05_DATASETS" / "quran_multilingual.json"

with open(dataset_path, "r", encoding="utf-8") as f:
    quran = json.load(f)

# The Arabic question we tested previously
question = "ماذا يقول القرآن عن الصبر"

# Only inspect five known patience verses
target_refs = [
    (2, 153),
    (2, 155),
    (3, 200),
    (16, 127),
    (70, 5),
]

selected_verses = []

for verse in quran:
    ref = (verse["surah_id"], verse["ayah_id"])

    if ref in target_refs:
        selected_verses.append(verse)

# Keep the verses in the requested order
selected_verses.sort(
    key=lambda v: target_refs.index(
        (v["surah_id"], v["ayah_id"])
    )
)

print("Question:", question)
print("Selected verses:", len(selected_verses))


# --------------------------------------------------
# 2. Load BGE-M3
# --------------------------------------------------

print("\nLoading BGE-M3...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)


# --------------------------------------------------
# 3. Generate sparse representations
# --------------------------------------------------

texts = [question] + [
    verse["arabic"] for verse in selected_verses
]

output = model.encode(
    texts,
    return_dense=False,
    return_sparse=True,
    return_colbert_vecs=False
)

sparse_vectors = output["lexical_weights"]

query_weights = sparse_vectors[0]


# --------------------------------------------------
# 4. Convert token IDs to readable tokens
# --------------------------------------------------

tokenizer = getattr(model, "tokenizer", None)

def readable_token(token_id):
    if tokenizer is None:
        return str(token_id)

    try:
        return tokenizer.convert_ids_to_tokens(
            int(token_id)
        )
    except Exception:
        return str(token_id)


print("\n========== QUESTION TOKENS ==========")

for token_id, weight in sorted(
    query_weights.items(),
    key=lambda item: item[1],
    reverse=True
):
    print(
        f"Token: {readable_token(token_id):<20}"
        f" ID: {token_id:<10}"
        f" Weight: {float(weight):.6f}"
    )


# --------------------------------------------------
# 5. Inspect token overlap with each verse
# --------------------------------------------------

print("\n========== VERSE TOKEN OVERLAP ==========")

for verse, verse_weights in zip(
    selected_verses,
    sparse_vectors[1:]
):
    common_tokens = set(query_weights) & set(verse_weights)

    score = sum(
        float(query_weights[token])
        * float(verse_weights[token])
        for token in common_tokens
    )

    ref = f'{verse["surah_id"]}:{verse["ayah_id"]}'

    print(f"\nVerse: {ref}")
    print("Arabic:", verse["arabic"])
    print(f"Common token count: {len(common_tokens)}")
    print(f"Sparse score: {score:.6f}")

    if not common_tokens:
        print("No shared token IDs found.")
    else:
        print("Shared tokens:")

        for token_id in sorted(
            common_tokens,
            key=lambda t: query_weights[t],
            reverse=True
        ):
            print(
                f"  {readable_token(token_id):<20}"
                f" Query weight: "
                f"{float(query_weights[token_id]):.6f}"
                f" | Verse weight: "
                f"{float(verse_weights[token_id]):.6f}"
            )
