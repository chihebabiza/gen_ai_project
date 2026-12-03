
import json
import numpy as np
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel

root = Path(__file__).resolve().parents[3]

# Load dataset
with open(
    root / "05_DATASETS" / "quran_multilingual.json",
    encoding="utf-8"
) as f:
    dataset = json.load(f)

# Load saved sparse embeddings
sparse_path = (
    root / "05_DATASETS" / "bge_m3" /
    "arabic_sparse_embeddings.npz"
)

saved = np.load(sparse_path)

token_ids = saved["token_ids"]
token_weights = saved["token_weights"]
offsets = saved["offsets"]

print("Loaded sparse embeddings.")
print("Number of verses:", len(offsets) - 1)

# Load model
print("\nLoading BGE-M3...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

# Queries
queries = {
    "Original": "ماذا يقول القرآن عن الصبر",
    "Expanded": (
        "الصبر الصابرين الصابرون اصبروا "
        "صابروا واصبر فاصبر صبرا صبرك"
    )
}

# Encode queries only
query_outputs = model.encode(
    list(queries.values()),
    return_dense=False,
    return_sparse=True,
    return_colbert_vecs=False
)

# Reconstruct verse dictionaries and calculate scores
def calculate_scores(query_weights):

    scores = np.zeros(len(dataset), dtype=np.float32)

    for i in range(len(dataset)):

        start = offsets[i]
        end = offsets[i + 1]

        verse_ids = token_ids[start:end]
        verse_weights = token_weights[start:end]

        score = 0.0

        for token, weight in query_weights.items():

            token_id = int(token)

            matches = np.where(verse_ids == token_id)[0]

            if len(matches) > 0:
                score += float(weight) * float(
                    verse_weights[matches[0]]
                )

        scores[i] = score

    return scores


# Important patience verses
targets = [(2, 153), (2, 155), (3, 200), (16, 127), (70, 5)]

for query_name, query_weights in zip(
    queries.keys(),
    query_outputs["lexical_weights"]
):

    print(f"\n========== {query_name.upper()} QUERY ==========")

    scores = calculate_scores(query_weights)

    top_indices = np.argsort(scores)[::-1][:10]

    print("\nTOP 10 RESULTS")

    for rank, index in enumerate(top_indices, start=1):

        verse = dataset[index]

        print(
            f"{rank}. {verse['surah_id']}:{verse['ayah_id']} "
            f"| Score: {scores[index]:.6f}"
        )

    print("\nPATIENCE VERSE RANKS")

    ranked_indices = np.argsort(scores)[::-1]
    ranks = np.empty(len(scores), dtype=np.int64)
    ranks[ranked_indices] = np.arange(1, len(scores) + 1)

    for surah, ayah in targets:

        index = next(
            i for i, verse in enumerate(dataset)
            if verse["surah_id"] == surah
            and verse["ayah_id"] == ayah
        )

        print(
            f"{surah}:{ayah} "
            f"| Rank: {ranks[index]} "
            f"| Score: {scores[index]:.6f}"
        )
