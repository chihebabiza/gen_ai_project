
import json
import re
import unicodedata
import numpy as np
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel

# Paths
root = Path(__file__).parent.parent.parent

dataset_path = root / "05_DATASETS" / "quran_multilingual.json"
sparse_path = root / "05_DATASETS" / "bge_m3" / "arabic_sparse_embeddings.npz"

# Arabic normalization
def normalize_arabic(text):
    text = unicodedata.normalize("NFD", text)

    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Mn"
    )

    text = text.replace("ـ", "")
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي")

    return unicodedata.normalize("NFC", text)

# Load dataset
with open(dataset_path, encoding="utf-8") as f:
    dataset = json.load(f)

# Load existing sparse embeddings
saved = np.load(sparse_path)

token_ids = saved["token_ids"]
token_weights = saved["token_weights"]
offsets = saved["offsets"]

# Load model
print("Loading BGE-M3...")
model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)

# Query
question = "ماذا يقول القرآن عن الصبر"
normalized_question = normalize_arabic(question)

print("\nQuestion:", question)
print("Normalized:", normalized_question)

# Encode normalized query
output = model.encode(
    [normalized_question],
    return_dense=False,
    return_sparse=True,
    return_colbert_vecs=False
)

query_sparse = output["lexical_weights"][0]

# Calculate sparse scores against saved verse embeddings
sparse_scores = np.zeros(len(dataset), dtype=np.float32)

for i in range(len(dataset)):
    start = offsets[i]
    end = offsets[i + 1]

    verse_ids = token_ids[start:end]
    verse_weights = token_weights[start:end]

    score = 0.0

    for token, weight in query_sparse.items():
        matches = np.where(verse_ids == int(token))[0]

        if len(matches) > 0:
            score += float(weight) * float(verse_weights[matches[0]])

    sparse_scores[i] = score

# Evaluate relevant verses
targets = [(2, 153), (2, 155), (3, 200), (16, 127), (70, 5)]

ranking = np.argsort(sparse_scores)[::-1]

rank_map = {
    int(index): rank
    for rank, index in enumerate(ranking, start=1)
}

print("\n========== NORMALIZED SPARSE EVALUATION ==========")

for surah, ayah in targets:
    index = next(
        i for i, verse in enumerate(dataset)
        if verse["surah_id"] == surah
        and verse["ayah_id"] == ayah
    )

    print(
        f"{surah}:{ayah} | "
        f"Score: {sparse_scores[index]:.6f} | "
        f"Rank: {rank_map[index]}"
    )

print("\n========== TOP 10 ==========")

for rank, index in enumerate(ranking[:10], start=1):
    verse = dataset[index]

    print(
        f"{rank}. {verse['surah_id']}:{verse['ayah_id']} "
        f"| Score: {sparse_scores[index]:.6f}"
    )
