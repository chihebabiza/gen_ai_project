
import json
import re
import unicodedata
import numpy as np
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel

# Paths
root = Path(__file__).resolve().parents[3]
dataset_path = root / "05_DATASETS" / "quran_multilingual.json"

# Load dataset
with open(dataset_path, encoding="utf-8") as f:
    dataset = json.load(f)

# Load model
print("Loading BGE-M3...")
model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)

# Arabic normalization
def normalize_arabic(text):
    text = unicodedata.normalize("NFD", text)

    # Remove Arabic diacritics
    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Mn"
    )

    # Remove Tatweel
    text = text.replace("ـ", "")

    # Normalize Alef variations
    text = re.sub(r"[أإآٱ]", "ا", text)

    # Normalize Alef Maqsura
    text = text.replace("ى", "ي")

    return unicodedata.normalize("NFC", text)

# Query and target verse
question = "ماذا يقول القرآن عن الصبر"

target_index = next(
    i for i, verse in enumerate(dataset)
    if verse["surah_id"] == 70
    and verse["ayah_id"] == 5
)

verse_text = dataset[target_index]["arabic"]

normalized_question = normalize_arabic(question)
normalized_verse = normalize_arabic(verse_text)

print("\nOriginal query:", question)
print("Normalized query:", normalized_question)

print("\nOriginal verse:", verse_text)
print("Normalized verse:", normalized_verse)

# Encode both versions
output = model.encode(
    [question, verse_text, normalized_question, normalized_verse],
    return_dense=False,
    return_sparse=True,
    return_colbert_vecs=False
)

original_query_sparse = output["lexical_weights"][0]
original_verse_sparse = output["lexical_weights"][1]

normalized_query_sparse = output["lexical_weights"][2]
normalized_verse_sparse = output["lexical_weights"][3]

# Sparse similarity
def sparse_similarity(query, verse):
    score = 0.0

    for token, weight in query.items():
        if token in verse:
            score += float(weight) * float(verse[token])

    return score

print("\n========== RESULTS ==========")

print(
    "Original sparse similarity:",
    sparse_similarity(original_query_sparse, original_verse_sparse)
)

print(
    "Normalized sparse similarity:",
    sparse_similarity(normalized_query_sparse, normalized_verse_sparse)
)

print("\nOriginal query tokens:")
print(model.tokenizer.tokenize(question))

print("\nNormalized query tokens:")
print(model.tokenizer.tokenize(normalized_question))

print("\nOriginal verse tokens:")
print(model.tokenizer.tokenize(verse_text))

print("\nNormalized verse tokens:")
print(model.tokenizer.tokenize(normalized_verse))
