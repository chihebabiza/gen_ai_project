
import json
import re
import unicodedata
from pathlib import Path

from FlagEmbedding import BGEM3FlagModel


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


# Load dataset
project_root = Path(__file__).resolve().parents[2]

dataset_path = (
    project_root
    / "05_DATASETS"
    / "quran_multilingual.json"
)

with open(dataset_path, "r", encoding="utf-8") as f:
    quran = json.load(f)


question = "ماذا يقول القرآن عن الصبر"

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


# Load model tokenizer
print("Loading BGE-M3 tokenizer...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

tokenizer = model.tokenizer


def show_tokens(label, text):
    tokens = tokenizer.tokenize(text)
    token_ids = tokenizer.convert_tokens_to_ids(tokens)

    print(f"\n{label}")
    print("Text:", text)
    print("Tokens:", tokens)
    print("Token IDs:", token_ids)


# Inspect question
show_tokens(
    "NORMALIZED QUESTION",
    normalize_arabic(question)
)

# Inspect target verses
for verse in selected_verses:
    ref = f'{verse["surah_id"]}:{verse["ayah_id"]}'

    normalized_text = normalize_arabic(
        verse["arabic"]
    )

    show_tokens(
        f"NORMALIZED VERSE {ref}",
        normalized_text
    )
