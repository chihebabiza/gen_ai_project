
"""Generate normalized Arabic sparse lexical vectors for the Quran corpus."""

import json
import re
import unicodedata
import numpy as np
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

root = Path(__file__).parent.parent.parent

dataset_path = root / "05_DATASETS" / "quran_multilingual.json"

output_path = (
    root
    / "05_DATASETS"
    / "bge_m3"
    / "arabic_sparse_embeddings_normalized.npz"
)

# --------------------------------------------------
# 2. Arabic normalization
# --------------------------------------------------

def normalize_arabic(text):
    """Normalize Arabic script for matching by removing diacritics and variants."""

    # Unicode normalization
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

# --------------------------------------------------
# 3. Load Quran dataset
# --------------------------------------------------

print("Loading Quran dataset...")

with open(dataset_path, encoding="utf-8") as f:
    dataset = json.load(f)

print("Verses loaded:", len(dataset))

# --------------------------------------------------
# 4. Normalize Arabic verses
# --------------------------------------------------

print("\nNormalizing Arabic verses...")

arabic_texts = [
    normalize_arabic(verse["arabic"])
    for verse in dataset
]

print("Normalization completed.")

print("\nOriginal verse:")
print(dataset[0]["arabic"])

print("\nNormalized verse:")
print(arabic_texts[0])

# --------------------------------------------------
# 5. Load BGE-M3
# --------------------------------------------------

print("\nLoading BGE-M3...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

# --------------------------------------------------
# 6. Generate sparse embeddings
# --------------------------------------------------

print("\nGenerating normalized sparse embeddings...")

all_token_ids = []
all_token_weights = []
offsets = [0]

batch_size = 32

for start in range(0, len(arabic_texts), batch_size):

    end = min(start + batch_size, len(arabic_texts))

    batch = arabic_texts[start:end]

    output = model.encode(
        batch,
        return_dense=False,
        return_sparse=True,
        return_colbert_vecs=False
    )

    lexical_weights = output["lexical_weights"]

    for verse_weights in lexical_weights:

        for token_id, weight in verse_weights.items():

            all_token_ids.append(int(token_id))
            all_token_weights.append(float(weight))

        offsets.append(len(all_token_ids))

    if end % 320 == 0 or end == len(arabic_texts):
        print(f"Processed {end}/{len(arabic_texts)} verses")

# --------------------------------------------------
# 7. Convert to NumPy arrays
# --------------------------------------------------

print("\nConverting embeddings to NumPy arrays...")

token_ids = np.array(
    all_token_ids,
    dtype=np.int32
)

token_weights = np.array(
    all_token_weights,
    dtype=np.float32
)

offsets = np.array(
    offsets,
    dtype=np.int64
)

# --------------------------------------------------
# 8. Save embeddings
# --------------------------------------------------

print("\nSaving normalized sparse embeddings...")

np.savez_compressed(
    output_path,
    token_ids=token_ids,
    token_weights=token_weights,
    offsets=offsets
)

# --------------------------------------------------
# 9. Verification
# --------------------------------------------------

print("\n========== VERIFICATION ==========")

print("Verses:", len(dataset))
print("Sparse entries:", len(token_ids))
print("Token IDs shape:", token_ids.shape)
print("Token weights shape:", token_weights.shape)
print("Offsets shape:", offsets.shape)

print("First offset:", offsets[0])
print("Last offset:", offsets[-1])

assert len(offsets) == len(dataset) + 1
assert offsets[0] == 0
assert offsets[-1] == len(token_ids)
assert len(token_ids) == len(token_weights)

print("\nSUCCESS: Normalized sparse embeddings saved.")

print("Output:", output_path)
