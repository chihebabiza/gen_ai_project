
"""Build persistent, language-specific ChromaDB collections from Quran data."""

import json
import numpy as np
import chromadb
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_root = Path(__file__).parent.parent.parent

dataset_path = project_root / "05_DATASETS" / "quran_multilingual.json"
embeddings_dir = project_root / "05_DATASETS" / "bge_m3"
database_dir = project_root / "05_DATASETS" / "chroma_db"


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading Quran dataset...")

with open(dataset_path, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("Verses loaded:", len(dataset))


# ==========================================
# 3. LOAD EXISTING EMBEDDINGS
# ==========================================

print("\nLoading BGE-M3 embeddings...")

arabic_embeddings = np.load(
    embeddings_dir / "arabic_embeddings.npy"
)

english_embeddings = np.load(
    embeddings_dir / "english_embeddings.npy"
)

french_embeddings = np.load(
    embeddings_dir / "french_embeddings.npy"
)

assert len(dataset) == len(arabic_embeddings)
assert len(dataset) == len(english_embeddings)
assert len(dataset) == len(french_embeddings)

print("All embedding files loaded successfully.")


# ==========================================
# 4. CREATE CHROMADB CLIENT
# ==========================================

print("\nCreating ChromaDB database...")

client = chromadb.PersistentClient(
    path=str(database_dir)
)


# ==========================================
# 5. CREATE THREE LANGUAGE COLLECTIONS
# ==========================================

language_embeddings = {
    "arabic": arabic_embeddings,
    "english": english_embeddings,
    "french": french_embeddings
}

for language, vectors in language_embeddings.items():

    print(f"\nCreating {language} collection...")

    collection = client.get_or_create_collection(
        name=f"quran_{language}",
        metadata={"hnsw:space": "cosine"}
    )

    # Avoid duplicate records when running the script again.
    if collection.count() > 0:
        print("Collection already contains data. Skipping.")
        continue

    ids = [
        f"{verse['surah_id']}_{verse['ayah_id']}"
        for verse in dataset
    ]

    documents = [
        verse[language]
        for verse in dataset
    ]

    metadatas = [
        {
            "surah_id": verse["surah_id"],
            "ayah_id": verse["ayah_id"],
            "language": language,
            "global_index": verse["global_index"]
        }
        for verse in dataset
    ]

    # Add records in batches of 1000
    batch_size = 1000

    for start in range(0, len(ids), batch_size):
        end = start + batch_size

        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            embeddings=vectors[start:end].tolist(),
            metadatas=metadatas[start:end]
        )

        print(f"Added verses {start + 1} to {min(end, len(ids))}")

    print(
        f"{language} collection created:",
        collection.count(),
        "verses"
    )


# ==========================================
# 6. VERIFY DATABASE
# ==========================================

print("\n===================================")
print("CHROMADB DATABASE SUMMARY")
print("===================================")

for language in language_embeddings:

    collection = client.get_collection(
        name=f"quran_{language}"
    )

    print(
        language,
        "->",
        collection.count(),
        "verses"
    )

print("\nChromaDB database created successfully!")
