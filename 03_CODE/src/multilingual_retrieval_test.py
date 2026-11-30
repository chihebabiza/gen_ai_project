
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# 1. Locate project files
project_root = Path(__file__).parent.parent.parent

chunks_path = project_root / "05_DATASETS" / "quran_chunks.json"
embeddings_path = project_root / "05_DATASETS" / "quran_embeddings.npy"

# 2. Load Quran data
with open(chunks_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

embeddings = np.load(embeddings_path)

# 3. Load embedding model
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# 4. Prepare questions in three languages
questions = {
    "Arabic": "ماذا يقول القرآن عن الصبر؟",
    "English": "What does the Quran say about patience?",
    "French": "Que dit le Coran sur la patience ?"
}

# 5. Find the position of the expected verse: Quran 2:153
target_index = next(
    i for i, chunk in enumerate(chunks)
    if chunk["surah_id"] == 2 and chunk["ayah_id"] == 153
)

# 6. Normalize Quran embeddings
normalized_embeddings = embeddings / np.linalg.norm(
    embeddings, axis=1, keepdims=True
)

# 7. Test every language
for language, question in questions.items():

    question_embedding = model.encode(question)

    normalized_question = question_embedding / np.linalg.norm(
        question_embedding
    )

    # Calculate cosine similarity
    similarities = normalized_embeddings @ normalized_question

    # Retrieve top 5
    top_indices = np.argsort(similarities)[-5:][::-1]

    # Find the rank of our expected verse
    target_rank = (
        int(np.sum(similarities > similarities[target_index])) + 1
    )

    print("\n" + "=" * 55)
    print("LANGUAGE:", language)
    print("QUESTION:", question)
    print("Expected verse 2:153 rank:", target_rank)

    for rank, index in enumerate(top_indices, start=1):
        chunk = chunks[index]

        print("\nRank:", rank)
        print("Reference:", f'{chunk["surah_id"]}:{chunk["ayah_id"]}')
        print("Surah:", chunk["surah_transliteration"])
        print("Text:", chunk["text"])
        print("Similarity:", round(float(similarities[index]), 4))
