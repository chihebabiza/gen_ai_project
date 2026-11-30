
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# 1. Locate files
project_root = Path(__file__).parent.parent.parent

chunks_path = project_root / "05_DATASETS" / "quran_chunks.json"
embeddings_path = project_root / "05_DATASETS" / "quran_embeddings.npy"

# 2. Load Quran chunks
with open(chunks_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

# 3. Load saved embeddings
embeddings = np.load(embeddings_path)

# 4. Load the embedding model
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# 5. Ask a question
question = "What does the Quran say about patience?"

# 6. Convert question into an embedding
question_embedding = model.encode(question)

# 7. Calculate cosine similarity
similarities = embeddings @ question_embedding / (
    np.linalg.norm(embeddings, axis=1)
    * np.linalg.norm(question_embedding)
)

# 8. Find the 5 most similar verses
top_indices = np.argsort(similarities)[-5:][::-1]

# 9. Display results
print("\nQuestion:", question)
print("\nMost relevant Quran verses:\n")

for index in top_indices:
    chunk = chunks[index]

    print("--------------------------------")
    print("Surah:", chunk["surah_transliteration"])
    print("Reference:", f'{chunk["surah_id"]}:{chunk["ayah_id"]}')
    print("Text:", chunk["text"])
    print("Similarity:", round(float(similarities[index]), 4))
