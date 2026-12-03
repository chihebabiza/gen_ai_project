
from FlagEmbedding import BGEM3FlagModel

print("Loading BGE-M3...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

print("Model loaded successfully!")

sentences = [
    "ماذا يقول القرآن عن الصبر؟",
    "What does the Quran say about patience?",
    "Que dit le Coran sur la patience ?"
]

print("\nGenerating embeddings...")

output = model.encode(
    sentences,
    batch_size=1,
    max_length=512,
    return_dense=True,
    return_sparse=False,
    return_colbert_vecs=False
)

embeddings = output["dense_vecs"]

print("\nEmbedding test successful!")
print("Shape:", embeddings.shape)
print("Data type:", embeddings.dtype)

print("\nSimilarity between languages:")

similarities = embeddings @ embeddings.T

print(similarities)
