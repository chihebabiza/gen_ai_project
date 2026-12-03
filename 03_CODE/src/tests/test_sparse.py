
from FlagEmbedding import BGEM3FlagModel

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

texts = [
    "ماذا يقول القرآن عن الصبر",
    "يَا أَيُّهَا الَّذِينَ آمَنُوا اسْتَعِينُوا بِالصَّبْرِ وَالصَّلَاةِ"
]

output = model.encode(
    texts,
    return_dense=True,
    return_sparse=True,
    return_colbert_vecs=False
)

print("Available output keys:")
print(output.keys())

print("\nDense vectors:")
print(output["dense_vecs"].shape)

print("\nSparse representations:")

for i, weights in enumerate(output["lexical_weights"]):
    print(f"\nText {i + 1}:")
    print("Number of weighted tokens:", len(weights))
    print("Sample:", list(weights.items())[:10])
