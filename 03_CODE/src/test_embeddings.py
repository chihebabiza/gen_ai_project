from sentence_transformers import SentenceTransformer, util

# Load our model
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Three example texts
verse = "إِنَّ اللَّهَ مَعَ الصَّابِرِينَ"

question = "ما علاقة الله بالصابرين؟"

unrelated = "ما هي عاصمة فرنسا؟"

# Convert texts into vectors
verse_embedding = model.encode(verse, convert_to_tensor=True)
question_embedding = model.encode(question, convert_to_tensor=True)
unrelated_embedding = model.encode(unrelated, convert_to_tensor=True)

# Calculate cosine similarity
similarity_1 = util.cos_sim(verse_embedding, question_embedding)
similarity_2 = util.cos_sim(verse_embedding, unrelated_embedding)

# Display results
print("Verse:", verse)

print("\nSimilarity with related question:")
print(similarity_1.item())

print("\nSimilarity with unrelated question:")
print(similarity_2.item())