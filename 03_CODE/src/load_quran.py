import json
from pathlib import Path

# 1. Load the dataset
dataset_path = Path(__file__).parent.parent.parent / "05_DATASETS" / "quran.json"

with open(dataset_path, "r", encoding="utf-8") as file:
    quran = json.load(file)

# 2. Create an empty list for all verses
all_verses = []

# 3. Loop through every Surah
for surah in quran:

    # 4. Loop through every verse in the Surah
    for verse in surah["verses"]:

        # 5. Create a structured document for each verse
        chunk = {
            "surah_id": surah["id"],
            "surah_name": surah["name"],
            "surah_transliteration": surah["transliteration"],
            "ayah_id": verse["id"],
            "text": verse["text"]
        }

        # 6. Add the document to our list
        all_verses.append(chunk)

# 7. Display results
print("Total verses:", len(all_verses))

print("\nFirst chunk:")
print(all_verses[0])

print("\nSecond chunk:")
print(all_verses[1])

# 8. Save all verses into a JSON file

output_path = Path(__file__).parent.parent.parent / "05_DATASETS" / "quran_chunks.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(all_verses, file, ensure_ascii=False, indent=4)

print("\nChunks saved successfully!")
print("Saved to:", output_path)