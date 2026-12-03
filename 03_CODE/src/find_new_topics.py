
import json

DATASET_PATH = "05_DATASETS/quran_multilingual.json"

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    verses = json.load(file)

topics = {
    "Gratitude (الشكر)": ["الشكر", "شاكر", "شكور", "اشكر"],
    "Justice (العدل)": ["العدل", "اعدلوا", "عدل", "القسط"],
    "Forgiveness (المغفرة)": ["المغفرة", "اغفر", "غفور", "غفار", "استغفر"],
}

for topic, terms in topics.items():
    print("\n" + "=" * 70)
    print(topic)
    print("=" * 70)

    matches = []

    for verse in verses:
        arabic = verse["arabic"]

        if any(term in arabic for term in terms):
            matches.append(verse)

    for verse in matches:
        print(
            f"{verse['surah_id']}:{verse['ayah_id']} "
            f"{verse['arabic']}"
        )

    print(f"\nTotal matches: {len(matches)}")
