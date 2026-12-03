
import json

DATASET_PATH = "05_DATASETS/quran_multilingual.json"

REFERENCES = [
    "35:2",
    "3:159",
    "10:21",
    "33:17",
    "44:42",
    "3:107",
    "36:58",
    "4:96",
    "67:28",
    "16:18",
    "39:53",
]

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("=" * 70)
print("ARABIC MERCY: VERSE INSPECTION")
print("=" * 70)

for reference in REFERENCES:

    surah_id, ayah_id = map(int, reference.split(":"))

    verse = next(
        (
            item for item in dataset
            if item["surah_id"] == surah_id
            and item["ayah_id"] == ayah_id
        ),
        None
    )

    if verse is None:
        print(f"\nVerse {reference} not found!")
        continue

    print(f"\n{'-' * 70}")
    print(f"REFERENCE: {reference}")
    print(f"\nARABIC:\n{verse['arabic']}")
    print(f"\nENGLISH:\n{verse['english']}")
    print(f"\nFRENCH:\n{verse['french']}")

print("\nInspection completed.")
