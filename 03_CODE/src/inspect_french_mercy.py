import json

DATASET_PATH = "05_DATASETS/quran_multilingual.json"

REFERENCES = [
    "6:54",
    "4:96",
    "17:82",
    "9:91",
    "10:58",
    "22:65",
    "10:107",
    "3:74",
    "39:53",
    "24:10",
]

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("=" * 70)
print("FRENCH MERCY: VERSE INSPECTION")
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
    print(f"\nFRENCH:\n{verse['french']}")
    print(f"\nARABIC:\n{verse['arabic']}")

print("\nInspection completed.")