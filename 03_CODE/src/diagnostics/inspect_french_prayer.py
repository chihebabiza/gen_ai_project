import json

DATASET_PATH = "05_DATASETS/quran_multilingual.json"

REFERENCES = [
    "84:21",
    "53:59",
    "2:185",
    "73:6",
    "73:20",
    "47:24",
    "7:204",
    "85:21",
    "2:203",
    "54:17",
]

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("=" * 70)
print("FRENCH PRAYER: VERSE INSPECTION")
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