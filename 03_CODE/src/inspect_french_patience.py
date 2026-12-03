import json

DATASET_PATH = "05_DATASETS/quran_multilingual.json"

REFERENCES = [
    "11:115",
    "84:21",
    "16:127",
    "53:59",
    "30:60",
    "11:11",
    "36:2",
    "6:54",
    "18:72",
    "3:200",
]

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("=" * 70)
print("FRENCH PATIENCE: VERSE INSPECTION")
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