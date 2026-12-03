import json

DATASET_PATH = "05_DATASETS/quran_multilingual.json"

REFERENCES = [
    "84:21",
    "50:1",
    "38:1",
    "85:21",
    "73:20",
    "7:204",
    "56:77",
    "2:185",
    "47:24",
    "23:9",
]

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("=" * 70)
print("ENGLISH PRAYER: VERSE INSPECTION")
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
    print(f"\nENGLISH:\n{verse['english']}")
    print(f"\nARABIC:\n{verse['arabic']}")

print("\nInspection completed.")