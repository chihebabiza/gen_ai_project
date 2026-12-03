import json

DATASET_PATH = "05_DATASETS/quran_multilingual.json"

REFERENCES = [
    "73:20",
    "38:9",
    "84:21",
    "16:18",
    "4:99",
    "85:21",
    "2:263",
    "10:58",
    "36:58",
    "42:19",
]

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("=" * 70)
print("ENGLISH MERCY: VERSE INSPECTION")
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