
import json

DATASET_PATH = "05_DATASETS/quran_multilingual.json"

REFERENCES = [
    "70:5",
    "16:127",
    "52:16",
    "73:10",
    "18:69",
    "11:11",
    "42:43",
    "2:153",
    "20:22",
    "30:60",
]

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("=" * 70)
print("ENGLISH PATIENCE: VERSE INSPECTION")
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
