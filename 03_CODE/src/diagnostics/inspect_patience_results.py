
import json

DATASET_PATH = "05_DATASETS/quran_multilingual.json"

# References retrieved by sparse and hybrid methods for AR_01
REFERENCES = [
    "20:130",
    "73:10",
    "38:17",
    "40:77",
    "12:90",
    "2:153",
]

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("=" * 70)
print("ARABIC PATIENCE: VERSE INSPECTION")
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
