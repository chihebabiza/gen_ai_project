import json
from pathlib import Path

# Locate the dataset
dataset_path = Path(__file__).parent.parent / "05_DATASETS" / "quran.json"

# Load the dataset
with open(dataset_path, "r", encoding="utf-8") as file:
    quran = json.load(file)

# Display basic information
print("Quran dataset loaded successfully!")
print("Number of Surahs:", len(quran))

# Display the first Surah
print("\nFirst Surah:")
print(quran[0])