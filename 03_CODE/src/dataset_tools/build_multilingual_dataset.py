
"""Build the aligned Arabic, English, and French Quran JSON dataset from XML."""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

# Project paths
project_root = Path(__file__).parent.parent.parent
data_dir = project_root / "05_DATASETS"

# Input files
files = {
    "arabic": data_dir / "quran-simple.xml",
    "english": data_dir / "en.ahmedali.xml",
    "french": data_dir / "fr.hamidullah.xml"
}

# Output file
output_path = data_dir / "quran_multilingual.json"


def load_translation(file_path):
    """Parse a Tanzil translation XML file into a verse-reference mapping.

    Args:
        file_path: Path to the translation XML file.

    Returns:
        A dictionary keyed by ``(surah_id, ayah_id)`` with verse text values.

    Raises:
        ValueError: If the XML contains a duplicate verse reference.
        OSError: If the input file cannot be read.
        xml.etree.ElementTree.ParseError: If the XML is malformed.
    """

    content = file_path.read_text(encoding="utf-8")

    # Remove the invalid header comment in memory
    content = re.sub(
        r"<!--.*?-->",
        "",
        content,
        count=1,
        flags=re.DOTALL
    )

    root = ET.fromstring(content)

    verses = {}

    for surah in root.findall(".//sura"):

        surah_id = int(surah.attrib["index"])

        for aya in surah.findall("aya"):

            ayah_id = int(aya.attrib["index"])
            text = aya.attrib["text"]

            reference = (surah_id, ayah_id)

            if reference in verses:
                raise ValueError(
                    f"Duplicate verse reference: {reference}"
                )

            verses[reference] = text

    return verses


# 1. Load all three languages
translations = {}

for language, file_path in files.items():

    print(f"Loading {language}...")

    translations[language] = load_translation(file_path)

    print(
        f"{language}: "
        f"{len(translations[language])} verses loaded"
    )


# 2. Verify that all languages have identical references
arabic_refs = set(translations["arabic"])

for language in ["english", "french"]:

    language_refs = set(translations[language])

    if language_refs != arabic_refs:

        missing = arabic_refs - language_refs
        extra = language_refs - arabic_refs

        raise ValueError(
            f"Reference mismatch in {language}.\n"
            f"Missing: {list(missing)[:10]}\n"
            f"Extra: {list(extra)[:10]}"
        )


# 3. Build unified dataset
dataset = []

for surah_id, ayah_id in sorted(arabic_refs):

    record = {
        "global_index": len(dataset) + 1,
        "surah_id": surah_id,
        "ayah_id": ayah_id,
        "arabic": translations["arabic"][(surah_id, ayah_id)],
        "english": translations["english"][(surah_id, ayah_id)],
        "french": translations["french"][(surah_id, ayah_id)]
    }

    dataset.append(record)


# 4. Verify the final dataset
assert len(dataset) == 6236

# 5. Save JSON
with open(output_path, "w", encoding="utf-8") as file:

    json.dump(
        dataset,
        file,
        ensure_ascii=False,
        indent=2
    )


# 6. Display results
print("\n" + "=" * 55)
print("MULTILINGUAL DATASET CREATED SUCCESSFULLY")
print("=" * 55)

print("Total verses:", len(dataset))
print("Total Surahs:", len(set(v["surah_id"] for v in dataset)))
print("Output:", output_path)

print("\nFirst record:")
print(json.dumps(dataset[0], ensure_ascii=False, indent=2))

print("\nLast record:")
print(json.dumps(dataset[-1], ensure_ascii=False, indent=2))
