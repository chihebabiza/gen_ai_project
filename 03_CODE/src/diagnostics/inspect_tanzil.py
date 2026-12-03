
import xml.etree.ElementTree as ET
from pathlib import Path
import re

project_root = Path(__file__).parent.parent.parent
data_dir = project_root / "05_DATASETS"

files = [
    "quran-simple.xml",
    "en.ahmedali.xml",
    "fr.hamidullah.xml"
]

for filename in files:

    file_path = data_dir / filename

    print("\n" + "=" * 65)
    print("FILE:", filename)
    print("=" * 65)

    # Read the original file
    content = file_path.read_text(encoding="utf-8")

    # Remove the first XML header comment in memory
    content = re.sub(
        r"<!--.*?-->",
        "",
        content,
        count=1,
        flags=re.DOTALL
    )

    # Parse the cleaned XML content
    root = ET.fromstring(content)

    print("Root tag:", root.tag)
    print("Root attributes:", root.attrib)

    # Find all verse elements
    verses = root.findall(".//sura/aya")

    print("Number of verses found:", len(verses))

    print("\nFirst 3 verses:")

    for verse in verses[:3]:
        print("Attributes:", verse.attrib)
        print("Text:", verse.text)

    print("\nLast verse:")

    if verses:
        print("Attributes:", verses[-1].attrib)
        print("Text:", verses[-1].text)

