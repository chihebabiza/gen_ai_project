
import requests
import zipfile
import sqlite3
from pathlib import Path

# Project folders
project_root = Path(__file__).parent.parent.parent

translations_dir = project_root / "05_DATASETS" / "translations"
translations_dir.mkdir(parents=True, exist_ok=True)

# Selected translations
translations = {
    "english_saheeh": (
        "https://quranenc.com/downloads/sqlite/english_saheeh.zip"
    ),
    "french_rashid": (
        "https://quranenc.com/downloads/sqlite/french_rashid.zip"
    )
}

# Download and extract
for name, url in translations.items():

    print("\n" + "=" * 60)
    print("PROCESSING:", name)
    print("=" * 60)

    zip_path = translations_dir / f"{name}.zip"
    extract_dir = translations_dir / name
    extract_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading...")

    response = requests.get(url, timeout=120)
    response.raise_for_status()

    zip_path.write_bytes(response.content)

    print("Downloaded:", zip_path)

    print("Extracting...")

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(extract_dir)

    print("Extracted to:", extract_dir)

    # Find SQLite database files
    db_files = list(extract_dir.rglob("*.sqlite"))
    db_files += list(extract_dir.rglob("*.db"))

    if not db_files:
        print("WARNING: No SQLite database found.")
        print("Extracted files:", list(extract_dir.rglob("*")))
        continue

    # Inspect database structure
    for db_path in db_files:

        print("\nDatabase:", db_path.name)

        connection = sqlite3.connect(db_path)
        cursor = connection.cursor()

        cursor.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            ORDER BY name
        """)

        tables = cursor.fetchall()

        print("Tables:")

        for (table_name,) in tables:

            print("\nTable:", table_name)

            cursor.execute(
                f'PRAGMA table_info("{table_name}")'
            )

            columns = cursor.fetchall()
            print("Columns:", [column[1] for column in columns])

            cursor.execute(
                f'SELECT * FROM "{table_name}" LIMIT 2'
            )

            print("Sample rows:")
            for row in cursor.fetchall():
                print(row)

        connection.close()

print("\nTranslation download and inspection completed!")

