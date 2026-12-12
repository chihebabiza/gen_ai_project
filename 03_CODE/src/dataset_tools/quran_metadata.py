"""Load Quran verse records and their Arabic and Latin Surah names."""

import json
import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_PATH = PROJECT_ROOT / "05_DATASETS" / "quran_multilingual.json"
QURAN_SIMPLE_XML = PROJECT_ROOT / "05_DATASETS" / "quran-simple.xml"

SURAH_LATIN_NAMES = {
    1: "Al-Fatihah", 2: "Al-Baqarah", 3: "Al 'Imran", 4: "An-Nisa'", 5: "Al-Ma'idah",
    6: "Al-An'am", 7: "Al-A'raf", 8: "Al-Anfal", 9: "At-Tawbah", 10: "Yunus",
    11: "Hud", 12: "Yusuf", 13: "Ar-Ra'd", 14: "Ibrahim", 15: "Al-Hijr",
    16: "An-Nahl", 17: "Al-Isra'", 18: "Al-Kahf", 19: "Maryam", 20: "Ta-Ha",
    21: "Al-Anbiya'", 22: "Al-Hajj", 23: "Al-Mu'minun", 24: "An-Nur", 25: "Al-Furqan",
    26: "Ash-Shu'ara'", 27: "An-Naml", 28: "Al-Qasas", 29: "Al-'Ankabut", 30: "Ar-Rum",
    31: "Luqman", 32: "As-Sajdah", 33: "Al-Ahzab", 34: "Saba'", 35: "Fatir",
    36: "Ya-Sin", 37: "As-Saffat", 38: "Sad", 39: "Az-Zumar", 40: "Ghafir",
    41: "Fussilat", 42: "Ash-Shura", 43: "Az-Zukhruf", 44: "Ad-Dukhan", 45: "Al-Jathiyah",
    46: "Al-Ahqaf", 47: "Muhammad", 48: "Al-Fath", 49: "Al-Hujurat", 50: "Qaf",
    51: "Adh-Dhariyat", 52: "At-Tur", 53: "An-Najm", 54: "Al-Qamar", 55: "Ar-Rahman",
    56: "Al-Waqi'ah", 57: "Al-Hadid", 58: "Al-Mujadilah", 59: "Al-Hashr", 60: "Al-Mumtahanah",
    61: "As-Saff", 62: "Al-Jumu'ah", 63: "Al-Munafiqun", 64: "At-Taghabun", 65: "At-Talaq",
    66: "At-Tahrim", 67: "Al-Mulk", 68: "Al-Qalam", 69: "Al-Haqqah", 70: "Al-Ma'arij",
    71: "Nuh", 72: "Al-Jinn", 73: "Al-Muzzammil", 74: "Al-Muddaththir", 75: "Al-Qiyamah",
    76: "Al-Insan", 77: "Al-Mursalat", 78: "An-Naba'", 79: "An-Nazi'at", 80: "'Abasa",
    81: "At-Takwir", 82: "Al-Infitar", 83: "Al-Mutaffifin", 84: "Al-Inshiqaq", 85: "Al-Buruj",
    86: "At-Tariq", 87: "Al-A'la", 88: "Al-Ghashiyah", 89: "Al-Fajr", 90: "Al-Balad",
    91: "Ash-Shams", 92: "Al-Layl", 93: "Ad-Duha", 94: "Ash-Sharh", 95: "At-Tin",
    96: "Al-'Alaq", 97: "Al-Qadr", 98: "Al-Bayyinah", 99: "Az-Zalzalah", 100: "Al-'Adiyat",
    101: "Al-Qari'ah", 102: "At-Takathur", 103: "Al-'Asr", 104: "Al-Humazah", 105: "Al-Fil",
    106: "Quraysh", 107: "Al-Ma'un", 108: "Al-Kawthar", 109: "Al-Kafirun", 110: "An-Nasr",
    111: "Al-Masad", 112: "Al-Ikhlas", 113: "Al-Falaq", 114: "An-Nas",
}


@lru_cache(maxsize=1)
def load_surah_names() -> dict:
    """Return Arabic and Latin names for all 114 Surahs.

    Arabic names are read from the bundled simple-script XML when available;
    Latin names come from :data:`SURAH_LATIN_NAMES`. The result is cached.
    """
    ar_names = {}
    if QURAN_SIMPLE_XML.exists():
        content = QURAN_SIMPLE_XML.read_text(encoding="utf-8")
        content = re.sub(r"<!--.*?-->", "", content, count=1, flags=re.DOTALL)
        root = ET.fromstring(content)
        for surah in root.findall(".//sura"):
            idx = int(surah.attrib["index"])
            ar_names[idx] = surah.attrib.get("name", f"سورة {idx}")

    return {
        idx: {
            "ar": ar_names.get(idx, f"سورة {idx}"),
            "lat": SURAH_LATIN_NAMES.get(idx, f"Surah {idx}"),
        }
        for idx in range(1, 115)
    }


@lru_cache(maxsize=1)
def load_quran_corpus():
    """Load the multilingual corpus and index its verses by reference.

    Each verse record is augmented with Arabic and Latin Surah names.

    Returns:
        A pair containing the verse list and a mapping from ``surah:ayah``
        references to the corresponding verse records. The result is cached.
    """
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    surah_names = load_surah_names()
    by_ref = {}
    for verse in dataset:
        sid = verse["surah_id"]
        aid = verse["ayah_id"]
        names = surah_names.get(sid, {"ar": f"سورة {sid}", "lat": f"Surah {sid}"})
        verse["surah_name_ar"] = names["ar"]
        verse["surah_name_lat"] = names["lat"]
        by_ref[f"{sid}:{aid}"] = verse

    return dataset, by_ref
