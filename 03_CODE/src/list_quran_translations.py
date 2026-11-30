
import requests

BASE_URL = "https://quranenc.com/api/v1/translations/list"

for language in ["en", "fr"]:
    print("\n" + "=" * 60)
    print("LANGUAGE:", language.upper())
    print("=" * 60)

    url = f"{BASE_URL}/{language}"
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    data = response.json()
    translations = data.get("translations", [])

    for item in translations:
        print("\nTitle:", item.get("title"))
        print("Key:", item.get("key"))
        print("Version:", item.get("version"))
        print("Description:", item.get("description"))
        print("Database:", item.get("database_url"))
