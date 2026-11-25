import os
import re
import urllib.request
import urllib.parse
import json

os.makedirs("data/raw/dict", exist_ok=True)
os.makedirs("data/raw/fiction", exist_ok=True)

HEADERS = {"User-Agent": "EventDrivenBrainBot/2.0 (research)"}

def fetch_url(url: str, timeout: int = 15) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()

def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[\[([^\|\]]+\|)?([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def fetch_wikipedia_ru(out_path: str, target_mb: float = 12.0):
    print(f"[wiki] Fetching Russian Wikipedia articles into {out_path}...")
    target_bytes = int(target_mb * 1024 * 1024)
    written = 0
    seen_titles = set()

    with open(out_path, "w", encoding="utf-8") as f:
        while written < target_bytes:
            try:
                api_url = (
                    "https://ru.wikipedia.org/w/api.php?"
                    "action=query&format=json&generator=random&grnnamespace=0&grnlimit=20"
                    "&prop=extracts&explaintext=1&exintro=0"
                )
                data = json.loads(fetch_url(api_url).decode("utf-8"))
                pages = data.get("query", {}).get("pages", {})
                if not pages:
                    break
                for _, page in pages.items():
                    title = page.get("title", "")
                    extract = page.get("extract", "")
                    if not title or title in seen_titles or len(extract) < 200:
                        continue
                    seen_titles.add(title)
                    for para in extract.split("\n"):
                        para = clean_text(para)
                        if len(para) >= 40:
                            line = para + "\n"
                            f.write(line)
                            written += len(line.encode("utf-8"))
                print(f"  [wiki] {written / (1024*1024):.2f} MB / {target_mb:.1f} MB ({len(seen_titles)} articles)")
            except Exception as e:
                print(f"  [wiki] warning: {e}")
                break

def fetch_fiction_ru(out_path: str, target_mb: float = 12.0):
    print(f"[fiction] Fetching Russian literature into {out_path}...")
    # Открытые классические произведения (Project Gutenberg / Lib.ru / public domain)
    urls = [
        "https://www.gutenberg.org/cache/epub/43383/pg43383.txt", # Война и мир (или классика RU)
        "https://www.gutenberg.org/cache/epub/28054/pg28054.txt", # Братья Карамазовы
        "https://www.gutenberg.org/cache/epub/1399/pg1399.txt",   # Анна Каренина
    ]
    written = 0
    target_bytes = int(target_mb * 1024 * 1024)
    with open(out_path, "w", encoding="utf-8") as f:
        for url in urls:
            if written >= target_bytes:
                break
            try:
                raw = fetch_url(url, timeout=25).decode("utf-8", errors="ignore")
                for line in raw.splitlines():
                    cleaned = clean_text(line)
                    if len(cleaned) >= 40 and any("а" <= c <= "я" or "А" <= c <= "Я" for c in cleaned):
                        out_line = cleaned + "\n"
                        f.write(out_line)
                        written += len(out_line.encode("utf-8"))
                        if written >= target_bytes:
                            break
                print(f"  [fiction] {written / (1024*1024):.2f} MB")
            except Exception as e:
                print(f"  [fiction] warning for {url}: {e}")

if __name__ == "__main__":
    fetch_wikipedia_ru("data/raw/dict/wiki_ru.txt", target_mb=12.0)
    fetch_fiction_ru("data/raw/fiction/literature_ru.txt", target_mb=12.0)
    print("Done.")
