import os
import re
import ssl
import json
import time
import urllib.request

os.makedirs("data/raw/dict", exist_ok=True)
os.makedirs("data/raw/fiction", exist_ok=True)

HEADERS = {"User-Agent": "EventDrivenBrainBot/2.0 (research)"}
CTX = ssl._create_unverified_context()

def fetch_url(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as resp:
                return resp.read()
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(1.5)
    return b""

def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[\[([^\|\]]+\|)?([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def fetch_hf_wikipedia(out_path: str, target_mb: float = 15.0):
    print(f"[wiki-hf] Fetching Russian Wikipedia via HuggingFace Datasets API into {out_path}...")
    target_bytes = int(target_mb * 1024 * 1024)
    written = 0
    offset = 0
    with open(out_path, "w", encoding="utf-8") as f:
        while written < target_bytes and offset < 5000:
            url = (
                "https://datasets-server.huggingface.co/rows?"
                f"dataset=wikimedia%2Fwikipedia&config=20231101.ru&split=train&offset={offset}&length=100"
            )
            try:
                data = json.loads(fetch_url(url, timeout=30).decode("utf-8"))
                rows = data.get("rows", [])
                if not rows:
                    break
                for r in rows:
                    text = r.get("row", {}).get("text", "")
                    for para in text.split("\n"):
                        para = clean_text(para)
                        if len(para) >= 40:
                            line = para + "\n"
                            f.write(line)
                            written += len(line.encode("utf-8"))
                offset += 100
                print(f"  [wiki-hf] {written / (1024*1024):.2f} MB / {target_mb:.1f} MB (offset={offset})")
            except Exception as e:
                print(f"  [wiki-hf] warning at offset={offset}: {e}")
                break

def fetch_fiction_ru(out_path: str, target_mb: float = 15.0):
    print(f"[fiction] Fetching Russian literature into {out_path}...")
    urls = [
        "https://www.gutenberg.org/cache/epub/28054/pg28054.txt",
        "https://www.gutenberg.org/cache/epub/1399/pg1399.txt",
        "https://www.gutenberg.org/cache/epub/43383/pg43383.txt",
    ]
    written = 0
    target_bytes = int(target_mb * 1024 * 1024)
    with open(out_path, "w", encoding="utf-8") as f:
        for url in urls:
            if written >= target_bytes:
                break
            try:
                raw = fetch_url(url, timeout=30).decode("utf-8", errors="ignore")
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
    fetch_hf_wikipedia("data/raw/dict/wiki_and_defs.txt", target_mb=15.0)
    fetch_fiction_ru("data/raw/fiction/stories_ru.txt", target_mb=15.0)
    print("Done.")
