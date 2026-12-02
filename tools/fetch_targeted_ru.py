import os
import re
import ssl
import json
import urllib.request

os.makedirs("data/raw/dict", exist_ok=True)
CTX = ssl._create_unverified_context()
HEADERS = {"User-Agent": "EventDrivenBrainBot/2.0"}

def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[\[([^\|\]]+\|)?([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

out_path = "data/raw/dict/wiki_extra_ru.txt"
written = 0
with open(out_path, "w", encoding="utf-8") as f:
    for offset in range(500, 1500, 100):
        url = (
            "https://datasets-server.huggingface.co/rows?"
            f"dataset=wikimedia%2Fwikipedia&config=20231101.ru&split=train&offset={offset}&length=100"
        )
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=25, context=CTX) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            rows = data.get("rows", [])
            for r in rows:
                text = r.get("row", {}).get("text", "")
                for para in text.split("\n"):
                    p = clean_text(para)
                    if len(p) >= 60 and not p.startswith("См. также") and not p.startswith("Примечания"):
                        line = p + "\n"
                        f.write(line)
                        written += len(line.encode("utf-8"))
            print(f"offset={offset}: {written / (1024*1024):.2f} MB")
        except Exception as e:
            print(f"warning at offset={offset}: {e}")
print(f"Done: {written / (1024*1024):.2f} MB saved to {out_path}")
