import os
import re
import ssl
import json
import urllib.parse
import urllib.request

os.makedirs("data/raw/dict", exist_ok=True)
CTX = ssl._create_unverified_context()
HEADERS = {"User-Agent": "EventDrivenBrainBot/2.0 (research)"}

TOPICS = [
    "Свет", "Оптика", "Небо", "Время", "Ветер", "Атмосфера", "Вода", "Лёд",
    "Кристаллизация", "Электричество", "Электрический_ток", "Магнетизм",
    "Гравитация", "Чёрная_дыра", "Звезда", "Галактика", "Космос", "Вселенная",
    "Энергия", "Термодинамика", "Квантовая_механика", "Атом", "Молекула",
    "Фотосинтез", "Звук", "Клетка", "Митохондрия", "ДНК", "Эволюция",
    "Сердце", "Мозг", "Нейрон", "Синапс", "Сон", "Сновидение", "Память",
    "Мышление", "Сознание", "Разум", "Интеллект", "Компьютер", "Алгоритм",
    "Математика", "Логика", "Программирование", "Искусственный_интеллект",
    "Нейронная_сеть", "Импульсная_нейронная_сеть", "Глубокое_обучение",
    "Машинное_обучение", "Обработка_естественного_языка", "Структура_данных",
    "База_данных", "Криптография", "Операционная_система", "Интернет",
    "Робототехника", "Когнитивистика", "Язык", "Речь", "Диалог", "Общение",
    "Приветствие", "Литература", "Книга", "Чтение", "Письменность",
    "Обучение", "Образование", "Наука", "Философия", "История_России",
    "Культура", "Экономика", "Психология", "Творчество", "Внимание",
    "Восприятие", "Химия", "Кислород", "Углерод", "Химическая_реакция",
    "Океан", "Земля", "Солнце", "Луна", "Климат", "Физика", "Биология",
    "Физика", "Биология",
    "Геометрия", "Информатика", "Электрон", "Фотон", "Масса", "Скорость",
    "Сила_(физика)", "Ускорение", "Теплота", "Работа_(физика)", "Мощность",
    "Рассеяние_Рэлея", "Цвет_неба", "Быстрый_сон", "Кровообращение",
    "Сердце_человека", "Мнемоника", "Скорочтение", "Научение", "Познание",
    "Русский_язык", "Точка_замерзания", "Оптика_атмосферы", "Фаза_сна",
]

def clean_wiki(text: str) -> str:
    text = text.replace("\u0301", "")
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

out_path = "data/raw/dict/wiki_science_ru.txt"
existing = set()
cleaned_lines = []
if os.path.exists(out_path):
    with open(out_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            c = line.replace("\u0301", "").strip()
            if c and c[:80] not in existing:
                existing.add(c[:80])
                cleaned_lines.append(c)

added = 0
for i in range(0, len(TOPICS), 20):
    batch = "|".join(TOPICS[i : i + 20])
    params = urllib.parse.urlencode({
        "action": "query",
        "prop": "extracts",
        "exintro": "1",
        "explaintext": "1",
        "redirects": "1",
        "titles": batch,
        "format": "json",
    })
    url = f"https://ru.wikipedia.org/w/api.php?{params}"
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=25, context=CTX) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        pages = data.get("query", {}).get("pages", {})
        for pid, pdata in pages.items():
            extract = pdata.get("extract", "")
            for para in extract.split("\n"):
                p = clean_wiki(para)
                if len(p) >= 60 and p[:80] not in existing:
                    cleaned_lines.append(p)
                    existing.add(p[:80])
                    added += 1
    except Exception as e:
        print(f"Batch {i} warning: {e}")

with open(out_path, "w", encoding="utf-8") as f:
    for line in cleaned_lines:
        f.write(line + "\n")

print(f"Cleaned U+0301 & added {added} paragraphs (total {len(cleaned_lines)}) in {out_path}")
