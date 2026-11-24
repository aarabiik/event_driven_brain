# -*- coding: utf-8 -*-
"""
Cleans canonical translations in generated_dict.rs to be concise single/double words,
and exports the updated dictionary.
"""
from generate_full_dict import build_entries

# Specific concise overrides for common concepts to guarantee natural speech
CLEAN_OVERRIDES = {
    "mi": "я",
    "sina": "ты",
    "ona": "он",
    "jan": "человек",
    "jan_pona": "друг",
    "jan_ike": "враг",
    "ilo": "система",
    "ilo_sona": "я",  # in dialogue, self-referential
    "kulupu": "сеть",
    "toki_pona": "Привет",
    "toki_sin": "общаться",
    "telo": "вода",
    "seli": "тепло",
    "kon": "пар",
    "lete": "холод",
    "kiwen": "металл",
    "ma": "мир",
    "suno": "солнце",
    "mun": "луна",
    "mun_suli": "звезда",
    "wawa": "энергия",
    "linja": "связь",
    "sike": "цикл",
    "leko": "блок",
    "insa": "внутри",
    "selo": "снаружи",
    "poka": "рядом",
    "pali": "создавать",
    "alasa": "искать",
    "lukin": "видеть",
    "kute": "слышать",
    "toki": "говорить",
    "moku": "питаться",
    "moli": "исчезать",
    "awen": "помнить",
    "weka": "удалять",
    "ante": "менять",
    "sin": "новый",
    "wan": "единый",
    "tu": "два",
    "pana": "давать",
    "kama_jo": "получать",
    "jo": "содержать",
    "open": "начинать",
    "pini": "завершать",
    "lawa": "управлять",
    "tawa": "двигаться",
    "kama": "становиться",
    "lape": "отдыхать",
    "pakala": "ошибка",
    "pona_pali": "чинить",
    "sona": "знать",
    "sona_sin": "новая идея",
    "sona_awen": "память",
    "pilin": "чувствовать",
    "pilin_pona": "радость",
    "pilin_ike": "усталость",
    "pilin_wawa": "вдохновение",
    "wile": "хотеть",
    "kama_sona": "учиться",
    "sona_lili": "начало",
    "ken": "мочь",
    "ken_pali": "уметь",
    "pona": "хорошо",
    "ike": "плохо",
    "suli": "большой",
    "lili": "маленький",
    "mute": "много",
    "pona_mute": "отлично",
    "tenpo": "время",
    "tenpo_ni": "сейчас",
    "tenpo_pini": "прошлое",
    "tenpo_kama": "будущее",
    "nasin": "путь",
    "en": "и",
    "anu": "или",
    "taso": "но",
    "tan": "потому что",
    "tan_ni": "поэтому",
    "la": "если",
    "ala": "не",
    "li": "есть",
    "e": "",
    "pi": "из",
    "seme": "что",
    "lon": "в",
    "lon_ni": "сейчас",
    "forma_ploskost": "плоскость",
    "priroda_trava": "трава",
    "priroda_zvezda": "звезда",
    "priroda_kosmos": "космос",
    "priroda_solnce": "солнце",
    "priroda_galaktika": "галактика",
    "priroda_veter": "ветер",
    "priroda_dozhd": "дождь",
    "priroda_groza": "гроза",
    "priroda_sneg": "снег",
    "priroda_led": "лёд",
    "priroda_okean": "океан",
    "priroda_more": "море",
    "priroda_reka": "река",
    "priroda_gora": "гора",
    "priroda_les": "лес",
    "teh_kompyuter": "компьютер",
    "teh_processor": "процессор",
    "teh_videokarta": "видеокарта",
    "teh_pamyat_ram": "память",
    "teh_disk_ssd": "диск",
    "teh_server": "сервер",
    "teh_set": "сеть",
    "teh_robot": "робот",
    "code_programma": "программа",
    "code_kod": "код",
    "code_yazyk_rust": "Rust",
    "code_algoritm": "алгоритм",
    "code_baza_dannyh": "база данных",
    "code_bag": "баг",
    "code_test": "тест",
    "ai_neyroset": "нейросеть",
    "ai_neyron": "нейрон",
    "ai_sinaps": "синапс",
    "ai_spayk": "спайк",
    "ai_dofamin": "дофамин",
    "ai_hippokamp": "память диалога",
    "ai_insayt": "инсайт",
    "materiya_zoloto": "золото",
    "materiya_serebro": "серебро",
    "materiya_zhelezo": "железо",
    "materiya_kamen": "камень",
    "math_veroyatnost": "вероятность",
    "math_logika": "логика",
    "code_var": "переменная",
    "code_fn": "функция",
    "code_borrow": "заимствование",
    "code_struct": "структура",
    "Result": "Result",
    "Option": "Option",
    "impl": "impl",
    "ale": "все",
    "kepeken": "использовать",
    "data": "данные",
    "pali_mute": "многопоточность",
    "tenpo_sama": "одновременно",
    "close": "закрывать",
    "life": "время жизни",
    "null": "null",
    "type": "тип",
    "copy": "копирование",
    "speed": "быстродействие",
    "synchro": "синхронизация",
    "race": "гонка данных",
    "sort": "сортировка",
    "sum": "сумма",
    "map": "хэш-таблица",
    "code_loop": "цикл",
    "code_if": "ветвление",
    "code_ownership": "владение",
    "code_async": "асинхронность",
    "code_channel": "канал",
    "code_iter": "итератор",
    "code_decorator": "декоратор",
    "code_raii": "RAII",
    "code_bfs": "обход в ширину",
    "code_binary_search": "бинарный поиск",
    "code_two_sum": "two sum",
}

def clean_definition(slug, orig_ru):
    if slug in CLEAN_OVERRIDES:
        return CLEAN_OVERRIDES[slug]
    # Otherwise clean the original: take the part before slash, remove fluff
    first_part = orig_ru.split('/')[0].strip()
    words = first_part.split()
    # If 1 or 2 words, keep
    if len(words) <= 2:
        return first_part
    # If starts with adjective like "идеальный", "величественная", "глубокий", "прочный", take noun
    fluff = ["идеальный", "идеальная", "идеальное", "величественная", "величественный", "глубокий", "глубокая",
             "прочный", "прочная", "гладкий", "гладкая", "чистый", "чистая", "чистое", "сильный", "могучий",
             "быстрый", "быстрая", "теплая", "теплый", "нежный", "нежная", "красивый", "красивая",
             "надежный", "надежная", "светлый", "светлая", "добрый", "добрая", "мудрый", "мудрая"]
    filtered = [w for w in words if w.lower() not in fluff]
    if filtered:
        return " ".join(filtered[:2])
    return words[0]

def export_clean():
    entries = build_entries()
    print(f"Loaded {len(entries)} entries. Cleaning definitions...")

    lines = []
    lines.append("/// Comprehensive dictionary of 1200+ fundamental conceptual roots")
    lines.append("/// Concise, natural Russian forms for human-like generation.")
    lines.append("pub const CONCEPT_DICTIONARY: &[(&str, &str, &[&str])] = &[")

    for slug, ru, stems in entries:
        clean_ru = clean_definition(slug, ru).replace('"', '\\"')
        stems_str = ", ".join(f'"{s.replace(chr(34), chr(92) + chr(34))}"' for s in stems)
        lines.append(f'    ("{slug}", "{clean_ru}", &[{stems_str}]),')

    lines.append("];")

    with open("generated_dict.rs", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote cleaned generated_dict.rs.")

if __name__ == "__main__":
    export_clean()
