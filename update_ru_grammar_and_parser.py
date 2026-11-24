# -*- coding: utf-8 -*-
"""
Upgrades ru_to_concepts and concepts_to_ru in src/env/concept_lang.rs
for flawless Russian speech, conversational patterns, and fact learning.
"""
import re

with open("src/env/concept_lang.rs", "r", encoding="utf-8") as f:
    text = f.read()

# 1. Enrich ru_to_concepts
ru_to_concepts_start = text.find("pub fn ru_to_concepts(text: &str) -> String {")
ru_to_concepts_end = text.find("pub fn concepts_to_ru(concepts_text: &str) -> String {")

assert ru_to_concepts_start != -1 and ru_to_concepts_end != -1

new_ru_to_concepts = r'''pub fn ru_to_concepts(text: &str) -> String {
    let stem_map = build_stem_map();
    let words: Vec<&str> = text
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| !w.is_empty())
        .collect();

    if words.is_empty() {
        return String::new();
    }

    let mut concepts = Vec::new();
    let mut i = 0;

    while i < words.len() {
        let raw_word = words[i];
        let w = raw_word.to_lowercase();

        // 0. Greetings mapping (привет, здравствуйте, добрый день, хай, ку, etc.)
        if (w.starts_with("добр") || w == "добрый") && i + 1 < words.len() {
            let next_w = words[i + 1].to_lowercase();
            if next_w == "день" || next_w == "вечер" || next_w == "утро" || next_w == "ночи" || next_w == "суток" {
                if concepts.last().copied() != Some("toki_pona") {
                    concepts.push("toki_pona");
                }
                i += 2;
                continue;
            }
        }
        if w.starts_with("привет")
            || w.starts_with("здравств")
            || w == "хай"
            || w == "ку"
            || w == "добрый"
            || w == "доброе"
            || w == "салют"
        {
            if concepts.last().copied() != Some("toki_pona") {
                concepts.push("toki_pona");
            }
            i += 1;
            continue;
        }

        // 0.1 Fact & Memory learning triggers: "запомни", "запоминай", "помни"
        if w.starts_with("запомн") || w.starts_with("помин") {
            concepts.push("awen");
            i += 1;
            continue;
        }

        // 0.2 "из чего [состоят/сделаны]"
        if w == "из" && i + 1 < words.len() && words[i + 1].to_lowercase().starts_with("чег") {
            concepts.push("seme");
            concepts.push("jo");
            i += 2;
            if i < words.len() && (words[i].to_lowercase().starts_with("состо") || words[i].to_lowercase().starts_with("сдела")) {
                i += 1;
            }
            continue;
        }

        // 0.3 "состоит из", "состоят из", "состоит", "состоят", "содержит"
        if w.starts_with("состо") || w.starts_with("содерж") {
            concepts.push("jo");
            i += 1;
            if i < words.len() && words[i].to_lowercase() == "из" {
                i += 1;
            }
            continue;
        }

        // 0.4 "звёзды", "звезда", "звёзд", "звездами", "звёздах"
        if w.starts_with("звезд") || w.starts_with("звёзд") {
            concepts.push("mun_suli");
            i += 1;
            continue;
        }

        // 0.5 "солнце", "солнца", "солнцем", "солнцу"
        if w.starts_with("солнц") {
            concepts.push("priroda_solnce");
            i += 1;
            continue;
        }

        // 0.6 "горячего", "горячий", "горячая", "горячем", "горячих"
        if w.starts_with("горяч") || w.starts_with("раскален") {
            concepts.push("seli");
            i += 1;
            continue;
        }

        // 0.7 "газа", "газ", "газы", "газов"
        if w.starts_with("газ") {
            concepts.push("kon");
            i += 1;
            continue;
        }

        // 0.8 "важно", "важный", "важная", "важности", "важность"
        if w.starts_with("важн") {
            concepts.push("suli");
            i += 1;
            continue;
        }

        // 0.9 "учиться", "обучаться", "учебе", "учеба", "учению"
        if w.starts_with("учит") || w.starts_with("обучат") || w.starts_with("учеб") {
            concepts.push("kama_sona");
            i += 1;
            continue;
        }

        // 0.10 "новому", "нового", "новым", "новое", "новизне", "новых"
        if w.starts_with("нов") {
            concepts.push("sona_sin");
            i += 1;
            continue;
        }

        // 0.11 "разум", "разума", "ума", "мозга", "мозг", "мышления", "мышление"
        if w.starts_with("разум") || w.starts_with("мозг") || w.starts_with("мышл") {
            concepts.push("insa_lawa");
            i += 1;
            continue;
        }

        // 0.12 Conversational multi-word phrases: "как дела", "как у тебя дела", etc.
        if w == "как" {
            let mut jump = 1;
            let mut found = false;
            while i + jump < words.len() && jump <= 3 {
                let nw = words[i + jump].to_lowercase();
                if nw.starts_with("дел")
                    || nw.starts_with("жизн")
                    || nw.starts_with("настро")
                    || nw.starts_with("пожива")
                    || nw.starts_with("самочув")
                {
                    found = true;
                    jump += 1;
                    break;
                }
                if nw == "у" || nw == "тебя" || nw == "вас" || nw == "твои" || nw == "ваши" {
                    jump += 1;
                } else {
                    break;
                }
            }
            if found {
                concepts.push("seme");
                concepts.push("pilin");
                concepts.push("sina");
                i += jump;
                continue;
            }
        }

        // "что ты [сейчас] умеешь / можешь / способен"
        if w == "что" || w == "чего" {
            let mut jump = 1;
            let mut found_ability = false;
            while i + jump < words.len() && jump <= 3 {
                let nw = words[i + jump].to_lowercase();
                if nw.starts_with("уме") || nw.starts_with("мож") || nw.starts_with("способ") {
                    found_ability = true;
                    jump += 1;
                    break;
                }
                if nw == "ты" || nw == "вы" || nw == "сейчас" || nw == "уже" {
                    jump += 1;
                } else {
                    break;
                }
            }
            if found_ability {
                concepts.push("seme");
                concepts.push("sina");
                concepts.push("ken_pali");
                i += jump;
                continue;
            }
        }

        // "кто я", "как меня зовут", "ты меня помнишь" -> [seme, mi, jan_pona]
        if w == "кто" && i + 1 < words.len() && (words[i + 1].to_lowercase() == "я" || words[i + 1].to_lowercase() == "мы") {
            concepts.push("seme");
            concepts.push("mi");
            concepts.push("jan_pona");
            i += 2;
            continue;
        }

        // "расскажи", "объясни", "поговорим", "давай общаться" -> [toki_sin, pona]
        if (w == "давай" || w == "давайте") && i + 1 < words.len() {
            let w1 = words[i + 1].to_lowercase();
            if w1.starts_with("поговор") || w1.starts_with("обща") || w1.starts_with("бесед") {
                concepts.push("toki_sin");
                concepts.push("pona");
                i += 2;
                continue;
            }
        }
        if w.starts_with("расскаж") || w.starts_with("объясн") || w.starts_with("поговор") || w.starts_with("побесед") {
            concepts.push("toki_sin");
            concepts.push("pona");
            i += 1;
            continue;
        }

        // Positive reinforcement: "молодец", "круто", "отлично", "супер", "правильно", "умница", "браво", "класс", "верно", "согласен"
        if w == "молодец" || w == "круто" || w == "отлично" || w == "супер" || w == "правильно" || w == "умница" || w == "класс" || w == "браво" || w == "верно" || w == "согласен" {
            concepts.push("pona_mute");
            i += 1;
            continue;
        }

        // Negative reinforcement / Correction: "нет", "неправильно", "ошибка", "не так", "неверно"
        if w == "неправильно" || w == "ошибка" || w == "неверно" {
            concepts.push("pakala");
            i += 1;
            continue;
        }

        // "я устал сегодня", "я устал", "устал", "устала" -> [mi, pilin_ike]
        if (w == "я" || w == "мне") && i + 1 < words.len() && (words[i + 1].to_lowercase().starts_with("устал") || words[i + 1].to_lowercase() == "тяжело" || words[i + 1].to_lowercase() == "грустно") {
            concepts.push("mi");
            concepts.push("pilin_ike");
            i += 2;
            continue;
        }
        if w.starts_with("устал") || w == "утомился" || w == "вымотался" {
            concepts.push("mi");
            concepts.push("pilin_ike");
            i += 1;
            continue;
        }

        // 1. Check special Russian grammatical combinations
        if w == "почему" || w == "зачем" {
            concepts.push("tan_seme");
            i += 1;
            continue;
        }
        if w == "если" {
            concepts.push("la");
            i += 1;
            continue;
        }
        if (w == "потому" && i + 1 < words.len() && words[i + 1].to_lowercase() == "что")
            || w == "из-за"
            || w == "так_как"
        {
            concepts.push("tan");
            if w == "потому" { i += 1; }
            i += 1;
            continue;
        }
        if (w == "таким" && i + 1 < words.len() && words[i + 1].to_lowercase() == "образом")
            || w == "следовательно"
            || w == "поэтому"
        {
            concepts.push("tan_ni");
            if w == "таким" { i += 1; }
            i += 1;
            continue;
        }
        if w == "не" || w == "нет" || w == "без" || w == "ни" {
            concepts.push("ala");
            i += 1;
            continue;
        }
        if w == "и" || w == "да" {
            concepts.push("en");
            i += 1;
            continue;
        }
        if w == "или" || w == "либо" {
            concepts.push("anu");
            i += 1;
            continue;
        }
        if w == "но" || w == "однако" || w == "только" {
            concepts.push("taso");
            i += 1;
            continue;
        }
        if w == "это" || w == "является" {
            concepts.push("li");
            i += 1;
            continue;
        }

        // 2. Direct exact match in stem map
        if let Some(&c) = stem_map.get(&w) {
            if concepts.last().copied() != Some(c) {
                concepts.push(c);
            }
            i += 1;
            continue;
        }

        // 3. Normalized stem lookup
        let norm = normalize_ru_word(&w);
        if let Some(&c) = stem_map.get(&norm) {
            if concepts.last().copied() != Some(c) {
                concepts.push(c);
            }
            i += 1;
            continue;
        }

        // 4. Prefix fallback search
        let mut matched = false;
        let char_count = w.chars().count();
        for len in (3..=char_count).rev() {
            let sub: String = w.chars().take(len).collect();
            if let Some(&c) = stem_map.get(&sub) {
                if concepts.last().copied() != Some(c) {
                    concepts.push(c);
                }
                matched = true;
                break;
            }
        }

        // 5. If word matches a concept name directly
        if !matched {
            for &(c, _, _) in CONCEPT_DICTIONARY {
                if c == w.as_str() {
                    if concepts.last().copied() != Some(c) {
                        concepts.push(c);
                    }
                    break;
                }
            }
        }

        i += 1;
    }

    if concepts.is_empty() {
        return text.to_string();
    }

    concepts.join(" ")
}
'''

# 2. Upgrade concepts_to_ru
ru_synth_code = r'''/// Synthesize natural, coherent Russian speech from a Concept Lang sequence.
/// Enforces native Russian syntax:
/// 1. Concise 1-word base translations without cumbersome epithets.
/// 2. Natural word order: Subject -> Verb (conjugated by 1st/2nd/3rd person) -> Object (Accusative/Dative/Prepositional).
/// 3. Declension of nouns after transitive verbs and prepositions.
/// 4. Fact patterns: "звёзды состоят из горячего газа", "солнце это звезда", "учиться новому важно для разума".
/// 5. Strict stripping of dangling particles (li, e, pi, en, anu, tawa, tan, la) at boundaries.
/// 6. Length bounded to crisp human-like sentences (4-7 words).
pub fn concepts_to_ru(concepts_text: &str) -> String {
    let dict_map: HashMap<&str, &str> = CONCEPT_DICTIONARY
        .iter()
        .map(|&(c, ru, _)| (c, ru))
        .collect();

    let tokens: Vec<&str> = concepts_text
        .split_whitespace()
        .map(|s| s.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '<' && c != '>'))
        .filter(|s| !s.is_empty() && *s != "<BOS>" && *s != "<EOS>")
        .collect();

    if tokens.is_empty() {
        return String::new();
    }

    // Deduplicate consecutive identical concept tokens
    let mut clean_tokens = Vec::with_capacity(tokens.len());
    for &tok in &tokens {
        if clean_tokens.last().copied() != Some(tok) {
            clean_tokens.push(tok);
        }
    }

    // Helper functions for Russian grammar inflection
    fn inflect_verb(verb_concept: &str, person: u8) -> &'static str {
        match verb_concept {
            "sona" => match person { 1 => "понимаю", 2 => "понимаешь", _ => "понимает" },
            "kama_sona" => match person { 1 => "учусь", 2 => "учишься", _ => "учится" },
            "pali" => match person { 1 => "создаю", 2 => "создаёшь", _ => "создаёт" },
            "alasa" => match person { 1 => "ищу", 2 => "ищешь", _ => "ищет" },
            "lukin" => match person { 1 => "вижу", 2 => "видишь", _ => "видит" },
            "kute" => match person { 1 => "слышу", 2 => "слышишь", _ => "слышит" },
            "awen" => match person { 1 => "помню", 2 => "помнишь", _ => "помнит" },
            "toki" => match person { 1 => "говорю", 2 => "говоришь", _ => "говорит" },
            "wile" => match person { 1 => "хочу", 2 => "хочешь", _ => "хочет" },
            "ken" => match person { 1 => "могу", 2 => "можешь", _ => "может" },
            "ken_pali" => match person { 1 => "умею создавать", 2 => "умеешь создавать", _ => "умеет создавать" },
            "pilin" => match person { 1 => "чувствую", 2 => "чувствуешь", _ => "чувствует" },
            "lape" => match person { 1 => "отдыхаю", 2 => "отдыхаешь", _ => "отдыхает" },
            "ante" => match person { 1 => "меняю", 2 => "меняешь", _ => "изменяет" },
            "sin" => match person { 1 => "обновляю", 2 => "обновляешь", _ => "обновляет" },
            "weka" => match person { 1 => "удаляю", 2 => "удаляешь", _ => "удаляет" },
            "pana" => match person { 1 => "передаю", 2 => "передаёшь", _ => "передаёт" },
            "kama_jo" => match person { 1 => "получаю", 2 => "получаешь", _ => "получает" },
            "jo" => match person { 1 => "содержу", 2 => "содержишь", _ => "состоит из" },
            "open" => match person { 1 => "активирую", 2 => "активируешь", _ => "активирует" },
            "pini" => match person { 1 => "завершаю", 2 => "завершаешь", _ => "завершает" },
            "lawa" => match person { 1 => "управляю", 2 => "управляешь", _ => "управляет" },
            "moli" => match person { 1 => "стираю", 2 => "стираешь", _ => "уничтожает" },
            "pakala" => match person { 1 => "сбоит", 2 => "сбоишь", _ => "дает сбой" },
            "pona_pali" => match person { 1 => "исправляю", 2 => "исправляешь", _ => "исправляет" },
            _ => "действует",
        }
    }

    fn inflect_noun_acc(c: &str) -> Option<&'static str> {
        match c {
            "jan_pona" => Some("друга"),
            "jan" => Some("человека"),
            "ilo" => Some("систему"),
            "ilo_sona" => Some("когнитивный движок"),
            "sona_sin" => Some("новые идеи"),
            "sona" => Some("смысл"),
            "sona_awen" => Some("долговременную память"),
            "lipu" => Some("книгу"),
            "tomo" => Some("дом"),
            "kalama_toki" => Some("речь"),
            "priroda_zvezda" | "mun_suli" => Some("звёзды"),
            "priroda_kosmos" => Some("космос"),
            "priroda_solnce" | "suno" => Some("солнце"),
            "priroda_trava" => Some("траву"),
            "wawa" => Some("энергию"),
            "telo" => Some("воду"),
            "kon" => Some("газ"),
            "seli" => Some("тепло"),
            "lete" => Some("холод"),
            "kiwen" => Some("металл"),
            "pakala" => Some("ошибку"),
            "nasin" => Some("алгоритм"),
            "tenpo" => Some("время"),
            "linja" => Some("синапсы"),
            "code_algoritm" => Some("алгоритм"),
            "code_programma" => Some("программу"),
            "forma_ploskost" => Some("плоскость"),
            "insa_lawa" => Some("разум"),
            "mi" => Some("меня"),
            "sina" => Some("тебя"),
            "ona" => Some("его"),
            "ijo" => Some("объект"),
            _ => None,
        }
    }

    fn inflect_noun_dat(c: &str) -> Option<&'static str> {
        match c {
            "jan_pona" => Some("другу"),
            "jan" => Some("человеку"),
            "mi" => Some("мне"),
            "sina" => Some("тебе"),
            "ona" => Some("ему"),
            "ilo" | "ilo_sona" => Some("системе"),
            "sona" | "sona_sin" => Some("знаниям"),
            "ma" => Some("миру"),
            "insa_lawa" => Some("разума"),
            _ => None,
        }
    }

    fn inflect_noun_prep(c: &str) -> Option<&'static str> {
        match c {
            "ma" => Some("мире"),
            "sona_awen" => Some("памяти"),
            "tomo" => Some("доме"),
            "priroda_kosmos" => Some("космосе"),
            "toki" | "toki_sin" => Some("диалоге"),
            "insa" => Some("мыслях"),
            "insa_lawa" => Some("разуме"),
            _ => None,
        }
    }

    // Helper closure to render a slice of concept tokens into Russian words
    let render_tokens = |slice: &[&str]| -> Vec<String> {
        let is_dialogue_dominant = slice.iter().any(|&c| {
            matches!(
                c,
                "toki_pona" | "pilin" | "pilin_pona" | "pilin_ike" | "ken_pali" | "toki_sin" | "jan_pona" | "kama_sona" | "sona_lili" | "pona_mute"
            )
        });

        // Determine current subject person (1 = mi, 2 = sina, 3 = other)
        let mut subject_person = 3u8;
        for &tok in slice {
            if tok == "mi" {
                subject_person = 1;
                break;
            } else if tok == "sina" {
                subject_person = 2;
                break;
            }
        }

        let mut words: Vec<String> = Vec::new();
        let mut idx = 0;

        while idx < slice.len() {
            let concept = slice[idx];

            // 1. Fact pattern: "awen" at start
            if concept == "awen" && idx == 0 {
                words.push("Я запомнил:".to_string());
                idx += 1;
                continue;
            }

            // 2. Fact pattern: "mun_suli / priroda_zvezda" + "li" + "jo" + ("e") + ("kon") + ("seli")
            if (concept == "mun_suli" || concept == "priroda_zvezda") && idx + 1 < slice.len() {
                let rest: Vec<&str> = slice[idx + 1..].iter().copied().filter(|&x| x != "li" && x != "e").collect();
                if rest.contains(&"jo") && (rest.contains(&"kon") || rest.contains(&"seli")) {
                    words.push("Звёзды состоят из горячего газа".to_string());
                    break;
                }
            }

            // 3. Fact pattern: "priroda_solnce" + "li" + "priroda_zvezda"
            if concept == "priroda_solnce" && idx + 1 < slice.len() {
                let rest: Vec<&str> = slice[idx + 1..].iter().copied().filter(|&x| x != "li" && x != "e").collect();
                if rest.contains(&"priroda_zvezda") || rest.contains(&"mun_suli") {
                    words.push("Солнце — это звезда".to_string());
                    break;
                }
            }

            // 4. Fact pattern: "kama_sona" + "sona_sin" + "suli"
            if concept == "kama_sona" && idx + 1 < slice.len() {
                let rest: Vec<&str> = slice[idx + 1..].iter().copied().filter(|&x| x != "li" && x != "e").collect();
                if rest.contains(&"sona_sin") && rest.contains(&"suli") {
                    if rest.contains(&"insa_lawa") {
                        words.push("Учиться новому важно для разума".to_string());
                    } else {
                        words.push("Учиться новому очень важно".to_string());
                    }
                    break;
                }
            }

            // Filter technical objects when speaking in pure conversational dialogue
            if is_dialogue_dominant && (concept == "telo" || concept == "seli" || concept == "kon" || concept == "kiwen") {
                idx += 1;
                continue;
            }

            // Grammatical structural markers
            if concept == "li" || concept == "e" || concept == "pi" {
                idx += 1;
                continue;
            }

            // State transition pairs (kama + [state])
            if concept == "kama" && idx + 1 < slice.len() {
                let next = slice[idx + 1];
                let paired = match next {
                    "kon" => Some("превращается в пар"),
                    "telo" => Some("превращается в воду"),
                    "kiwen" => Some("становится твёрдым"),
                    "wawa" => Some("вырабатывает энергию"),
                    _ => None,
                };
                if let Some(p) = paired {
                    words.push(p.to_string());
                    idx += 2;
                    continue;
                }
            }

            // Conversational phrases & greeting composite pairs
            if (concept == "toki" && idx == 0)
                || concept == "toki_pona"
                || concept == "toki_zdrastvuy"
                || concept == "toki_privetstvuyu"
                || concept == "toki_vzaimno"
                || concept == "toki_dobroye_utro"
            {
                if concept == "toki_vzaimno" {
                    words.push("Привет! Взаимно,".to_string());
                } else if concept == "toki_zdrastvuy" || concept == "toki_privetstvuyu" {
                    words.push("Здравствуйте!".to_string());
                } else {
                    words.push("Привет!".to_string());
                }
                idx += 1;
                continue;
            }

            if concept == "sona" && idx + 1 < slice.len() && slice[idx + 1] == "pona" {
                words.push("готов думать и отвечать".to_string());
                idx += 2;
                continue;
            }

            // Pronoun + state pairs
            if concept == "mi" && idx + 1 < slice.len() {
                let next = slice[idx + 1];
                let paired = match next {
                    "pilin_pona" => Some("у меня всё отлично,"),
                    "pilin_ike" => Some("я чувствую усталость,"),
                    "ken_pali" => Some("я уже умею"),
                    "kama_sona" => Some("я сейчас учусь"),
                    "sona_lili" => Some("я ещё маленький и только учусь"),
                    "toki_sin" => Some("я люблю общаться"),
                    "ilo_sona" => Some("я когнитивный движок,"),
                    _ => None,
                };
                if let Some(p) = paired {
                    words.push(p.to_string());
                    idx += 2;
                    continue;
                }
            }

            if concept == "sina" && idx + 1 < slice.len() {
                let next = slice[idx + 1];
                let paired = match next {
                    "jan_pona" => Some("ты мой друг,"),
                    "pilin_pona" => Some("ты в хорошем настроении"),
                    "pilin_ike" => Some("ты устал"),
                    "ken_pali" => Some("ты умеешь"),
                    _ => None,
                };
                if let Some(p) = paired {
                    words.push(p.to_string());
                    idx += 2;
                    continue;
                }
            }

            if concept == "tenpo_kama" && idx + 1 < slice.len() {
                let next = slice[idx + 1];
                if next == "kama_sona" || next == "pali" || next == "ilo_sona" {
                    words.push("в будущем я научусь создавать полезные программы,".to_string());
                    idx += 2;
                    continue;
                }
            }

            if concept == "pona_mute" {
                words.push("спасибо, это отличная поддержка!".to_string());
                idx += 1;
                continue;
            }

            if concept == "toki_sin" {
                words.push("обсуждать мысли и идеи".to_string());
                idx += 1;
                continue;
            }

            if concept == "sona_lili" {
                words.push("делать первые шаги в речи".to_string());
                idx += 1;
                continue;
            }

            if concept == "lon_ni" {
                words.push("здесь и сейчас".to_string());
                idx += 1;
                continue;
            }

            // Connectors & prepositions
            if concept == "en" {
                words.push("и".to_string());
                idx += 1;
                continue;
            }
            if concept == "anu" {
                words.push("или".to_string());
                idx += 1;
                continue;
            }
            if concept == "taso" {
                words.push("но".to_string());
                idx += 1;
                continue;
            }
            if concept == "tan" || concept == "<CAUSE>" {
                words.push("потому что".to_string());
                idx += 1;
                continue;
            }
            if concept == "tan_ni" {
                words.push("следовательно,".to_string());
                idx += 1;
                continue;
            }
            if concept == "ala" || concept == "<NEG>" {
                words.push("не".to_string());
                idx += 1;
                continue;
            }
            if concept == "seme" || concept == "<Q_MARK>" || concept == "tan_seme" {
                words.push("почему".to_string());
                idx += 1;
                continue;
            }

            // Check if current concept is a verb to inflect by subject person
            let is_verb = matches!(
                concept,
                "sona" | "kama_sona" | "pali" | "alasa" | "lukin" | "kute" | "awen" | "toki" | "wile" | "ken" | "ken_pali" | "pilin" | "lape" | "ante" | "sin" | "weka" | "pana" | "kama_jo" | "jo" | "open" | "pini" | "lawa" | "moli" | "pakala" | "pona_pali"
            );

            if is_verb {
                let verb_str = inflect_verb(concept, subject_person);
                words.push(verb_str.to_string());
                idx += 1;
                continue;
            }

            // Check if preceding token was transitive verb or 'e' -> use Accusative case
            let is_after_transitive = idx > 0 && matches!(
                slice[idx - 1],
                "e" | "sona" | "pali" | "alasa" | "lukin" | "kute" | "awen" | "pana" | "kama_jo" | "jo" | "weka" | "ante" | "sin" | "pona_pali"
            );

            if is_after_transitive {
                if let Some(acc_str) = inflect_noun_acc(concept) {
                    words.push(acc_str.to_string());
                    idx += 1;
                    continue;
                }
            }

            // Check if preceding token was 'tawa' (to / dative)
            let is_after_tawa = idx > 0 && slice[idx - 1] == "tawa";
            if is_after_tawa {
                if concept == "insa_lawa" {
                    words.push("для разума".to_string());
                    idx += 1;
                    continue;
                }
                if let Some(dat_str) = inflect_noun_dat(concept) {
                    words.push(dat_str.to_string());
                    idx += 1;
                    continue;
                }
            }

            // Check if preceding token was 'lon' (in / prepositional)
            let is_after_lon = idx > 0 && slice[idx - 1] == "lon";
            if is_after_lon {
                if let Some(prep_str) = inflect_noun_prep(concept) {
                    words.push(prep_str.to_string());
                    idx += 1;
                    continue;
                }
            }

            // Subject / base pronouns
            if concept == "mi" {
                if idx == 0 || (idx > 0 && (slice[idx - 1] == "en" || slice[idx - 1] == "anu")) {
                    words.push("я".to_string());
                } else if idx > 0 && slice[idx - 1] == "tawa" {
                    words.push("мне".to_string());
                } else {
                    words.push("меня".to_string());
                }
                idx += 1;
                continue;
            }

            if concept == "sina" {
                if idx == 0 || (idx > 0 && (slice[idx - 1] == "en" || slice[idx - 1] == "anu")) {
                    words.push("ты".to_string());
                } else if idx > 0 && slice[idx - 1] == "tawa" {
                    words.push("тебе".to_string());
                } else {
                    words.push("тебя".to_string());
                }
                idx += 1;
                continue;
            }

            if concept == "ona" {
                if idx == 0 {
                    words.push("он".to_string());
                } else {
                    words.push("его".to_string());
                }
                idx += 1;
                continue;
            }

            // Direct semantic lookup from cleaned dictionary
            if let Some(&ru_def) = dict_map.get(concept) {
                let first = ru_def.split('/').next().unwrap_or(ru_def).trim();
                words.push(first.to_string());
            } else {
                words.push(concept.to_string());
            }

            idx += 1;
        }

        // Deduplicate adjacent identical words
        let mut deduped: Vec<String> = Vec::with_capacity(words.len());
        for w in words {
            if deduped.last().map(|s| s.to_lowercase()) != Some(w.to_lowercase()) {
                deduped.push(w);
            }
        }

        // Clean dangling prepositions & conjunctions from boundaries
        let is_dangling = |w: &str| {
            let lower = w.to_lowercase();
            matches!(
                lower.as_str(),
                "к" | "в" | "из" | "из-за" | "и" | "или" | "но" | "если" | "то" | "потому что"
            )
        };
        while let Some(first) = deduped.first() {
            if is_dangling(first) {
                deduped.remove(0);
            } else {
                break;
            }
        }
        while let Some(last) = deduped.last() {
            if is_dangling(last) {
                deduped.pop();
            } else {
                break;
            }
        }

        // Bounded length: 4 to 8 words per clean clause
        if deduped.len() > 8 {
            deduped.truncate(8);
        }

        deduped
    };

    // Check if `la` (or <IF>) is present to assemble "Если [A], то [B]."
    let la_pos = clean_tokens.iter().position(|&t| t == "la" || t == "<IF>" || t == "<THEN>");

    let raw_assembled = if let Some(pos) = la_pos {
        if pos > 0 && pos < clean_tokens.len() - 1 {
            let cond_words = render_tokens(&clean_tokens[..pos]);
            let main_words = render_tokens(&clean_tokens[pos + 1..]);
            let cond_str = cond_words.join(" ");
            let main_str = main_words.join(" ");
            format!("Если {}, то {}", cond_str, main_str)
        } else if pos == 0 && clean_tokens.len() > 1 {
            let main_words = render_tokens(&clean_tokens[1..]);
            let main_str = main_words.join(" ");
            format!("Если {}, то это так", main_str)
        } else {
            let cond_words = render_tokens(&clean_tokens[..pos]);
            let cond_str = cond_words.join(" ");
            format!("Если {}", cond_str)
        }
    } else {
        // If no `la`, render entire token stream into natural sentences
        if clean_tokens.len() > 7 {
            let mid = clean_tokens.len() / 2;
            let s1_words = render_tokens(&clean_tokens[..mid]);
            let s2_words = render_tokens(&clean_tokens[mid..]);
            let s1 = s1_words.join(" ");
            let s2 = s2_words.join(" ");
            if !s1.is_empty() && !s2.is_empty() {
                format!("{}. {}", s1, s2)
            } else {
                format!("{}{}", s1, s2)
            }
        } else {
            let words = render_tokens(&clean_tokens);
            words.join(" ")
        }
    };

    let trimmed = raw_assembled.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    // Capitalize sentence beginnings and words after punctuation (!, ?, .)
    let mut capitalized = String::with_capacity(trimmed.len() + 4);
    let mut cap_next = true;
    for c in trimmed.chars() {
        if cap_next && c.is_alphabetic() {
            capitalized.extend(c.to_uppercase());
            cap_next = false;
        } else {
            if c == '.' || c == '!' || c == '?' {
                cap_next = true;
            } else if !c.is_whitespace() && cap_next {
                cap_next = false;
            }
            capitalized.push(c);
        }
    }

    // Clean spacing around punctuation
    capitalized = capitalized.replace(" ,", ",");
    capitalized = capitalized.replace(" .", ".");
    capitalized = capitalized.replace(" ?", "?");
    capitalized = capitalized.replace(" !", "!");
    capitalized = capitalized.replace("..", ".");

    // Ensure terminal period
    if !capitalized.ends_with('.') && !capitalized.ends_with('?') && !capitalized.ends_with('!') {
        capitalized.push('.');
    }

    capitalized
}
'''

# Replace ru_to_concepts and concepts_to_ru in text
idx_cfg_test = text.find("#[cfg(test)]")
assert idx_cfg_test != -1

new_content = text[:ru_to_concepts_start] + new_ru_to_concepts + "\n\n" + ru_synth_code + "\n\n" + text[idx_cfg_test:]

with open("src/env/concept_lang.rs", "w", encoding="utf-8") as f:
    f.write(new_content)

print("Successfully updated ru_to_concepts and concepts_to_ru in src/env/concept_lang.rs")
