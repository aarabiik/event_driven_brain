# -*- coding: utf-8 -*-
"""
Applies the natural native Russian synthesizer to src/env/concept_lang.rs
"""

code_snippet = r'''/// Synthesize natural, coherent Russian speech from a Concept Lang sequence.
/// Enforces native Russian syntax:
/// 1. Concise 1-word base translations without cumbersome epithets.
/// 2. Natural word order: Subject -> Verb (conjugated by 1st/2nd/3rd person) -> Object (Accusative/Dative/Prepositional).
/// 3. Declension of nouns after transitive verbs and prepositions.
/// 4. Strict stripping of dangling particles (li, e, pi, en, anu, tawa, tan, la) at boundaries.
/// 5. Length bounded to crisp human-like sentences (4-7 words).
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
            "jo" => match person { 1 => "содержу", 2 => "содержишь", _ => "содержит" },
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
            if concept == "toki_pona" {
                words.push("Привет!".to_string());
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

        // Bounded length: 4 to 7 words per clean clause
        if deduped.len() > 7 {
            deduped.truncate(7);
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
            format!("Следовательно, {}", main_words.join(" "))
        } else {
            let all_words = render_tokens(&clean_tokens);
            all_words.join(" ")
        }
    } else if clean_tokens.len() > 7 {
        let split_pos = clean_tokens.len() / 2;
        let s1_words = render_tokens(&clean_tokens[..split_pos]);
        let s2_words = render_tokens(&clean_tokens[split_pos..]);
        let s1 = s1_words.join(" ");
        let s2 = s2_words.join(" ");
        format!("{}. {}", s1, s2)
    } else {
        let all_words = render_tokens(&clean_tokens);
        all_words.join(" ")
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
}'''

with open("src/env/concept_lang.rs", "r", encoding="utf-8") as f:
    text = f.read()

# Replace concepts_to_ru definition up to tests
idx_start = text.find("pub fn concepts_to_ru(")
idx_end = text.find("#[cfg(test)]", idx_start)
assert idx_start != -1 and idx_end != -1, "Could not locate concepts_to_ru"

new_text = text[:idx_start] + code_snippet + "\n\n" + text[idx_end:]

with open("src/env/concept_lang.rs", "w", encoding="utf-8") as f:
    f.write(new_text)

print("Applied upgraded concepts_to_ru to src/env/concept_lang.rs")
