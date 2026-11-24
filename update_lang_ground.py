with open('src/main.rs', 'r', encoding='utf-8') as f:
    text = f.read()

# 1. Particles and question words cannot be openers
target_openers_filter = """            // Syntagm predicates and enders cannot be conversational openers
            if sc.starts_with("phr_pred_") || sc.starts_with("phr_end_") {
                continue;
            }"""

replacement_openers_filter = """            // Syntagm predicates, enders and grammatical particles cannot be conversational openers
            if sc.starts_with("phr_pred_") || sc.starts_with("phr_end_") || matches!(sc, "pi" | "li" | "e" | "la" | "en" | "anu" | "o" | "seme" | "tan_seme") {
                continue;
            }"""

assert target_openers_filter in text, "target_openers_filter not found"
text = text.replace(target_openers_filter, replacement_openers_filter, 1)

# 2. detected_lang_opt grounding into query_tokens
target_lang_detect = """        let detected_lang_opt = crate::env::concept_lang::detect_target_language(&lower_prompt);"""

replacement_lang_detect = """        let detected_lang_opt = crate::env::concept_lang::detect_target_language(&lower_prompt);
        if let Some(target_l) = detected_lang_opt {
            let (target_tok, target_pred) = match target_l {
                "python" => ("lang_python", "phr_pred_lang_python_info"),
                "rust" => ("lang_rust", "phr_pred_lang_rust_info"),
                "cpp" => ("lang_cpp", "phr_pred_lang_cpp_info"),
                _ => ("lang_python", "phr_pred_lang_python_info"),
            };
            if !query_tokens.contains(&target_tok) {
                query_tokens.push(target_tok);
            }
            if !query_tokens.contains(&target_pred) {
                query_tokens.push(target_pred);
            }
            if !query_tokens.contains(&"phr_start_ya_spaykovyy_ii") {
                query_tokens.push("phr_start_ya_spaykovyy_ii");
            }
        }"""

assert target_lang_detect in text, "target_lang_detect not found"
text = text.replace(target_lang_detect, replacement_lang_detect, 1)

with open('src/main.rs', 'w', encoding='utf-8') as f:
    f.write(text)

print("Updated opener filter and language grounding in query_tokens!")
