with open('src/main.rs', 'r', encoding='utf-8') as f:
    text = f.read()

target_pairs = """            ("phr_pred_umeyu_uchitsya", "phr_end_prover_na_dele", 2.30),
            ("phr_pred_umeyu_kod_i_svyazi", "phr_end_prover_na_dele", 2.30),
        ];"""

replacement_pairs = """            ("phr_pred_umeyu_uchitsya", "phr_end_prover_na_dele", 2.30),
            ("phr_pred_umeyu_kod_i_svyazi", "phr_end_prover_na_dele", 2.30),

            // Greetings: toki_pona / welcome
            ("toki_pona", "phr_start_privet", 3.20),
            ("toki_pona", "phr_start_rad_videt", 3.10),
            ("toki_pona", "phr_start_vzaimno", 3.00),
            ("toki_pona", "phr_start_zdravstvuy", 3.00),
            ("phr_start_privet", "phr_pred_otvechayu_ponyatno", 2.60),
            ("phr_start_privet", "phr_pred_delyus", 2.60),
            ("phr_start_rad_videt", "phr_pred_otvechayu_ponyatno", 2.60),
            ("phr_start_rad_videt", "phr_pred_delyus", 2.60),
            ("phr_start_vzaimno", "phr_pred_otvechayu_ponyatno", 2.60),
            ("phr_start_zdravstvuy", "phr_pred_otvechayu_ponyatno", 2.60),
            ("phr_pred_otvechayu_ponyatno", "phr_end_gotov", 2.50),
            ("phr_pred_delyus", "phr_end_gotov", 2.50),
            ("toki_pona", "phr_end_gotov", 2.60),
        ];"""

assert target_pairs in text, "target_pairs not found"
text = text.replace(target_pairs, replacement_pairs, 1)

target_cand = """                    // Openers cannot be chosen in the middle of a sentence
                    if cand.starts_with("phr_start_") {
                        continue;
                    }"""

replacement_cand = """                    // Openers cannot be chosen in the middle of a sentence
                    if cand.starts_with("phr_start_") {
                        continue;
                    }

                    // Short greetings must not attach philosophical questions or unrelated reasoning predicates
                    if is_short_reply && (cand == "phr_end_a_kak_ty_dumaesh" || cand == "phr_pred_razbirayus_v_svyazyah") {
                        continue;
                    }"""

assert target_cand in text, "target_cand not found"
text = text.replace(target_cand, replacement_cand, 1)

# Also fix the unused mut warning on deduplicated_start_scores
text = text.replace("let mut deduplicated_start_scores:", "let deduplicated_start_scores:")

with open('src/main.rs', 'w', encoding='utf-8') as f:
    f.write(text)

print("Updated greeting synapses and constraints!")
