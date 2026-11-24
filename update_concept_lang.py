# -*- coding: utf-8 -*-
"""
Updates src/env/concept_lang.rs with the 1200+ CONCEPT_DICTIONARY
and updated natural speech synthesizer logic.
"""
import re

def update_lang():
    with open("generated_dict.rs", "r", encoding="utf-8") as f:
        new_dict_code = f.read().strip()

    with open("src/env/concept_lang.rs", "r", encoding="utf-8") as f:
        content = f.read()

    # Replace CONCEPT_DICTIONARY slice
    pattern = re.compile(r"pub const CONCEPT_DICTIONARY: &\[\(&str, &str, &\[&str\]\)\] = &\[.*?\];", re.DOTALL)
    assert pattern.search(content), "Could not find CONCEPT_DICTIONARY in src/env/concept_lang.rs"
    content = pattern.sub(new_dict_code, content)

    # Update build_stem_map capacity to 16384 for fast lookups
    content = content.replace("HashMap::with_capacity(2048)", "HashMap::with_capacity(16384)")

    # Update test_dictionary_size to assert >= 1200
    content = content.replace("CONCEPT_DICTIONARY.len() >= 100", "CONCEPT_DICTIONARY.len() >= 1200")

    with open("src/env/concept_lang.rs", "w", encoding="utf-8") as f:
        f.write(content)

    print("Updated src/env/concept_lang.rs with 1200+ concepts dictionary.")

if __name__ == "__main__":
    update_lang()
