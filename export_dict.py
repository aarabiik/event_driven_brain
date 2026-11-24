# -*- coding: utf-8 -*-
import sys
from generate_full_dict import build_entries

def generate_rust_code():
    entries = build_entries()
    print(f"Generating Rust code for {len(entries)} concepts...")

    lines = []
    lines.append("/// Comprehensive dictionary of 1200+ fundamental conceptual roots")
    lines.append("/// Structured into:")
    lines.append("/// 1. Beings, Entities, Roles, Pronouns")
    lines.append("/// 2. Emotions, states, character (150+ roots)")
    lines.append("/// 3. Thinking, speech and dialogue (180+ roots)")
    lines.append("/// 4. Everyday life, actions (250+ roots)")
    lines.append("/// 5. People, society, relations (120+ roots)")
    lines.append("/// 6. Time, space, quantities, qualities (180+ roots)")
    lines.append("/// 7. Science, technology, nature, universe, code (320+ roots)")
    lines.append("pub const CONCEPT_DICTIONARY: &[(&str, &str, &[&str])] = &[")

    for slug, ru, stems in entries:
        ru_escaped = ru.replace('"', '\\"')
        stems_str = ", ".join(f'"{s.replace(chr(34), chr(92) + chr(34))}"' for s in stems)
        lines.append(f'    ("{slug}", "{ru_escaped}", &[{stems_str}]),')

    lines.append("];")

    code = "\n".join(lines) + "\n"
    with open("generated_dict.rs", "w", encoding="utf-8") as f:
        f.write(code)

    print("Wrote generated_dict.rs successfully.")

if __name__ == "__main__":
    generate_rust_code()
