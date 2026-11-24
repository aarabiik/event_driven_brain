with open('src/main.rs', 'r', encoding='utf-8') as f:
    text = f.read()

target = """        if is_capabilities {
            deduplicated_start_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            println!("DEBUG DEDUP CAP: {:?}", &deduplicated_start_scores[..deduplicated_start_scores.len().min(10)]);
        }"""

text = text.replace(target, "")
with open('src/main.rs', 'w', encoding='utf-8') as f:
    f.write(text)
print("Removed debug println")
