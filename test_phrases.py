import subprocess

rust_test = """
#[test]
fn test_target_phrases() {
    let phrases = [
        "Привет, как у тебя дела?",
        "Что ты сейчас умеешь?",
        "Запомни: звёзды состоят из горячего газа",
        "Из чего состоят звёзды?",
        "Почему важно учиться новому?",
    ];
    for p in phrases {
        println!("{:<45} -> {}", p, event_driven_brain::env::concept_lang::ru_to_concepts(p));
    }
}
"""

with open("tests/target_phrases_test.rs", "w", encoding="utf-8") as f:
    f.write(rust_test)

out = subprocess.run(["cargo", "test", "--test", "target_phrases_test", "--", "--nocapture"], capture_output=True, text=True)
print(out.stdout)
print(out.stderr)
