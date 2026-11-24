import re

with open('school_code_curriculum.md', encoding='utf-8') as f:
    curriculum = f.read()

cur_tokens = set()
for match in re.finditer(r'\[C\]:\s*(.+)', curriculum):
    chain = match.group(1).strip()
    for tok in re.split(r'\s*->\s*', chain):
        if tok.strip():
            cur_tokens.add(tok.strip())

print('Unique tokens in curriculum:', len(cur_tokens))

with open('src/env/concept_lang.rs', encoding='utf-8') as f:
    lang_content = f.read()

missing = []
for tok in sorted(cur_tokens):
    pat = f'("{tok}",'
    if pat not in lang_content:
        missing.append(tok)

print('Missing in CONCEPT_DICTIONARY:', len(missing))
for m in missing:
    print('  -', m)
