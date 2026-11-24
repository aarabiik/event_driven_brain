import re

with open('src/env/concept_lang.rs', 'r', encoding='utf-8') as f:
    text = f.read()

concepts = re.findall(r'\("([a-zA-Z0-9_]+)",\s*"', text)
if 'pali_zharit' in concepts:
    idx = concepts.index('pali_zharit')
    print('pali_zharit idx:', idx, 'mod 512:', idx % 512, 'mod 256:', idx % 256)
