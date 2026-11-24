import subprocess
res = subprocess.run(['cargo', 'test', '--', 'test_ru_to_concepts_translation', '--nocapture'], capture_output=True, text=True)
print(res.stdout)
