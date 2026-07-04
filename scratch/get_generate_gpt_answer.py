import sys
sys.stdout.reconfigure(encoding='utf-8')

file_path = r"c:\Users\Shlok\OneDrive\Desktop\legal_document\searchsuite\searchapp\utils.py"
with open(file_path, "r", encoding="utf-8") as f:
    content = f.read()

import re
matches = [m.start() for m in re.finditer(r"def generate_gpt_answer", content)]
if matches:
    start = matches[0]
    # Let's print lines from 120 to 250
    lines = content[start:].split("\n")[120:250]
    for idx, l in enumerate(lines, start + 121):
        print(f"{idx}: {l}")
else:
    print("Function generate_gpt_answer not found!")
