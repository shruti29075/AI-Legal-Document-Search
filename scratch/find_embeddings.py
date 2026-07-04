import sys
sys.stdout.reconfigure(encoding='utf-8')

file_path = r"c:\Users\Shlok\OneDrive\Desktop\legal_document\searchsuite\searchapp\utils.py"
with open(file_path, "r", encoding="utf-8") as f:
    content = f.read()

# Let's find def statements
import re
defs = [m.start() for m in re.finditer(r"def ", content)]

print("=== FUNCTIONS IN UTILS.PY ===")
for i in range(len(defs)):
    start = defs[i]
    end = defs[i+1] if i+1 < len(defs) else len(content)
    func_header = content[start:content.find("\n", start)]
    print(func_header)

print("\n=== SEARCHING FOR GET_EMBEDDING OR CREATION ===")
matches = [m.start() for m in re.finditer(r"embeddings\.create|get_embedding", content)]
for m in matches:
    start_line = content.count("\n", 0, m) - 10
    end_line = content.count("\n", 0, m) + 10
    print(f"\n--- Match at line {start_line+11} ---")
    lines = content.split("\n")[max(0, start_line):min(len(content.split("\n")), end_line)]
    for idx, l in enumerate(lines, start_line + 1):
        print(f"{idx}: {l}")
