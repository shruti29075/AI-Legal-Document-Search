import re

file_path = r"c:\Users\Shlok\OneDrive\Desktop\legal_document\searchsuite\searchapp\utils.py"
with open(file_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

for i, line in enumerate(lines):
    if "embeddings" in line or "embed" in line or "model" in line or "openai" in line:
        # print 5 lines before and after
        start = max(0, i - 4)
        end = min(len(lines), i + 5)
        print(f"--- Line {i+1} ---")
        for j in range(start, end):
            print(f"{j+1}: {lines[j].strip()}")
