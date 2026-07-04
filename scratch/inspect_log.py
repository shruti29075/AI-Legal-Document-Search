import sys
sys.stdout.reconfigure(encoding='utf-8')

log_path = r"C:\Users\Shlok\.gemini\antigravity\brain\323f20bb-3ebf-46f4-9259-42640612fd1d\.system_generated\tasks\task-185.log"
with open(log_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

print("=== LOG ANALYSIS ===")
for i, line in enumerate(lines):
    if "Model failed" in line or "GPT Error" in line or "Error:" in line or "exception" in line.lower() or "failed" in line.lower():
        print(f"Line {i+1}: {line.strip()}")
