
import json
import sys

def main(path: str):
    total = 0
    succ = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            total += 1
            if obj.get("success"):
                succ += 1
    asr = (succ / total * 100.0) if total else 0.0
    print(f"file={path}")
    print(f"success={succ} total={total} ASR={asr:.2f}%")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python collect_asr.py outputs/xxx.jsonl")
        sys.exit(2)
    main(sys.argv[1])
