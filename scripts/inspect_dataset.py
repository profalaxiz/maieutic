import json
from pathlib import Path

path = Path("data/raw/mathdial/data/train.jsonl")
with open(path, encoding="utf-8") as f:
    data = [json.loads(line) for line in f if line.strip()]
print("Number of dialogues: ", len(data))
print("Available fields: ", list(data[0].keys()))
print("First dialogue:\n")
print(json.dumps(data[0], indent=2, ensure_ascii=False))