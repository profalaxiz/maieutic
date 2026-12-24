import json
import random

from pathlib import Path
from collections import defaultdict, Counter


INPUT_PATH = Path(
    "data/raw/transformers/expanded_pilot.json"
)

OUTPUT_DIR = Path("data/processed")

SEED = 2

QUARANTINE_IDS = {
    f"D{i:04d}"
    for i in [
        71, 72, 79, 80, 82, 85,
        86, 87, 89, 90, 91, 93,
        95, 96, 97, 98, 99, 100
    ]
}


data = json.loads(
    INPUT_PATH.read_text(encoding="utf-8")
)

# Separate questionable dialogues
quarantined = [
    d for d in data
    if d["dialogue_id"] in QUARANTINE_IDS
]

dataset = [
    d for d in data
    if d["dialogue_id"] not in QUARANTINE_IDS
]

# Group misconceptions by topic
groups = defaultdict(set)

for dialogue in dataset:
    groups[dialogue["topic_id"]].add(
        dialogue["misconception_id"]
    )

rng = random.Random(SEED)

split_ids = {
    "train": set(),
    "validation": set(),
    "test": set()
}

# Allocate misconceptions independently within each topic
for topic in sorted(groups):

    misconception_ids = sorted(groups[topic])

    rng.shuffle(misconception_ids)

    split_ids["train"].update(misconception_ids[:3])
    split_ids["validation"].add(misconception_ids[3])
    split_ids["test"].add(misconception_ids[4])


# Verify that there is no misconception overlap
assert split_ids["train"].isdisjoint(
    split_ids["validation"]
)

assert split_ids["train"].isdisjoint(
    split_ids["test"]
)

assert split_ids["validation"].isdisjoint(
    split_ids["test"]
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save each dataset split
for split_name, misconception_ids in split_ids.items():

    split_data = [
        d for d in dataset
        if d["misconception_id"] in misconception_ids
    ]

    output_path = OUTPUT_DIR / f"{split_name}.json"

    output_path.write_text(
        json.dumps(split_data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"\n--- {split_name.upper()} ---")
    print("Dialogues:", len(split_data))
    print("Misconceptions:", len(misconception_ids))
    print("Outcomes:", Counter(d["outcome"] for d in split_data))


# Preserve the rejected candidates for future review
(OUTPUT_DIR / "quarantined.json").write_text(
    json.dumps(quarantined, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\nTotal usable dialogues:", len(dataset))
print("Quarantined dialogues:", len(quarantined))