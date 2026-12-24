import json
from pathlib import Path
from collections import Counter
from statistics import mean


DATA_PATH = Path("data/raw/transformers/generated_pilot.json")

data = json.loads(
    DATA_PATH.read_text(encoding="utf-8")
)

topics = Counter()
misconceptions = Counter()
scenarios = Counter()
actions = Counter()
outcomes = Counter()
sequences = Counter()

lengths = []
review_flags = []

for dialogue in data:

    dialogue_id = dialogue["dialogue_id"]

    topics[dialogue["topic_id"]] += 1
    misconceptions[dialogue["misconception_id"]] += 1
    scenarios[dialogue["scenario_type"]] += 1
    outcomes[dialogue["outcome"]] += 1

    messages = dialogue["messages"]
    lengths.append(len(messages))

    action_sequence = tuple(
        message["action"]
        for message in messages
        if message["role"] == "assistant"
    )

    actions.update(action_sequence)
    sequences[action_sequence] += 1

    # Flag resolved dialogues without final verification
    if (
        dialogue["outcome"] == "resolved"
        and action_sequence[-1] != "VERIFY"
    ):
        review_flags.append({
            "dialogue_id": dialogue_id,
            "reason": "Resolved without final verification"
        })


def print_distribution(title, counter):

    print(f"\n--- {title} ---")

    for key, count in counter.most_common():
        print(f"{key}: {count}")


print("Total dialogues:", len(data))
print("Total messages:", sum(lengths))
print("Average messages:", round(mean(lengths), 2))
print("Unique misconceptions:", len(misconceptions))

print_distribution("Topics", topics)
print_distribution("Student scenarios", scenarios)
print_distribution("Teaching actions", actions)
print_distribution("Outcomes", outcomes)
print_distribution("Teaching sequences", sequences)

print("\n--- Dialogues requiring review ---")

for flag in review_flags:
    print(flag["dialogue_id"], flag["reason"])