import json
import csv
import random

from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/sft"
RESULTS_DIR = ROOT / "results"

ACTIONS = [
    "PROBE",
    "HINT",
    "CORRECT",
    "EXPLAIN"
]

random.seed(42)


def load_dataset(split):

    path = DATA_DIR / f"{split}.jsonl"

    with path.open(encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def audit_dataset(dataset, split):

    issues = []
    seen = set()

    duplicate_count = 0

    for example in dataset:

        example_id = (
            f"{example['dialogue_id']}-"
            f"{example['message_index']}"
        )

        prompt = example["prompt"]
        completion = example["completion"]

        if not prompt or prompt[0]["role"] != "system":
            issues.append((example_id, "Missing system prompt"))

        if not prompt or prompt[-1]["role"] != "user":
            issues.append((example_id, "Invalid final prompt role"))

        if (
            len(completion) != 1
            or completion[0]["role"] != "assistant"
        ):
            issues.append((example_id, "Invalid completion"))

        if example["action"] not in ACTIONS:
            issues.append((example_id, "Invalid action"))

        for message in prompt + completion:

            if not message["content"].strip():
                issues.append((example_id, "Empty message"))

        # Check for exact duplicate training examples

        signature = json.dumps(
            {
                "prompt": prompt,
                "completion": completion
            },
            sort_keys=True
        )

        if signature in seen:
            duplicate_count += 1
            issues.append((example_id, "Duplicate example"))

        seen.add(signature)

        # Heuristic: a probe should normally contain a question

        if (
            example["action"] == "PROBE"
            and len(completion) == 1
            and "?" not in completion[0]["content"]
        ):
            issues.append(
                (example_id, "PROBE without question mark")
            )

    print(f"\n--- {split.upper()} AUDIT ---")

    print("Examples:", len(dataset))
    print("Exact duplicates:", duplicate_count)
    print("Issues detected:", len(issues))

    for example_id, issue in issues:
        print(f"{example_id} | {issue}")

    print("\nAction distribution:")

    print(
        Counter(
            example["action"]
            for example in dataset
        )
    )

    return issues


def create_review_sample(train, validation):

    review_examples = []

    for split, dataset, sample_size in [
        ("train", train, 3),
        ("validation", validation, 2)
    ]:

        for action in ACTIONS:

            candidates = [
                example
                for example in dataset
                if example["action"] == action
            ]

            selected = random.sample(
                candidates,
                min(sample_size, len(candidates))
            )

            for example in selected:

                review_examples.append({
                    "split": split,
                    "dialogue_id": example["dialogue_id"],
                    "message_index": example["message_index"],
                    "topic_id": example["topic_id"],
                    "action": example["action"],
                    "system_prompt": example["prompt"][0]["content"],
                    "student_answer": example["prompt"][-1]["content"],
                    "tutor_response": example["completion"][0]["content"],
                    "factual_correctness": "",
                    "action_adherence": "",
                    "information_disclosure": "",
                    "notes": ""
                })

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        RESULTS_DIR / "sft_quality_review.csv"
    )

    with output_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=review_examples[0].keys()
        )

        writer.writeheader()
        writer.writerows(review_examples)

    print("\n--- Review Sample ---")
    print("Selected examples:", len(review_examples))
    print(f"Saved to: {output_path}")


def main():

    train = load_dataset("train")
    validation = load_dataset("validation")

    audit_dataset(train, "train")
    audit_dataset(validation, "validation")

    create_review_sample(train, validation)


if __name__ == "__main__":
    main()