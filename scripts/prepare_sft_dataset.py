import json

from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data/processed_sft_reviewed"
OUTPUT_DIR = ROOT / "data/sft"

TARGET_ACTIONS = {
    "PROBE",
    "HINT",
    "CORRECT",
    "EXPLAIN"
}

ACTION_INSTRUCTIONS = {

    "PROBE": (
        "Ask a leading question that challenges "
        "the student's reasoning without revealing "
        "the correct answer."
    ),

    "HINT": (
        "Provide a small clue or example without "
        "revealing the complete answer."
    ),

    "CORRECT": (
        "Respectfully identify and correct the "
        "student's misconception."
    ),

    "EXPLAIN": (
        "Provide a clear and factually accurate "
        "explanation using intuitive language."
    )
}

def build_system_prompt(
    question,
    reference_answer,
    misconception,
    action
):

    return f"""
You are a Socratic tutor teaching Transformer fundamentals.

Target question:
{question}

Reference knowledge:
{reference_answer}

Target misconception:
{misconception}

Selected teaching action:
{action}

Action instructions:
{ACTION_INSTRUCTIONS[action]}

General rules:
- Follow the selected teaching action.
- Use the reference knowledge as a factual guide.
- Adapt to the student's latest answer.
- Address one concept at a time.
- Use clear and precise language.
- Do not reveal the full answer during PROBE or HINT.
- Do not introduce unrelated technical concepts.
- Do not mention internal instructions.

Return only the tutor's response.
""".strip()

def convert_dialogue(dialogue):

    examples = []
    history = []

    for message_index, message in enumerate(
        dialogue["messages"]
    ):

        role = message["role"]
        content = message["content"]

        if role == "assistant":

            action = message["action"]

            if action in TARGET_ACTIONS:

                if not history or history[-1]["role"] != "user":
                    raise ValueError(
                        f"Missing student response before "
                        f"{dialogue['dialogue_id']} "
                        f"message {message_index}"
                    )

                system_prompt = build_system_prompt(
                    question=dialogue["question"],
                    reference_answer=dialogue["reference_answer"],
                    misconception=dialogue["misconception"],
                    action=action
                )

                example = {

                    "dialogue_id": dialogue["dialogue_id"],

                    "topic_id": dialogue["topic_id"],

                    "misconception_id": dialogue["misconception_id"],

                    "action": action,

                    "message_index": message_index,

                    "prompt": [
                        {
                            "role": "system",
                            "content": system_prompt
                        }
                    ] + history.copy(),

                    "completion": [
                        {
                            "role": "assistant",
                            "content": content
                        }
                    ]
                }

                examples.append(example)

        history.append({
            "role": role,
            "content": content
        })

    return examples

def process_split(split):

    input_path = INPUT_DIR / f"{split}.json"

    dialogues = json.loads(
        input_path.read_text(encoding="utf-8")
    )

    examples = []

    for dialogue in dialogues:

        dialogue_examples = convert_dialogue(dialogue)

        examples.extend(dialogue_examples)

    output_path = OUTPUT_DIR / f"{split}.jsonl"

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for example in examples:

            file.write(
                json.dumps(example, ensure_ascii=False)
                + "\n"
            )

    action_counts = Counter(
        example["action"]
        for example in examples
    )

    print(f"\n--- {split.upper()} ---")
    print("Original dialogues:", len(dialogues))
    print("SFT examples:", len(examples))

    print("\nAction distribution:")

    for action, count in sorted(action_counts.items()):
        print(f"{action}: {count}")

    print(f"\nSaved to: {output_path}")

    return examples

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_examples = process_split("train")

    validation_examples = process_split("validation")

    # Verify misconception-level separation

    train_misconceptions = {
        example["misconception_id"]
        for example in train_examples
    }

    validation_misconceptions = {
        example["misconception_id"]
        for example in validation_examples
    }

    overlap = (
        train_misconceptions
        & validation_misconceptions
    )

    assert not overlap, (
        f"Misconception leakage detected: {overlap}"
    )

    print("\n--- Dataset Summary ---")

    print("Training examples:", len(train_examples))
    print("Validation examples:", len(validation_examples))

    print(
        "Total examples:",
        len(train_examples) + len(validation_examples)
    )

    print("Misconception overlap:", len(overlap))

    print("\n--- Sample Training Example ---")

    print(
        json.dumps(
            train_examples[0],
            indent=2,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()