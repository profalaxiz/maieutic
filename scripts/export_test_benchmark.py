import json

from pathlib import Path
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from response_generator import generate_response


ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = ROOT / "data/processed/test.json"

TRAIN_PATH = ROOT / "data/sft/train.jsonl"

VALIDATION_PATH = ROOT / "data/sft/validation.jsonl"

OUTPUT_PATH = (
    ROOT / "data/benchmark/heldout_test_cases.json"
)

TARGET_ACTIONS = {
    "PROBE",
    "HINT",
    "CORRECT",
    "EXPLAIN"
}


def load_jsonl(path):

    with path.open(encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def verify_split(test_dialogues):

    train_examples = load_jsonl(TRAIN_PATH)

    validation_examples = load_jsonl(VALIDATION_PATH)

    development_dialogues = {
        example["dialogue_id"]
        for example in train_examples + validation_examples
    }

    development_misconceptions = {
        example["misconception_id"]
        for example in train_examples + validation_examples
    }

    test_ids = {
        dialogue["dialogue_id"]
        for dialogue in test_dialogues
    }

    test_misconceptions = {
        dialogue["misconception_id"]
        for dialogue in test_dialogues
    }

    dialogue_overlap = (
        test_ids & development_dialogues
    )

    misconception_overlap = (
        test_misconceptions & development_misconceptions
    )

    print("Test dialogues:", len(test_ids))

    print(
        "Test misconceptions:",
        len(test_misconceptions)
    )

    print("Dialogue overlap:", len(dialogue_overlap))

    print(
        "Misconception overlap:",
        len(misconception_overlap)
    )

    assert len(test_dialogues) == len(test_ids) == 17

    assert len(test_misconceptions) == 7

    assert not dialogue_overlap

    assert not misconception_overlap


def export_case(dialogue, message_index):

    messages = dialogue["messages"]

    target = messages[message_index]

    history = [
        {
            "role": message["role"],
            "content": message["content"]
        }
        for message in messages[:message_index]
    ]

    if not history or history[-1]["role"] != "user":

        raise ValueError(
            f"Invalid conversation history in "
            f"{dialogue['dialogue_id']}, "
            f"message {message_index}"
        )

    dummy_response = SimpleNamespace(
        message=SimpleNamespace(content="")
    )

    with patch(
        "response_generator.chat",
        return_value=dummy_response
    ) as mock_chat:

        response_suffix = generate_response(
            action=target["action"],
            question=dialogue["question"],
            reference_answer=dialogue["reference_answer"],
            misconception=dialogue["misconception"],
            history=history
        )

    arguments = mock_chat.call_args.kwargs

    return {
        "case_id": (
            f"{dialogue['dialogue_id']}"
            f"_M{message_index:02d}"
        ),

        "dialogue_id": dialogue["dialogue_id"],
        "topic_id": dialogue["topic_id"],

        "misconception_id": (
            dialogue["misconception_id"]
        ),

        "action": target["action"],

        "student_answer": history[-1]["content"],

        "reference_answer": dialogue["reference_answer"],

        "reference_response": target["content"],

        "messages": arguments["messages"],

        "options": arguments["options"],

        "response_suffix": response_suffix
    }


def main():

    test_dialogues = json.loads(
        TEST_PATH.read_text(encoding="utf-8")
    )

    verify_split(test_dialogues)

    cases = []

    for dialogue in test_dialogues:

        for index, message in enumerate(
            dialogue["messages"]
        ):

            if message["role"] != "assistant":
                continue

            if message.get("action") not in TARGET_ACTIONS:
                continue

            case = export_case(dialogue, index)

            cases.append(case)

    assert cases

    case_ids = [
        case["case_id"]
        for case in cases
    ]

    assert len(case_ids) == len(set(case_ids))

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            cases,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n--- HELD-OUT BENCHMARK ---")

    print("Total cases:", len(cases))

    print("\nAction distribution:")

    for action, count in sorted(
        Counter(
            case["action"]
            for case in cases
        ).items()
    ):

        print(f"{action}: {count}")

    print("\nTopic distribution:")

    for topic, count in sorted(
        Counter(
            case["topic_id"]
            for case in cases
        ).items()
    ):

        print(f"{topic}: {count}")

    print("\nSaved to:", OUTPUT_PATH)

    print("\n--- SAMPLE CASE ---")

    print(
        json.dumps(
            cases[0],
            indent=2,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()