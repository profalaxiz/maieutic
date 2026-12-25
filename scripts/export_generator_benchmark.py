import json

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmark_generators import (
    CASES,
    QUESTION,
    REFERENCE_ANSWER,
    MISCONCEPTION
)

from response_generator import generate_response


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    ROOT / "data/benchmark/generator_cases.json"
)


def main():

    exported_cases = []

    for case in CASES:

        history = [
            {
                "role": "assistant",
                "content": QUESTION
            },
            {
                "role": "user",
                "content": case["answer"]
            }
        ]

        # Substitute a dummy Ollama response.
        # This captures the prompt without running inference.

        dummy_response = SimpleNamespace(
            message=SimpleNamespace(
                content=""
            )
        )

        with patch(
            "response_generator.chat",
            return_value=dummy_response
        ) as mock_chat:

            response_suffix = generate_response(
                action=case["action"],
                question=QUESTION,
                reference_answer=REFERENCE_ANSWER,
                misconception=MISCONCEPTION,
                history=history
            )

        arguments = mock_chat.call_args.kwargs

        exported_cases.append({
            "case_id": case["id"],
            "action": case["action"],
            "student_answer": case["answer"],
            "messages": arguments["messages"],
            "options": arguments["options"],
            "response_suffix": response_suffix
        })

        print("Exported:", case["id"])

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            exported_cases,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nTotal cases:", len(exported_cases))
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()