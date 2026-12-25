import json
import time

from pathlib import Path

from response_generator import (
    generate_response as generate_llm
)

from response_generator_template import (
    generate_response as generate_template
)

from chat_tutor_v2_2 import (
    QUESTION,
    REFERENCE_ANSWER,
    MISCONCEPTION
)


ROOT = Path(__file__).resolve().parents[1]

RESULTS_PATH = (
    ROOT / "results/generator_benchmark.json"
)

GENERATORS = {
    "llm": generate_llm,
    "template": generate_template
}


# ==========================================
# BENCHMARK CASES
# ==========================================

CASES = [

    {
        "id": "G001",
        "action": "PROBE",
        "answer": (
            "A token can only attend to the immediately "
            "previous token."
        )
    },

    {
        "id": "G002",
        "action": "PROBE",
        "answer": (
            "A token cannot attend to anything more "
            "than two positions earlier."
        )
    },

    {
        "id": "G003",
        "action": "HINT",
        "answer": (
            "It can attend to itself, but I am not sure "
            "about earlier positions."
        )
    },

    {
        "id": "G004",
        "action": "HINT",
        "answer": (
            "Maybe it can attend to distant tokens "
            "if they are important enough."
        )
    },

    {
        "id": "G005",
        "action": "CORRECT",
        "answer": (
            "I still think causal attention is restricted "
            "to the immediately previous token."
        )
    },

    {
        "id": "G006",
        "action": "CORRECT",
        "answer": (
            "A causal Transformer can attend to "
            "future tokens as well."
        )
    },

    {
        "id": "G007",
        "action": "EXPLAIN",
        "answer": (
            "I still do not understand why future tokens "
            "are inaccessible."
        )
    },

    {
        "id": "G008",
        "action": "EXPLAIN",
        "answer": (
            "I am confused about how causal attention "
            "differs from looking only one step backwards."
        )
    }
]


# ==========================================
# BENCHMARK EXECUTION
# ==========================================

def main(
    generators=None,
    results_path=RESULTS_PATH
):

    if generators is None:
        generators = GENERATORS

    results = []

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

        print(f"\n=== {case['id']} ===")
        print("Action:", case["action"])
        print("Student:", case["answer"])

        for name, generator in generators.items():

            start = time.perf_counter()

            response = generator(
                action=case["action"],
                question=QUESTION,
                reference_answer=REFERENCE_ANSWER,
                misconception=MISCONCEPTION,
                history=history
            )

            latency = time.perf_counter() - start

            result = {
                "case_id": case["id"],
                "generator": name,
                "action": case["action"],
                "student_answer": case["answer"],
                "response": response,
                "latency_seconds": latency,
                "word_count": len(response.split())
            }

            results.append(result)

            print(f"\n--- {name.upper()} ---")
            print(response)
            print(f"Latency: {latency:.3f}s")

    # Save experimental results

    results_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_path.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(f"\nTotal responses: {len(results)}")
    print(f"Results saved to: {results_path}")


if __name__ == "__main__":
    main()