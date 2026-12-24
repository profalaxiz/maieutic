import csv
import json
import time

from pathlib import Path
from collections import Counter

from student_model import assess_student


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT / "data/evaluation/student_assessor_dev.csv"
)

RESULTS_PATH = (
    ROOT / "results/student_assessor_v2.json"
)

CLAIMS = [
    "current_token",
    "distant_past",
    "future_tokens"
]

QUESTIONS = {
    "Q01": (
        "Which positions can a token attend to "
        "in a standard causal Transformer?"
    ),

    "Q02": (
        "Token 4 wants to attend to positions "
        "1, 4 and 6. Which are accessible "
        "in a causal Transformer?"
    ),

    "Q03": (
        "Token 5 wants to attend to positions "
        "2, 5 and 7. Which are accessible "
        "in a causal Transformer?"
    ),

    "Q04": (
        "Can token 5 attend to token 2 "
        "in a causal Transformer?"
    ),

    "Q05": (
        "Can a token attend to its own position "
        "in a causal Transformer?"
    ),

    "Q06": (
        "Can token 4 attend to token 6 "
        "in a causal Transformer?"
    )
}

def main():

    with DATASET_PATH.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        dataset = list(csv.DictReader(file))

    total = len(dataset)

    correct_statuses = 0
    correct_claims = 0
    exact_matches = 0

    total_latency = 0.0

    results = []
    confusion = Counter()
    status_totals = Counter()
    status_correct = Counter()

    for example in dataset:

        question = QUESTIONS[example["question_id"]]

        expected_claims = {
            claim: example[claim]
            for claim in CLAIMS
        }

        expected_status = example["status"]

        start = time.perf_counter()

        assessment = assess_student(
            question,
            example["answer"]
        )

        latency = time.perf_counter() - start

        predicted_claims = assessment["claims"]
        predicted_status = assessment["status"]

        status_match = predicted_status == expected_status

        claim_matches = sum(
            predicted_claims[claim] == expected_claims[claim]
            for claim in CLAIMS
        )

        exact_match = claim_matches == len(CLAIMS)

        correct_statuses += int(status_match)
        correct_claims += claim_matches
        exact_matches += int(exact_match)

        total_latency += latency

        confusion[(expected_status, predicted_status)] += 1
        status_totals[expected_status] += 1
        status_correct[expected_status] += int(status_match)

        results.append({
            "id": example["id"],
            "question": question,
            "answer": example["answer"],
            "expected_status": expected_status,
            "predicted_status": predicted_status,
            "expected_claims": expected_claims,
            "predicted_claims": predicted_claims,
            "status_correct": status_match,
            "claim_matches": claim_matches,
            "exact_match": exact_match,
            "latency_seconds": latency
        })

        print(
            f"{example['id']} | "
            f"Expected: {expected_status} | "
            f"Predicted: {predicted_status} | "
            f"Claims: {claim_matches}/3 | "
            f"Latency: {latency:.2f}s"
        )

    status_accuracy = correct_statuses / total

    claim_accuracy = (
        correct_claims / (total * len(CLAIMS))
    )

    exact_match_accuracy = exact_matches / total

    average_latency = total_latency / total

    print("\n--- Evaluation Summary ---")

    print("Total examples:", total)

    print(
        f"Status accuracy: "
        f"{status_accuracy:.2%}"
    )

    print(
        f"Claim accuracy: "
        f"{claim_accuracy:.2%}"
    )

    print(
        f"Exact-match accuracy: "
        f"{exact_match_accuracy:.2%}"
    )

    print(
        f"Average latency: "
        f"{average_latency:.2f}s"
    )

    print("\n--- Accuracy by Status ---")

    for status in status_totals:

        accuracy = (
            status_correct[status]
            / status_totals[status]
        )

        print(f"{status}: {accuracy:.2%}")

    print("\n--- Confusion Matrix ---")

    labels = [
        "correct",
        "partial",
        "incorrect",
        "unsure"
    ]

    print(f"{'Actual/Pred':<14}", end="")

    for label in labels:
        print(f"{label:>12}", end="")

    print()

    for actual in labels:

        print(f"{actual:<14}", end="")

        for predicted in labels:
            print(
                f"{confusion[(actual, predicted)]:>12}",
                end=""
            )

        print()

    report = {
        "model": "qwen2.5:7b-instruct-q4_K_M",
        "total_examples": total,
        "status_accuracy": status_accuracy,
        "claim_accuracy": claim_accuracy,
        "exact_match_accuracy": exact_match_accuracy,
        "average_latency_seconds": average_latency,
        "results": results
    }

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()

