import csv
import json
import time

from collections import Counter

from student_model_direct import (
    assess_student_direct,
    MODEL
)

from evaluate_assessor import (
    ROOT,
    DATASET_PATH,
    QUESTIONS
)


def main():

    with DATASET_PATH.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        dataset = list(csv.DictReader(file))

    results = []

    correct = 0
    total_latency = 0

    status_totals = Counter()
    status_correct = Counter()

    for example in dataset:

        question = QUESTIONS[example["question_id"]]

        start = time.perf_counter()

        evaluation = assess_student_direct(
            question,
            example["answer"]
        )

        latency = time.perf_counter() - start

        expected = example["status"]
        predicted = evaluation["status"]

        match = expected == predicted

        correct += int(match)
        total_latency += latency

        status_totals[expected] += 1
        status_correct[expected] += int(match)

        results.append({
            "id": example["id"],
            "question": question,
            "answer": example["answer"],
            "expected_status": expected,
            "predicted_status": predicted,
            "evidence": evaluation["evidence"],
            "correct": match,
            "latency_seconds": latency
        })

        print(
            f"{example['id']} | "
            f"Expected: {expected} | "
            f"Predicted: {predicted} | "
            f"Latency: {latency:.2f}s"
        )

    total = len(dataset)

    accuracy = correct / total
    average_latency = total_latency / total

    print("\n--- Direct Assessment Summary ---")

    print("Total examples:", total)
    print(f"Status accuracy: {accuracy:.2%}")
    print(f"Average latency: {average_latency:.2f}s")

    print("\n--- Accuracy by Status ---")

    for status in status_totals:

        acc = (
            status_correct[status]
            / status_totals[status]
        )

        print(f"{status}: {acc:.2%}")

    report = {
        "model": MODEL,
        "method": "direct_rubric_assessment",
        "total_examples": total,
        "status_accuracy": accuracy,
        "average_latency_seconds": average_latency,
        "results": results
    }

    output = (
        ROOT / "results/student_assessor_direct.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()