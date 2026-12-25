import json
import math

from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/sft"
RESULTS_DIR = ROOT / "results"

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"


def load_dataset(split):

    path = DATA_DIR / f"{split}.jsonl"

    with path.open(encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]

def analyze_example(example, tokenizer):

    prompt_ids = tokenizer.apply_chat_template(
        example["prompt"],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False
    )

    full_ids = tokenizer.apply_chat_template(
        example["prompt"] + example["completion"],
        tokenize=True,
        add_generation_prompt=False,
        return_dict=False
    )

    # Verify the prompt-completion boundary

    prefix_match = (
        full_ids[:len(prompt_ids)] == prompt_ids
    )

    completion_tokens = (
        len(full_ids) - len(prompt_ids)
        if prefix_match else None
    )

    return {
        "dialogue_id": example["dialogue_id"],
        "message_index": example["message_index"],
        "action": example["action"],
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": completion_tokens,
        "total_tokens": len(full_ids),
        "prefix_match": prefix_match
    }

def percentile(values, p):

    sorted_values = sorted(values)

    index = math.ceil(
        len(sorted_values) * p / 100
    ) - 1

    return sorted_values[index]


def analyze_split(split, tokenizer):

    dataset = load_dataset(split)

    results = [
        analyze_example(example, tokenizer)
        for example in dataset
    ]

    total_lengths = [
        result["total_tokens"]
        for result in results
    ]

    prompt_lengths = [
        result["prompt_tokens"]
        for result in results
    ]

    completion_lengths = [
        result["completion_tokens"]
        for result in results
        if result["prefix_match"]
    ]

    boundary_failures = sum(
        not result["prefix_match"]
        for result in results
    )

    print(f"\n--- {split.upper()} TOKEN ANALYSIS ---")

    print("Examples:", len(results))

    print(f"Average prompt tokens: {mean(prompt_lengths):.2f}")

    if completion_lengths:
        print(
            f"Average completion tokens: "
            f"{mean(completion_lengths):.2f}"
        )

    print(f"Average total tokens: {mean(total_lengths):.2f}")

    print("Minimum sequence length:", min(total_lengths))
    print("Median sequence length:", percentile(total_lengths, 50))
    print("90th percentile:", percentile(total_lengths, 90))
    print("95th percentile:", percentile(total_lengths, 95))
    print("Maximum sequence length:", max(total_lengths))

    print("Prompt boundary failures:", boundary_failures)

    print("\n--- Candidate Training Sequence Lengths ---")

    for limit in [256, 512, 1024, 2048]:

        exceeds = sum(
            length > limit
            for length in total_lengths
        )

        print(
            f"Max length {limit}: "
            f"{exceeds} examples exceed limit "
            f"({exceeds / len(results):.1%})"
        )

    return results

def main():

    print("Loading tokenizer:", MODEL_ID)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    print("Tokenizer loaded successfully.")
    print("Token count in tokenizer:", len(tokenizer))

    train_results = analyze_split(
        "train",
        tokenizer
    )

    validation_results = analyze_split(
        "validation",
        tokenizer
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "model": MODEL_ID,
        "train": train_results,
        "validation": validation_results
    }

    output = RESULTS_DIR / "sft_token_analysis.json"

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()