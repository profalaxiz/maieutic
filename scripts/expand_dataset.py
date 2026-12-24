import json
import os
import argparse
import time

from pathlib import Path
from getpass import getpass
from openai import OpenAI, RateLimitError

from generate_dataset import (
    MODEL,
    build_prompt,
    generate_with_retry
)


DATA_DIR = Path("data/raw/transformers")

CATALOG_PATH = DATA_DIR / "misconceptions.json"
INPUT_PATH = DATA_DIR / "cleaned_pilot.json"
OUTPUT_PATH = DATA_DIR / "expanded_pilot.json"

SELECTED_MISCONCEPTIONS = [
    "M001", "M003",          # Tokenization
    "M006", "M008",          # Embeddings
    "M011", "M013",          # Positional encoding
    "M016", "M017", "M019",  # Self-attention
    "M021", "M025",          # Multi-head attention
    "M026", "M028",          # Transformer blocks
    "M031", "M033"           # Architecture
]

CHALLENGES = {
    "challenge_partial": {
        "base_scenario": "confused_uncertain",
        "outcome": "partially_resolved",
        "description": (
            "The student improves but retains some confusion "
            "or fails to apply the concept independently."
        )
    },

    "challenge_unresolved": {
        "base_scenario": "confident_incorrect",
        "outcome": "unresolved",
        "description": (
            "The student continues to hold the original "
            "misconception despite appropriate tutoring."
        )
    }
}

def build_challenge_prompt(topic, misconception, challenge):

    config = CHALLENGES[challenge]

    prompt = build_prompt(
        topic,
        misconception,
        config["base_scenario"]
    )

    prompt += f"""

Additional scenario requirements:

Student behaviour:
{config["description"]}

Required outcome:
{config["outcome"]}

- Maintain high factual accuracy in tutor responses.
- The tutor should genuinely attempt to help.
- Do not create an unsuccessful outcome by making
  the tutor deliberately incompetent.
- Include realistic student resistance, confusion,
  incorrect reasoning or misunderstanding of hints.
- Use a VERIFY action to assess the student's progress.
- The final student response must support the required outcome.
- Do not simply relabel a successful dialogue as unsuccessful.
- For partially resolved outcomes, the student must
  demonstrate some correct understanding but make
  a meaningful mistake in the final verification.

- For unresolved outcomes, the final student response
  must clearly retain the original misconception.

- The verification question should have a clear,
  technically justified answer.

- When asking for specific token IDs or token splits,
  provide a hypothetical vocabulary and sufficient
  assumptions to determine the answer.

Generate exactly 3 or 4 conversation turns.
Keep each tutor and student response under 25 words.
Keep the complete JSON response concise.

"""

    return prompt

def generate_challenge(client, prompt, expected_outcome):

    for attempt in range(1, 4):

        try:
            time.sleep(65 if MODEL.startswith("qwen/") else 7)

            dialogue = generate_with_retry(client, prompt)

            if dialogue is None:
                continue

            if dialogue["outcome"] != expected_outcome:
                print(f"Attempt {attempt}: Incorrect outcome.")
                continue

            return dialogue

        except RateLimitError as e:

            if "requests per minute" not in str(e).lower():
                raise

            print("Rate limit reached. Waiting...")
            time.sleep(15)

    return None

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args()

    client = OpenAI(
        api_key=os.getenv("GROQ_API_KEY") or getpass("API key: "),
        base_url="https://api.groq.com/openai/v1"
    )

    catalog = json.loads(
        CATALOG_PATH.read_text(encoding="utf-8")
    )

    if OUTPUT_PATH.exists():
        dataset = json.loads(
            OUTPUT_PATH.read_text(encoding="utf-8")
        )
    else:
        dataset = json.loads(
            INPUT_PATH.read_text(encoding="utf-8")
        )

    existing = {
        (d["misconception_id"], d["scenario_type"])
        for d in dataset
    }

    generated = 0

    for topic_id, topic in catalog.items():

        for misconception in topic["misconceptions"]:

            if misconception["id"] not in SELECTED_MISCONCEPTIONS:
                continue

            for challenge, config in CHALLENGES.items():

                if generated >= args.limit:
                    print("Total dialogues:", len(dataset))
                    return

                key = (misconception["id"], challenge)

                if key in existing:
                    continue

                prompt = build_challenge_prompt(
                    topic["name"],
                    misconception,
                    challenge
                )

                dialogue = generate_challenge(
                    client,
                    prompt,
                    config["outcome"]
                )

                if dialogue is None:
                    print("Skipped:", key)
                    continue

                next_id = len(dataset) + 1

                record = {
                    "dialogue_id": f"D{next_id:04d}",
                    "scenario_id": f"S{next_id:04d}",
                    "topic_id": topic_id,
                    "question": dialogue["messages"][0]["content"],
                    "reference_answer": misconception["correct_concept"],
                    "student_level": "beginner",
                    "misconception_id": misconception["id"],
                    "misconception": misconception["misconception"],
                    "scenario_type": challenge,
                    "source": MODEL,
                    "messages": dialogue["messages"],
                    "outcome": dialogue["outcome"]
                }

                dataset.append(record)
                existing.add(key)
                generated += 1

                OUTPUT_PATH.write_text(
                    json.dumps(dataset, indent=2, ensure_ascii=False),
                    encoding="utf-8"
                )

                print(
                    f"Generated {record['dialogue_id']} | "
                    f"{topic_id} | "
                    f"{misconception['id']} | "
                    f"{record['outcome']}"
                )

    print("Total dialogues:", len(dataset))


if __name__ == "__main__":
    main()
