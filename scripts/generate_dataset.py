import json
import argparse
import os

from pathlib import Path
from getpass import getpass
from openai import OpenAI, BadRequestError


DATA_DIR = Path("data/raw/transformers")

CATALOG_PATH = DATA_DIR / "misconceptions.json"
PILOT_PATH = DATA_DIR / "pilot.json"
OUTPUT_PATH = DATA_DIR / "generated_pilot.json"

MODEL = os.getenv(
    "TUTOR_GENERATOR_MODEL",
    "openai/gpt-oss-20b"
)

ACTIONS = [
    "ASSESS",
    "PROBE",
    "HINT",
    "CORRECT",
    "EXPLAIN",
    "VERIFY",
    "ADVANCE"
]

SCENARIOS = {
    "confident_incorrect":
        "The student confidently believes the misconception.",

    "confused_uncertain":
        "The student is confused and expresses uncertainty."
}

def build_prompt(topic, misconception, scenario):

    return f"""
Generate one realistic Socratic tutoring dialogue
for an undergraduate computer science student.

Topic: {topic}

Misconception:
{misconception["misconception"]}

Correct concept:
{misconception["correct_concept"]}

Student behaviour:
{SCENARIOS[scenario]}

Rules:
1. Generate 3 to 7 conversation turns.
2. Each turn contains exactly one tutor response
   and one student response.
3. The first teaching action must be ASSESS.
4. The first student response must express the misconception.
5. Guide the student without revealing answers prematurely.
6. Adapt teaching actions to the student's responses.
7. Keep technical content accurate and concise.
8. Use hypothetical examples when exact technical details
   depend on a particular model or tokenizer.
9. Stay within the current learning topic.
10. Before marking an outcome as resolved, use VERIFY
    to test the student's understanding with a new example.

Available actions:
ASSESS, PROBE, HINT, CORRECT, EXPLAIN, VERIFY.

Outcomes:
- resolved: Independent correct understanding demonstrated.
- partially_resolved: Understanding improved but remains incomplete.
- unresolved: The original misconception remains.

Return a JSON object containing turns and outcome.

Each turn must contain:
- action: the tutor's teaching action
- tutor: the tutor's response
- student: the student's response
"""

def generate_dialogue(client, prompt):

    schema = {
        "type": "object",
        "properties": {
            "turns": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                action for action in ACTIONS
                                if action != "ADVANCE"
                            ]
                        },
                        "tutor": {
                            "type": "string"
                        },
                        "student": {
                            "type": "string"
                        }
                    },
                    "required": ["action", "tutor", "student"],
                    "additionalProperties": False
                }
            },
            "outcome": {
                "type": "string",
                "enum": [
                    "resolved",
                    "partially_resolved",
                    "unresolved"
                ]
            }
        },
        "required": ["turns", "outcome"],
        "additionalProperties": False
    }

    response = client.chat.completions.create(
        model=MODEL,
        max_completion_tokens=900 if MODEL.startswith("qwen/") else 8192,
        reasoning_effort="none" if MODEL.startswith("qwen/") else "low",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert educational dialogue designer."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "tutoring_dialogue",
                "strict": True,
                "schema": schema
            }
        }
    )

    result = json.loads(
        response.choices[0].message.content
    )

    messages = []

    # Convert paired turns into individual messages
    for turn in result["turns"]:

        messages.append({
            "role": "assistant",
            "action": turn["action"],
            "content": turn["tutor"]
        })

        messages.append({
            "role": "user",
            "content": turn["student"]
        })

    return {
        "messages": messages,
        "outcome": result["outcome"]
    }

def validate_dialogue(dialogue):

    messages = dialogue.get("messages", [])

    if not isinstance(messages, list):
        return False

    if not 6 <= len(messages) <= 14:
        return False

    if dialogue.get("outcome") not in [
        "resolved",
        "partially_resolved",
        "unresolved"
    ]:
        return False

    for i, message in enumerate(messages):

        expected_role = "assistant" if i % 2 == 0 else "user"

        if message.get("role") != expected_role:
            return False

        if not message.get("content", "").strip():
            return False

        if expected_role == "assistant":
            if message.get("action") not in ACTIONS:
                return False

        elif "action" in message:
            return False

    if messages[0]["action"] != "ASSESS":
        return False

    if messages[-1]["role"] != "user":
        return False

    return True


def generate_with_retry(client, prompt, max_attempts=3):

    for attempt in range(1, max_attempts + 1):

        try:
            dialogue = generate_dialogue(client, prompt)

            if validate_dialogue(dialogue):
                return dialogue

            print(
                f"Attempt {attempt}: "
                "Dialogue failed structural validation."
            )

            messages = dialogue.get("messages", [])

            print("Message count:", len(messages))
            print("Roles:", [m.get("role") for m in messages])
            print("Actions:", [m.get("action") for m in messages])

        except BadRequestError as e:

            error = str(e).lower()

            retryable_errors = [
                "failed to validate json",
                "max completion tokens reached",
                "does not match the expected schema",
                "failed_generation"
            ]

            if not any(msg in error for msg in retryable_errors):
                raise

            print(f"Attempt {attempt}: API generation failed.")
            print("Error details:", str(e.body)[:300])

        except json.JSONDecodeError:

            print(f"Attempt {attempt}: Invalid JSON received.")

    return None


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=2)
    args = parser.parse_args()

    api_key = os.getenv("GROQ_API_KEY") or getpass("API key: ")

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1"
    )

    catalog = json.loads(
        CATALOG_PATH.read_text(encoding="utf-8")
    )

    # Resume from existing output if available
    if OUTPUT_PATH.exists():
        dataset = json.loads(
            OUTPUT_PATH.read_text(encoding="utf-8")
        )
    else:
        dataset = json.loads(
            PILOT_PATH.read_text(encoding="utf-8")
        )

        # Our two manually written dialogues belong to scenario A
        for dialogue in dataset:
            dialogue["scenario_type"] = "confident_incorrect"
            dialogue["source"] = "manual"

    existing = {
        (d["misconception_id"], d["scenario_type"])
        for d in dataset
    }

    generated = 0

    for topic_id, topic in catalog.items():

        for misconception in topic["misconceptions"]:

            for scenario in SCENARIOS:

                key = (misconception["id"], scenario)

                if key in existing:
                    continue

                if generated >= args.limit:
                    return

                prompt = build_prompt(
                    topic["name"],
                    misconception,
                    scenario
                )

                dialogue = generate_with_retry(client, prompt)

                if dialogue is None:
                    print("Skipped after 3 attempts:", key)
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
                    "scenario_type": scenario,
                    "source": MODEL,
                    "messages": dialogue["messages"],
                    "outcome": dialogue["outcome"]
                }

                dataset.append(record)
                existing.add(key)
                generated += 1

                # Save after every successful generation
                OUTPUT_PATH.write_text(
                    json.dumps(dataset, indent=2, ensure_ascii=False),
                    encoding="utf-8"
                )

                print(
                    f"Generated {record['dialogue_id']} | "
                    f"{topic_id} | "
                    f"{misconception['id']} | "
                    f"{scenario}"
                )

    print(f"Total dialogues: {len(dataset)}")


if __name__ == "__main__":
    main()