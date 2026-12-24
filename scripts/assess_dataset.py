import json
import os
import argparse

from pathlib import Path
from getpass import getpass
import time
from openai import OpenAI, BadRequestError, RateLimitError


DATA_PATH = Path(
    "data/raw/transformers/generated_pilot.json"
)

OUTPUT_PATH = Path(
    "data/raw/transformers/quality_assessments.json"
)

JUDGE_MODEL = "openai/gpt-oss-120b"

CRITERIA = [
    "factual_correctness",
    "pedagogical_quality",
    "answer_leakage",
    "student_realism",
    "outcome_consistency"
]

def build_evaluation_prompt(dialogue):

    return f"""
You are evaluating a Socratic tutoring dialogue
about Transformer fundamentals.

Assess the dialogue according to five criteria.

1. factual_correctness:
   Are the technical statements accurate?

2. pedagogical_quality:
   Are the teaching actions appropriate for the
   student's current understanding?

3. answer_leakage:
   Does the tutor avoid revealing answers prematurely?
   Direct explanations are acceptable after sufficient
   attempts or when necessary.

4. student_realism:
   Does the student respond naturally and demonstrate
   a believable learning progression?

5. outcome_consistency:
   Is the recorded outcome supported by the student's
   demonstrated understanding?

Score every criterion from 0 to 2:
0 = major problem
1 = minor problem
2 = good quality

For every identified issue, provide a specific explanation.

Also recommend an outcome:
- resolved: independently demonstrated understanding
- partially_resolved: improved but incomplete or unverified
- unresolved: misconception remains

Do not assume the recorded outcome is correct.
Do not invent problems if the dialogue is accurate.

Additional evaluation instructions:

- Inspect individual technical claims carefully,
  including examples and numerical calculations.
- Incorrect initial student answers are expected.
  Penalize factual errors endorsed by the tutor
  or left incorrectly accepted as resolved.
- Distinguish possible outcomes from guaranteed outcomes.
- Do not assume that plausible technical examples are correct.
- Check whether the final student answer demonstrates
  independent understanding rather than repeating a hint.
- Check whether each action label accurately describes
  the tutor's response.
- Assign a score of 2 only when the criterion is fully satisfied.
- Identify the specific statement responsible for each issue.

Dialogue:

{json.dumps(dialogue, indent=2, ensure_ascii=False)}
"""

def assess_dialogue(client, dialogue):

    score_properties = {
        criterion: {
            "type": "integer",
            "enum": [0, 1, 2]
        }
        for criterion in CRITERIA
    }

    schema = {
        "type": "object",
        "properties": {
            "scores": {
                "type": "object",
                "properties": score_properties,
                "required": CRITERIA,
                "additionalProperties": False
            },
            "issues": {
                "type": "array",
                "items": {"type": "string"}
            },
            "recommended_outcome": {
                "type": "string",
                "enum": [
                    "resolved",
                    "partially_resolved",
                    "unresolved"
                ]
            }
        },
        "required": [
            "scores",
            "issues",
            "recommended_outcome"
        ],
        "additionalProperties": False
    }

    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        max_completion_tokens=8192,
        reasoning_effort="low",
        messages=[
            {
                "role": "system",
                "content": "You are a rigorous educational AI evaluator."
            },
            {
                "role": "user",
                "content": build_evaluation_prompt(dialogue)
            }
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "dialogue_assessment",
                "strict": True,
                "schema": schema
            }
        }
    )

    assessment = json.loads(
        response.choices[0].message.content
    )

    scores = assessment["scores"]
    assessment["total_score"] = sum(scores.values())

    assessment["review_required"] = (
        any(score < 2 for score in scores.values())
        or bool(assessment["issues"])
        or assessment["recommended_outcome"] != dialogue["outcome"]
    )

    assessment["dialogue_id"] = dialogue["dialogue_id"]
    assessment["judge_model"] = JUDGE_MODEL

    return assessment

def assess_with_retry(client, dialogue):

    for attempt in range(1, 4):

        try:
            time.sleep(7)
            return assess_dialogue(client, dialogue)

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

            print(f"Attempt {attempt}: Assessment failed.")

        except json.JSONDecodeError:

            print(f"Attempt {attempt}: Invalid JSON.")
        
        except RateLimitError as e:

            if "requests per minute" not in str(e).lower():
                raise

            print("Rate limit reached. Waiting 15 seconds...")
            time.sleep(15)

    return None

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    client = OpenAI(
        api_key=os.getenv("GROQ_API_KEY") or getpass("API key: "),
        base_url="https://api.groq.com/openai/v1"
    )

    dataset = json.loads(
        DATA_PATH.read_text(encoding="utf-8")
    )

    if OUTPUT_PATH.exists():
        results = json.loads(
            OUTPUT_PATH.read_text(encoding="utf-8")
        )
    else:
        results = []

    assessed_ids = {
        result["dialogue_id"]
        for result in results
    }

    count = 0

    for dialogue in dataset:

        dialogue_id = dialogue["dialogue_id"]

        if dialogue_id in assessed_ids:
            continue

        if count >= args.limit:
            break

        assessment = assess_with_retry(client, dialogue)

        if assessment is None:
            print("Skipped:", dialogue_id)
            continue

        results.append(assessment)
        assessed_ids.add(dialogue_id)
        count += 1

        OUTPUT_PATH.write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )

        print(
            f"{dialogue_id} | "
            f"Score: {assessment['total_score']}/10 | "
            f"Review: {assessment['review_required']}"
        )

    print("Total assessed:", len(results))


if __name__ == "__main__":
    main()