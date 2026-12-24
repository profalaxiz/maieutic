import json
from ollama import chat

# MODEL = "llama3.2:3b-instruct-q4_K_M"
MODEL = "qwen2.5:7b-instruct-q4_K_M"

CLAIMS = [
    "current_token",
    "distant_past",
    "future_tokens"
]


def extract_claims(question, answer):

    schema = {
        "type": "object",
        "properties": {
            claim: {
                "type": "string",
                "enum": ["yes", "no", "unknown"]
            }
            for claim in CLAIMS
        },
        "required": CLAIMS,
        "additionalProperties": False
    }

    prompt = f"""
You are a semantic claim extractor.

Extract what the student believes, even if
their beliefs are factually incorrect.

Extract three claims:

current_token:
Can a token attend to itself?

distant_past:
Can a token attend to tokens earlier than
its immediately preceding token?

future_tokens:
Can a token attend to tokens after itself?

For each claim:
- yes: the student explicitly or implicitly allows it.
- no: the student explicitly or implicitly excludes it.
- unknown: the student provides insufficient information.

Do not answer the question yourself.
Do not assume the student knows the correct answer.

Examples:

Student: A token can attend exclusively to itself.
Output:
{{"current_token": "yes",
  "distant_past": "no",
  "future_tokens": "no"}}

Student: Every position is accessible without restrictions.
Output:
{{"current_token": "yes",
  "distant_past": "yes",
  "future_tokens": "yes"}}

Student: Earlier positions are accessible,
but I am unsure about the current and later positions.
Output:
{{"current_token": "unknown",
  "distant_past": "yes",
  "future_tokens": "unknown"}}

Student: I cannot answer this question.
Output:
{{"current_token": "unknown",
  "distant_past": "unknown",
  "future_tokens": "unknown"}}

Now extract claims from the following student answer.

Question: {question}

Student: {answer}

Return only the JSON object.
"""

    response = chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You extract claims from text."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        format=schema,
        options={
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": 128
        }
    )

    return json.loads(response.message.content)


def classify_claims(claims):

    current = claims["current_token"]
    past = claims["distant_past"]
    future = claims["future_tokens"]

    if all(value == "unknown" for value in claims.values()):
        return "unsure"

    if current == "yes" and past == "yes" and future == "no":
        return "correct"

    # The core misconception we are addressing
    if past == "no":
        return "incorrect"

    if current == "yes" or past == "yes" or future == "no":
        return "partial"

    return "incorrect"


def assess_student(question, answer):

    claims = extract_claims(question, answer)

    return {
        "claims": claims,
        "status": classify_claims(claims)
    }

if __name__ == "__main__":

    question = (
        "Which positions can a token attend to "
        "in a standard causal Transformer?"
    )

    answers = [
        # Original cases
        "It can only look one position backwards.",
        "It can look anywhere in the whole sequence.",
        "It can attend to itself and earlier tokens, but not later ones.",
        "I have no idea.",

        # New cases
        "It can see all previous positions but not itself.",
        "Only the tokens that come after it.",
        "It cannot access future tokens.",
        "Every position up to and including its own is accessible.",
        "The attention mask determines that, but I don't know its rules.",
        "It can attend to itself and every other position."
    ]

    for answer in answers:

        result = assess_student(question, answer)

        print("\nStudent:", answer)
        print("Claims:", result["claims"])
        print("Status:", result["status"])