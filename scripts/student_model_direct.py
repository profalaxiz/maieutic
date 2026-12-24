import json

from ollama import chat


MODEL = "qwen2.5:7b-instruct-q4_K_M"


def assess_student_direct(question, answer):

    schema = {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": [
                    "correct",
                    "partial",
                    "incorrect",
                    "unsure"
                ]
            },
            "evidence": {
                "type": "string"
            }
        },
        "required": ["status", "evidence"],
        "additionalProperties": False
    }

    prompt = f"""
You evaluate student understanding of causal self-attention.

Reference knowledge:
- A token can attend to itself.
- A token can attend to all earlier positions.
- A token cannot attend to future positions.

For a query at position i, an attention position j
is allowed if j <= i.

Assessment rubric:

CORRECT:
The student demonstrates all three parts of the
reference knowledge, explicitly or implicitly.

PARTIAL:
The student demonstrates some correct knowledge
but omits other parts or makes an additional mistake.

INCORRECT:
The student explicitly denies access to distant
earlier positions, or expresses incorrect knowledge
without demonstrating any correct knowledge.

UNSURE:
The student expresses uncertainty without providing
any substantive claim about accessible positions.

Rules:
- Interpret the answer in the context of the question.
- Reason about numerical positions when necessary.
- Do not treat omitted information as incorrect.
- Explicit denial of distant past access takes
  priority over partial correctness.
- Do not invent claims that the student did not make.
- Provide brief evidence supporting your classification.

Question:
{question}

Student answer:
{answer}

Return only the JSON assessment.
"""

    response = chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a careful student assessor."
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