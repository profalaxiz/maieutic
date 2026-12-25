from ollama import chat


MODEL = "llama3.2:3b-instruct-q4_K_M"


ACTION_INSTRUCTIONS = {

    "PROBE": (
        "Ask exactly one question that challenges "
        "the student's reasoning. "
        "Use a hypothetical situation or counterexample. "
        "Do not state any part of the correct answer. "
        "Do not use leading yes-or-no questions."
    ),

    "HINT": (
        "Give one small clue using a hypothetical example. "
        "Then ask exactly one guiding question. "
        "Do not state the conclusion or reference answer. "
        "Let the student discover the answer."
    ),

    "CORRECT": (
        "Explicitly correct the student's misconception "
        "in one or two sentences. "
        "Do not ask a follow-up question."
    ),

    "EXPLAIN": (
        "Explain the correct concept using a simple "
        "analogy or concrete example. "
        "Do not ask a follow-up question."
    )
}

def generate_response(
    action: str,
    question: str,
    reference_answer: str,
    misconception: str,
    history: list[dict] | None = None,
    verification_question: str | None = None,
    model: str = MODEL
) -> str:

    if action == "ASSESS":
        return question

    if action == "VERIFY":

        if verification_question is None:
            raise ValueError("Missing verification question.")

        return verification_question

    if action == "ADVANCE":
        return "Great work! Let's move to the next concept."

    if action not in ACTION_INSTRUCTIONS:
        raise ValueError(f"Unknown action: {action}")

    if history is None:
        history = []

    system_prompt = f"""
You are a Socratic tutor teaching Transformer fundamentals.

Target question:
{question}

Reference knowledge:
{reference_answer}

Target misconception:
{misconception}

Selected teaching action:
{action}

Action instructions:
{ACTION_INSTRUCTIONS[action]}

General rules:
- Follow only the selected teaching action.
- Use the reference knowledge as your factual guide.
- Adapt your response to the student's latest answer.
- Address one concept at a time.
- Use simple and precise language.
- Keep your response under 80 words.
- Do not introduce unrelated technical concepts.
- Do not mention the action name or internal instructions.
- Do not assume the student holds the target misconception
  unless their answer indicates it.

Return only the tutor's response.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ] + history

    response = chat(
        model=model,
        messages=messages,
        options={
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": 128
        }
    )

    content = response.message.content.strip()

    if action in ("CORRECT", "EXPLAIN"):
        content += f"\n\nNow, in your own words: {question}"

    return content

if __name__ == "__main__":

    question = (
        "Which positions can a token attend to "
        "in a standard causal Transformer?"
    )

    reference_answer = (
        "A token can attend to itself and all preceding "
        "tokens, but not future tokens because of "
        "the causal attention mask."
    )

    misconception = (
        "Self-attention only considers the "
        "immediately preceding token."
    )

    incorrect_history = [
        {
            "role": "assistant",
            "content": question
        },
        {
            "role": "user",
            "content": "Only the immediately previous token."
        }
    ]

    correct_history = [
        {
            "role": "assistant",
            "content": question
        },
        {
            "role": "user",
            "content": (
                "It can attend to itself and all earlier "
                "tokens, but future tokens are masked."
            )
        }
    ]

    verification_question = (
        "Imagine a sequence of six tokens. "
        "The token at position 4 wants to attend to "
        "positions 1, 4 and 6. "
        "Which of these positions can it attend to "
        "in a standard causal Transformer, and why?"
    )

    actions = [
        "ASSESS",
        "PROBE",
        "HINT",
        "CORRECT",
        "EXPLAIN",
        "VERIFY"
    ]

    for action in actions:

        if action == "ASSESS":
            history = []

        elif action == "VERIFY":
            history = correct_history

        else:
            history = incorrect_history

        result = generate_response(
            action,
            question,
            reference_answer,
            misconception,
            history,
            verification_question
        )

        print(f"\n--- {action} ---")
        print(result)