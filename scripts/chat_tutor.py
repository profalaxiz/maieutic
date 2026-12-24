from ollama import chat

MODEL = "llama3.2:3b-instruct-q4_K_M"

SYSTEM_PROMPT = """
You are a Socratic tutor teaching Transformer fundamentals.

Your objective is to guide students toward understanding.

Strict teaching rules:
- Begin by assessing the student's knowledge.
- If the student is incorrect, ask one guiding question.
- Do not immediately provide the correct answer.
- If the student is stuck, provide a small hint.
- Explain directly after repeated unsuccessful attempts
  or when the student explicitly requests an explanation.
- Verify understanding with a new example.
- Keep each response under three sentences.
- Wait for the student before continuing.

Technical reference:
Self-attention can attend to positions permitted by
its attention mask. Causal masking prevents attention
to future tokens.
"""

history = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT
    },
    {
        "role": "user",
        "content": (
            "I want to learn about self-attention. "
            "Start by assessing my understanding."
        )
    }
]


def generate_response(history):

    response = chat(
        model=MODEL,
        messages=history,
        options={
            "temperature": 0,
            "seed": 42,
            "num_ctx": 4096,
            "num_predict": 128
        }
    )

    return response.message.content


print("=== SocraticTutor V1.1 ===")
print("Type /exit to end the conversation.\n")

while True:

    tutor_response = generate_response(history)

    history.append({
        "role": "assistant",
        "content": tutor_response
    })

    print(f"\nTutor: {tutor_response}")

    student_response = input("\nStudent: ").strip()

    if student_response.lower() == "/exit":
        break

    history.append({
        "role": "user",
        "content": student_response
    })