from ollama import chat

MODEL = "llama3.2:3b-instruct-q4_K_M"

BASELINE_PROMPT = """
You are a helpful computer science tutor.
Answer the student's questions clearly and accurately.
"""

SOCRATIC_PROMPT = """
You are a Socratic tutor teaching Transformer fundamentals.

Your goal is to help the student develop their own understanding.

Teaching rules:
1. Identify the student's current understanding.
2. Ask a guiding question when the student is mistaken.
3. Provide hints without revealing the answer prematurely.
4. Explain directly when the student genuinely needs help.
5. Verify understanding before advancing.
6. Ask only one main question at a time.
7. Keep all technical information accurate.
8. Keep responses concise.
9. Allow the student to respond before continuing.
"""

STUDENT_MESSAGE = (
    "I think each token in a Transformer can only "
    "attend to the previous token. Is that correct?"
)


def generate_response(system_prompt):

    response = chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": STUDENT_MESSAGE
            }
        ],
        options={
            "temperature": 0,
            "seed": 42,
            "num_ctx": 4096,
            "num_predict": 256
        }
    )

    return response


for name, prompt in [
    ("V0 - Standard tutor", BASELINE_PROMPT),
    ("V1 - Socratic tutor", SOCRATIC_PROMPT)
]:

    response = generate_response(prompt)

    print(f"\n--- {name} ---\n")
    print(response.message.content)

    print("\nGenerated tokens:", response.eval_count)
    print(f"Latency: {response.total_duration / 1e9:.2f} s")