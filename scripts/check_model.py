from ollama import chat

MODEL = "llama3.2:3b-instruct-q4_K_M"

response = chat(
    model=MODEL,
    messages=[
        {
            "role": "user",
            "content": (
                "I think each token in a Transformer "
                "can only attend to the previous token. "
                "Is that correct?"
            )
        }
    ],
    options={
        "temperature": 0,
        "num_ctx": 4096,
        "num_predict": 128
    }
)

print("\nModel response:\n")
print(response.message.content)

# Performance metrics
generation_time = response.eval_duration / 1e9
total_time = response.total_duration / 1e9
tokens_generated = response.eval_count

print("\n--- Performance ---")
print("Prompt tokens:", response.prompt_eval_count)
print("Generated tokens:", tokens_generated)
print(f"Generation time: {generation_time:.2f} s")
print(f"Total latency: {total_time:.2f} s")

if generation_time > 0:
    print(
        f"Generation speed: "
        f"{tokens_generated / generation_time:.2f} tokens/s"
    )