TEMPLATES = {

    "PROBE": (
        "Consider the sentence: 'The animal was tired "
        "because it had been running.' "
        "Which earlier word would help the token 'it' "
        "understand what it refers to?"
    ),

    "HINT": (
        "Think about causality. The model has access "
        "to earlier context, but it must not use information "
        "that appears later. What does that suggest "
        "about the accessible positions?"
    ),

    "EXPLAIN": (
        "Imagine reading a sentence from left to right. "
        "At your current position, you can consider "
        "everything you have already read, including "
        "the current word, but you cannot read ahead. "
        "Standard causal self-attention follows this rule."
    )
}


def generate_response(
    action,
    question,
    reference_answer,
    misconception,
    history=None,
    verification_question=None
):

    if action == "ASSESS":
        return question

    if action == "VERIFY":

        if verification_question is None:
            raise ValueError("Missing verification question.")

        return verification_question

    if action == "ADVANCE":
        return "Great work! Let's move to the next concept."

    if action == "CORRECT":
        return (
            reference_answer
            + "\n\nNow, in your own words: "
            + question
        )

    if action == "EXPLAIN":
        return (
            TEMPLATES[action]
            + "\n\nNow, in your own words: "
            + question
        )

    if action in TEMPLATES:
        return TEMPLATES[action]

    raise ValueError(f"Unknown action: {action}")

