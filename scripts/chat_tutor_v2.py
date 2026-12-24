from student_model import assess_student
from student_state import StudentState, update_state
from teaching_policy import select_action
from response_generator import generate_response

MAX_TURNS = 12

TOPIC_ID = "T04"
MISCONCEPTION_ID = "M016"

QUESTION = (
    "Which positions can a token attend to "
    "in a standard causal Transformer?"
)

REFERENCE_ANSWER = (
    "A token can attend to itself and all preceding "
    "tokens, but not future tokens because of "
    "the causal attention mask."
)

MISCONCEPTION = (
    "Self-attention only considers the "
    "immediately preceding token."
)

VERIFICATION_QUESTION = (
    "Imagine a sequence of six tokens. "
    "The token at position 4 wants to attend to "
    "positions 1, 4 and 6. "
    "Which of these positions can it attend to "
    "in a standard causal Transformer, and why?"
)

def print_debug(state, assessment):

    print("\n[Student state]")

    print("Claims:", assessment["claims"])
    print("Status:", state.last_status)
    print("Last action:", state.last_action)
    print("Attempts:", state.attempts_in_concept)
    print("Difficulties:", state.consecutive_difficulties)
    print("Hints:", state.hints_given)
    print("Verified:", state.verified)

    print()

def main():

    state = StudentState(
        topic_id=TOPIC_ID,
        misconception_id=MISCONCEPTION_ID
    )

    history = []

    print("=== SocraticTutor V2 ===")
    print("Topic: Causal self-attention")
    print("Type /exit to end the conversation.\n")

    while state.attempts_in_concept < MAX_TURNS:

        # 1. Select teaching action
        action = select_action(state)

        # 2. Generate tutor response
        tutor_response = generate_response(
            action=action,
            question=QUESTION,
            reference_answer=REFERENCE_ANSWER,
            misconception=MISCONCEPTION,
            history=history,
            verification_question=VERIFICATION_QUESTION
        )

        print(f"Tutor [{action}]: {tutor_response}")

        if action == "ADVANCE":
            return

        # 3. Receive student response
        while True:

            student_answer = input("\nStudent: ").strip()

            if student_answer == "/exit":
                return

            if student_answer:
                break

        # 4. Store conversation
        history.append({
            "role": "assistant",
            "content": tutor_response
        })

        history.append({
            "role": "user",
            "content": student_answer
        })

        # 5. Identify the question being answered
        if action in ("CORRECT", "EXPLAIN"):
            assessment_question = QUESTION
        else:
            assessment_question = tutor_response

        # 6. Assess student understanding
        assessment = assess_student(
            assessment_question,
            student_answer
        )

        # 7. Update student state
        update_state(
            state,
            assessment["status"],
            action
        )

        # 8. Display debug information
        print_debug(state, assessment)

        # 9. Check successful verification
        if state.verified:

            print(
                "Tutor [ADVANCE]: Great work! "
                "You passed the verification question."
            )

            print("\nConcept completed.")
            return

    print("\nSession limit reached.")
    print("The concept has not been verified.")


if __name__ == "__main__":
    main()