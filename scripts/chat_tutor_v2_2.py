from student_model_direct import assess_student_direct
from student_state import StudentState, update_state
from teaching_policy import select_action
from response_generator_template import generate_response
from verifier import verify_positions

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

VERIFICATION_CASES = [
    (4, [1, 4, 6]),
    (5, [2, 5, 7]),
    (6, [3, 6, 8])
]

def print_debug(state, assessment):

    print("\n[Student state]")

    print("Assessment method:", assessment["method"])
    print("Status:", state.last_status)
    print("Last action:", state.last_action)
    print("Attempts:", state.attempts_in_concept)
    print("Difficulties:", state.consecutive_difficulties)
    print("Hints:", state.hints_given)
    print("Verified:", state.verified)

    if "evidence" in assessment:
        print("Evidence:", assessment["evidence"])

    print()


def main():

    state = StudentState(
        topic_id=TOPIC_ID,
        misconception_id=MISCONCEPTION_ID
    )

    history = []
    verification_attempts = 0

    print("=== Maieutic V2.2 ===")
    print("Topic: Causal self-attention")
    print("Type /exit to end the conversation.\n")

    while state.attempts_in_concept < MAX_TURNS:

        # 1. Select teaching action
        action = select_action(state)

        verification_question = None

        # 2. Prepare structured verification
        if action == "VERIFY":

            index = (
                verification_attempts
                % len(VERIFICATION_CASES)
            )

            query, candidates = VERIFICATION_CASES[index]

            verification_question = (
                f"Token {query} wants to attend to "
                f"positions {candidates}. "
                "Which positions are accessible "
                "in a standard causal Transformer?\n"
                "Enter comma-separated positions, "
                "or 'none' if none are accessible."
            )

        # 3. Generate tutor response
        tutor_response = generate_response(
            action=action,
            question=QUESTION,
            reference_answer=REFERENCE_ANSWER,
            misconception=MISCONCEPTION,
            history=history,
            verification_question=verification_question
        )

        print(f"Tutor [{action}]: {tutor_response}")

        if action == "ADVANCE":
            return

        # 4. Receive and validate student input
        while True:

            student_answer = input("\nStudent: ").strip()

            if student_answer == "/exit":
                return

            if not student_answer:
                continue

            if action == "VERIFY":

                try:
                    assessment = verify_positions(
                        student_answer,
                        query,
                        candidates
                    )

                    assessment["method"] = "deterministic"

                    verification_attempts += 1

                except ValueError as error:

                    print(f"Invalid input: {error}")
                    continue

            break

        # 5. Store conversation history
        history.append({
            "role": "assistant",
            "content": tutor_response
        })

        history.append({
            "role": "user",
            "content": student_answer
        })

        # 6. Assess open-ended student responses
        if action != "VERIFY":

            if action in ("CORRECT", "EXPLAIN"):
                assessment_question = QUESTION
            else:
                assessment_question = tutor_response

            assessment = assess_student_direct(
                assessment_question,
                student_answer
            )

            assessment["method"] = "llm_rubric"

        # 7. Update student state
        update_state(
            state,
            assessment["status"],
            action
        )

        # 8. Display debug information
        print_debug(state, assessment)

        # 9. Check verification result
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