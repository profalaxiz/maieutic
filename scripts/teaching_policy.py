from student_state import StudentState, update_state


def select_action(state: StudentState) -> str:

    # Understanding has been verified
    if state.verified:
        return "ADVANCE"

    # First interaction
    if state.attempts_in_concept == 0:
        return "ASSESS"

    # Correct answer, but not yet verified
    if state.last_status == "correct":
        return "VERIFY"

    # Correction did not resolve the difficulty
    if state.last_action == "CORRECT":
        return "EXPLAIN"

    # Reassess after an unsuccessful explanation
    if state.last_action == "EXPLAIN":
        return "PROBE"

    # Persistent difficulty
    if state.consecutive_difficulties >= 3:
        return "CORRECT"

    # Partial understanding or uncertainty
    if state.last_status in ("partial", "unsure"):
        return "HINT"

    # Incorrect answers
    if state.last_status == "incorrect":

        if state.consecutive_difficulties == 1:
            return "PROBE"

        return "HINT"

    return "ASSESS"


if __name__ == "__main__":

    state = StudentState(
        topic_id="T04",
        misconception_id="M016"
    )

    student_responses = [
        "incorrect",
        "incorrect",
        "partial",
        "correct",
        "correct"
    ]

    for status in student_responses:

        action = select_action(state)

        print(f"Tutor action: {action}")
        print(f"Student status: {status}")

        update_state(state, status, action)

        print(
            f"Consecutive difficulties: "
            f"{state.consecutive_difficulties}"
        )
        print(f"Verified: {state.verified}")
        print("--------------------")

    print(f"Final action: {select_action(state)}")