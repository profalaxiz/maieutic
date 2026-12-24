from dataclasses import dataclass


@dataclass
class StudentState:

    topic_id: str
    misconception_id: str

    attempts_in_concept: int = 0
    consecutive_difficulties: int = 0
    hints_given: int = 0

    last_status: str = "unknown"
    last_action: str | None = None

    verified: bool = False


def update_state(
    state: StudentState,
    status: str,
    action: str
):

    state.attempts_in_concept += 1

    state.last_status = status
    state.last_action = action

    if action == "HINT":
        state.hints_given += 1

    if status == "correct":
        state.consecutive_difficulties = 0
    else:
        state.consecutive_difficulties += 1

    if action == "VERIFY":
        state.verified = status == "correct"

    return state

if __name__ == "__main__":

    state = StudentState(
        topic_id="T04",
        misconception_id="M016"
    )

    interactions = [
        ("incorrect", "ASSESS"),
        ("incorrect", "PROBE"),
        ("partial", "HINT"),
        ("correct", "CORRECT"),
        ("correct", "VERIFY")
    ]

    for status, action in interactions:

        update_state(state, status, action)

        print(f"\nAction: {action}")
        print(f"Status: {state.last_status}")
        print(f"Attempts: {state.attempts_in_concept}")
        print(f"Difficulties: {state.consecutive_difficulties}")
        print(f"Hints: {state.hints_given}")
        print(f"Verified: {state.verified}")