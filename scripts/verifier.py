import re


def verify_positions(
    answer: str,
    query_position: int,
    candidate_positions: list[int]
) -> dict:

    answer = answer.strip().lower()

    # Parse the student's selected positions
    if answer == "none":
        selected = set()

    elif re.fullmatch(r"\d+(?:\s*,\s*\d+)*", answer):

        selected = {
            int(position.strip())
            for position in answer.split(",")
        }

    else:
        raise ValueError(
            "Enter comma-separated positions, "
            "for example: 1, 4"
        )

    # Validate the selected positions
    if not selected.issubset(set(candidate_positions)):
        raise ValueError(
            "Select only from the provided positions."
        )

    # Calculate the correct answer
    expected = {
        position
        for position in candidate_positions
        if position <= query_position
    }

    correct = selected == expected

    return {
        "status": "correct" if correct else "incorrect",
        "selected_positions": sorted(selected),
        "expected_positions": sorted(expected),
        "verified": correct
    }

if __name__ == "__main__":

    tests = [
        ("1, 4", 4, [1, 4, 6], True),
        ("1, 4, 6", 4, [1, 4, 6], False),
        ("6", 4, [1, 4, 6], False),
        ("2, 5", 5, [2, 5, 7], True),
        ("5", 5, [2, 5, 7], False),
        ("none", 2, [3, 4, 5], True),
        ("3, 6", 6, [3, 6, 8], True),
        ("3", 6, [3, 6, 8], False)
    ]

    passed = 0

    for answer, query, candidates, expected in tests:

        result = verify_positions(
            answer,
            query,
            candidates
        )

        match = result["verified"] == expected

        passed += int(match)

        print(
            f"Query: {query} | "
            f"Candidates: {candidates} | "
            f"Student: {answer} | "
            f"Status: {result['status']} | "
            f"Test passed: {match}"
        )

    print(f"\nTests passed: {passed}/{len(tests)}")