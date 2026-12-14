"""Select the student prefix for a new expert continuation."""

import random


def handoff(events, task_id, attempt, seed, limits):
    eligible = []
    used_input = used_output = 0
    for turn, event in enumerate(events, start=1):
        used_input += event["input_tokens"]
        used_output += event.get("output_tokens", 0)
        if (
            turn >= limits["calls"]
            or used_input >= limits["total_input"]
            or used_output >= limits["total_output"]
        ):
            break
        if "observation" in event and "submitted" not in event["observation"]:
            eligible.append(turn)
    if not eligible:
        return []
    rng = random.Random(f"{seed}/{task_id}/{attempt}")
    return events[: rng.choice(eligible)]
