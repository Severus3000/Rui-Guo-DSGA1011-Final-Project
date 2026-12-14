"""Replay the two 24-question collection batches with the final six-state checks."""

import csv
import json
from pathlib import Path
from handoff import handoff

DATA = Path(__file__).resolve().parents[1] / "data"
LIMITS = dict(calls=24, total_input=131072, total_output=16384)


def usable(row):
    return 0 < row["longest"] <= 8192 and len(row["passed"]) == 6 and all(row["passed"])


def check_cut(task, attempt, row):
    # Events store input length, output length and eligibility after tool feedback.
    events = []
    for n, m, eligible in row["events"]:
        events.append(
            dict(
                input_tokens=n,
                output_tokens=m,
                observation={} if eligible else {"submitted": True},
            )
        )
    prefix = handoff(events, task, attempt, 20261121, LIMITS)
    if len(prefix) != row["cut"]:
        raise ValueError((task, attempt, len(prefix), row["cut"]))


def select(data):
    tasks = data["tasks"]
    retained = {}
    for batch, extra in enumerate(data["second"]):
        paired = {}
        for i in range(1 + batch * 24, 25 + batch * 24):
            key = f"F{i:02}"
            task = tasks[key]
            check_cut(key, 1, task["oec1"])
            if usable(task["full"]) and usable(task["oec1"]):
                paired[key] = task
                for mode in ("full", "oec1"):
                    retained[key + "-" + mode] = task[mode]["tokens"]
        gap = sum(t["full"]["tokens"] - t["oec1"]["tokens"] for t in paired.values())
        # Preserve the order of the second continuations collected before regrading.
        for key in extra:
            row = tasks[key]["oec2"]
            check_cut(key, 2, row)
            n = row["tokens"]
            if key in paired and usable(row) and abs(gap - n) < abs(gap):
                retained[key + "-oec2"] = n
                gap -= n
    return retained


if __name__ == "__main__":
    result = select(json.loads((DATA / "selection.json").read_text()))
    with (DATA / "B94.csv").open() as f:
        expected = {r["id"]: int(r["tokens"]) for r in csv.DictReader(f)}
    if result != expected:
        raise ValueError("Training roster mismatch")
    print(
        "48 candidates, 42 paired questions, 42 full and 52 OEC trajectories verified."
    )
