"""Recompute the five report tables and four question-level intervals."""

import csv
import random
import statistics
from pathlib import Path

data = Path(__file__).resolve().parent / "data"


def read(name):
    with (data / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def select(rows, **filters):
    return [row for row in rows if all(row[k] == v for k, v in filters.items())]


def total(rows, key):
    return sum(int(row[key]) for row in rows)


def fraction(rows, key):
    return f"{total(rows, key)}/{len(rows)}"


arms = {"full": "Full expert", "oec_matched": "OEC", "mixed": "Mixed"}
actions = read("expert_actions.csv")
if "fresh" in globals():
    episodes, paired = globals()["fresh"]
else:
    episodes = read("episodes.csv")
    paired = read("A540.csv")
demos = read("B94.csv")

print(
    "Table 1    Questions   Trajectories   Expert actions   Expert tokens   SQL tokens"
)
for arm, label in arms.items():
    group = select(actions, arm=arm)
    print(
        label,
        len({r["question"] for r in group}),
        len({r["trajectory"] for r in group}),
        len(group),
        format(total(group, "tokens"), ","),
        format(total(select(group, tool="execute_sql"), "tokens"), ","),
    )

print("\nTable 2    Development and test success (%) ± sample SD")
for arm, label in arms.items():
    cells = []
    for split, size in [("dev", 35), ("test", 28)]:
        group = select(episodes, split=split, arm=arm)
        rates = []
        for seed in range(73000, 163001, 10000):
            runs = select(group, seed=str(seed))
            assert len(runs) == len({r["question"] for r in runs}) == size
            rates.append(100 * total(runs, "passed") / size)
        cells.append(f"{statistics.mean(rates):.1f} ± {statistics.stdev(rates):.1f}")
    print(label, *cells)

print("\nTable 3    From scratch   SQL execution error   Wrong SQL result   Overall")
for arm, label in arms.items():
    group = select(episodes, split="test", arm=arm)
    print(
        label,
        *(
            fraction(select(group, start=s), "passed")
            for s in ("cold", "explicit", "semantic")
        ),
        fraction(group, "passed"),
    )

if paired:
    print(
        "\nTable 4    Incorrect start (direct, repaired)   Correct start (direct, preserved)"
    )
    for split in ("dev", "test"):
        for arm, label in arms.items():
            cells = []
            for condition in ("W", "C"):
                group = select(paired, arm=arm, split=split, condition=condition)
                cells.extend(fraction(group, k) for k in ("direct", "pass3"))
            print(split, label, *cells)

print("\nTable 5    First   Additional   Total")
for state in ("no_sql", "errors_only", "fail", "pass", "total"):
    group = demos if state == "total" else select(demos, state=state)
    counts = [len(select(group, method=m)) for m in ("oec1", "oec2")]
    print(
        {
            "no_sql": "Documents only",
            "errors_only": "SQL errors only",
            "fail": "Failed checks",
            "pass": "Passed checks",
            "total": "Total",
        }[state],
        *counts,
        sum(counts),
    )

print("\nPaired differences from Full expert in percentage points with 95% intervals")
for split, arm, fresh in [
    ("dev", "oec_matched", False),
    ("test", "oec_matched", False),
    ("test", "mixed", True),
    ("test", "mixed", False),
]:
    group = select(episodes, split=split)
    if fresh:
        group = select(group, start="cold")
    # Each resampled question carries all ten matched inference seeds.
    differences = []
    for question in sorted({r["question"] for r in group}):
        runs = select(group, question=question)
        differences.append(
            total(select(runs, arm=arm), "passed")
            - total(select(runs, arm="full"), "passed")
        )
    n = len(differences)
    rng = random.Random(42)
    boot = sorted(
        100 * sum(rng.choices(differences, k=n)) / (10 * n) for _ in range(20000)
    )
    print(
        split,
        arms[arm],
        n,
        "questions",
        f"{10 * sum(differences) / n:+.2f}",
        f"[{boot[499]:+.2f}, {boot[19499]:+.2f}]",
    )
