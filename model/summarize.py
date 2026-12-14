"""Summarize a complete run_all.sh directory. Fail on incomplete or mixed runs."""

import argparse
import csv
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def records(path, paired):
    models = {}
    episodes = []
    pairs = []
    for split, n in [("dev", 35), ("test", 28)]:
        for arm in ("full", "oec_matched", "mixed"):
            for seed in range(73000, 163001, 10000):
                for mode in ["all", "correct"] if paired else ["all"]:
                    folder = path / f"{split}-{arm}-{seed}-{mode}"
                    info = read(folder / "run.json")
                    key = info["identity"]
                    correct = mode == "correct"
                    wanted = {f"{split[0].upper()}{i:02}" for i in range(1, n + 1)}
                    starts = set(read(ROOT / "model/starts.json"))
                    if correct:
                        wanted &= starts
                    purpose = "paired_correct" if correct else "independent_rerun"
                    if (key["split"], key["arm"], key["seed"], key["purpose"]) != (
                        split,
                        arm,
                        seed,
                        purpose,
                    ) or sorted(info["questions"]) != sorted(wanted):
                        raise ValueError(folder)
                    model = (key.get("adapter"), info["inputs"])
                    if models.setdefault(arm, model) != model:
                        raise ValueError("Mixed adapter or inputs")
                    for task in sorted(wanted):
                        d = folder / task
                        row = read(d / "result.json")
                        trace = read(d / "trace.json")
                        if (
                            read(d / "identity.json") != key
                            or row["id"] != task
                            or row["status"] not in ("pass", "fail")
                        ):
                            raise ValueError(d)
                        direct = int(
                            len(trace) == 1
                            and (trace[0].get("observation") or {}).get("submitted")
                            == "q1"
                        )
                        passed = int(row["status"] == "pass")
                        if not correct:
                            episodes.append(
                                dict(
                                    split=split,
                                    seed=str(seed),
                                    arm=arm,
                                    question=task,
                                    start=row["start"],
                                    passed=passed,
                                    immediate=direct,
                                )
                            )
                        if paired and task in starts:
                            pairs.append(
                                dict(
                                    split=split,
                                    task=task,
                                    seed=str(seed),
                                    arm=arm,
                                    condition="C" if correct else "W",
                                    direct=direct,
                                    pass3=passed,
                                )
                            )
    return episodes, pairs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--paired", action="store_true")
    a = p.parse_args()
    episodes, pairs = records(a.path, a.paired)
    for name, rows in [("episodes", episodes), ("paired", pairs)]:
        if rows:
            with (a.path / (name + ".csv")).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print("Fresh evaluation. Tables 1 and 5 describe the fixed training data.")
    runpy.run_path(str(ROOT / "tables.py"), init_globals={"fresh": (episodes, pairs)})
