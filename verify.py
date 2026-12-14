"""Verify the files and archived outcomes. No model, network or dependencies required."""

import csv
import hashlib
import math
import json
import runpy
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
if not __debug__:
    sys.exit("Run without Python optimization flags.")
for line in (root / "SHA256SUMS").read_text().splitlines():
    expected, name = line.split("  ", 1)
    with (root / name).open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        sys.exit(f"Hash mismatch for {name}")


def read(name):
    with (root / "data" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


arms = ("full", "oec_matched", "mixed")
actions, demos = read("expert_actions.csv"), read("B94.csv")
for arm in arms:
    group = [x for x in actions if x["arm"] == arm]
    selection = [
        r
        for r in demos
        if (
            r["mixed"] == "1"
            if arm == "mixed"
            else (r["method"] == "full") == (arm == "full")
        )
    ]
    assert {r["id"] for r in selection} == {x["trajectory"] for x in group}
    for r in selection:
        records = [x for x in group if x["trajectory"] == r["id"]]
        assert sum(int(x["tokens"]) for x in records) == int(r["tokens"])
        assert sum(
            int(x["tokens"]) for x in records if x["tool"] == "execute_sql"
        ) == int(r["execute_sql"])
    if (root / "training/parent").is_dir():
        path = root / "training" / "stage2" / arm / "train.tokens.jsonl"
        samples = [json.loads(s) for s in path.read_text().splitlines()]
        for r in samples:
            assert sum(i != -100 for i in r["labels"]) == r["supervised_tokens"]
        assert Counter((x["trajectory"], int(x["tokens"])) for x in group) == Counter(
            (x["trajectory_id"], x["supervised_tokens"]) for x in samples
        )

updates = read("updates.csv")
assert len(updates) == 272
for name in ("stage1", *arms):
    run = [r for r in updates if r["run"] == name]
    folder = "stage1" if name == "stage1" else "stage2/" + name
    config = json.loads((root / "training" / folder / "data-config.json").read_text())
    assert [int(r["step"]) for r in run] == list(
        range(1, config["checkpoint_updates"][-1] + 1)
    )
    assert (
        sum(int(r["supervised_tokens"]) for r in run)
        == config["supervised_tokens"] * config["epochs"]
    )
    assert all(
        math.isfinite(float(r[k])) and float(r[k]) > 0
        for r in run
        for k in ("loss", "grad_norm")
    )

episodes = read("episodes.csv")
index = {(r["split"], r["question"], r["arm"], int(r["seed"])): r for r in episodes}
keys = {
    (s, f"{s[0].upper()}{i:02}", a, seed)
    for s, n in (("test", 28), ("dev", 35))
    for i in range(1, n + 1)
    for a in arms
    for seed in range(73000, 163001, 10000)
}
assert len(episodes) == 1890 and set(index) == keys
paired = read("A540.csv")
pairs = {
    (r["split"], r["task"], r["arm"], int(r["seed"]), r["condition"]): r for r in paired
}
assert len(pairs) == len(paired) == 540
for k, row in index.items():
    if row["start"] == "semantic":
        wrong = pairs[k + ("W",)]
        assert (wrong["pass3"], wrong["direct"]) == (row["passed"], row["immediate"])
        assert k + ("C",) in pairs

full = (root / "model/reference.json").exists()
path = root / ("model/reference.json" if full else "data/reference.json")
refs = [r for r in json.loads(path.read_text()) if r["arm"] in arms]
results = {(r["split"], r["id"], r["arm"], r["seed"]): r["status"] for r in refs}
assert len(refs) == len(results) == len(index)
assert all(
    results[k] == ("pass" if row["passed"] == "1" else "fail")
    for k, row in index.items()
)

runpy.run_path(str(root / "tables.py"))
print("\nAdditional databases (first three test seeds)")
runpy.run_path(str(root / "audit.py"))
print("\nPaired test outcomes on six states (repaired, preserved)")
for arm in arms:
    print(
        arm,
        *[
            sum(
                int(r["pass6"])
                for r in paired
                if r["split"] == "test" and r["arm"] == arm and r["condition"] == c
            )
            for c in ("W", "C")
        ],
    )
print(
    "OEC candidates failing a check:",
    dict(
        sorted(
            Counter(
                r["prior_shape"]
                for r in demos
                if r["state"] == "fail" and r["method"] != "full"
            ).items()
        )
    ),
)
print("1,890 archived verdicts match. Offline verification passed.")
