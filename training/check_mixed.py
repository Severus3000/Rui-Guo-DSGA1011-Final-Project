"""Rebuild the mixed allocation from the two published corpora and verify every decision."""

import csv
import json
from pathlib import Path
import random
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
DOMAINS = {
    "sales": [1, 2, 3, 6, *range(25, 31)],
    "finance": [*range(7, 13), *range(31, 37)],
    "staff_store_approval": [4, 5, 13, 14, 15, 16, 19, *range(37, 43)],
    "reports": [17, 18, 20, 21, 22, 23, 24, *range(43, 49)],
}


def load(arm):
    actions = defaultdict(list)
    with (ROOT.parent / "data" / "expert_actions.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["arm"] == arm:
                actions[r["trajectory"]].append(r)
    rows = defaultdict(list)
    for line in (ROOT / "stage2" / arm / "train.tokens.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[r["trajectory_id"]].append(r)
    tasks = defaultdict(list)
    for name, group in sorted(rows.items()):
        steps = [
            dict(tool=x["tool"], target=int(x["tokens"]), sequence=len(r["input_ids"]))
            for x, r in zip(actions[name], group, strict=True)
        ]
        tasks[name.split("-")[0]].append((name, group, steps))
    return tasks


def stats(group):
    steps = [s for _, _, ss in group for s in ss]
    return (
        sum(s["target"] for s in steps),
        sum(s["target"] for s in steps if s["tool"] == "execute_sql"),
    )


def main():
    full, oec = load("full"), load("oec_matched")
    assert set(full) == set(oec)
    domain = {f"F{i:02}": name for name, ids in DOMAINS.items() for i in ids}
    budgets = {k: (stats(full[k]), stats(oec[k])) for k in full}
    length = {
        k: sum(max(s["sequence"] for s in g[0][2]) for g in (full[k], oec[k])) / 2
        for k in full
    }
    pairs, leftover = [], []
    for name in DOMAINS:
        keys = sorted(
            (k for k in full if domain[k] == name), key=lambda k: (length[k], k)
        )
        pairs.extend(zip(keys[::2], keys[1::2]))
        if len(keys) % 2:
            leftover.append(keys[-1])
    leftover.sort(key=lambda k: (length[k], k))
    pairs.extend(zip(leftover[::2], leftover[1::2]))
    assert len(pairs) == 21 and len({k for p in pairs for k in p}) == 42
    target, sql_target = stats([x for g in full.values() for x in g])
    rng = random.Random(42)
    best = None
    for _ in range(8192):
        chosen = {p[rng.randrange(2)] for p in pairs}
        if sum(len(oec[k]) - 1 for k in chosen) != 5:
            continue
        total, sql = map(sum, zip(*(budgets[k][int(k in chosen)] for k in full)))
        expert_suffix = sum(budgets[k][1][0] for k in chosen)
        if (
            abs(total - target) > 0.01 * target
            or not 0.47 <= expert_suffix / total <= 0.53
        ):
            continue
        score = (abs(sql - sql_target), abs(total - target))
        if best is None or score < best[0]:
            best = score, chosen
    if best is None:
        raise RuntimeError(
            "No allocation met prespecified coverage and supervision constraints"
        )
    chosen = best[1]
    mixed = {k: oec[k] if k in chosen else full[k] for k in sorted(full)}
    rows = [r for g in mixed.values() for _, rs, _ in g for r in rs]

    actual = [
        json.loads(line)
        for line in (ROOT / "stage2/mixed/train.tokens.jsonl").read_text().splitlines()
    ]
    assert rows == actual
    print("Verified the mixed allocation and all", len(rows), "training decisions.")


if __name__ == "__main__":
    main()
