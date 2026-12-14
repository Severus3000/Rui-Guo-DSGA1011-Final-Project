"""Compare every archived supervised token count with its reconstructed batch."""

import csv
import math
from pathlib import Path

root = Path(__file__).resolve().parent
from stage1.train import inputs
from stage2.worker import ARMS, dataset


def main():
    if not __debug__:
        raise SystemExit("Remove -O to enable checks.")
    _, steps = inputs()
    counts = {"stage1": [s["supervised_tokens"] for s in steps]}
    for arm in ARMS:
        _, batches = dataset(arm)
        counts[arm] = [sum(s["supervised_tokens"] for s in batch) for batch in batches]
    with (root.parent / "data/updates.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == sum(map(len, counts.values()))
    for arm, tokens in counts.items():
        group = [r for r in rows if r["run"] == arm]
        assert [(int(r["step"]), int(r["supervised_tokens"])) for r in group] == list(
            enumerate(tokens, 1)
        )
        for row in group:
            for name in ["loss", "grad_norm"]:
                value = float(row[name])
                assert math.isfinite(value) and value > 0
        print(arm, len(group), "updates match the batch schedule")


if __name__ == "__main__":
    main()
