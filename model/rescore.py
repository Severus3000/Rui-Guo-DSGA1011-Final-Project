"""Grade archived SQL on the three synthetic databases without loading a model."""

import argparse
from types import SimpleNamespace
from evaluate import HERE, check, core, database, harness


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["test", "dev"], default="test")
    p.add_argument(
        "--all",
        action="store_true",
        help="Rescore all three models and ten seeds in this split",
    )
    a = p.parse_args()
    assets = HERE / ("dev" if a.split == "dev" else "bank")
    for name, digest in core.read(HERE / "hashes.json").items():
        if not name.startswith("adapters/"):
            check(HERE / name, digest)
    harness.PUBLIC = assets / "public"
    worlds = core.read(assets / "worlds-private.json")
    starts = core.read(HERE / "starts.json")
    cards = core.read(assets / ("cards35.json" if a.split == "dev" else "cards28.json"))
    tasks = {c["id"]: c for c in cards}
    examples = {"dev": ["D01", "D31"], "test": ["T04", "T21"]}[a.split]
    records = [
        r
        for r in core.read(HERE / "reference.json")
        if r["split"] == a.split
        and r["arm"] != "stage1"
        and (
            a.all
            or (
                r["id"] in examples and r["arm"] == "oec_matched" and r["seed"] == 73000
            )
        )
    ]
    if len(records) != (len(tasks) * 30 if a.all else 2):
        raise ValueError("Unexpected record count")
    with database(worlds) as (db, execution):
        for key in sorted(set(tasks) & set(starts)):
            ep = core.episode(
                tasks[key],
                execution(),
                assets,
                starts[key],
            )
            for field, expected in [("wrong_sql", "fail"), ("correct_sql", "pass")]:
                if (
                    grade(tasks[key], starts[key][field], db, assets)["status"]
                    != expected
                ):
                    raise ValueError((key, field))
            print(key, "paired prompts and SQL verified")
        cache = {}
        for r in records:
            k = (r["id"], r["sql"])
            if k not in cache:
                cache[k] = grade(tasks[k[0]], k[1], db, assets)
            result = cache[k]
            if any(result[field] != r[field] for field in ("status", "states")):
                raise ValueError((r["id"], r["arm"], r["seed"], result, r["states"]))
        print(len(records), "archived outcomes match the new grades")


def grade(card, sql, db, assets):
    ep = SimpleNamespace(submission=bool(sql), submitted_attempt={"sql": sql})
    return core.grade(card, ep, db, assets)


if __name__ == "__main__":
    main()
