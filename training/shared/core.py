"""Pure schedule/data/checkpoint contracts. No model loading at import."""

import hashlib, json, random
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def key(row):
    return f"{row['trajectory_id']}:{row['target_index']}"


def validate_rows(rows, max_length):
    seen = set()
    for r in rows:
        k = key(r)
        if k in seen:
            raise ValueError("duplicate decision")
        seen.add(k)
        ids = r["input_ids"]
        labels = r["labels"]
        mask = r["attention_mask"]
        if not 1 < len(ids) <= max_length or not len(ids) == len(labels) == len(mask):
            raise ValueError("length")
        if any(x != 1 for x in mask):
            raise ValueError("stored padding forbidden")
        starts = [i for i, x in enumerate(labels) if x != -100]
        if not starts or starts[0] < 1 or starts != list(range(starts[0], len(ids))):
            raise ValueError("non suffix mask")
        if (
            labels[starts[0] :] != ids[starts[0] :]
            or len(starts) != r["supervised_tokens"]
        ):
            raise ValueError("labels")
        if 248046 not in labels:
            raise ValueError("missing assistant end")
        if any(not isinstance(x, int) or x < 0 or x >= 248320 for x in ids):
            raise ValueError("vocabulary")
    return {key(r): r for r in rows}


def schedule(rows, cfg):
    result = []
    for epoch in range(cfg["epochs"]):
        order = list(range(len(rows)))
        random.Random(cfg["seed"] + epoch).shuffle(order)
        for start in range(0, len(order), cfg["accumulation"]):
            selected = [rows[i] for i in order[start : start + cfg["accumulation"]]]
            result.append(
                {
                    "update": len(result) + 1,
                    "epoch": epoch + 1,
                    "decisions": [key(r) for r in selected],
                    "supervised_tokens": sum(r["supervised_tokens"] for r in selected),
                    "weights": [r["loss_weight"] for r in selected],
                    "weighted_target_mass": sum(
                        r["supervised_tokens"] * r["loss_weight"] for r in selected
                    ),
                    "compute_tokens": sum(len(r["input_ids"]) for r in selected),
                    "epoch_end": start + cfg["accumulation"] >= len(order),
                }
            )
    return result
