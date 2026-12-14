"""Generate development or test episodes with a published adapter and score them on MySQL."""

import argparse
import csv
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import eval_core as core
import harness
from runtime import database

HERE = Path(__file__).resolve().parent


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Hash mismatch: {path}")


@contextmanager
def server(base, output):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with (output / "server.log").open("w") as log:
        proc = subprocess.Popen(
            [
                str(Path(sys.executable).parent / "mlx_lm.server"),
                "--model",
                str(base),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            stdout=log,
            stderr=log,
        )
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"MLX server exited. See {log.name}")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("MLX server startup")
            yield port
        finally:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def save_comparison(out, cards, rows, reference):
    comparison = []
    for card in cards:
        key = card["id"]
        if key in rows:
            row, old = rows[key], reference[key]
            comparison.append(
                dict(
                    id=key,
                    start=card["start"],
                    status=row["status"],
                    original=old["status"],
                    same_sql=row["sql"] == old["sql"] if "sql" in old else None,
                    same_states=row["states"] == old["states"]
                    if "states" in old
                    else None,
                    calls=row["calls"],
                )
            )
    core.write(out / "comparison.json", comparison)


def run(args, cards, reference, identity, hashes):
    starts = core.read(HERE / "starts.json") if args.correct else {}
    out = args.out
    ids = [card["id"] for card in cards]
    inputs = {k: v for k, v in hashes.items() if k not in {"evaluate.py", "README.md"}}
    manifest = dict(identity=identity, questions=ids, inputs=inputs)
    manifest_path = out / "run.json"
    folders = sorted(out.glob("[DT][0-9][0-9]"))
    if manifest_path.exists():
        if core.read(manifest_path) != manifest:
            raise ValueError(
                "Output belongs to a different checkpoint, seed, question set or evaluation bundle."
            )
    elif args.resume:
        if (
            not folders
            or folders[0].name != ids[0]
            or not any((f / "identity.json").exists() for f in folders)
        ):
            raise ValueError(
                "Cannot identify the original run. Use a new output directory."
            )
    rows = {}
    for folder in folders:
        key = folder.name
        marker = folder / "identity.json"
        if key not in ids or (marker.exists() and core.read(marker) != identity):
            raise ValueError(f"Run settings do not match {folder}")
        if (folder / "result.json").exists():
            row = core.read(folder / "result.json")
            if (
                not marker.is_file()
                or row["id"] != key
                or row["status"] not in ("pass", "fail")
                or not (folder / "trace.json").is_file()
            ):
                raise ValueError(f"Inconsistent completed question: {folder}")
            rows[key] = row
    if not manifest_path.exists():
        core.write(manifest_path, manifest)
    if len(rows) == len(cards):
        save_comparison(out, cards, rows, reference)
        return

    # Each attempt gets a fresh SQL fixture, server log and model requests.
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=out))
    for folder in folders:
        if folder.name not in rows:
            folder.rename(attempt / ("previous-" + folder.name))
    if args.resume:
        save_comparison(out, cards, rows, reference)
    assets = HERE / ("bank" if args.split == "test" else "dev")
    worlds = core.read(assets / "worlds-private.json")

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    budget = core.TokenBudget(args.base)
    with (
        database(worlds, attempt / "mysql") as (db, execution),
        server(args.base, attempt) as port,
    ):
        transport = core.http_backend(port, str(args.base))
        adapter = args.adapter or HERE / "adapters" / args.arm

        def backend(request):
            return transport(dict(request, adapters=str(adapter)))

        for card in cards:
            k = card["id"]
            if k in rows:
                continue
            episode = core.episode(
                card,
                execution(),
                assets=assets,
                correct=starts.get(k),
            )
            row = core.run_one(
                card,
                episode,
                db,
                budget,
                backend,
                args.out / k,
                identity,
                assets=assets,
            )
            rows[k] = row
            save_comparison(out, cards, rows, reference)
            print(k, row["status"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--arm",
        choices=("stage1", "full", "oec_matched", "mixed"),
        default="oec_matched",
    )
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument(
        "--seed", type=int, choices=range(73000, 163001, 10000), default=73000
    )
    parser.add_argument(
        "--all", action="store_true", help="Run all questions in this split"
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        help="Evaluate a converted MLX adapter against the selected reference arm",
    )
    parser.add_argument(
        "--correct",
        action="store_true",
        help="Run all paired correct starts in this split",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted run in the same output directory",
    )
    args = parser.parse_args()
    if args.correct and (args.arm == "stage1" or args.all):
        parser.error("--correct runs its own subset for the three main models.")
    if args.arm == "stage1" and (args.split != "test" or args.seed > 93000):
        parser.error(
            "The auxiliary stage1 baseline has references for test seeds 73000, 83000 and 93000 only."
        )
    hashes = core.read(HERE / "hashes.json")
    for name, h in hashes.items():
        check(HERE / name, h)
    args.base = args.base.resolve()
    for name, h in core.read(HERE / "base.json")["files"].items():
        check(args.base / name, h)
    if not args.resume:
        args.out.mkdir(parents=True, exist_ok=False)
    core.CONFIG["seed_base"] = args.seed
    test = args.split == "test"
    assets = HERE / ("bank" if test else "dev")
    harness.PUBLIC = assets / "public"
    cards = core.read(assets / ("cards28.json" if test else "cards35.json"))
    if args.correct:
        starts = core.read(HERE / "starts.json")
        cards = [c for c in cards if c["id"] in starts]
        if len(cards) != (4 if test else 5):
            raise ValueError("Incomplete paired split")
    elif not args.all:
        ids = ("T04", "T21") if test else ("D01", "D31")
        cards = [c for c in cards if c["id"] in ids]
    reference = {
        r["id"]: r
        for r in core.read(HERE / "reference.json")
        if r["split"] == args.split and r["arm"] == args.arm and r["seed"] == args.seed
    }
    identity = dict(
        split=args.split,
        arm=args.arm,
        seed=args.seed,
        config=core.CONFIG,
        purpose="independent_rerun",
    )
    if args.correct:
        with (HERE.parent / "data/A540.csv").open() as f:
            reference = {
                r["task"]: dict(status="pass" if r["pass3"] == "1" else "fail")
                for r in csv.DictReader(f)
                if r["condition"] == "C"
                and r["split"] == args.split
                and r["arm"] == args.arm
                and int(r["seed"]) == args.seed
            }
        identity["purpose"] = "paired_correct"
        if set(reference) != {c["id"] for c in cards}:
            raise ValueError("Missing paired records")
    if args.adapter:
        args.adapter = args.adapter.resolve()
        identity["adapter"] = {
            n: hashlib.sha256((args.adapter / n).read_bytes()).hexdigest()
            for n in ("adapter_config.json", "adapters.safetensors")
        }
    # Advisory lock on the directory is released by the OS on interruption.
    fd = os.open(args.out, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                "Another evaluator is using this output directory."
            ) from None
        run(args, cards, reference, identity, hashes)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
