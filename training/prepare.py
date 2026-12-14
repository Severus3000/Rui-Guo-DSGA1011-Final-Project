"""Restore two Spider tool outputs locally and verify the original stage-one export."""

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import urllib.request
import zipfile

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "stage1"
URL = (
    "https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/"
    "4a01bbac6520cd35b216db9e1724e5e1ada60aa4/spider_data.zip"
)
SHA = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"


def restore(path):
    tokenizer = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    output = (DATA / "inputs.template").read_bytes()
    with zipfile.ZipFile(path) as archive:
        for key, spec in json.loads((DATA / "spider.json").read_text()).items():
            name = spec["database"]
            db = archive.read(f"spider_data/database/{name}/{name}.sqlite")
            if hashlib.sha256(db).hexdigest() != spec["sha256"]:
                raise ValueError(f"Unexpected Spider database version: {name}")
            cx = sqlite3.connect(":memory:")
            try:
                cx.deserialize(db)
                cx.execute("PRAGMA query_only = ON")
                rows = cx.execute(spec["query"]).fetchall()
            finally:
                cx.close()
            fragment = " " + json.dumps(rows, ensure_ascii=False) + ","
            ids = tokenizer.encode(fragment, add_special_tokens=False).ids
            output = output.replace(
                f"@{key}@".encode(), ", ".join(map(str, ids)).encode()
            )
    expected = json.loads((DATA / "data-config.json").read_text())["sha256"]
    if hashlib.sha256(output).hexdigest() != expected:
        raise ValueError(
            "Reconstructed training data did not match the original SHA-256."
        )
    target = DATA / "train.tokens.jsonl"
    if target.exists() and target.read_bytes() != output:
        raise FileExistsError("An unrelated training file already exists.")
    if not target.exists():
        target.write_bytes(output)
    print("Stage 1 training inputs verified:", expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--spider", type=Path, help="Path to an existing spider_data.zip")
    src.add_argument(
        "--download",
        action="store_true",
        help="Download the pinned Spider archive (196 MiB)",
    )
    args = parser.parse_args()
    if args.spider:
        restore(args.spider)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spider_data.zip"
            urllib.request.urlretrieve(URL, path)
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != SHA:
                    raise ValueError("Spider download hash mismatch")
            restore(path)
