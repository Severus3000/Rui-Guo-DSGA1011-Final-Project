"""Install only the pinned datasets and weights. Keep the source tree intact."""

from pathlib import Path
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
ZIP_SHA = "26a3f98f0bc2450e5ccc53e4649ef9c855271a83befe9c6e1498e32761653ab1"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def install(path):
    if digest(path) != ZIP_SHA:
        raise ValueError("Use the original Rui-Guo-NLP-Experiment-Assets.zip from the README.")
    assets = json.loads((ROOT / "assets.json").read_text())
    with (
        zipfile.ZipFile(path) as archive,
        tempfile.TemporaryDirectory(dir=ROOT) as staging,
    ):
        if sorted(archive.namelist()) != sorted(assets):
            raise ValueError("Unexpected files in the asset archive.")
        for name, expected in assets.items():
            dest = ROOT / name
            if not dest.resolve().is_relative_to(ROOT) or dest.is_symlink():
                raise ValueError(name)
            if dest.exists():
                if digest(dest) != expected:
                    raise ValueError(
                        f"Refusing to overwrite {name}. Use a clean checkout."
                    )
                continue
            temp = Path(staging) / name
            temp.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as src, temp.open("wb") as out:
                shutil.copyfileobj(src, out)
            if digest(temp) != expected:
                raise ValueError(name)
        for name in assets:
            temp = Path(staging) / name
            if temp.exists():
                (ROOT / name).parent.mkdir(parents=True, exist_ok=True)
                temp.rename(ROOT / name)
    print(f"Verified {len(assets)} assets. Source files unchanged.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zip", type=Path)
    install(p.parse_args().zip)
