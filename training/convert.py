"""Convert the project's rank-16 Qwen PEFT adapter into an unmerged MLX adapter."""

from pathlib import Path
import argparse
import json
import hashlib
from safetensors import safe_open
from safetensors.numpy import save_file
import numpy as np

ROOT = Path(__file__).resolve().parent


def convert(src, out):
    cfg = json.loads((src / "adapter_config.json").read_text())
    if (cfg["base_model_name_or_path"], cfg["r"], cfg["lora_alpha"], cfg["bias"]) != (
        "Qwen/Qwen3.5-9B",
        16,
        32,
        "none",
    ) or any(
        cfg.get(k)
        for k in (
            "use_dora",
            "use_rslora",
            "fan_in_fan_out",
            "modules_to_save",
            "alpha_pattern",
            "rank_pattern",
            "lora_bias",
        )
    ):
        raise ValueError("Incompatible LoRA settings")
    modules = json.loads((ROOT / "shared/lora-modules.json").read_text())["modules"]
    source = src / "adapter_model.safetensors"
    tensors = {}
    keys = []
    with safe_open(source, framework="np") as weights:
        unused = set(weights.keys())
        for m in modules:
            name = m["name"]
            if not name.startswith("model.language_model."):
                raise ValueError(name)
            key = "language_model.model." + name.removeprefix("model.language_model.")
            keys.append(key)
            for letter, shape in [
                ("A", (16, m["in_features"])),
                ("B", (m["out_features"], 16)),
            ]:
                original = f"base_model.model.{name}.lora_{letter}.weight"
                unused.remove(original)
                w = weights.get_tensor(original)
                if (
                    w.shape != shape
                    or w.dtype != np.float32
                    or not np.isfinite(w).all()
                ):
                    raise ValueError(original)
                tensors[key + ".lora_" + letter.lower()] = np.ascontiguousarray(w.T)
        if unused:
            raise ValueError("Unexpected tensors")
    out.mkdir(parents=True, exist_ok=False)
    save_file(tensors, str(out / "adapters.safetensors"))
    config = dict(
        fine_tune_type="lora",
        num_layers=-1,
        lora_parameters=dict(rank=16, scale=2, dropout=0.0, keys=sorted(keys)),
    )
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        len(keys),
        "modules converted from",
        hashlib.sha256(source.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    convert(a.source, a.output)
