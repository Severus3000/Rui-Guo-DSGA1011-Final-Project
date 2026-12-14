"""Stage 1 Qwen3.5-9B A100 worker (explicit smoke/train modes); --check is CPU/data-only, never constructs a model."""

import argparse
import gc
import hashlib
import json
import random
import time
import resource
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "data-config.json").read_text())
DATA_HASH = CONFIG["sha256"]
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def inputs():
    manifest = json.loads((HERE / "bundle-manifest.json").read_text())
    for name, digest in manifest.items():
        p = (HERE.parent / name).resolve()
        if (
            not p.is_relative_to(HERE.parent.resolve())
            or hashlib.sha256(p.read_bytes()).hexdigest() != digest
        ):
            raise ValueError("bundle drift: " + name)
    assert CONFIG["revision"] == REV and CONFIG["model"] == "Qwen/Qwen3.5-9B"
    assert CONFIG["microbatch"] == 1 and CONFIG["packing"] is False
    assert (
        CONFIG["scheduler"] == "constant"
        and CONFIG["base_dtype"] == "bfloat16"
        and CONFIG["adapter_dtype"] == "float32"
    )
    assert CONFIG["action_weights"] == dict(read=1, execute_sql=1, finish=1)
    assert CONFIG["loss_normalization"] == "supervised_tokens_per_accumulation_window"
    from shared.core import validate_rows, schedule, sha

    data = HERE / "train.tokens.jsonl"
    if sha(data) != DATA_HASH:
        raise ValueError("Wrong training export")
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    index = validate_rows(rows, CONFIG["max_length"])
    for row in rows:
        row["loss_weight"] = 1
    steps = schedule(
        rows,
        dict(
            epochs=CONFIG["epochs"],
            seed=CONFIG["seed"],
            accumulation=CONFIG["accumulation"],
        ),
    )
    assert len(rows) == CONFIG["decisions"]
    assert len({r["trajectory_id"] for r in rows}) == CONFIG["trajectories"]
    assert sum(r["supervised_tokens"] for r in rows) == CONFIG["supervised_tokens"]
    assert [s["update"] for s in steps if s["epoch_end"]] == CONFIG[
        "checkpoint_updates"
    ]
    return index, steps


def run(out, cache, smoke_only):
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    from peft import LoraConfig, get_peft_model
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from routes import native_construction, bind_fused
    from shared.training import accumulate, restore_checkpoint, save_checkpoint
    from shared.core import write

    if torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("One A100 is required")
    rows, steps = inputs()
    out.mkdir(parents=True, exist_ok=False)
    write(out / "schedule.json", steps)
    modules = json.loads((HERE.parent / "shared/lora-modules.json").read_text())
    identity = dict(
        model="Qwen/Qwen3.5-9B",
        revision=REV,
        data=DATA_HASH,
        seed=CONFIG["seed"],
        config_sha256=hashlib.sha256(
            (HERE / "data-config.json").read_bytes()
        ).hexdigest(),
    )
    targets = [m["name"] for m in modules["modules"]]

    def fresh():
        random.seed(CONFIG["seed"])
        torch.manual_seed(CONFIG["seed"])
        torch.cuda.manual_seed_all(CONFIG["seed"])
        with native_construction(hf):
            base = hf.Qwen3_5ForConditionalGeneration.from_pretrained(
                identity["model"],
                revision=REV,
                cache_dir=str(cache),
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            ).to("cuda")
        model = get_peft_model(
            base,
            LoraConfig(
                r=CONFIG["rank"],
                lora_alpha=CONFIG["alpha"],
                lora_dropout=CONFIG["dropout"],
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=targets,
            ),
        )
        params = [p for p in model.parameters() if p.requires_grad]
        assert (
            len(params) == modules["trainable_tensors"]
            and sum(p.numel() for p in params) == modules["trainable_parameters"]
        )
        assert all(
            p.dtype == torch.float32 and "lora_" in name
            for name, p in model.named_parameters()
            if p.requires_grad
        )
        model.config.use_cache = False
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        calls = bind_fused(
            model, hf, chunk_gated_delta_rule, lambda *args, **kw: None, None
        )
        model.train()
        return (
            model,
            torch.optim.AdamW(
                params, lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"]
            ),
            calls,
        )

    def step(model, opt, calls, entry, path):
        for k in calls:
            calls[k] = 0
        batch = [rows[k] for k in entry["decisions"]]
        loss = accumulate(model, batch, "cuda")
        params = [p for p in model.parameters() if p.requires_grad]
        norm = torch.nn.utils.clip_grad_norm_(
            params, CONFIG["gradient_clip"], error_if_nonfinite=True
        )
        if norm.item() <= 0:
            raise ValueError("Empty gradient")
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        with path.open("a") as log:
            print(
                json.dumps(
                    dict(
                        update=entry["update"],
                        loss=loss,
                        norm=norm.item(),
                        tokens=entry["supervised_tokens"],
                        peak_bytes=torch.cuda.max_memory_allocated(),
                    )
                ),
                file=log,
            )

    def smoke():
        started = time.monotonic()
        model, opt, calls = fresh()
        # Compare sparse target-logit CE to the ordinary full-sequence masked objective.
        row = max(rows.values(), key=lambda r: len(r["input_ids"]))
        ids = torch.tensor([row["input_ids"]], device="cuda")
        labels = torch.tensor([row["labels"]], device="cuda")
        output = model(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
        ).logits
        y = labels[:, 1:].flatten()
        logits = output[:, :-1].reshape(-1, output.shape[-1]).float()
        mask = y != -100
        full = torch.nn.functional.cross_entropy(
            logits, y, ignore_index=-100, reduction="sum"
        )
        sparse = torch.nn.functional.cross_entropy(
            logits[mask], y[mask], reduction="sum"
        )
        torch.testing.assert_close(full, sparse, rtol=1e-5, atol=1e-4)
        mask_result = dict(
            masked_loss=float(full.detach()),
            selected_loss=float(sparse.detach()),
            supervised=int(mask.sum()),
            ignored=int((~mask).sum()),
        )
        del output, logits, full, sparse
        smoke_entry = dict(steps[0], decisions=list(steps[0]["decisions"]))
        longest_key = max(rows, key=lambda k: len(rows[k]["input_ids"]))
        if longest_key not in smoke_entry["decisions"]:
            smoke_entry["decisions"][-1] = longest_key
        smoke_entry["supervised_tokens"] = sum(
            rows[k]["supervised_tokens"] for k in smoke_entry["decisions"]
        )
        write(out / "smoke-batch.json", smoke_entry)
        step(model, opt, calls, smoke_entry, out / "smoke-step.jsonl")
        assert any(
            p.detach().count_nonzero().item()
            for n, p in model.named_parameters()
            if ".lora_B." in n
        )
        ck = save_checkpoint(model, opt, out / "smoke", identity, 1)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.zero_()
        assert restore_checkpoint(model, opt, ck, identity) == 1
        write(
            out / "smoke-passed.json",
            dict(
                **mask_result,
                exact_adapter_reload=True,
                elapsed_seconds=time.monotonic() - started,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                cpu_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trainable_parameters=modules["trainable_parameters"],
                formal_training_started=False,
            ),
        )

    smoke()
    if smoke_only:
        return
    gc.collect()
    torch.cuda.empty_cache()
    model, opt, calls = fresh()
    for entry in steps:
        step(model, opt, calls, entry, out / "updates.jsonl")
        if entry["epoch_end"]:
            ck = save_checkpoint(
                model, opt, out / f"epoch-{entry['epoch']}", identity, entry["update"]
            )
            assert restore_checkpoint(model, opt, ck, identity) == entry["update"]
    write(
        out / "completed.json",
        dict(epochs=CONFIG["epochs"], updates=len(steps), revision=REV, data=DATA_HASH),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--train", action="store_true", help="Run both training epochs")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.check:
        rows, steps = inputs()
        import math

        per_epoch = math.ceil(CONFIG["decisions"] / CONFIG["accumulation"])
        assert CONFIG["checkpoint_updates"] == [
            per_epoch * i for i in range(1, CONFIG["epochs"] + 1)
        ]
        assert CONFIG["max_length"] == 4096
        for epoch in range(1, CONFIG["epochs"] + 1):
            entries = [x for x in steps if x["epoch"] == epoch]
            flat = [k for x in entries for k in x["decisions"]]
            assert len(entries) == per_epoch
            assert len(flat) == len(set(flat)) == CONFIG["decisions"]
            assert (
                sum(x["supervised_tokens"] for x in entries)
                == CONFIG["supervised_tokens"]
            )
        (HERE / "checked-schedule.json").write_text(json.dumps(steps, indent=2) + "\n")
        print(f"{len(rows)} decisions, {len(steps)} updates, 2 checkpoints")
    else:
        if not args.output or not args.cache:
            parser.error("supply output and cache")
        run(args.output, args.cache, args.smoke)
