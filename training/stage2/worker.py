"""One pass per corpus with an identical update count and common stage-one adapter."""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.core import sha, read, write, validate_rows

HERE = Path(__file__).resolve().parent
ARMS = ("full", "oec_matched", "mixed")
UPDATES = 14


def dataset(arm):
    cfg = read(HERE / arm / "data-config.json")
    path = HERE / arm / "train.tokens.jsonl"
    assert sha(path) == cfg["sha256"]
    rows = list(
        validate_rows(
            [json.loads(line) for line in path.read_text().splitlines()], 8192
        ).values()
    )
    random.Random(cfg["seed"]).shuffle(rows)
    for row in rows:
        row["loss_weight"] = 1
    assert (
        len(rows) == cfg["decisions"]
        and sum(r["supervised_tokens"] for r in rows) == cfg["supervised_tokens"]
    )
    return cfg, [
        rows[i * len(rows) // UPDATES : (i + 1) * len(rows) // UPDATES]
        for i in range(UPDATES)
    ]


def check(parent, fresh=False):
    if fresh:
        # A new run can differ numerically. Accept only a complete epoch-one checkpoint.
        d = parent.parent
        assert parent.name == "adapter"
        assert (
            sha(d / "checksums.json") == read(d / "COMPLETE.json")["checksums_sha256"]
        )
        checks = read(d / "checksums.json")
        for name in [
            "identity.json",
            "adapter/adapter_config.json",
            "adapter/adapter_model.safetensors",
        ]:
            assert sha(d / name) == checks[name]
        identity = read(d / "identity.json")
        config = HERE.parent / "stage1/data-config.json"
        cfg = read(config)
        assert identity["config_sha256"] == sha(config)
        assert identity["completed_updates"] == cfg["checkpoint_updates"][0]
        assert (
            identity["data"] == cfg["sha256"]
            and identity["revision"] == cfg["revision"]
        )
        assert identity["model"] == cfg["model"] and identity["seed"] == cfg["seed"]

    for name, digest in read(HERE / "bundle-manifest.json").items():
        assert sha(HERE.parent / name) == digest, name
    for arm in ARMS:
        cfg, batches = dataset(arm)
        assert all(batches) and cfg["checkpoint_updates"] == [len(batches)]
        if fresh:
            continue
        assert sha(parent / "adapter_model.safetensors") == cfg["parent_weights"]
        assert sha(parent / "adapter_config.json") == cfg["parent_config"]


def run(arm, parent, cache, out, smoke):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from routes import native_construction, bind_fused
    from shared.training import (
        accumulate,
        save_checkpoint,
        restore_checkpoint,
        summed_loss,
    )

    cfg, batches = dataset(arm)
    assert torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name()
    out.mkdir(exist_ok=False, parents=True)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    with native_construction(hf):
        base = hf.Qwen3_5ForConditionalGeneration.from_pretrained(
            cfg["model"],
            revision=cfg["revision"],
            cache_dir=str(cache),
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda")
    model = PeftModel.from_pretrained(base, str(parent), is_trainable=True)
    saved = load_file(str(parent / "adapter_model.safetensors"))
    initial = get_peft_model_state_dict(model)
    assert initial.keys() == saved.keys() and all(
        torch.equal(initial[k].detach().cpu(), saved[k]) for k in saved
    )
    del initial
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    bind_fused(
        model,
        hf,
        chunk_gated_delta_rule,
        lambda *a, **kw: None,
        None,
        max_calls=6 if smoke else 2 * cfg["decisions"],
        max_length=8192,
    )
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    assert all(
        "lora_" in n and p.dtype == torch.float32
        for n, p in model.named_parameters()
        if p.requires_grad
    )
    assert len(params) == len(saved)
    opt = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0.0)
    ident = {k: cfg[k] for k in ("model", "revision", "seed", "parent_weights")}
    ident["parent_weights"] = sha(parent / "adapter_model.safetensors")
    ident.update(
        data=cfg["sha256"], config_sha256=sha(HERE / arm / "data-config.json"), arm=arm
    )
    if smoke:
        row = max(
            (r for group in batches for r in group), key=lambda x: len(x["labels"])
        )
        probe = min(
            (r for group in batches for r in group), key=lambda r: len(r["labels"])
        )
        batches = [[row]]
        assert model.is_gradient_checkpointing
        print(
            dict(
                mask_probe=len(probe["labels"]),
                input_tokens=len(row["labels"]),
                supervised_tokens=row["supervised_tokens"],
            ),
            flush=True,
        )
        peaks = {}

        def phase(name):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            print(dict(starting=name), flush=True)

        def record(name):
            torch.cuda.synchronize()
            peaks[name] = torch.cuda.max_memory_allocated()
            print(dict(finished=name, peak_bytes=peaks[name]), flush=True)

        phase("mask_probe")
        model.eval()
        with torch.enable_grad():
            ids = torch.tensor([probe["input_ids"]], device="cuda")
            labels = torch.tensor(probe["labels"][1:], device="cuda")
            logits = (
                model(
                    input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
                )
                .logits[0, :-1]
                .detach()
                .float()
            )
            reference = torch.nn.functional.cross_entropy(
                logits, labels, ignore_index=-100, reduction="sum"
            )
            del logits
            selected = summed_loss(model, probe, "cuda").detach()
            torch.testing.assert_close(reference, selected, rtol=1e-4, atol=1e-3)
        record("mask_probe")
    model.train()
    for step, batch in enumerate(batches, 1):
        if smoke:
            model.zero_grad(set_to_none=True)
            phase("forward")
            objective = summed_loss(model, row, "cuda") / row["supervised_tokens"]
            record("forward")
            phase("backward")
            objective.backward()
            loss = objective.detach().item()
            assert all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in params
            )
            record("backward")
            phase("optimizer")
        else:
            loss = accumulate(model, batch, "cuda")
        norm = torch.nn.utils.clip_grad_norm_(
            params, 1.0, error_if_nonfinite=True
        ).item()
        assert norm > 0
        opt.step()
        if smoke:
            record("optimizer")
        opt.zero_grad(set_to_none=True)
        print(
            json.dumps(
                dict(
                    arm=arm,
                    step=step,
                    loss=loss,
                    grad_norm=norm,
                    targets=sum(r["supervised_tokens"] for r in batch),
                )
            ),
            flush=True,
        )
    assert any(
        not torch.equal(v.detach().cpu(), saved[k])
        for k, v in get_peft_model_state_dict(model).items()
    )
    ck = save_checkpoint(model, opt, out / "epoch-1", ident, len(batches))
    if smoke:

        def prediction():
            with torch.enable_grad():
                return (
                    model(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        use_cache=False,
                        logits_to_keep=1,
                    )
                    .logits.detach()
                    .cpu()
                )

        model.eval()
        expected = prediction()
        with torch.no_grad():
            for p in params:
                p.zero_()
        assert restore_checkpoint(model, opt, ck, ident) == 1
        assert torch.equal(expected, prediction())
        write(
            out / "smoke-passed.json",
            dict(
                length=len(row["labels"]),
                real_length=len(row["labels"]),
                target_count=row["supervised_tokens"],
                mask_ce=float(reference),
                selected_ce=float(selected),
                exact_reload_logits=True,
                phase_peak_bytes=peaks,
                peak_allocated_bytes=max(peaks.values()),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            ),
        )
    write(
        out / "completed.json",
        dict(arm=arm, updates=len(batches), smoke=smoke, identity=ident),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("check", "smoke", *ARMS))
    p.add_argument("parent", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--fresh-parent",
        action="store_true",
        help="Use a new, verified first-epoch training checkpoint",
    )
    a = p.parse_args()
    if not __debug__:
        p.error("Run without Python optimization flags")
    if a.mode != "check" and not (a.cache and a.out):
        p.error("Training needs --cache and --out")
    check(a.parent, a.fresh_parent)
    print("Stage 2 inputs verified for all three arms. Each uses 14 updates.")
    if a.mode != "check":
        run(
            ARMS[0] if a.mode == "smoke" else a.mode,
            a.parent,
            a.cache,
            a.out,
            a.mode == "smoke",
        )
