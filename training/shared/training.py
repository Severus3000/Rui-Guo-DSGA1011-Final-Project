"""Shared CPU-testable loss, accumulation and unmerged checkpoint operations."""

import random, os
from pathlib import Path
import torch
from .core import sha, read, write


def summed_loss(model, row, device):
    ids = torch.tensor([row["input_ids"]], device=device)
    labels = torch.tensor(row["labels"], device=device)
    target = torch.nonzero(labels[1:] != -100, as_tuple=False).flatten() + 1
    # Position t-1 predicts label t; full transformer context, full vocabulary CE.
    logits = model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=False,
        logits_to_keep=target - 1,
    ).logits
    if logits.shape[1] != len(target):
        raise RuntimeError("selected logits shape mismatch")
    loss = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), labels[target], reduction="sum"
    )
    if not torch.isfinite(loss):
        raise RuntimeError("nonfinite loss")
    return loss


def accumulate(model, rows, device, guard=lambda: None):
    model.zero_grad(set_to_none=True)
    denominator = sum(r["supervised_tokens"] for r in rows)
    if denominator <= 0:
        raise ValueError("empty supervision")
    total = 0.0
    for row in rows:
        guard()
        loss = summed_loss(model, row, device)
        weight = row["loss_weight"]
        if weight not in (0.5, 1):
            raise ValueError("invalid loss weight")
        (loss * weight / denominator).backward()
        total += float(loss.detach()) * weight
        del loss
        guard()
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any(
        p.grad is None or not torch.isfinite(p.grad).all() for p in params
    ):
        raise RuntimeError("missing/nonfinite gradients")
    return total / denominator


def cpu_tree(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().clone()
    if isinstance(x, dict):
        return {k: cpu_tree(v) for k, v in x.items()}
    if isinstance(x, list):
        return [cpu_tree(v) for v in x]
    if isinstance(x, tuple):
        return tuple(cpu_tree(v) for v in x)
    return x


def tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(
            a.detach().cpu(), b.detach().cpu()
        )
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(tree_equal(a[k], b[k]) for k in a)
        )
    if isinstance(a, (tuple, list)):
        return (
            type(a) == type(b)
            and len(a) == len(b)
            and all(tree_equal(x, y) for x, y in zip(a, b))
        )
    return a == b


def rng_state():
    return {
        "python": random.getstate(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(x):
    random.setstate(x["python"])
    torch.set_rng_state(x["cpu"])
    if x["cuda"]:
        torch.cuda.set_rng_state_all(x["cuda"])


def save_checkpoint(model, optimizer, dest, identity, step):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(dest / "adapter", safe_serialization=True)
    torch.save(
        {
            "optimizer": cpu_tree(optimizer.state_dict()),
            "rng": rng_state(),
            "completed_updates": step,
        },
        dest / "training-state.pt",
    )
    write(
        dest / "identity.json", {**identity, "completed_updates": step, "merge": False}
    )
    write(
        dest / "checksums.json",
        {str(p.relative_to(dest)): sha(p) for p in dest.rglob("*") if p.is_file()},
    )
    # Flush payload before the commit marker. A killed write remains inadmissible.
    for p in dest.rglob("*"):
        if p.is_file():
            with p.open("rb") as f:
                os.fsync(f.fileno())
    # Commit marker is last; partial checkpoints cannot be resumed/evaluated.
    write(dest / "COMPLETE.json", {"checksums_sha256": sha(dest / "checksums.json")})
    with (dest / "COMPLETE.json").open("rb") as f:
        os.fsync(f.fileno())
    fd = os.open(dest, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return dest


def verify_checkpoint(dest, identity):
    dest = Path(dest)
    if read(dest / "COMPLETE.json")["checksums_sha256"] != sha(dest / "checksums.json"):
        raise ValueError("checkpoint manifest drift")
    checks = read(dest / "checksums.json")
    for name, digest in checks.items():
        p = (dest / name).resolve()
        if not p.is_relative_to(dest.resolve()) or sha(p) != digest:
            raise ValueError("checkpoint drift")
    actual = read(dest / "identity.json")
    if actual.get("merge") is not False or any(
        actual.get(k) != v for k, v in identity.items()
    ):
        raise ValueError("checkpoint identity mismatch")
    return actual


def restore_checkpoint(model, optimizer, dest, identity):
    from peft import set_peft_model_state_dict, get_peft_model_state_dict
    from safetensors.torch import load_file

    dest = Path(dest)
    actual = verify_checkpoint(dest, identity)
    state = load_file(str(dest / "adapter/adapter_model.safetensors"))
    expected = get_peft_model_state_dict(model)
    if set(state) != set(expected) or any(
        state[k].shape != expected[k].shape or not torch.isfinite(state[k]).all()
        for k in state
    ):
        raise ValueError("adapter keys/shape/finite mismatch")
    set_peft_model_state_dict(model, state)
    loaded = get_peft_model_state_dict(model)
    if any(
        not torch.equal(v.cpu(), loaded[k].detach().cpu()) for k, v in state.items()
    ):
        raise ValueError("adapter reload not exact")
    # Only this runner's hash-verified local artifact; never load untrusted pickle.
    training = torch.load(
        dest / "training-state.pt", map_location="cpu", weights_only=True
    )
    if training["completed_updates"] != actual["completed_updates"]:
        raise ValueError("step mismatch")
    optimizer.load_state_dict(training["optimizer"])
    if not tree_equal(cpu_tree(optimizer.state_dict()), training["optimizer"]):
        raise ValueError("optimizer reload not exact")
    restore_rng(training["rng"])
    if not tree_equal(rng_state(), training["rng"]):
        raise ValueError("RNG reload not exact")
    return actual["completed_updates"]
