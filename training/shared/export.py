"""Build labels for one approved expert action."""

import json, hashlib


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def export_decision(tokenizer, record, split_registry):
    required = {
        "trajectory_id",
        "family_id",
        "split",
        "messages",
        "tools",
        "target_index",
        "approved_target_indices",
        "review_passed",
    }
    if set(record) != required:
        raise ValueError(
            "unexpected/missing fields; evaluator metadata must stay outside model input"
        )
    if record["split"] != "train" or split_registry.get(record["family_id"]) != "train":
        raise ValueError("split isolation failed")
    i = record["target_index"]
    if not record["review_passed"] or i not in record["approved_target_indices"]:
        raise ValueError("unreviewed/error-prefix target")
    messages = record["messages"]
    if not 0 < i < len(messages) or messages[i].get("role") != "assistant":
        raise ValueError("target must be an assistant turn with history")
    allowed = {"role", "content", "tool_calls", "tool_call_id", "name"}
    for msg in messages[: i + 1]:
        if set(msg) - allowed or msg.get("role") not in {
            "system",
            "user",
            "assistant",
            "tool",
        }:
            raise ValueError("message metadata/role not allowed")
    kwargs = dict(
        tools=record["tools"], tokenize=True, return_dict=False, enable_thinking=False
    )
    prefix = tokenizer.apply_chat_template(
        messages[:i], add_generation_prompt=True, **kwargs
    )
    full = tokenizer.apply_chat_template(
        messages[: i + 1], add_generation_prompt=False, **kwargs
    )
    if full[: len(prefix)] != prefix:
        raise ValueError("chat-template prefix drift; do not guess a mask")
    if len(full) > 16384 or len(full) <= len(prefix):
        raise ValueError("length limit/empty target")
    labels = [-100] * len(prefix) + full[len(prefix) :]
    # Labels are unshifted; causal loss shifts labels[1:] against logits[:-1].
    supervised = sum(x != -100 for x in labels[1:])
    if supervised == 0:
        raise ValueError("no predicted labels")
    return {
        "trajectory_id": record["trajectory_id"],
        "family_id": record["family_id"],
        "target_index": i,
        "input_ids": full,
        "labels": labels,
        "attention_mask": [1] * len(full),
        "supervised_tokens": supervised,
        "visible_input_sha256": digest(
            {"messages": messages[:i], "tools": record["tools"]}
        ),
        "token_sha256": digest(full),
    }
