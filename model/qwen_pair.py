"""Run one bounded sequence of model calls and tool observations."""


def play(episode, budget, complete, seed, *, model, config, sql_errors=()):
    spent_in = spent_out = 0
    events = []
    reason = "call_limit"
    for step in range(episode.remaining["calls"]):
        request = episode.request()
        prompt = budget.prompt(**request)
        limit = min(
            config["per_output"],
            config["context"] - prompt,
            config["total_output"] - spent_out,
        )
        if prompt + spent_in > config["total_input"] or limit <= 0:
            reason = (
                "input_budget"
                if prompt + spent_in > config["total_input"]
                else "context_limit"
                if prompt >= config["context"]
                else "output_budget"
            )
            break
        request.update(
            model=model,
            max_tokens=limit,
            temperature=config["temperature"],
            top_p=config["top_p"],
            top_k=config["top_k"],
            seed=seed + step,
            stream=False,
            chat_template_kwargs={"enable_thinking": False},
        )
        event = {"request": request, "input_tokens": prompt}
        events.append(event)
        spent_in += prompt
        response = complete(request)  # Transport/infra failures abort the comparison.
        event["response"] = response
        try:
            (choice,) = response["choices"]
            msg = choice["message"]
            usage = response.get("usage") or {}
            actual_in = usage.get("prompt_tokens", prompt)
            output = usage.get("completion_tokens")
            if output is None:
                output = budget.output(msg)
            if any(type(x) is not int or x < 0 for x in (actual_in, output)):
                raise ValueError("invalid token usage")
            spent_in += max(0, actual_in - prompt)
            event.update(input_tokens=max(prompt, actual_in), output_tokens=output)
            spent_out += output
            if (
                spent_in > config["total_input"]
                or max(prompt, actual_in) + output > config["context"]
                or output > limit
            ):
                reason = (
                    "input_budget"
                    if spent_in > config["total_input"]
                    else "context_limit"
                    if max(prompt, actual_in) + output > config["context"]
                    else "output_budget"
                )
                break
            if choice["finish_reason"] == "length":
                reason = "generation_length"
                break
            if choice["finish_reason"] not in ("stop", "tool_calls"):
                raise ValueError("unexpected provider finish")
            (call,) = msg["tool_calls"]
            if (
                msg.get("reasoning_content")
                or msg["role"] != "assistant"
                or call["type"] != "function"
                or not isinstance(call["id"], str)
                or not call["id"]
            ):
                raise ValueError("invalid tool call")
            name = call["function"]["name"]
            if name not in {t["function"]["name"] for t in request["tools"]}:
                raise ValueError("tool unavailable")
            if name in episode.remaining and not episode.remaining[name]:
                reason = name + "_limit"
                break
            event["observation"] = episode.apply(msg)
        except sql_errors as err:
            reason = "sql_limit" if type(err).__name__ == "SQLLimit" else "sql_rejected"
            event["detail"] = str(err)
            break
        except (ValueError, KeyError, TypeError, IndexError) as err:
            reason = "protocol_error"
            event["detail"] = str(err)
            break
        if episode.submission:
            reason = "submitted"
            break
    return {
        "termination": reason,
        "calls": len(events),
        "input_tokens": spent_in,
        "output_tokens": spent_out,
        "events": events,
    }
