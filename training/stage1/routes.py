"""Explicit DeltaNet-only intervention; no imports of tensor packages at module import."""

from contextlib import contextmanager


@contextmanager
def native_construction(hf):
    names = (
        "FusedRMSNormGated",
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
    )
    saved = {n: getattr(hf, n) for n in names}
    try:
        for n in names:
            setattr(hf, n, None)
        yield
    finally:
        for n, value in saved.items():
            setattr(hf, n, value)


def has_fused_backward(tensor):
    todo = [tensor.grad_fn]
    seen = set()
    while todo:
        fn = todo.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        if "ChunkGatedDeltaRuleFunctionBackward" in type(fn).__name__:
            return True
        todo.extend(x[0] for x in fn.next_functions)
    return False


def bind_fused(model, hf, fused, log, memory):
    if fused.__module__ != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError("unexpected fused implementation")
    layers = [
        (n, m)
        for n, m in model.named_modules()
        if type(m).__name__ == "Qwen3_5GatedDeltaNet"
    ]
    if len(layers) != 24:
        raise RuntimeError("linear layer count drift")
    calls = {n: 0 for n, _ in layers}
    for name, module in layers:
        if (
            module.causal_conv1d_fn is not None
            or module.chunk_gated_delta_rule is not hf.torch_chunk_gated_delta_rule
            or type(module.norm).__name__ != "Qwen3_5RMSNormGated"
        ):
            raise RuntimeError("non-DeltaNet route changed: " + name)

        def wrap(
            q,
            k,
            v,
            *,
            g,
            beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
            _name=name,
        ):
            if (
                calls[_name] >= 48
                or len(q.shape) != 4
                or q.shape[0] not in (1, 2)
                or not 2 <= q.shape[1] <= 4998
                or tuple(q.shape[2:]) != (32, 128)
                or k.shape != q.shape
                or v.shape != q.shape
                or initial_state is not None
                or output_final_state
                or not use_qk_l2norm_in_kernel
            ):
                raise RuntimeError("unexpected DeltaNet invocation: " + _name)
            if (
                any(str(t.dtype) != "torch.bfloat16" for t in (q, k, v, beta))
                or str(g.dtype) != "torch.float32"
            ):
                raise RuntimeError("DeltaNet dtype drift")
            calls[_name] += 1

            output, state = fused(
                q,
                k,
                v,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
            )
            if state is not None or not has_fused_backward(output):
                raise RuntimeError("fused autograd route not present")

            return output, state

        module.chunk_gated_delta_rule = wrap
    log(
        "routes_bound",
        linear_layers=24,
        delta="fla-core 0.4.1 chunk_gated_delta_rule",
        conv="torch Conv1d",
        norm="Qwen3_5RMSNormGated",
        sdpa="automatic, profiled at runtime",
    )
    return calls


def attach_memory_hooks(model, log, memory):
    handles = []

    def gradient_hook(name, phase):
        def hook(grad):
            log("layer_memory", layer=name, phase=phase, **memory())
            return grad

        return hook

    for name, module in model.named_modules():
        if type(module).__name__ != "Qwen3_5DecoderLayer":
            continue

        def pre(m, args, kwargs, _name=name):
            log("layer_memory", layer=_name, phase="forward_enter", **memory())
            x = args[0] if args else kwargs["hidden_states"]
            if x.requires_grad:
                x.register_hook(gradient_hook(_name, "input_gradient_ready"))

        def post(m, args, output, _name=name):
            log("layer_memory", layer=_name, phase="forward_exit", **memory())
            x = output[0] if isinstance(output, (tuple, list)) else output
            if x.requires_grad:
                x.register_hook(gradient_hook(_name, "output_gradient_ready"))

        handles.append(module.register_forward_pre_hook(pre, with_kwargs=True))
        handles.append(module.register_forward_hook(post))
    if len(handles) != 64:
        raise RuntimeError("expected 32 decoder layers")
    return handles
