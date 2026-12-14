def variant(model, use_compile):
    import torch

    return torch.compile(model) if use_compile else model


def compare(reference, candidate, *, rtol, atol):
    import torch

    if reference.keys() != candidate.keys():
        raise ValueError("Tensor names do not match.")
    for name, tensor in reference.items():
        if tensor is None or candidate[name] is None:
            raise ValueError(name)
        torch.testing.assert_close(candidate[name], tensor, rtol=rtol, atol=atol)
