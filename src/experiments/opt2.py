def precision(name):
    import torch

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[name]
    return (
        torch.autocast("cuda", dtype=dtype, enabled=name != "fp32"),
        torch.amp.GradScaler("cuda", enabled=name == "fp16"),
    )
