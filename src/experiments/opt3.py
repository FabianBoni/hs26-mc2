def batches(mode, base, ranks):
    if ranks not in (1, 2, 4) or base < 1:
        raise ValueError("Invalid configuration.")
    if mode == "strong":
        if base % ranks:
            raise ValueError(
                "Global batch size must be divisible by the number of ranks."
            )
        return base // ranks, base
    if mode == "weak":
        return base, base * ranks
    raise ValueError(mode)
