def log_due(step, interval=10):
    if interval < 10:
        raise ValueError("The logging interval must be at least 10 steps.")
    return (step + 1) % interval == 0
