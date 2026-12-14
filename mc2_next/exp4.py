"""Wie stark verändert die Beobachtung einen Forward Pass?
Vergleiche denselben GPU-Forward in vier Modi. Prüfe zusätzlich TorchLens auf CPU und GPU.
Trenne Hostzeiten von Gerätezeiten. Halte die Speicherung von Aktivierungen fest.
"""
from contextlib import nullcontext
MODES=("baseline","basic","shapes_stacks","torchlens")

def profiler(mode,device):
    if mode=="baseline": return nullcontext()
    if mode=="torchlens":
        raise NotImplementedError("TODO: TorchLens-Capture um den Forward legen, Version und Aktivierungen dokumentieren.")
    from torch.profiler import profile,ProfilerActivity as A
    if mode not in MODES: raise ValueError(mode)
    details=mode=="shapes_stacks"
    return profile(activities=[A.CPU]+([A.CUDA] if device=="cuda" else []),
                   record_shapes=details,with_stack=details)

def overhead_pct(seconds,baseline):
    return 100*(seconds/baseline-1)

# TODO: run mit festen Inputs, identischem Gradientenmodus und Warm-up.
# Gleiche Messgrenzen je Modus wählen. Rendering und Export ausserhalb messen.
# Graph, Formen und Timingfelder mit Torchview und dem nativen Profiler vergleichen.
