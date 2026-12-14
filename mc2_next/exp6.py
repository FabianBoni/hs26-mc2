"""Wann lohnt sich die Kompilierung?
Zwei Batchgrössen aus Experiment 5 jeweils eager und kompiliert testen.
Ersten kompletten Schritt getrennt messen, Cachezustand dokumentieren.
"""
def variant(model,compiled):
    import torch
    return torch.compile(model) if compiled else model

def compare(reference,candidate,*,rtol,atol):
    import torch
    if reference.keys()!=candidate.keys(): raise ValueError("Unterschiedliche Tensoren")
    for name,tensor in reference.items():
        if tensor is None or candidate[name] is None: raise ValueError(name)
        torch.testing.assert_close(candidate[name],tensor,rtol=rtol,atol=atol)

# TODO: Mit reset() zwei identische Modelle laden. Outputs und benannte Gradienten
# vor dem Optimizer-Schritt sammeln. Toleranzen begründen. Pro Form inkl. backward
# aufwärmen. Native Traces, Fusion, Kernelanzahl, Graph Breaks und Recompiles prüfen.
# Wie viele Schritte kompensieren die einmaligen Mehrkosten?
