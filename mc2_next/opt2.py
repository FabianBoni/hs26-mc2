"""Wie trennst du den Effekt der Präzision vom Effekt des Backends?
Bis zu vier unterstützte Kombinationen bei gleichem Budget vergleichen.
"""
def precision(name):
    import torch
    dtype={"fp32":torch.float32,"fp16":torch.float16,"bf16":torch.bfloat16}[name]
    return (torch.autocast("cuda",dtype=dtype,enabled=name!="fp32"),
            torch.amp.GradScaler("cuda",enabled=name=="fp16"))

# TODO: Autocast nur um Forward und Loss. scaler.scale(loss).backward(),
# scaler.unscale_(opt), Gradienten prüfen, scaler.step(opt), scaler.update().
# Höchste FP32-Präzision als Referenz. Backend und echte Datentypen erfassen.
# Genauigkeit, Lernkurve, Speedup, Speicher und Tensor-Core-Nachweis getrennt prüfen.
