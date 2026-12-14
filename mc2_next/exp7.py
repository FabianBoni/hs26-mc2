"""Welchen Anteil hat die Attention an der gesamten Schrittzeit?
Nur den Attention-Kern tauschen. Projektionen und Kopfformen bleiben gleich.
"""
from contextlib import nullcontext
BACKENDS={"math":"MATH","flash":"FLASH_ATTENTION","efficient":"EFFICIENT_ATTENTION","cudnn":"CUDNN_ATTENTION"}

def request(name):
    if name=="auto": return nullcontext()
    from torch.nn.attention import sdpa_kernel, SDPBackend
    return sdpa_kernel(getattr(SDPBackend,BACKENDS[name]))

def attention(q,k,v):
    import torch.nn.functional as F
    return F.scaled_dot_product_attention(q,k,v,dropout_p=0.0,is_causal=False)

# TODO: request um Forward und Backward legen. Inputs, Outputs und Gradienten
# mit exp6.compare prüfen. Alle Backends auf Verfügbarkeit testen, Fehler festhalten.
# Auto, Math und maximal zwei weitere unterstützte Varianten in FP32 messen.
# Angefordertes und im Trace beobachtetes Backend getrennt erfassen.
# Attention separat und ganze Schritte messen. Graph und Trace mit exp5/6 vergleichen.
