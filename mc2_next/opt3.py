"""Wie skaliert DDP auf 1, 2 und 4 GPUs?
Strong Scaling hält die globale Batchgrösse fest, Weak Scaling die lokale.
"""
def batches(mode,base,ranks):
    if ranks not in (1,2,4) or base<1: raise ValueError("Konfiguration")
    if mode=="strong":
        if base%ranks: raise ValueError("Globale Batchgrösse muss teilbar sein")
        return base//ranks,base
    if mode=="weak": return base,base*ranks
    raise ValueError(mode)

# TODO: Eigenes Slurm-Skript. Genau ein Prozess je GPU, auch bei der Referenz.
# Rank, Gerät, DistributedSampler und set_epoch setzen. Validierung ohne Doppelzählung.
# Gleiche Schrittzahl, synchronisierte Zeitfenster, langsamsten Rank und globale Bilder
# verwenden. Worker pro Rank, Kommunikation, Wartezeiten, Traces und Effizienz berichten.
