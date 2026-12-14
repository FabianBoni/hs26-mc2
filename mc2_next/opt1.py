"""Wie gut sagen Kurztests das Volltraining voraus?
Je ein Job für eager, compiled und das schnellste unterstützte FP32-SDPA-Backend.
"""
def log_due(step,interval=10):
    if interval<10: raise ValueError("Intervall mindestens 10")
    return (step+1)%interval==0

# TODO: Eigenen Volltrainings-Runner statt Kurzbenchmark schreiben. Gleiches Budget
# ab einer Epoche, gleiche Initialisierung, Datenreihenfolge und Validierung.
# W&B bewusst aktivieren. Kein Dauerprofiling. Loss, Accuracy, Bilder, Laufzeit,
# Durchsatz, Auslastung, RAM, VRAM, Versionen und Job-ID loggen.
# Lernkurven über Zeit und Bilder, Run-Links und Abbildungen ins Notebook.
