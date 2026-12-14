# HPC MC2 · Gerüst ab Experiment 4

[Auftrag HS26](https://github.com/fhnw-hpc/hs26-mc2). Dieser Ordner ergänzt exp3 im Repo. Entpacke ihn direkt neben exp3. Bestehende Dateien bleiben unverändert. Keine Beispielmessungen sind Teil der Abgabe.

## Einstieg
Im Ordner mc2_next mit Python ab 3.11 starten. Der Planmodus braucht keine zusätzlichen Pakete.

```bash
python run.py exp4
python run.py exp7
```

Öffne dann die entsprechende Datei. Notiere deine Hypothese im report.ipynb, bevor du misst. Suche nach TODO. Nutze das Notebook als Vorlage für dein gemeinsames Berichtsnotebook. Ergänze die endgültige Interpretation selbst.

| Datei | Vorbereitet | Dein nächster Schritt |
|---|---|---|
| exp4.py | Profiler-Modi und Overhead | TorchLens und gleichartige Forward-Messung |
| exp5.py | lauffähige Messschleife und Traces | Batchauswahl und GPU-Auslastung |
| exp6.py | Compile-Schalter und Tensorvergleich | Korrektheit und erste Ausführung |
| exp7.py | SDPA-Funktion und Backend-Kontext | Alternative in SmallViT einbinden |
| exp8.py | DataLoader und Wartezeit | Reale Datenpipeline messen |
| opt1.py | Logging-Intervall | Volltraining und W&B |
| opt2.py | Autocast und GradScaler | Präzisionsvergleich |
| opt3.py | lokale und globale Batchgrösse | DDP und eigener Multi-GPU-Job |

## Schnittstelle
Für Kurztests eine Funktion mit dieser Signatur in der jeweiligen Datei ergänzen. exp5.py zeigt das vollständige Muster für einen Trainingsschritt. Für Experiment 4 nur Forward verwenden.

```python
def run(a, data, reset, out):
    from common import resident, window, write_csv
    x, y = resident(data, a.batches[0], a.device)
    model, opt = reset()
    # Eigene Messung mit Warm-up und mindestens drei unabhängigen Wiederholungen.
    # Erst nach erfolgreichem Lauf Messwerte als Liste von Dictionaries speichern.
    raise NotImplementedError
```

reset lädt Ausgangsgewichte und erzeugt Adam mit Standardoptionen und exportierter Lernrate. window misst ein Fenster und setzt GPU-Spitzenwerte nach dem Warm-up zurück. Es erwartet gleich grosse Batches. Für Inference, isolierte Attention, Datenpipeline und Volltraining die Messgrenzen bewusst anpassen. Pro Durchlauf ein neues Zielverzeichnis verwenden. DONE markiert das reguläre Ende der jeweiligen Funktion, keine fachliche Vollständigkeit.

## Funktionstest und Cluster
Benötigt die eigenen vertrauenswürdigen exp3/smallvit.py und exp3/inputs.pt aus prepare.py. Bei anderem Pfad --source verwenden. Weitere Batchgrössen als zusätzliche Einträge in data["batches"] vorbereiten. CPU-Test ist ein Funktionstest. Für Pflichtmessungen CUDA-fähiges PyTorch mit Profiler nutzen. Zusätzliche Pakete siehe environment.txt.

```bash
python run.py exp5 --run --device cpu --steps 3 --warmup 2 --out results/test
export VENV=/pfad/zur/venv
sbatch job.sh exp5 --batches 4 64 --trace
```

Der zweite Aufruf ist ein Beispiel nach Prüfung der Calculon-Partition, Ressourcen, Module und GPU-Syntax. Nur für Einzel-GPU-Kurztests. Die beiden Batches sind Startwerte. Für exp5 selbst bis zu vier geeignete Grössen wählen. GPU-Auslastung wird noch nicht erfasst. Slurm-Log aufheben. Für die Abgabe die relevanten CSVs und Metadaten aus results in einen versionierten Berichtsordner kopieren, Traces separat verlinken. Keine Bilddaten oder Gewichte committen.
