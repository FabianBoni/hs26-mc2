# HPC MC2 · Experiment 3
Wie verändert sich die Zeit für denselben Trainingsschritt auf einer GPU? Notiere vorab deine Prognose in report.ipynb.
[Auftrag HS26](https://github.com/fhnw-hpc/hs26-mc2#experiment-3-run-on-a-gpu-through-slurm)

## 1 · Lokales Notebook
Entpacke exp3 neben dem Notebook. Verwende die bestehende manuelle, unkompilierte Klasse mit eigenständigem Konstruktor, FP32 und Adam mit Standardoptionen ausser der Lernrate. Die folgenden Variablennamen sind Beispiele. Nimm das Ausgangsmodell vor dem Training und die transformierten Places365-Batches aus Experiment 2. Verwende den tatsächlichen Seed und die bisherige Lernrate.

```python
from exp3.prepare import prepare
prepare(model, images64, labels64, seed=seed, lr=optimizer.param_groups[0]["lr"],
        batch4=(images4, labels4))
```

Ohne batch4 werden die ersten vier Bilder des grossen Batches genommen. Falls die alten Batches fehlen, ziehe einmalig neue Batches mit festem Seed und wiederhole beide Messungen damit. Für erforderliche Konstruktorargumente ergänze init_kwargs als Dictionary. Der Export braucht lesbaren Quellcode der Klasse und prüft vier Ausgaben. Bei externen Hilfsfunktionen oder fehlendem Notebook-Quelltext die Klasse samt Abhängigkeiten zuerst in ein eigenes Python-Modul verschieben und importieren. Keine fremden Klassen ausführen. inputs.pt enthält Bilddaten und Gewichte, privat halten.

## 2 · Vergleichsbasis
Im Terminal im entpackten Ordner exp3 mit deiner PyTorch-Umgebung ausführen.

```bash
python benchmark.py --device cpu --threads 4 --out results/cpu
```

Für beide Geräte exakt dieselben Dateien verwenden. Der Benchmark wiederholt ein festes Batch ohne DataLoader. Jeder der drei Läufe beginnt mit denselben Gewichten und neuem Adam. 15 Warm-up-Schritte, dann 100 gemessene Schritte, anschliessend separater Trace über fünf Schritte je Batch. Die GPU synchronisiert an den Fenstergrenzen. Speicherpeaks in Bytes ab Ende des Warm-ups einschliesslich bestehender Belegung. H2D misst Kopien von Bildern und Labels aus normalem Hostspeicher in vorab reservierte GPU-Tensoren. Keine End-to-End-Messung. CPU-Zeit im GPU-Profil ist keine CPU-Baseline.

## 3 · Calculon
Übertrage den Ordner einschliesslich smallvit.py und inputs.pt in deinen privaten Arbeitsbereich. Prüfe die lokalen Slurm-Vorgaben für Partition, Account, GPU-Anforderung und Module. Die Ressourcen in job.sh sind Vorschläge. Aktiviere bei Bedarf die vom Cluster vorgegebenen Module vor der venv. Nutze eine CUDA-fähige PyTorch-Installation mit Profiler und CUPTI. Auf dem Login-Knoten nur einreichen.

```bash
export VENV=/absoluter/pfad/zur/venv
sbatch job.sh
squeue -u "$USER"
```

Lies exp3-JOBID.log und prüfe results/gpu-JOBID/DONE. Bei erneutem CPU-Lauf neuen Zielordner wählen. Für den Vergleich Ergebnisse zurückkopieren. Bei unterschiedlichen Rechnern die Aussagekraft im Bericht einordnen. Alternativ CPU-Lauf auf einem reservierten CPU-Knoten wiederholen. Kein GPU-Lauf ohne Zuteilung.

## 4 · Bericht
Öffne report.ipynb mit pandas, matplotlib und Jupyter. Trage die Job-ID ein. Öffne trace_4.json und trace_64.json im lokalen Trace-Viewer oder in Perfetto und markiere CPU-Launch, CUDA-Kernel und Lücken im Zeitverlauf. Ergebnisse, Skripte und Joblog zusammen aufbewahren. Keine grossen Traces oder Bilddaten ins Git-Repository aufnehmen.
