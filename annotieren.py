"""Messwerte aus Experiment 2, jeweils fünf profilierte CPU-Schritte."""
from pathlib import Path
import re
import subprocess


def annotieren(quelle, laufordner):
    ordner = Path(laufordner)
    ordner.mkdir(parents=True, exist_ok=True)
    knoten = dict(re.findall(r'(\d+) \[label=<(.*?)</TABLE>>', quelle, re.S))
    for nummer, name in [('1', 'unfold'), ('3', 'Linear'), ('22', 'mean')]:
        if f'>{name}<BR' not in knoten.get(nummer, ''):
            raise ValueError(f'Knoten {nummer} sollte {name} sein. Graph prüfen.')

    hinweise = r'''
    graph [labelloc=t fontname="Helvetica" fontsize=14
           label="SmallViT  |  CPU-Profiling\nTensorformen für Batch 4  ·  Self CPU über 5 Schritte je Batchgrösse"]
    node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=10
          margin="0.16,0.11" color="#238264" fillcolor="#E4F7ED"]
    patch [label="Forward  ·  Patch-Extraktion\naten::im2col\nB4   2,989 ms (6,08 %)    |    B64   6,852 ms (10,29 %)"]
    projektion [label="Forward  ·  Patch-Projektion\nB64   aten::mm   3,112 ms (4,67 %)\nB4   aten::linear   2,546 ms (5,18 %) über alle Linear-Schichten"]
    kopie [label="Speicher  ·  reshape / clone\nB64   aten::copy_   3,524 ms (5,29 %)\nTensorform (64, 64, 192)"
           color="#C56B11" fillcolor="#FFF1D9"]
    gradient [label="Backward  ·  Gewichtsgradient (16, 192)\nB64   aten::mm   2,261 ms (3,39 %)"
              color="#BF4055" fillcolor="#FDE8ED"]
    pooling [label="Forward  ·  Mean Pooling\nB4   aten::div_   4,004 ms (8,15 %)"]
    {rank=same; 1; patch}
    {rank=same; 3; projektion}
    {rank=same; 2; kopie}
    {rank=same; 4; gradient}
    {rank=same; 22; pooling}
    edge [style=dashed dir=none constraint=false color="#238264"]
    1 -> patch
    3 -> projektion
    3 -> kopie [color="#C56B11"]
    3 -> gradient [color="#BF4055"]
    22 -> pooling
    '''
    dot = quelle.rstrip().removesuffix('}') + hinweise + '\n}'
    for formatname in ('svg', 'pdf'):
        ziel = ordner / f'smallvit_annotiert.{formatname}'
        subprocess.run(['dot', '-T' + formatname, '-o', str(ziel)],
                       input=dot, text=True, check=True)
        print(ziel.resolve())
