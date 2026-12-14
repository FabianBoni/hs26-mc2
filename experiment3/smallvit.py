import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SmallViT(nn.Module):
    def __init__(self):
        # Inerhit functions and variables from nn.Module
        super().__init__()
        # declare the layers of the model
        self.projektion = nn.Linear(8 * 8 * 3, 16)
        self.positionen = nn.Embedding(64, 16)
        self.query = nn.Linear(16, 16)
        self.key = nn.Linear(16, 16)
        self.value = nn.Linear(16, 16)
        self.ausgabe_projektion = nn.Linear(16, 16)
        self.klassifikator = nn.Linear(16, 365)

    def forward(self, bilder):
        # Eingabe: (Batch, 3 Farbkanäle, 64 Pixel, 64 Pixel)
        patches = F.unfold(bilder, kernel_size=8, stride=8)  # (Batch, 192, 64)
        patches = patches.transpose(1, 2)                    # (Batch, 64, 192)
        tokens = self.projektion(patches)                    # (Batch, 64, 16)
        tokens = tokens + self.positionen.weight

        # Pro Patch: 2 Köpfe mit je 8 Merkmalen
        q = self.query(tokens).unflatten(-1, (2, 8)).transpose(1, 2)
        k = self.key(tokens).unflatten(-1, (2, 8)).transpose(1, 2)

        # Pro Bild und Kopf: jede Query mit allen 64 Keys vergleichen
        scores = (q @ k.transpose(-2, -1)) / (8 ** 0.5)
        gewichte = scores.softmax(dim=-1)  # (Batch, 2, 64, 64)
        v = self.value(tokens).unflatten(-1, (2, 8)).transpose(1, 2)
        kontext = gewichte @ v             # (Batch, 2, 64, 8)
        # kontext hat die Form (Batch, 2 Köpfe, 64 Patches, 8 Merkmale)
        kontext = kontext.transpose(1, 2)             # (Batch, 64, 2, 8)
        kontext = kontext.flatten(start_dim=2)        # (Batch, 64, 16)
        patchvektoren = self.ausgabe_projektion(kontext)

        bildvektoren = patchvektoren.mean(dim=1)      # (Batch, 16)
        return self.klassifikator(bildvektoren)       # (Batch, 365)

Model = SmallViT