import torch.nn as nn
import torch.nn.functional as F


class SmallViT(nn.Module):
    def __init__(self):

        super().__init__()

        self.projection = nn.Linear(8 * 8 * 3, 16)
        self.positions = nn.Embedding(64, 16)
        self.query = nn.Linear(16, 16)
        self.key = nn.Linear(16, 16)
        self.value = nn.Linear(16, 16)
        self.output_projection = nn.Linear(16, 16)
        self.classifier = nn.Linear(16, 365)

    def forward(self, images):

        patches = F.unfold(images, kernel_size=8, stride=8)
        patches = patches.transpose(1, 2)
        tokens = self.projection(patches)
        tokens = tokens + self.positions.weight

        q = self.query(tokens).unflatten(-1, (2, 8)).transpose(1, 2)
        k = self.key(tokens).unflatten(-1, (2, 8)).transpose(1, 2)

        # Scale by the square root of the dimension of one head.
        scores = (q @ k.transpose(-2, -1)) / (8**0.5)
        weights = scores.softmax(dim=-1)
        v = self.value(tokens).unflatten(-1, (2, 8)).transpose(1, 2)
        context = weights @ v

        context = context.transpose(1, 2)
        context = context.flatten(start_dim=2)
        patch_vectors = self.output_projection(context)

        image_vectors = patch_vectors.mean(dim=1)
        return self.classifier(image_vectors)


Model = SmallViT


def load_weights(model, state):
    # Translate legacy layer names without modifying the archived checkpoints.
    aliases = {
        "projektion": "projection",
        "positionen": "positions",
        "ausgabe_projektion": "output_projection",
        "klassifikator": "classifier",
    }
    weights = {}
    for key, value in state.items():
        layer, separator, parameter = key.partition(".")
        weights[aliases.get(layer, layer) + separator + parameter] = value
    model.load_state_dict(weights)


def normalize_checkpoint(checkpoint):
    # Older checkpoints use the original German keys for the epoch and model state.
    aliases = {"epoche": "epoch", "modell": "model"}
    return {aliases.get(key, key): value for key, value in checkpoint.items()}
