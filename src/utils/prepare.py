import argparse
import copy
import hashlib
import inspect
import textwrap
from collections import OrderedDict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.utils.paths import INPUTS
from src.utils.reporting import comparison, read_json


def historical_keys(state):
    """Restore the original serialized names without renaming any model layers."""
    aliases = {
        "projection": "projektion",
        "positions": "positionen",
        "output_projection": "ausgabe_projektion",
        "classifier": "klassifikator",
    }

    def rename(items):
        result = OrderedDict()
        for key, value in items.items():
            layer, dot, suffix = key.partition(".")
            result[aliases.get(layer, layer) + dot + suffix] = value
        return result

    weights = rename(state)
    weights._metadata = rename(state._metadata)
    return weights


def prepare(
    model,
    images,
    labels,
    seed,
    lr,
    init_kwargs=None,
    batch4=None,
    *,
    root,
    legacy=False,
):

    assert images.shape == (64, 3, 64, 64) and images.dtype == torch.float32
    assert labels.shape == (64,) and labels.dtype == torch.long
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    code = "import math, torch\nfrom torch import nn\nimport torch.nn.functional as F\n"
    code += textwrap.dedent(inspect.getsource(type(model)))
    code += "\nModel = " + type(model).__name__ + "\n"
    namespace = {}
    # Validate the standalone export of the local model class before writing any tensors.
    exec(code, namespace)  # noqa: S102
    exported_model = namespace["Model"](**(init_kwargs or {})).cpu().eval()
    exported_model.load_state_dict(model.state_dict())

    with torch.no_grad():
        x = images[:4].cpu()
        torch.testing.assert_close(
            exported_model(x), copy.deepcopy(model).cpu().eval()(x)
        )
    (root / "smallvit.py").write_text(code)
    weights = exported_model.state_dict()
    torch.save(
        {
            "weights": historical_keys(weights) if legacy else weights,
            "kwargs": init_kwargs or {},
            "seed": int(seed),
            "lr": float(lr),
            "batches": {
                4: batch4 if batch4 is not None else (images[:4], labels[:4]),
                64: (images, labels),
            },
        },
        root / "inputs.pt",
    )


def export_inputs(target):
    """Rebuild the private resident batches, refusing to replace an existing file."""
    from src.utils.data_loading import first_batch, loaders, places
    from src.utils.smallvit import SmallViT

    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    train, _ = loaders(places("train-standard"))
    batches = {size: tuple(first_batch(train.dataset, size)) for size in (4, 64)}
    with TemporaryDirectory() as temp, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        folder = Path(temp) / "export"
        prepare(
            SmallViT(),
            *batches[64],
            seed=42,
            lr=0.001,
            batch4=batches[4],
            root=folder,
            legacy=True,
        )
        content = (folder / "inputs.pt").read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    expected = read_json(comparison(3) / "inputs/batches.json")["source_sha256"]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(content)
    print(digest, target)
    if digest != expected:
        print(
            "Different from the historical export. Check dataset order, transforms and PyTorch version."
        )
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=export_inputs.__doc__)
    parser.add_argument("target", type=Path, nargs="?", default=INPUTS)
    export_inputs(parser.parse_args().target)
