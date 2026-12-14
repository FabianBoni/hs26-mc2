import inspect
import textwrap
from pathlib import Path

import torch


def prepare(model, images, labels, seed, lr, init_kwargs=None, batch4=None, *, root):

    assert images.shape == (64, 3, 64, 64) and images.dtype == torch.float32
    assert labels.shape == (64,) and labels.dtype == torch.long
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    code = "import math, torch\nfrom torch import nn\nimport torch.nn.functional as F\n"
    code += textwrap.dedent(inspect.getsource(type(model)))
    code += "\nModel = " + type(model).__name__ + "\n"
    namespace = {}
    exec(code, namespace)
    exported_model = namespace["Model"](**(init_kwargs or {})).cpu().eval()
    exported_model.load_state_dict(model.state_dict())
    import copy

    with torch.no_grad():
        x = images[:4].cpu()
        torch.testing.assert_close(
            exported_model(x), copy.deepcopy(model).cpu().eval()(x)
        )
    (root / "smallvit.py").write_text(code)
    torch.save(
        dict(
            weights=exported_model.state_dict(),
            kwargs=init_kwargs or {},
            seed=int(seed),
            lr=float(lr),
            batches={
                4: batch4 if batch4 is not None else (images[:4], labels[:4]),
                64: (images, labels),
            },
        ),
        root / "inputs.pt",
    )
