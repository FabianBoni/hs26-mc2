"""Hilfeskript."""
import inspect, textwrap, math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

def prepare(model, images, labels, seed, lr, init_kwargs=None, batch4=None):
    """64 echte, bereits transformierte Bilder. Optional separater Originalbatch mit 4 Bildern."""
    assert images.shape == (64,3,64,64) and images.dtype == torch.float32
    assert labels.shape == (64,) and labels.dtype == torch.long
    root = Path(__file__).resolve().parent
    code = 'import math, torch\nfrom torch import nn\nimport torch.nn.functional as F\n'
    code += textwrap.dedent(inspect.getsource(type(model)))
    code += '\nModel = '+type(model).__name__+'\n'
    ns = {}
    exec(code, ns)
    check = ns['Model'](**(init_kwargs or {})).cpu().eval()
    check.load_state_dict(model.state_dict())
    import copy
    with torch.no_grad():
        x = images[:4].cpu()
        torch.testing.assert_close(check(x),copy.deepcopy(model).cpu().eval()(x))
    (root/'smallvit.py').write_text(code)
    torch.save(dict(weights=check.state_dict(),kwargs=init_kwargs or {},seed=int(seed),
                    lr=float(lr),batches={4:batch4 if batch4 is not None else (images[:4],labels[:4]),
                                          64:(images,labels)}),root/'inputs.pt')
