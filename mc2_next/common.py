"""Gemeinsame Bausteine. Importiert PyTorch erst bei einer Messung."""
import csv, json, time, statistics, os, platform, hashlib, sys, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def load(folder, device, threads):
    import torch
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA fehlt. Kein stiller Wechsel auf CPU.")
    sys.path.insert(0, str(folder.resolve()))
    from smallvit import Model
    data = torch.load(folder/"inputs.pt", map_location="cpu", weights_only=True)
    def reset():
        random.seed(data["seed"])
        torch.manual_seed(data["seed"])
        model = Model(**data["kwargs"])
        model.load_state_dict(data["weights"])
        model = model.float().to(device).train()
        return model, torch.optim.Adam(model.parameters(), lr=data["lr"])
    return data, reset

def resident(data, batch, device):
    import torch
    if batch not in data["batches"]:
        raise ValueError(f"Batch {batch} fehlt. Ergänze echte Bilder in batches.")
    x, y = data["batches"][batch]
    if x.dtype != torch.float32 or y.dtype != torch.long or len(x)!=batch or len(y)!=batch:
        raise ValueError("Batchgrösse oder Datentyp stimmt nicht")
    return x.to(device), y.to(device)

def train_step(model, opt, x, y):
    import torch
    opt.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    return loss.detach()

def sync(device):
    import torch
    if device == "cuda":
        torch.cuda.synchronize()

def window(fn, device, steps, batch):
    """Nur gleich grosse Batches. Warm-up und Wiederholungen organisiert der Aufrufer."""
    import torch
    sync(device)
    gpu = device == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(steps):
        fn()
    sync(device)
    dt = time.perf_counter() - start
    return dict(batch=batch, steps=steps, images=batch*steps, seconds=dt,
                ms=1000*dt/steps, images_s=batch*steps/dt,
                allocated_bytes=torch.cuda.max_memory_allocated() if gpu else None,
                reserved_bytes=torch.cuda.max_memory_reserved() if gpu else None)

def trace(fn, device, path):
    from torch.profiler import profile, ProfilerActivity as A
    sync(device)
    with profile(activities=[A.CPU]+([A.CUDA] if device=="cuda" else []),
                 record_shapes=True,profile_memory=True) as p:
        for _ in range(5):
            fn()
            p.step()
        sync(device)
    p.export_chrome_trace(str(path))

def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def save_meta(out, args, data):
    import torch
    from importlib.metadata import version, PackageNotFoundError
    packages = {}
    for name in ("torch","torchvision","torchlens","wandb"):
        try: packages[name]=version(name)
        except PackageNotFoundError: pass
    meta=dict(args=vars(args), versions=packages, python=platform.python_version(),
              host=platform.node(), cpu=platform.processor() or platform.machine(),
              threads=torch.get_num_threads(), seed=data["seed"],lr=data["lr"],
              cuda=torch.version.cuda, precision=torch.get_float32_matmul_precision(),
              slurm={k:os.getenv("SLURM_"+k) for k in
                     ("JOB_ID","CPUS_PER_TASK","JOB_GPUS","JOB_PARTITION","MEM_PER_NODE","NTASKS")},
              hashes={f:hashlib.file_digest((args.source/f).open("rb"),"sha256").hexdigest()
                      for f in ("inputs.pt","smallvit.py")})
    if args.device=="cuda":
        prop=torch.cuda.get_device_properties(0)
        meta.update(gpu=prop.name,vram=prop.total_memory)
    (out/"meta.json").write_text(json.dumps(meta,default=str,indent=2))
