import argparse
import gc
import json
import math
import os
import platform
import time
import warnings
from contextlib import nullcontext
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile, record_function

from src.experiments.exp5 import capture, prepare_batch
from src.utils.benchmarking import load, train_step, write_csv

BACKENDS = {
    "math": "MATH",
    "flash": "FLASH_ATTENTION",
    "efficient": "EFFICIENT_ATTENTION",
    "cudnn": "CUDNN_ATTENTION",
}
OPS = {
    "math": "aten::_scaled_dot_product_attention_math",
    "flash": "aten::_scaled_dot_product_flash_attention",
    "efficient": "aten::_scaled_dot_product_efficient_attention",
    "cudnn": "aten::_scaled_dot_product_cudnn_attention",
}
BATCHES = (4, 4096)
STEPS = {4: 1600, 4096: 200}
WARMUP = 15
REPEATS = 5
ATOL = 1e-5
RTOL = 1e-4
FLOOR = 1e-7


def save(path, data):
    path.write_text(json.dumps(data, indent=2, default=str))


def request(name):
    if name in ("manual", "auto"):
        return nullcontext()
    return sdpa_kernel(getattr(SDPBackend, BACKENDS[name]))


def manual(q, k, v):
    weights = ((q @ k.transpose(-2, -1)) / (8**0.5)).softmax(dim=-1)
    return weights @ v


def attention(q, k, v):
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
    )


def project(model, images):
    patches = F.unfold(images, kernel_size=8, stride=8).transpose(1, 2)
    tokens = model.projection(patches) + model.positions.weight
    q = model.query(tokens).unflatten(-1, (2, 8)).transpose(1, 2)
    k = model.key(tokens).unflatten(-1, (2, 8)).transpose(1, 2)
    v = model.value(tokens).unflatten(-1, (2, 8)).transpose(1, 2)
    return q, k, v


def sdpa_forward(self, images):
    q, k, v = project(self, images)
    context = attention(q, k, v)
    context = context.transpose(1, 2).flatten(start_dim=2)
    return self.classifier(self.output_projection(context).mean(dim=1))


def initialize(reset, name):
    model, opt = reset()
    if name != "manual":
        model.forward = MethodType(sdpa_forward, model)
    return model, opt


def inputs(reset, x):
    model, _ = reset()
    with torch.no_grad():
        qkv = tuple(t.detach().requires_grad_() for t in project(model, x))
        upstream = torch.randn(qkv[0].shape, device=x.device, dtype=x.dtype)
    assert all(
        t.shape == (len(x), 2, 64, 8) and t.stride() == (1024, 8, 16, 1) for t in qkv
    )
    return qkv, upstream


def graph(output, leaves):
    nodes = []
    seen = {}

    def visit(fn):
        if fn in seen:
            return seen[fn]
        index = len(seen)
        seen[fn] = index
        name = type(fn).__name__
        if hasattr(fn, "variable"):
            name = next(n for n, t in zip("QKV", leaves) if t is fn.variable)
        nodes.append(
            {
                "id": index,
                "op": name,
                "shapes": [list(m.shape) for m in fn._input_metadata],
                "parents": [visit(p) for p, _ in fn.next_functions if p is not None],
            }
        )
        return index

    visit(output.grad_fn)
    return nodes


def compare(reference, candidate, batch, name):
    assert candidate.keys() == reference.keys()
    rows = []
    for label, a in reference.items():
        b = candidate[label]
        diff = (a - b).abs()
        finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        error = ""
        try:
            torch.testing.assert_close(b, a, atol=ATOL, rtol=RTOL)
        except AssertionError as exc:
            error = str(exc)
        rows.append(
            {
                "batch": batch,
                "requested": name,
                "tensor": label,
                "finite": finite,
                "max_abs": diff.max().item(),
                "max_rel": (diff / a.abs().clamp_min(FLOOR)).max().item(),
                "atol": ATOL,
                "rtol": RTOL,
                "floor": FLOOR,
                "passed": finite and not error,
                "error": error,
            }
        )
    return rows


def model_values(reset, name, x, y):
    model, opt = initialize(reset, name)
    images = x.detach().requires_grad_()
    opt.zero_grad(set_to_none=True)
    logits = model(images)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    result = {"logits": logits.detach(), "loss": loss.detach(), "input": images.grad}
    result.update({n: p.grad for n, p in model.named_parameters()})
    return result


def observe(keys, name):
    hits = [backend for backend, op in OPS.items() if op in keys]
    if (
        name == "manual"
        and not hits
        and "aten::bmm" in keys
        and "aten::_softmax" in keys
    ):
        return "manual"
    return hits[0] if len(hits) == 1 else "unverified"


def probe(reset, x, y, qkv, upstream, name, out, result):
    fn = manual if name == "manual" else attention
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True
    ) as prof:
        with record_function("attention_forward"):
            output = fn(*qkv)
            torch.cuda.synchronize()
            result["forward"] = True
        with record_function("attention_backward"):
            grads = torch.autograd.grad(output, qkv, upstream)
            torch.cuda.synchronize()
            result["backward"] = True
    out.mkdir(exist_ok=True)
    prof.export_chrome_trace(str(out / "attention.json"))
    keys = [op.key for op in prof.key_averages()]
    result["observed"] = observe(keys, name)
    save(out / "graph.json", graph(output, qkv))
    values = {"attention": output.detach(), **dict(zip("QKV", grads))}
    values.update(model_values(reset, name, x, y))
    return values


def compatibility(reset, x, y, root):
    qkv, upstream = inputs(reset, x)
    batch = len(x)
    params = torch.backends.cuda.SDPAParams(*qkv, None, 0.0, False, False)
    cuda = torch.backends.cuda
    probes = {
        "flash": cuda.can_use_flash_attention,
        "efficient": cuda.can_use_efficient_attention,
        "cudnn": cuda.can_use_cudnn_attention,
    }
    reports, checks = [], []
    reference = None
    for name in ("manual", "auto", *BACKENDS):
        row = {
            "batch": batch,
            "requested": name,
            "observed": "none",
            "forward": False,
            "backward": False,
            "correctness": "untested",
            "status": "unsupported",
            "reason": "",
            "eligible": "N/A",
            "fallback": "N/A",
        }
        path = root / f"{name}_{batch}"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with request(name):
                    if name in probes:
                        row["eligible"] = probes[name](params, debug=True)
                    values = probe(reset, x, y, qkv, upstream, name, path, row)
                if name == "manual":
                    reference = values
                test = compare(reference, values, batch, name)
                checks.extend(test)
                row["correctness"] = (
                    "pass" if all(t["passed"] for t in test) else "fail"
                )
                row["fallback"] = name in BACKENDS and row["observed"] != name
                if row["correctness"] == "fail":
                    row.update(status="mismatch", reason="See correctness.csv")
                elif row["observed"] == "unverified" or row["fallback"]:
                    row.update(
                        status="excluded", reason="Dispatch differs or lacks evidence"
                    )
                else:
                    row.update(status="supported")
                del values
            except RuntimeError as exc:
                row["reason"] = str(exc)
                if row["backward"] or name in ("manual", "auto", "math"):
                    row["status"] = "error"
            row["warnings"] = " | ".join(dict.fromkeys(str(w.message) for w in caught))
        reports.append(row)
        print(
            batch, name, row["observed"], row["status"], row["reason"][:100], flush=True
        )
        if row["status"] in ("mismatch", "error"):
            write_csv(root / f"compatibility_{batch}.csv", reports)
            if checks:
                write_csv(root / f"correctness_{batch}.csv", checks)
            raise RuntimeError(f"Validation failed for {batch} {name}")
    write_csv(root / f"compatibility_{batch}.csv", reports)
    write_csv(root / f"correctness_{batch}.csv", checks)
    return reports, checks


def validate(root, reset):
    reports, checks = [], []
    for batch in BATCHES:
        x, y = prepare_batch(batch)
        rows, tests = compatibility(reset, x, y, root)
        reports.extend(rows)
        checks.extend(tests)
        del x, y
    write_csv(root / "compatibility.csv", reports)
    write_csv(root / "correctness.csv", checks)
    supported = [
        name
        for name in ("manual", "auto", *BACKENDS)
        if all(r["status"] == "supported" for r in reports if r["requested"] == name)
    ]
    assert supported[:3] == ["manual", "auto", "math"]
    save(root / "selected.json", supported[:5])


def clear():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def isolated(fn, qkv, upstream, scope, steps):
    if scope == "backward":
        block = 32 if steps == 1600 else 8
        elapsed = 0
        for _ in range(steps // block):
            outputs = [fn(*qkv) for _ in range(block)]
            torch.cuda.synchronize()
            start = time.perf_counter()
            for output in outputs:
                torch.autograd.grad(output, qkv, upstream)
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            del outputs, output
        return elapsed
    torch.cuda.synchronize()
    start = time.perf_counter()
    if scope == "forward":
        for _ in range(steps):
            fn(*qkv)
    else:
        for _ in range(steps):
            torch.autograd.grad(fn(*qkv), qkv, upstream)
    torch.cuda.synchronize()
    return time.perf_counter() - start


def measure(reset, x, y, name, scope):
    steps = STEPS[len(x)]
    if scope == "training":
        model, opt = initialize(reset, name)
        for _ in range(WARMUP):
            train_step(model, opt, x, y)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(steps):
            loss = train_step(model, opt, x, y)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert math.isfinite(loss.item())
    else:
        fn = manual if name == "manual" else attention
        qkv, upstream = inputs(reset, x)
        clear()
        for _ in range(WARMUP):
            if scope == "forward":
                fn(*qkv)
            else:
                torch.autograd.grad(fn(*qkv), qkv, upstream)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        elapsed = isolated(fn, qkv, upstream, scope, steps)
    return {
        "batch": len(x),
        "requested": name,
        "scope": scope,
        "tokens": 64,
        "heads": 2,
        "head_dim": 8,
        "warmup": WARMUP,
        "steps": steps,
        "elapsed_s": elapsed,
        "time_ms": 1000 * elapsed / steps,
        "images": steps * len(x),
        "images_s": steps * len(x) / elapsed,
        "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }


def run(root, reset, stage):
    names = json.loads((root / "selected.json").read_text())
    for batch in BATCHES:
        x, y = prepare_batch(batch)
        if stage == "profile":
            for name in names:
                clear()
                with request(name):
                    capture(
                        lambda name=name: initialize(reset, name),
                        x,
                        y,
                        root / f"{name}_{batch}",
                    )
                print("profile", batch, name, flush=True)
            continue
        rows = []
        for rep in range(REPEATS):
            offset = rep % len(names)
            for name in names[offset:] + names[:offset]:
                with request(name):
                    for scope in ("forward", "backward", "combined", "training"):
                        clear()
                        row = measure(reset, x, y, name, scope)
                        rows.append({"rep": rep + 1, **row})
                        print(batch, rep + 1, name, scope, row["time_ms"], flush=True)
                write_csv(root / f"windows_{batch}.csv", rows)
        del x, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=["validate", "measure", "profile"])
    args = parser.parse_args()
    assert (
        torch.cuda.device_count() == 1
        and ProfilerActivity.CUDA in torch.profiler.supported_activities()
    )
    data, reset = load(Path("data"), "cuda", 4)
    props = torch.cuda.get_device_properties(0)
    cuda = torch.backends.cuda
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    env = {
        "job": os.environ["SLURM_JOB_ID"],
        "node": platform.node(),
        "cpu": cpu,
        "gpu": props.name,
        "uuid": str(props.uuid),
        "capacity_mib": props.total_memory / 2**20,
        "capability": torch.cuda.get_device_capability(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_tf32": cuda.matmul.allow_tf32,
        "precision": torch.get_float32_matmul_precision(),
        "seed": data["seed"],
        "lr": data["lr"],
        "threads": torch.get_num_threads(),
        "dtype": "FP32",
        "flash_built": cuda.is_flash_attention_available(),
        "registered": {
            name: {
                key: torch._C._dispatch_has_kernel_for_dispatch_key(op, key)
                for key in ("CUDA", "CompositeImplicitAutograd")
            }
            for name, op in OPS.items()
        },
        "flags": {
            "auto": True,
            "math": cuda.math_sdp_enabled(),
            "flash": cuda.flash_sdp_enabled(),
            "efficient": cuda.mem_efficient_sdp_enabled(),
            "cudnn": cuda.cudnn_sdp_enabled(),
        },
    }
    save(args.root / f"environment_{args.stage}.json", env)
    if args.stage == "validate":
        save(
            args.root / "configuration.json",
            {
                "steps": STEPS,
                "warmup": WARMUP,
                "repeats": REPEATS,
                "qkv_stride": [1024, 8, 16, 1],
                "model": "SmallViT",
                "optimizer": "Adam",
                "loss": "cross_entropy",
                "scale": 1 / math.sqrt(8),
                "dropout": 0,
                "causal": False,
                "mask": None,
            },
        )
        validate(args.root, reset)
    else:
        run(args.root, reset, args.stage)


if __name__ == "__main__":
    main()
