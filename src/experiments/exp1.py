"""Check four-image memorisation and train SmallViT twice on CPU."""

import random

import torch
from torch.nn import functional as F

from src.utils.benchmarking import write_csv
from src.utils.cpu_run import start_run, training_pair
from src.utils.data_loading import loaders, places

EPOCHS = 5


def four_images(train):
    indices = random.Random(42).sample(range(len(train)), 4)
    images, labels = zip(*(train[i] for i in indices))
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)


def verify_training(images, labels):
    """Collect the original milestones and finite checks in one seeded run."""
    assert torch.get_float32_matmul_precision() == "highest"
    assert images.device.type == "cpu" and images.dtype == torch.float32
    assert images.shape == (4, 3, 64, 64) and labels.dtype == torch.long
    assert torch.all((images >= 0) & (images <= 1))
    model, optimizer = training_pair()
    parameters = dict(model.named_parameters())
    assert all(p.dtype == torch.float32 for p in parameters.values())
    checks, milestones = [], []
    for update in range(1, 102):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), labels)
        if update == 1:
            before = loss.detach()
        loss.backward()
        flags = [torch.isfinite(loss.detach())]
        for name, parameter in parameters.items():
            if parameter.grad is None:
                raise FloatingPointError(
                    f"Missing gradient for {name} at update {update}"
                )
            flags.append(torch.isfinite(parameter.grad).all())
        checks.append(torch.stack(flags))
        optimizer.step()

        # The first Adam update preceded the 100 numbered steps.
        step = update - 1
        if step in (0, 1, 10, 25, 50, 100):
            with torch.no_grad():
                logits = model(images)
                milestones.append(
                    (
                        step,
                        F.cross_entropy(logits, labels),
                        (logits.argmax(1) == labels).sum(),
                    )
                )

    # Read the diagnostic flags and snapshots only after all updates.
    failures = (~torch.stack(checks)).nonzero().tolist()
    if failures:
        index, field = failures[0]
        name = ["loss", *parameters][field]
        raise FloatingPointError(f"Non-finite {name} at update {index + 1}")
    steps, losses, correct = zip(*milestones)
    if not torch.isfinite(losses[-1]):
        raise FloatingPointError("Non-finite final loss")
    initial, after, *values = torch.stack([before, *losses]).tolist()
    counts = torch.stack(correct).tolist()
    report = (
        f"CPU input and parameter dtype {images.dtype}\n"
        f"Matmul precision {torch.get_float32_matmul_precision()}\n"
        f"Finite loss and gradients for all {len(parameters)} parameter tensors at all {update} updates\n"
        f"Final loss in the new check {values[-1]:.4f}\n"
    )
    log = f"Loss before:  {initial:.4f}\nLoss after: {after:.4f}\n\n"
    for step, value, count in zip(steps[1:], values, counts[1:], strict=True):
        log += f"Step {step:3d} | Loss {value:.4f} | Correct {count}/4\n"
    return report, log


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(2, dtype=torch.float64, device=next(model.parameters()).device)
    count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            count += len(labels)
            totals[0] += loss.detach().double() * len(labels)
            totals[1] += (logits.detach().argmax(1) == labels).sum()
    return (totals / count).tolist()


def fit(train_loader, val_loader, checkpoint_path=None):
    model, optimizer = training_pair()
    if checkpoint_path is not None:
        train_loader.generator.manual_seed(42)
    history = []
    best_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader)
        history.append((epoch, train_loss, train_acc, val_loss, val_acc))
        print(
            f"Epoch {epoch} | Training loss {train_loss:.4f} | Validation loss {val_loss:.4f}"
            f" | Training accuracy {train_acc:.2%} | Validation accuracy {val_acc:.2%}"
        )
        if checkpoint_path is not None and val_loss < best_loss:
            best_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                },
                checkpoint_path,
            )
    return model, history


def save_history(path, history, steps_per_epoch):
    write_csv(
        path,
        [
            {
                "steps": epoch * steps_per_epoch,
                "train_loss": tl,
                "val_loss": vl,
                "train_pct": 100 * ta,
                "val_pct": 100 * va,
            }
            for epoch, tl, ta, vl, va in history
        ],
    )


def main():
    out = start_run(
        1,
        __doc__,
        epochs_per_run=EPOCHS,
        batch_size=32,
        subset=[2048, 512],
        check_batch=4,
        check_updates=101,
    )
    train = places("train-standard")
    report, log = verify_training(*four_images(train))
    (out / "finite_check.txt").write_text(report)
    (out / "overfit.txt").write_text(log)
    print(report, log, sep="")
    train_loader, val_loader = loaders(train)
    # Preserve the original notebook's preview before the first training run.
    next(iter(train_loader))
    _, history = fit(train_loader, val_loader)
    save_history(out / "first_run.csv", history, len(train_loader))
    path = out / "best_checkpoint.pt"
    model, history = fit(train_loader, val_loader, path)
    save_history(out / "checkpoint_run.csv", history, len(train_loader))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    loss, accuracy = run_epoch(model, val_loader)
    torch.testing.assert_close(
        [loss, accuracy], [checkpoint["val_loss"], checkpoint["val_acc"]]
    )
    print(f"Reloaded epoch {checkpoint['epoch']} | Validation loss {loss:.6f}")
    (out / "DONE").touch()


if __name__ == "__main__":
    main()
