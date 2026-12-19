"""Training loop with per-epoch CSV logging, AMP, cosine schedule, checkpoint/resume."""

import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from challenge.data import get_test_loader, get_train_loader
from challenge.models import build_model

# AugMix default recipe
DEFAULT_BATCH = {"wrn": 64, "wrn10": 32, "cct": 128, "vit": 128}
DEFAULT_LR = {"wrn": 0.1, "wrn10": 0.04, "cct": 5e-4, "vit": 5e-4}
WARMUP_EPOCHS = 5

# wrnx shares wrn's hyperparameters (batch/lr)
DEFAULT_BATCH.update({"wrnx": 64})
DEFAULT_LR.update({"wrnx": 0.1})


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, scaler, device):
    model.train()
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, n = 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda"):
            logits = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return correct / n


def make_optimizer(model_name, model, lr):
    if model_name.startswith("wrn"):
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True
        )
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)


def make_scheduler(model_name, optimizer, epochs):
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if model_name.startswith("wrn"):
        return cosine
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, total_iters=WARMUP_EPOCHS
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, [warmup, cosine], milestones=[WARMUP_EPOCHS]
    )


def load_checkpoint(model, optimizer, scheduler, scaler, ckpt_path, epochs):
    """Resume from checkpoint if it exists and matches the requested schedule.

    A mismatch (e.g. smoke run with 1 epoch followed by a 200-epoch run) starts
    fresh: loading the old scheduler state would carry over the wrong T_max.
    Returns (start_epoch, log_rows).
    """
    if not Path(ckpt_path).exists():
        return 0, []
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if state.get("epochs") != epochs:
        print(
            f"[resume] checkpoint epochs={state.get('epochs')} != requested "
            f"{epochs} -> starting fresh (old checkpoint discarded)"
        )
        return 0, []
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    return state["epoch"] + 1, state.get("log", [])


def save_checkpoint(
    model, optimizer, scheduler, scaler, epoch, log, ckpt_path, epochs=None
):
    run_dir = Path(ckpt_path).parent
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "epochs": epochs,
            "log": log,
        },
        ckpt_path,
    )


def train_model(
    model_name,
    epochs=200,
    batch_size=None,
    lr=None,
    datadir="data",
    outdir="runs",
    use_augmix=True,
    extra_aug=False,
    smoke=False,
    seed=1,
    num_workers=2,
):
    """Train one model and log per-epoch metrics to runs/<name>/log.csv.

    Resume-safe: re-running the call continues from the last saved epoch.
    extra_aug=True: add Gaussian noise + random-resize on top of AugMix
    (used by the wrnx run targeting noise/pixelate corruptions).
    smoke=True: 1 epoch on a small subset, for a quick end-to-end check.
    """
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = batch_size or DEFAULT_BATCH[model_name]
    lr = lr or DEFAULT_LR[model_name]
    if smoke:
        epochs, batch_size, subset = 1, 64, 2000
    else:
        subset = None

    run_dir = Path(outdir) / model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(model_name).to(device)
    optimizer = make_optimizer(model_name, model, lr)
    scheduler = make_scheduler(model_name, optimizer, epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    start_epoch, log = load_checkpoint(
        model, optimizer, scheduler, scaler, run_dir / "ckpt.pt", epochs
    )

    train_loader = get_train_loader(
        datadir, batch_size, use_augmix, extra_aug, num_workers, subset
    )
    test_loader = get_test_loader(datadir, 1000, num_workers)
    n_params = sum(p.numel() for p in model.parameters())

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scaler, device
        )
        test_acc = evaluate(model, test_loader, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        dt = time.time() - t0
        log.append(
            {
                "epoch": epoch + 1,
                "lr": current_lr,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_acc": test_acc,
                "epoch_time": dt,
            }
        )
        print(
            f"[{model_name}] epoch {epoch + 1}/{epochs} "
            f"loss {train_loss:.4f} train_acc {train_acc:.4f} "
            f"test_acc {test_acc:.4f} lr {current_lr:.5f} {dt:.0f}s",
            flush=True,
        )
        save_checkpoint(
            model, optimizer, scheduler, scaler, epoch, log, run_dir / "ckpt.pt", epochs
        )
        with open(run_dir / "log.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(log[0].keys()))
            writer.writeheader()
            writer.writerows(log)

    return model, n_params
