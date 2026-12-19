"""Figures: training curves (criterion 3) and evaluation bar chart (criterion 4)."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from challenge.data import CORRUPTIONS

MODEL_LABELS = {
    "wrn": "WRN-28-4 (CNN)",
    "wrn10": "WRN-28-10 (CNN)",
    "wrnx": "WRN-28-4 + Noise/Resize",
    "cct": "CCT (CNN+Transformer)",
    "vit": "ViT (Transformer)",
}


def plot_training(model_name, log_csv="runs", outdir="figures"):
    """x = epoch, y = training loss + train/test accuracy."""
    path = Path(log_csv) / model_name / "log.csv"
    df = pd.read_csv(path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(df.epoch, df.train_loss)
    ax1.set(
        xlabel="Epoch", ylabel="Training loss", title=f"{model_name} - training loss"
    )
    ax2.plot(df.epoch, df.train_acc, label="train acc")
    ax2.plot(df.epoch, df.test_acc, label="test acc")
    ax2.set(xlabel="Epoch", ylabel="Accuracy", title=f"{model_name} - accuracy")
    ax2.legend()
    fig.tight_layout()
    Path(outdir).mkdir(exist_ok=True)
    out = Path(outdir) / f"training_{model_name}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_results(results, outdir="figures", filename="eval_all.png", title=None):
    """Grouped bar chart: error per corruption for every model + avg-error markers.

    results: dict model_name -> dict with 'results' and 'avg_error' (from eval.py json).
    """
    Path(outdir).mkdir(exist_ok=True)
    categories = ["original"] + CORRUPTIONS
    xs = range(len(categories))
    width = 0.8 / len(results)
    fig, ax = plt.subplots(figsize=(14, 5))
    for i, (name, out) in enumerate(results.items()):
        errors = [1 - out["results"][c] for c in categories]
        ax.bar(
            [x + i * width for x in xs],
            errors,
            width,
            label=f"{MODEL_LABELS.get(name, name)} (avg-error {out['avg_error']:.3f})",
        )
    ax.set_xticks(
        [x + 0.4 - width / 2 for x in xs], categories, rotation=45, ha="right"
    )
    ax.set_ylabel("Error (1 - accuracy)")
    ax.set_title(title or "Evaluasi CIFAR-10 (original) dan CIFAR-10-C (severity 5)")
    ax.axhline(0.3, color="gray", lw=0.8, ls="--")
    ax.axhline(0.2, color="gray", lw=0.8, ls="--")
    ax.legend()
    fig.tight_layout()
    out = Path(outdir) / filename
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
