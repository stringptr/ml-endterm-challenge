"""Evaluate checkpoints on CIFAR-10 test and all 15 CIFAR-10-C corruptions (severity 5)."""
import json
from pathlib import Path

import torch

from challenge.data import CORRUPTIONS, get_cifar10c_loader, get_test_loader
from challenge.models import build_model
from challenge.train import evaluate


def load_trained(model_name, ckpt_path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name).to(device)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def eval_model(model_name, ckpt_path, datadir="data", outdir="results",
               device=None, smoke=False):
    """Returns dict: accuracy on original test set + each corruption, and avg-error."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained(model_name, ckpt_path, device)
    results = {}

    test_loader = get_test_loader(datadir, 1000, subset=500 if smoke else None)
    results["original"] = evaluate(model, test_loader, device)

    n_examples = 500 if smoke else 10000
    for corr in CORRUPTIONS:
        loader = get_cifar10c_loader(corr, 5, n_examples, datadir, 1000)
        results[corr] = evaluate(model, loader, device)
        print(f"[{model_name}] {corr}: {results[corr]:.4f}", flush=True)

    avg_error = 1 - sum(results[c] for c in CORRUPTIONS) / len(CORRUPTIONS)
    out = {"model": model_name, "results": results, "avg_error": avg_error}
    Path(outdir).mkdir(exist_ok=True)
    with open(Path(outdir) / f"{model_name}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[{model_name}] avg-error (CIFAR-10-C sev 5): {avg_error:.4f}")
    return out
