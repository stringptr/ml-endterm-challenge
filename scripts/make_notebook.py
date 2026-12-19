"""Generate report.ipynb. Run: uv run python scripts/make_notebook.py"""
import sys
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md("""# Robust CIFAR-10 Classifier — CNN, ViT, dan CNN+Transformer

Klasifikasi CIFAR-10 dengan model *deep learning* yang dilatih *from scratch* (tanpa pretrained)
dan diuji keandalannya terhadap kerusakan pada **CIFAR-10-C** (15 tipe korupsi, severity 5).

**Struktur kode** (modular di `src/challenge/`):
- `augmix.py` — port AugMix (Hendrycks et al., ICLR 2020) dari [google-research/augmix](https://github.com/google-research/augmix)
- `data.py` — loader CIFAR-10 (train/test) + CIFAR-10-C via [RobustBench](https://github.com/RobustBench/robustbench)
- `models/wrn.py` — Wide ResNet (CNN), basis [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar)
- `models/cct.py` — Compact Convolutional Transformer (CNN+Transformer), basis [SHI-Labs/Compact-Transformers](https://github.com/SHI-Labs/Compact-Transformers)
- `models/vit.py` — ViT kecil patch-4 (Transformer murni), konfigurasi ViT-Ti ala [omihub777/ViT-CIFAR](https://github.com/omihub777/ViT-CIFAR)
- `train.py` — loop training (AMP, cosine schedule, checkpoint/resume)
- `eval.py` + `plots.py` — evaluasi & visualisasi

**Cara pakai**: jalankan sel berurutan dari atas ke bawah. Sel training aman di-re-run —
otomatis lanjut dari checkpoint terakhir. Estimasi waktu tiap model ±2–4 jam di RTX 3050 4GB.""")

code("""import sys, pathlib
sys.path.insert(0, str(pathlib.Path("src").resolve()))

# SMOKE=True: jalur cepat untuk verifikasi notebook end-to-end (1 epoch, subset kecil).
# Set SMOKE=False untuk training penuh.
SMOKE = False

EPOCHS = 1 if SMOKE else {"wrn": 200, "cct": 200, "vit": 200}
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
print("device:", DEVICE)""")

md("""## 1. Data Preprocessing & Augmentation (Kriteria 1)

**Preprocessing**: gambar 32×32 di-`ToTensor` lalu dinormalisasi dengan mean/std statistik CIFAR-10.
Data uji CIFAR-10-C dinormalisasi dengan statistik yang sama (input dari RobustBench berupa tensor [0,1]).

**Data augmentation** (train saja):
1. `RandomCrop(32, padding=4)` — translasi invariance.
2. `RandomHorizontalFlip` — flip invariance.
3. **AugMix** (width=3, depth 1–3, severity 3) — inti strategi robustness. AugMix mencampur 3 rantai
   augmentasi ringan (rotate, shear, brightness, dll.) dengan bobot Dirichlet, menghasilkan gambar
   "korup tapi label tetap benar", sehingga model belajar invarian terhadap korupsi tanpa pernah
   melihat data CIFAR-10-C. Ini memenuhi aturan tugas: **tidak ada data korupsi dipakai saat training**,
   dan AugMix bukan pretrained model.
4. `label_smoothing=0.1` pada loss — meringankan over-confidence terhadap pola spesifik.

Semua model dilatih dengan pipeline augmentasi yang sama agar perbandingan adil.""")

code("""import matplotlib.pyplot as plt
from challenge.data import get_train_loader, unnormalize

train_loader = get_train_loader("data", batch_size=64, use_augmix=True,
                                subset=2000 if SMOKE else None)
raw = get_train_loader("data", batch_size=64, use_augmix=False,
                       subset=2000 if SMOKE else None)

imgs_aug = next(iter(train_loader))[0][:8]
imgs_raw = next(iter(raw))[0][:8]

fig, axes = plt.subplots(2, 8, figsize=(14, 4))
for i in range(8):
    axes[0, i].imshow(unnormalize(imgs_raw[i])); axes[0, i].axis("off")
    axes[1, i].imshow(unnormalize(imgs_aug[i])); axes[1, i].axis("off")
axes[0, 0].set_ylabel("asli"); axes[1, 0].set_ylabel("AugMix")
fig.suptitle("Batch asli vs hasil augmentasi (crop+flip+AugMix)")
plt.show()""")

md("""## 2. Arsitektur & Pelatihan (Kriteria 2)

Tiga arsitektur dilatih dari scratch dengan pipeline augmentasi yang sama:

| Model | Kategori | Arsitektur ringkas | Optimizer |
|---|---|---|---|
| **WRN-28-4** | CNN | Wide ResNet depth 28, widening 4, pre-activation block | SGD momentum 0.9, lr 0.1, wd 5e-4 |
| **CCT** | CNN+Transformer | Conv tokenizer (2 conv+pool → 64 token) + 7 transformer layer, dim 192 | AdamW lr 5e-4, wd 0.05 |
| **ViT** | Transformer murni | Patch-4 → 64 token, dim 192, depth 12, 3 heads, CLS token | AdamW lr 5e-4, wd 0.05 |

**Recipe pelatihan**: 200 epoch, cosine LR schedule (ViT/CCT dengan warmup 5 epoch),
AMP mixed precision (hemat memori GPU 4GB), batch 64 (WRN) / 128 (CCT, ViT),
checkpoint otomatis per epoch — sel bisa di-re-run untuk resume.""")

code("""from challenge.models import build_model

for name in ["wrn", "cct", "vit"]:
    n = sum(p.numel() for p in build_model(name).parameters())
    print(f"{name:>4}: {n/1e6:.2f}M parameters")""")

md("""### 2a. Training WRN-28-4 (CNN)""")

code("""from challenge.train import train_model

model_wrn, n_params = train_model("wrn", epochs=1 if SMOKE else 200, smoke=SMOKE)
print("WRN-28-4 params:", f"{n_params/1e6:.2f}M")""")

md("""### 2b. Training CCT (CNN+Transformer)""")

code("""model_cct, n_params = train_model("cct", epochs=1 if SMOKE else 200, smoke=SMOKE)
print("CCT params:", f"{n_params/1e6:.2f}M")""")

md("""### 2c. Training ViT (Transformer murni)""")

code("""model_vit, n_params = train_model("vit", epochs=1 if SMOKE else 200, smoke=SMOKE)
print("ViT params:", f"{n_params/1e6:.2f}M")""")

md("""## 3. Visualisasi Progress Pelatihan (Kriteria 3)

Sumbu-x: epoch; sumbu-y: training loss dan accuracy (train & test).""")

code("""from challenge.plots import plot_training
import matplotlib.image as mpimg

for name in ["wrn", "cct", "vit"]:
    out = plot_training(name)
    plt.figure(figsize=(12, 4))
    plt.imshow(mpimg.imread(out)); plt.axis("off"); plt.title(name)
    plt.show()""")

md("""## 4. Evaluasi (Kriteria 4 & 5)

Evaluasi pada test set CIFAR-10 asli + seluruh 15 tipe korupsi CIFAR-10-C severity 5
(10.000 contoh per korupsi, `gaussian_noise` → `jpeg_compression`).
Run pertama mengunduh CIFAR-10-C (±3GB) ke `data/`.""")

code("""import json
from pathlib import Path
from challenge.eval import eval_model

for name in ["wrn", "cct", "vit"]:
    eval_model(name, f"runs/{name}/ckpt.pt", smoke=SMOKE)

results = {name: json.load(open(Path("results") / f"{name}.json"))
           for name in ["wrn", "cct", "vit"]}""")

code("""from challenge.plots import plot_results

out = plot_results(results)
import matplotlib.image as mpimg
plt.figure(figsize=(14, 6))
plt.imshow(mpimg.imread(out)); plt.axis("off")
plt.show()

import pandas as pd
df = pd.DataFrame({name: {k: round(v, 4) for k, v in r["results"].items()}
                   for name, r in results.items()})
df.loc["avg-error"] = {name: round(r["avg_error"], 4) for name, r in results.items()}
df.loc["original-acc"] = {name: round(r["results"]["original"], 4) for name, r in results.items()}
df""")

md("""## Analisis

(angka diisi setelah evaluasi)

- Perbandingan CNN vs Transformer terhadap korupsi: lihat bar chart di atas.
  Paper pembanding: [Bhojanapalli et al. 2021](https://arxiv.org/abs/2103.14586),
  [Paul & Chen 2022](https://arxiv.org/abs/2105.07581).
- Referensi robustness benchmark: [RobustBench](https://robustbench.github.io),
  paper CIFAR-10-C [Hendrycks & Dietterich 2019](https://arxiv.org/abs/1903.12261).

### Pranala sumber kode yang digunakan
- AugMix: https://github.com/google-research/augmix (port ops di `src/challenge/augmix.py`)
- Wide ResNet: https://github.com/kuangliu/pytorch-cifar
- CCT: https://github.com/SHI-Labs/Compact-Transformers (paper: https://arxiv.org/abs/2104.05704)
- ViT-CIFAR: https://github.com/omihub777/ViT-CIFAR (paper ViT: https://arxiv.org/abs/2010.11929)
- RobustBench: https://github.com/RobustBench/robustbench""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parent.parent / "report.ipynb"
nbf.write(nb, out)
print("wrote", out)
