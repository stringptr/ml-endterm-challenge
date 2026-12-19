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


md("""# Robust CIFAR-10 Classifier - CNN, ViT, dan CNN+Transformer

Klasifikasi CIFAR-10 dengan model *deep learning* yang dilatih *from scratch* (tanpa pretrained)
dan diuji keandalannya terhadap kerusakan pada **CIFAR-10-C** (15 tipe korupsi, severity 5).

**Struktur kode** (modular di `src/challenge/`):
- `augmix.py` - port AugMix (Hendrycks et al., ICLR 2020) dari [google-research/augmix](https://github.com/google-research/augmix)
- `data.py` - loader CIFAR-10 (train/test) + CIFAR-10-C via [RobustBench](https://github.com/RobustBench/robustbench)
- `models/wrn.py` - Wide ResNet (CNN), basis [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar)
- `models/cct.py` - Compact Convolutional Transformer (CNN+Transformer), basis [SHI-Labs/Compact-Transformers](https://github.com/SHI-Labs/Compact-Transformers)
- `models/vit.py` - ViT kecil patch-4 (Transformer murni), konfigurasi ViT-Ti ala [omihub777/ViT-CIFAR](https://github.com/omihub777/ViT-CIFAR)
- `train.py` - loop training (AMP, cosine schedule, checkpoint/resume)
- `eval.py` + `plots.py` - evaluasi & visualisasi

**Cara pakai**: jalankan sel berurutan dari atas ke bawah. Sel training aman di-re-run -
otomatis lanjut dari checkpoint terakhir. Estimasi waktu tiap model ±2-4 jam di RTX 3050 4GB.""")

code("""import sys, pathlib
sys.path.insert(0, str(pathlib.Path("src").resolve()))

# SMOKE=True: jalur cepat untuk verifikasi notebook end-to-end (1 epoch, subset kecil).
# Set SMOKE=False untuk training penuh.
SMOKE = False

DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
print("device:", DEVICE)""")

md("""## 1. Data Preprocessing & Augmentation (Kriteria 1)

**Preprocessing**: gambar 32×32 di-`ToTensor` lalu dinormalisasi dengan mean/std statistik CIFAR-10.
Data uji CIFAR-10-C dinormalisasi dengan statistik yang sama (input dari RobustBench berupa tensor [0,1]).

**Data augmentation** (train saja):
1. `RandomCrop(32, padding=4)` - translasi invariance.
2. `RandomHorizontalFlip` - flip invariance.
3. **AugMix** (width=3, depth 1-3, severity 3) - inti strategi robustness. AugMix mencampur 3 rantai
   augmentasi ringan (rotate, shear, brightness, dll.) dengan bobot Dirichlet, menghasilkan gambar
   "korup tapi label tetap benar", sehingga model belajar invarian terhadap korupsi tanpa pernah
   melihat data CIFAR-10-C. Ini memenuhi aturan tugas: **tidak ada data korupsi dipakai saat training**,
   dan AugMix bukan pretrained model.
4. `label_smoothing=0.1` pada loss - meringankan over-confidence terhadap pola spesifik.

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
| **CCT** | CNN+Transformer | Conv tokenizer (2 conv+pool -> 64 token) + 7 transformer layer, dim 192 | AdamW lr 5e-4, wd 0.05 |
| **ViT** | Transformer murni | Patch-4 -> 64 token, dim 192, depth 12, 3 heads, CLS token | AdamW lr 5e-4, wd 0.05 |

**Recipe pelatihan**: 200 epoch, cosine LR schedule (ViT/CCT dengan warmup 5 epoch),
AMP mixed precision (hemat memori GPU 4GB), batch 64 (WRN) / 128 (CCT, ViT),
checkpoint otomatis per epoch - sel bisa di-re-run untuk resume.""")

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

md("""### 2d. Training WRN-28-4 + augmentasi ekstra (wrnx)

Variasi tambahan di luar perbandingan 3 model di atas. WRN dilatih ulang dengan **augmentasi
ekstra** (`extra_aug=True`): **Gaussian noise** (p=0.5, σ ~ U[0.05, 0.15]) dan
**random-resize** (downscale 24-28 px lalu kembali ke 32) di atas pipeline AugMix standar.
Tujuannya menambal kelemahan WRN pada kelompok korupsi *noise* (gaussian/shot/impulse -
33% dari total error) dan `pixelate`, yang tidak ditiru oleh ops AugMix.

Run ini terpisah (`runs/wrnx/`) dengan hyperparameter yang identik dengan WRN biasa -
satu-satunya perbedaan adalah augmentasinya, sehingga efeknya bisa diatribusikan dengan
bersih. Perbandingan 3 model di atas tetap apple-to-apple dengan pipeline yang sama.""")

code("""model_wrnx, n_params = train_model("wrnx", epochs=1 if SMOKE else 200,
                                   extra_aug=True, smoke=SMOKE)
print("WRN-28-4+ params:", f"{n_params/1e6:.2f}M")""")

md("""## 3. Visualisasi Progress Pelatihan (Kriteria 3)

Sumbu-x: epoch; sumbu-y: training loss dan accuracy (train & test).""")

code("""from challenge.plots import plot_training
import matplotlib.image as mpimg

for name in ["wrn", "cct", "vit", "wrnx"]:
    out = plot_training(name)
    plt.figure(figsize=(12, 4))
    plt.imshow(mpimg.imread(out)); plt.axis("off"); plt.title(name)
    plt.show()""")

md("""## 4. Evaluasi (Kriteria 4 & 5)

Evaluasi pada test set CIFAR-10 asli + seluruh 15 tipe korupsi CIFAR-10-C severity 5
(10.000 contoh per korupsi, `gaussian_noise` -> `jpeg_compression`). Jalankan setelah
keempat training selesai. CIFAR-10-C diambil dari `data/CIFAR-10-C/` (tar sudah
terverifikasi MD5-nya, tidak perlu download ulang).""")

code("""import json
from pathlib import Path
from challenge.eval import eval_model

NAMES = ["wrn", "cct", "vit", "wrnx"]
for name in NAMES:
    eval_model(name, f"runs/{name}/ckpt.pt", smoke=SMOKE)

results = {name: json.load(open(Path("results") / f"{name}.json")) for name in NAMES}""")

code("""from challenge.plots import plot_results

import matplotlib.image as mpimg

out = plot_results({k: results[k] for k in ["wrn", "cct", "vit"]},
                   filename="eval_3way.png",
                   title="Perbandingan 3 arsitektur (pipeline augmentasi identik)")
plt.figure(figsize=(14, 6))
plt.imshow(mpimg.imread(out)); plt.axis("off")
plt.show()

out = plot_results({k: results[k] for k in ["wrn", "wrnx"]},
                   filename="eval_extra_aug.png",
                   title="Efek augmentasi ekstra: WRN vs WRN+ (hanya beda augmentasi)")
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

### Perbandingan 3 arsitektur (pipeline augmentasi identik)

| Model | Param | Clean acc | avg-error (sev 5) |
|---|---|---|---|
| **WRN-28-4** (CNN) | 5.85M | **0.9571** | **0.2102** |
| CCT (CNN+Transformer) | 2.39M | 0.9167 | 0.2855 |
| ViT (Transformer) | 5.36M | 0.8449 | 0.3395 |

CNN (WRN) menang di **kedua** metrik - akurasi bersih dan keandalan terhadap korupsi -
meski ukurannya di tengah. Temuan ini konsisten dengan literatur: robustness lebih
ditentukan oleh strategi augmentasi (AugMix) daripada jenis arsitektur.

- **CCT** berada di posisi tengah. Tokenizer konvolusionalnya memberi sebagian keunggulan
  CNN (akurasi bersih 0.9167), tetapi kapasitasnya lebih kecil (2.39M param) dan
  perhatian global-nya kurang menguntungkan pada korupsi bertingkat rendah seperti
  `contrast` (acc 0.5260 vs WRN 0.8115).
- **ViT dari scratch** paling rapuh, terutama pada `contrast` (0.4058), `fog` (0.5953),
  dan `frost` (0.6900). Ini sejalan dengan temuan
  [Bhojanapalli et al. 2021](https://arxiv.org/abs/2103.14586) bahwa ViT tidak otomatis
  lebih robust terhadap korupsi - keunggulan robustness Transformer lebih ditentukan
  pipeline training ([Paul & Chen 2022](https://arxiv.org/abs/2105.07581)), dan pada
  data sekecil CIFAR-10 model transformer murni butuh data/regularisasi jauh lebih besar.

### Analisis kelemahan WRN (dasar pemilihan augmentasi ekstra)

Rincian error (1 − acc) WRN per kelompok korupsi:

| Kelompok | Korupsi | Jumlah error | Porsi |
|---|---|---|---|
| Noise | gaussian 0.346, shot 0.306, impulse 0.393 | 1.044 | 33% |
| Digital | elastic 0.179, pixelate 0.388, jpeg 0.188 | 0.755 | 24% |
| Blur | defocus 0.089, glass 0.304, motion 0.128, zoom 0.117 | 0.638 | 20% |
| Weather | snow 0.141, frost 0.184, fog 0.143 | 0.468 | 15% |
| Brightness+contrast | 0.060 + 0.188 | 0.249 | 8% |

Dua kelemahan terbesar: (1) korupsi *noise* - sepertiga dari total error, karena ops AugMix
tidak meniru korupsi noise frekuensi tinggi; (2) `pixelate` - karena tidak ada ops AugMix
yang meniru downscale-upscale. Keduanya dijawab oleh augmentasi ekstra pada run **wrnx**:
Gaussian noise dan random-resize (lihat sel 2d).

### Efek augmentasi ekstra (WRN vs WRN+)

Kedua run memakai hyperparameter yang identik; satu-satunya perbedaan adalah augmentasi.
Perbandingan akurasi pada korupsi sasaran:

| Korupsi | Acc WRN | Acc WRN+ | Δ |
|---|---|---|---|
| gaussian_noise | 0.6542 | 0.8821 | +22.8 |
| shot_noise | 0.6941 | 0.8909 | +19.7 |
| impulse_noise | 0.6074 | 0.8552 | +24.8 |
| pixelate | 0.6117 | 0.8680 | +25.6 |
| glass_blur | 0.6961 | 0.8467 | +15.1 |
| contrast | 0.8115 | 0.7106 | −10.1 |
| fog | 0.8569 | 0.7763 | −8.1 |
| original | 0.9571 | 0.9167 | −4.0 |

Empat korupsi sasaran naik 20-25 poin dan avg-error turun dari 0.2102 ke **0.1460**.
Trade-off-nya: clean acc turun 4 poin, dan `contrast` serta `fog` memburuk 8-10 poin karena
GaussianNoise membuat model kurang peka terhadap perubahan kontras halus. σ noise bisa
diperkecil untuk menahan regresi itu, tetapi tidak diperlukan karena avg-error global sudah
jauh di bawah ambang yang dituju.

### Referensi

- Robustness benchmark: [RobustBench](https://robustbench.github.io),
  paper CIFAR-10-C [Hendrycks & Dietterich 2019](https://arxiv.org/abs/1903.12261).
- Perbandingan robustness CNN vs Transformer:
  [Bhojanapalli et al. 2021](https://arxiv.org/abs/2103.14586),
  [Paul & Chen 2022](https://arxiv.org/abs/2105.07581).
- AugMix: [Hendrycks et al. 2020](https://arxiv.org/abs/1912.02781).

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
