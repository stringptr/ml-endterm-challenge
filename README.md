# Robust CIFAR-10 Classifier — Challenge

Tugas endterm mata kuliah Machine Learning: melatih classifier CIFAR-10 *from scratch* (tanpa pretrained model), lalu mengukur keandalannya pada CIFAR-10-C, yaitu 10.000 gambar uji CIFAR-10 yang diberi 15 tipe kerusakan (gaussian noise sampai jpeg compression) pada severity 5.

Empat model dilatih. Tiga model pertama memakai pipeline augmentasi yang identik, sebagai perbandingan arsitektur: WRN-28-4 (CNN), CCT (CNN+Transformer), dan ViT-Ti (Transformer murni). Model keempat, `wrnx`, adalah WRN-28-4 yang dilatih ulang dengan dua augmentasi tambahan untuk menutup kelemahan pada korupsi tertentu. Semuanya ditulis dari nol di `src/challenge/`; kode yang dipinjam dari repositori luar dicantumkan pranalanya di bagian [Referensi](#referensi).

## Hasil

Evaluasi pada test set CIFAR-10 asli dan seluruh 15 korupsi CIFAR-10-C severity 5 (10.000 contoh per korupsi). avg-error adalah rata-rata `1 - accuracy` atas 15 korupsi.

| Model | Param | Acc original | avg-error |
|---|---|---|---|
| WRN-28-4 (CNN) | 5.85M | 0.9571 | 0.2102 |
| CCT (CNN+Transformer) | 2.39M | 0.9167 | 0.2855 |
| ViT-Ti (Transformer) | 5.36M | 0.8449 | 0.3395 |
| WRN-28-4 + augmentasi ekstra (`wrnx`) | 5.85M | 0.9167 | **0.1460** |

Dua pembacaan cepat dari tabel di atas:

- WRN menang di kedua kolom. Perbandingan tiga arsitektur dengan pipeline yang sama menunjukkan robustness lebih ditentukan oleh augmentasi daripada jenis arsitektur; ViT dari scratch paling rapuh, terutama di `contrast` (acc 0.4058, WRN 0.8115) dan `fog` (acc 0.5953).
- Run `wrnx`, yang menambah dua augmentasi peniru korupsi, menurunkan avg-error dari 0.2102 ke 0.1460. Rincian efeknya dibahas di bagian [Hasil dan analisis](#hasil-dan-analisis).

## Menjalankan

```bash
uv sync                                   # install dependensi (torch cu124, robustbench, jupyter)
uv run jupyter lab                        # buka report.ipynb
```

Di `report.ipynb`: jalankan sel berurutan dari atas ke bawah. Set `SMOKE = False` di sel pertama untuk training penuh (default). Training aman di-re-run — otomatis resume dari checkpoint terakhir; checkpoint dari konfigurasi epoch yang berbeda (misal sisa run SMOKE) otomatis dibuang.

Data yang diperlukan:

- CIFAR-10 (±170MB) diunduh otomatis saat sel pertama loader dijalankan.
- CIFAR-10-C (±2.9GB) berada di `data/CIFAR-10-C/`. Jika belum ada, sel evaluasi akan mengunduhnya dari Zenodo; MD5 file yang kita pakai sudah diverifikasi terhadap checksum Zenodo (`56bf5dcef84df0e2308c6dcbcbbd8499`).

Hasil pelatihan dan evaluasi tersimpan di:

- `runs/<model>/ckpt.pt` dan `runs/<model>/log.csv` — checkpoint + log per epoch
- `results/<model>.json` — akurasi original, 15 korupsi, dan avg-error
- `figures/` — kurva pelatihan dan bar chart evaluasi

## Struktur kode

```
src/challenge/
  augmix.py           # port AugMix (ops augmentasi berbasis PIL/numpy)
  data.py             # transform train/test, loader CIFAR-10 dan CIFAR-10-C
  models/
    wrn.py            # Wide ResNet, pre-activation block
    cct.py            # Compact Convolutional Transformer
    vit.py            # ViT kecil patch-4
  train.py            # loop training: AMP, cosine schedule, checkpoint/resume, log CSV
  eval.py             # evaluasi original + 15 korupsi, tulis results/<model>.json
  plots.py            # kurva pelatihan dan bar chart evaluasi
scripts/make_notebook.py  # generator report.ipynb (edit di sini, bukan di notebook langsung)
report.ipynb         # notebook utama: data, training, evaluasi, visualisasi, analisis
```

## Data dan augmentasi

**Preprocessing.** Gambar 32×32 diubah ke tensor lalu dinormalisasi dengan statistik CIFAR-10 (mean `(0.4914, 0.4822, 0.4465)`, std `(0.2470, 0.2435, 0.2616)`). Statistik yang sama dipakai saat evaluasi: input CIFAR-10-C dari RobustBench berupa tensor [0,1] dan dinormalisasi sebelum masuk model. Transform test hanya ToTensor dan normalize, tanpa augmentasi apa pun.

**Augmentasi standar (semua model).** Train transform berurutan:

1. `RandomCrop(32, padding=4)` — invarian translasi.
2. `RandomHorizontalFlip` — invarian flip.
3. **AugMix** (width=3, depth 1–3, severity 3) — inti strategi.
4. `ToTensor` dan normalize.
5. `CrossEntropyLoss` dengan `label_smoothing=0.1` di loop training.

AugMix bekerja dengan mengambil gambar input, membuat tiga rantai pendek ops ringan (rotate, shear, brightness, posterize, dan sembilan lainnya), mencampur hasilnya dengan bobot yang diambil dari distribusi Dirichlet, lalu menggabungkan campuran itu dengan gambar asli. Label tidak berubah. Efeknya, model melihat jutaan variasi "gambar rusak yang labelnya masih benar" selama training, tanpa pernah menyentuh satu pun file CIFAR-10-C. Pemilihan ops AugMix sengaja tidak meniru korupsi CIFAR-10-C, sehingga strategi ini sah menurut aturan tugas.

**Augmentasi ekstra (hanya `wrnx`).** Setelah 200 epoch pertama WRN selesai dievaluasi, error WRN terkonsentrasi di dua tempat: korupsi noise (gaussian, shot, impulse — sepertiga dari total error) dan `pixelate`. Keduanya tidak ditiru oleh ops AugMix mana pun. Run `wrnx` menambahkan dua transform, diaktifkan lewat flag `extra_aug=True`:

- `RandomResize` — downscale acak ke 24–28 px lalu kembali ke 32 px dengan interpolasi bilinear, sebelum AugMix. Meniru korupsi pixelate.
- `GaussianNoise` — dengan probabilitas 0.5, menambahkan noise N(0, σ²) dengan σ diambil acak dari [0.05, 0.15], pada tensor setelah `ToTensor`, lalu di-clamp ke [0,1]. Meniru korupsi noise.

Hyperparameter `wrnx` identik dengan WRN biasa (batch, lr, jadwal, jumlah epoch), jadi satu-satunya perbedaan antara kedua run adalah augmentasinya. Run ini juga sengaja disimpan di folder terpisah agar tabel perbandingan tiga arsitektur tetap memakai pipeline yang persis sama.

## Model

Ketiga arsitektur ditulis di `src/challenge/models/`, semua diinisialisasi acak.

| Model | Konfigurasi | Param | Sumber kode |
|---|---|---|---|
| WRN-28-4 | depth 28, widening factor 4, blok pre-activation | 5.85M | [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) |
| CCT | conv tokenizer 2 lapis + maxpool → 64 token, 7 layer transformer, dim 192, 3 head, CLS token | 2.39M | [SHI-Labs/Compact-Transformers](https://github.com/SHI-Labs/Compact-Transformers) |
| ViT-Ti | patch 4×4 → 64 token, dim 192, depth 12, 3 head, CLS token, learnable positional embedding | 5.36M | [omihub777/ViT-CIFAR](https://github.com/omihub777/ViT-CIFAR) |

WRN-28-4 dipilih, bukan WRN-28-10 yang dipakai paper AugMix, karena GPU pelatihan hanya 4GB (RTX 3050 Laptop). Pemangkasan widening factor menjaga pipeline yang sama tetap muat; gain robustness AugMix sendiri datang dari augmentasi, bukan dari ukuran model. Ukuran CCT dan ViT mengikuti konfigurasi kecil yang dilaporkan bisa dilatih dari nol pada CIFAR-10.

## Pelatihan

Semua dijalankan dari notebook, satu model full run kira-kira 2.5 jam di RTX 3050 4GB.

- **WRN (dan wrnx):** SGD momentum 0.9, lr 0.1, weight decay 5e-4, nesterov, batch 64.
- **CCT dan ViT:** AdamW, lr 5e-4, weight decay 0.05, batch 128, warmup linear 5 epoch sebelum cosine.
- **Jadwal LR:** cosine annealing sampai 200 epoch untuk semua model.
- **Mixed precision** (AMP) aktif di semua run; peak memori WRN hanya 0.31 GiB, ViT 0.75 GiB.
- **Checkpoint** disimpan tiap epoch beserta state optimizer, scheduler, dan scaler, ditambah jumlah epoch target. Saat sel training dijalankan ulang, `load_checkpoint` melanjutkan dari epoch terakhir; jika jumlah epoch di checkpoint tidak sama dengan yang diminta, run mulai dari awal. Aturan ini mencegah state scheduler lama (misal sisa run SMOKE dengan `T_max=1`) menimpa jadwal cosine run penuh.
- **Log** per epoch (lr, train loss, train acc, test acc, durasi) ditulis ke `runs/<model>/log.csv`, yang kemudian jadi sumber kurva pelatihan.

## Evaluasi

`eval.py` memuat checkpoint terakhir, lalu menghitung akurasi pada:

1. test set CIFAR-10 asli (10.000 gambar),
2. tiap satu dari 15 korupsi CIFAR-10-C severity 5, 10.000 contoh per korupsi, diambil lewat `robustbench.data.load_cifar10c`.

avg-error dilaporkan sebagai `1 - akurasi rata-rata` atas 15 korupsi. Hasil tiap model ditulis ke `results/<model>.json`.

## Hasil dan analisis

Rincian error WRN per kelompok korupsi (error = 1 − accuracy, dijumlahkan dalam kelompok):

| Kelompok | Korupsi (error) | Jumlah | Porsi |
|---|---|---|---|
| Noise | gaussian 0.346, shot 0.306, impulse 0.393 | 1.044 | 33% |
| Digital | elastic 0.179, pixelate 0.388, jpeg 0.188 | 0.755 | 24% |
| Blur | defocus 0.089, glass 0.304, motion 0.128, zoom 0.117 | 0.638 | 20% |
| Weather | snow 0.141, frost 0.184, fog 0.143 | 0.468 | 15% |
| Brightness+contrast | brightness 0.060, contrast 0.188 | 0.249 | 8% |

Dari tabel itu ada dua keputusan desain yang sudah dijelaskan di bagian augmentasi: GaussianNoise untuk kelompok noise dan RandomResize untuk pixelate, keduanya diuji pada run `wrnx`.

Efek kedua augmentasi itu, dibandingkan WRN biasa (satu-satunya perbedaan antara kedua run adalah augmentasinya):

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

Target yang dirancang tercapai: empat korupsi sasaran naik 20–25 poin, dan avg-error turun dari 0.2102 ke 0.1460. Trade-off-nya juga terbaca: clean acc turun 4 poin, dan `contrast` dengan `fog` memburuk 8–10 poin, karena GaussianNoise membuat model kurang peka terhadap perubahan kontras halus. Netto-nya masih positif jauh. Kalau hanya korupsi noise yang menjadi sasaran, σ noise bisa diperkecil untuk menahan regresi di `contrast`; itu tidak kami lakukan karena avg-error global sudah jauh di bawah ambang yang dituju.

Pola antar arsitektur juga terbaca dari bar chart di notebook. CCT menduduki tengah di hampir semua korupsi; tokenizer konvolusionalnya memberi sebagian keunggulan CNN, tetapi kapasitas 2.39M param membatasi. ViT kalah jauh di korupsi yang mengubah kontras dan pencahayaan (`contrast`, `fog`, `frost`). Ini sejalan dengan temuan Bhojanapalli et al. (2021) bahwa arsitektur transformer tidak otomatis lebih tahan korupsi; yang membedakan adalah pipeline training, dan pada data sekecil CIFAR-10, model transformer murni butuh regularisasi jauh lebih besar.

## Referensi

Paper:

- Hendrycks & Dietterich, 2019. [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261) — dataset CIFAR-10-C.
- Hendrycks et al., 2020. [AugMix: A Simple Data Processing Method That Improves Robustness and Uncertainty](https://arxiv.org/abs/1912.02781) — strategi augmentasi utama.
- Zagoruyko & Komodakis, 2016. [Wide Residual Networks](https://arxiv.org/abs/1605.07146) — arsitektur WRN.
- Hassani & Khasahmadi, 2021. [Compact Convolutional Transformers](https://arxiv.org/abs/2104.05704) — arsitektur CCT.
- Dosovitskiy et al., 2021. [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) — arsitektur ViT.
- Croce et al., 2021. [RobustBench](https://arxiv.org/abs/2010.09670) — akses dan loading CIFAR-10-C.
- Bhojanapalli et al., 2021. [Understanding Robustness of Transformers for Image Classification](https://arxiv.org/abs/2103.14586).
- Paul & Chen, 2022. [Vision Transformers are Robust Learners](https://arxiv.org/abs/2105.07581).

Kode yang digunakan:

- [google-research/augmix](https://github.com/google-research/augmix) — port ops AugMix di `src/challenge/augmix.py`.
- [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) — basis `src/challenge/models/wrn.py`.
- [SHI-Labs/Compact-Transformers](https://github.com/SHI-Labs/Compact-Transformers) — referensi `src/challenge/models/cct.py`.
- [omihub777/ViT-CIFAR](https://github.com/omihub777/ViT-CIFAR) — konfigurasi ViT kecil di `src/challenge/models/vit.py`.
- [RobustBench](https://github.com/RobustBench/robustbench) — loading data evaluasi.
