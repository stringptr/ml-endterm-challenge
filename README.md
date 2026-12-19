# Robust CIFAR-10 Classifier - Challenge

Tugas endterm mata kuliah Machine Learning: melatih classifier CIFAR-10 *from scratch* (tanpa pretrained model), lalu mengukur keandalannya pada CIFAR-10-C, yaitu 10.000 gambar uji CIFAR-10 yang diberi 15 tipe kerusakan (gaussian noise sampai jpeg compression) pada severity 5.

Empat model dilatih. Tiga model pertama memakai pipeline augmentasi yang identik, sebagai perbandingan arsitektur: WRN-28-4 (CNN), CCT (CNN+Transformer), dan ViT-Ti (Transformer murni). Model keempat, `wrnx`, adalah WRN-28-4 yang dilatih ulang dengan dua augmentasi tambahan untuk menutup kelemahan pada korupsi tertentu. Semuanya ditulis dari nol di `src/challenge/`, kode yang diambil dari repositori luar dicantumkan referensinya di bagian [Referensi](#referensi).

## Menjalankan

```bash
uv sync                                   # install dependensi (torch cu124, robustbench, jupyter)
uv run jupyter lab                        # buka report.ipynb
```

Di `report.ipynb`: jalankan sel berurutan dari atas ke bawah. Set `SMOKE = False` di sel pertama untuk training penuh (default). Training otomatis resume dari checkpoint terakhir.

Data yang diperlukan:

- CIFAR-10 (±170MB) diunduh otomatis saat sel pertama loader dijalankan.
- CIFAR-10-C (±2.9GB) berada di `data/CIFAR-10-C/`. Jika belum ada, sel evaluasi akan mengunduhnya secara otomatis.

Hasil pelatihan dan evaluasi:

- `runs/<model>/ckpt.pt` dan `runs/<model>/log.csv`, checkpoint dan log per epoch
- `results/<model>.json`, akurasi original, 15 korupsi, dan avg-error
- `figures/`, kurva pelatihan dan bar chart evaluasi

## Struktur kode

```
src/challenge/
  augmix.py           # port AugMix, (Hendrycks et al., ICLR 2020) dari [google-research/augmix](https://github.com/google-research/augmix)
  data.py             # transform train/test, loader CIFAR-10 dan CIFAR-10-C
  models/
    wrn.py            # Wide ResNet, berbasis [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar)
    cct.py            # Compact Convolutional Transformer, berbasis [SHI-Labs/Compact-Transformers](https://github.com/SHI-Labs/Compact-Transformers)
    vit.py            # ViT kecil patch-4, (Transformer murni), konfigurasi ViT-Ti ala [omihub777/ViT-CIFAR](https://github.com/omihub777/ViT-CIFAR)
  train.py            # loop training: AMP, cosine schedule, checkpoint/resume, log CSV
  eval.py             # evaluasi original + 15 korupsi, tulis results/<model>.json
  plots.py            # kurva pelatihan dan bar chart evaluasi
report.ipynb         # notebook utama: data, training, evaluasi, visualisasi, analisis
```

## Referensi

Paper:

- Hendrycks & Dietterich, 2019. [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261) - dataset CIFAR-10-C.
- Hendrycks et al., 2020. [AugMix: A Simple Data Processing Method That Improves Robustness and Uncertainty](https://arxiv.org/abs/1912.02781) - strategi augmentasi utama.
- Zagoruyko & Komodakis, 2016. [Wide Residual Networks](https://arxiv.org/abs/1605.07146) - arsitektur WRN.
- Hassani & Khasahmadi, 2021. [Compact Convolutional Transformers](https://arxiv.org/abs/2104.05704) - arsitektur CCT.
- Dosovitskiy et al., 2021. [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) - arsitektur ViT.
- Croce et al., 2021. [RobustBench](https://arxiv.org/abs/2010.09670) - akses dan loading CIFAR-10-C.
- Bhojanapalli et al., 2021. [Understanding Robustness of Transformers for Image Classification](https://arxiv.org/abs/2103.14586).
- Paul & Chen, 2022. [Vision Transformers are Robust Learners](https://arxiv.org/abs/2105.07581).

Kode yang digunakan:

- [google-research/augmix](https://github.com/google-research/augmix) - port ops AugMix di `src/challenge/augmix.py`.
- [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) - basis `src/challenge/models/wrn.py`.
- [SHI-Labs/Compact-Transformers](https://github.com/SHI-Labs/Compact-Transformers) - referensi `src/challenge/models/cct.py`.
- [omihub777/ViT-CIFAR](https://github.com/omihub777/ViT-CIFAR) - konfigurasi ViT kecil di `src/challenge/models/vit.py`.
- [RobustBench](https://github.com/RobustBench/robustbench) - loading data evaluasi.
