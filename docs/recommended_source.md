
## 1. Strategi augmentasi (paling menentukan untuk CIFAR-10-C)

Untuk menembus avg-error < 0.20 pada severity 5, augmentasi biasanya lebih berpengaruh daripada arsitektur.

| Sumber | Inti | Link |
|---|---|---|
| **AugMix** (Hendrycks et al., ICLR 2020) | Mencampur beberapa rantai augmentasi plus Jensen-Shannon consistency loss. Standar baku untuk CIFAR-10-C. | Paper: arxiv.org/abs/1912.02781, kode: github.com/google-research/augmix |
| **PRIME** (Modas et al., CVPR 2022) | Augmentasi berbasis primitif sederhana, tanpa data korupsi. Sering mengungguli AugMix. | arxiv.org/abs/2112.13547, github.com/amodas/PRIME-augmentations |
| **PixMix** (Hendrycks et al., CVPR 2022) | Mencampur gambar dengan pola fraktal. Bagus untuk robustness dan kalibrasi. | arxiv.org/abs/2112.05135, github.com/andyzoujm/pixmix |
| **APR** (Chen et al., ICCV 2021) | Amplitude-phase recombination, efektif untuk noise frekuensi. | arxiv.org/abs/2108.08487 |
| **Mixup / CutMix / TrivialAugment / AutoAugment** | Augmentasi pelengkap yang ringan. | Ada di `torchvision.transforms` dan `torchvision.transforms.v2` |

Catatan: AugMix dan PRIME memang dirancang agar tidak memakai jenis korupsi yang sama dengan CIFAR-10-C, sehingga aman dan sah untuk tugas ini. Jangan melatih memakai data CIFAR-10-C itu sendiri.

## 2. Arsitektur CNN

- **Wide ResNet (WRN-28-10 / WRN-40-2)** (Zagoruyko & Komodakis): arxiv.org/abs/1605.07146. Backbone yang dipakai AugMix dan banyak paper robustness lain.
- **ResNeXt-29** dan **DenseNet**: juga dipakai di benchmark AugMix.
- **kuangliu/pytorch-cifar**: github.com/kuangliu/pytorch-cifar. Kumpulan ResNet, VGG, DenseNet, dan lainnya untuk CIFAR-10, dengan kode ringkas dan mudah dimodifikasi.
- **"How to Train Your ResNet"** (Myrtle.ai / David Page): myrtle.ai/learn/how-to-train-your-resnet. Resep training cepat dari scratch, berguna jika GPU terbatas.
- **ConvMixer** (Trockman & Kolter): arxiv.org/abs/2201.09792, github.com/locuslab/convmixer. Kecil dan sederhana, cukup kuat di CIFAR-10.

## 3. Vision Transformer dari scratch (untuk bonus +5)

ViT standar sulit dilatih dari scratch pada data sekecil CIFAR-10, jadi pilih varian yang dirancang untuk data kecil.

- **ViT-CIFAR**: github.com/omihub777/ViT-CIFAR. Implementasi ViT sederhana untuk CIFAR dari scratch.
- **Compact Convolutional Transformers (CCT)** (Hassani et al.): arxiv.org/abs/2104.05704, github.com/SHI-Labs/Compact-Transformers. Ini juga cocok untuk kategori CNN+Transformer, karena tokenizer-nya berbasis konvolusi.
- **Vision Transformer for Small-Size Datasets** (Lee et al., SPT + LSA): arxiv.org/abs/2112.13492.
- **Escaping the Big Data Paradigm with Compact Transformers**: judul lain dari paper CCT di atas.

## 4. Perbandingan CNN vs ViT terhadap korupsi

Berguna untuk bagian penjelasan dan analisis laporan:

- **Bhojanapalli et al., "Understanding Robustness of Transformers for Image Classification"** (ICCV 2021): arxiv.org/abs/2103.14586.
- **Paul & Chen, "Vision Transformers are Robust Learners"** (AAAI 2022): arxiv.org/abs/2105.07581.
- **Hendrycks & Dietterich, "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations"**: arxiv.org/abs/1903.12261. Paper asli CIFAR-10-C.

## 5. Referensi untuk membandingkan hasil

- **RobustBench**: robustbench.github.io, bagian "Corruptions" untuk CIFAR-10. Isinya daftar model dan paper beserta akurasi korupsinya, sekaligus menunjukkan target yang realistis.

## Saran kombinasi praktis

1. **Baseline kuat**: WRN-28-10 (atau WRN-40-2 jika GPU terbatas) dengan AugMix, label smoothing, dan cosine LR schedule, dilatih 100-200 epoch.
2. **Peningkat tambahan**: PRIME atau PixMix, atau tambahan Gaussian noise ringan dan CutMix.
3. **Untuk bonus**: bandingkan WRN (CNN), CCT (CNN+Transformer), dan ViT-CIFAR atau SPT-LSA ViT (Transformer murni) dengan pipeline augmentasi yang sama.
