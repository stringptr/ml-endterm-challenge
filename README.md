# Robust CIFAR-10 Classifier — Challenge

Klasifikasi CIFAR-10 (training from scratch, tanpa pretrained model) yang handal terhadap
korupsi CIFAR-10-C (15 tipe korupsi, severity 5). Tiga arsitektur dibandingkan:
WRN-28-4 (CNN), CCT (CNN+Transformer), ViT-Ti (Transformer murni).

## Menjalankan

```bash
uv sync                                   # install dependensi (torch cu124, robustbench, jupyter)
uv run jupyter lab                        # buka report.ipynb
```

Di `report.ipynb`: jalankan sel berurutan dari atas ke bawah. Set `SMOKE = False` di sel pertama
untuk training penuh (default). Training aman di-re-run — otomatis resume dari checkpoint terakhir.

- Kode modular ada di `src/challenge/` (data, augmix, models, train, eval, plots).
- Checkpoint + log per epoch: `runs/<model>/`. Hasil evaluasi: `results/<model>.json`.
- Angka evaluasi lengkap + bar chart muncul di notebook setelah sel evaluasi.
