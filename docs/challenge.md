# Machine Learning - Challenge UAS 
Disusun oleh Muhammad Fahmy Nadhif 

- Tugas individu 
- Open book/reference. Boleh menggunakan repositori kode dari luar asal disertakan pranala ke sumbernya.
- Total nilai: 100 dengan tambahan nilai UAS sampai dengan 33 poin


## Tantangan: Creating Robust Classifier
Buatlah sebuah model *deep learning* yang dapat melakukan klasifikasi objek visual pada dataset CIFAR-10. Model tersebut tidak hanya memiliki performa yang baik pada gambar asli pada CIFAR-10, tetapi juga mesti handal dalam mengklasifikasi gambar versi yang sudah agak dirusak (corrupted images).

Berikut penjelasan lebih lanjut mengenai dataset yang digunakan.

### CIFAR-10
CIFAR-10 merupakan dataset yang dibentuk oleh tim riset [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html), terdiri dari 60,000 gambar RGB (50,000 train dan 10,000 test) berdimensi 32x32. CIFAR-10 memiliki 10 kelas / kategori objek: *airplane*, *automobile*, *bird*, *cat*, *deer*, *dog*, *frog*, *horse*, *ship*, *truck*.

Dataset CIFAR-10 dapat dengan mudah diakses pada PyTorch dengan menggunakan library `torchvision`.

```python
from torchvision import datasets

train_data = datasets.CIFAR10(
    ...,
    train=True,
    download=True,
    ...
)

test_data = datasets.CIFAR10(
    ...,
    train=False,
    download=True,
    ...
)
```


### CIFAR-10-C
CIFAR-10-C merupakan dataset yang dibentuk oleh ([Hendrycks and Dietterich, ICLR2019](https://arxiv.org/pdf/1903.12261v1.pdf)) untuk melakukan *benchmarking* kehandalan berbagai *deep learning classifiers* terhadap berbagai kerusakan atau *noise* pada gambar objek.

CIFAR-10-C berasal dari sampel uji CIFAR-10 yang asli, lalu diberikan variasi dengan berbagai jenis kerusakan (*corruption*) dan tingkat *severity*. Terdapat 15 jenis keruasakan dan 5 tingkatan *severity* pada dataset CIFAR-10-C.

<figure class="image">
    <img src="horse-cifar10c.png" width="600">
    <figcaption>Sampel CIFAR-10-C untuk objek `horse`. Tipe kerusakan (dari kiri-atas ke kanan-bawah): `original`, `gaussian_noise`, `shot_noise`, `impulse_noise`, `defocus_blur`, `glass_blur`, `motion_blur`, `zoom_blur`, `snow`, `frost`, `fog`, `brightness`, `contrast`, `elastic_transform`, `pixelate`, `jpeg_compression`</figcaption>
</figure>

Dataset CIFAR-10-C dapat diakses dan diunduh dengan menggunakan [RobustBench](https://github.com/RobustBench/robustbench) ([Croce et al. NeurIPS2021](https://arxiv.org/abs/2010.09670)).

Berikut contoh pengaksesan dataset CIFAR-10-C dengan RobustBench.

`pip install git+https://github.com/RobustBench/robustbench.git`

```python
from robustbench.data import load_cifar10c

NUM_EXAMPLES = 10000
SEVERITY = 5
DATADIR = "data"
SHUFFLE = False
CORRUPTION_TYPE = "gaussian_noise"

x_test, y_test = load_cifar10c(
    NUM_EXAMPLES,
    SEVERITY, DATADIR, SHUFFLE,
    [CORRUPTION_TYPE]
)
```

## Kriteria Penilaian
Tugas Anda adalah membentuk sebuah *deep learning classifier* yang dilatih dengan *training set* dari CIFAR-10, lalu melakukan evaluasi empiris berdasarkan data uji dari CIFAR-10 itu sendiri (`original`) dan seluruh data uji pada CIFAR-10-C (dari `gaussian_noise` hingga `jpeg_compression`). Tingkat severity dari CIFAR-10-C yang digunakan adalah `SEVERITY=5`.

Anda dibebaskan untuk menggunakan strategi pelatihan model apapun, dengan menggunakan *training from scratch* dan **tidak boleh**  menggunakan model yang sudah dilakukan pralatih (pretrained model).

Berikut ini kelengkapan yang akan dinilai:

1. [__25 poin__] Implementasi *data preprocessing* (termasuk strategi data augmentation, jika ada) beserta penjelasannya.

2. [__35 poin__/__40__] Implementasi arsitektur dan pelatihan model beserta penjelasannya (Gunakan perbandingan CNN, Vision Transformer dan CNN+Transformer untuk mendapatkan bonus +5).

3. [__10 poin__] Visualisasi progress pelatihan (sumbu $x$: epoch, sumbu $y$: training loss dan accoracy)

4. [__10 poin__] Penyajian/visualisasi hasil evaluasi (*accuracy* atau *error*) keseluruhan 

$$\mathrm{error} = 1 - \mathrm{accuracy}$$

5. [__20 poin__] Jika hasil evaluasi pada CIFAR-10-C menghasilkan angka error rata-rata ($\text{avg-error}$) tertentu, berikut kondisi nilai yang didapatkan:
    - [__+10 poin__] $0.30 \leq \text{avg-error} < 0.35$
    - [__+15 poin__] $0.20 \leq \text{avg-error} < 0.3$
    - [__+20 poin__] $\text{avg-error} < 0.20$

6. Boleh menggunakan bantuan AI, tapi paraphrase your code and understand the explanations.
7. Kriteria penilaian nantinya akan di kali dengan 0,3 misal total yang di dapatkan adalah 90 maka 90x0,3 = 27 begitu juga seterusnya. (Nilai Maksimal jika semua terpenuhi adalah 33)
8. Boleh bekerja sama dengan teman yang lain tetapi ingat "Similaritas kode diatas 50% (**tidak di hitung library**) dengan salah satu teman atau teman yang lain maka nilainya akan 0".
9. Tidak ada Toleransi sedikitpun soal keterlambatan, **nilai 0**.
   
    Diagram batang di bawah ini merupakan contoh hasil yang akan mendapatkan skor +10 poin (error rata-rata dari `gaussian_noise` hingga `jpeg_compression` di antara 0.30 dan 0.35).

<figure class="image">
    <img src="results_examples2.png" width="600">
    <figcaption>Contoh hasil evaluasi lengkap CIFAR-10 (`train` dan `original`) dan CIFAR-10-C (`gaussian_noise` - `jpeg_compression`)</figcaption>
</figure>

## Luaran
Luaran utama dari tugas ini adalah file jupyter notebook (`*.ipynb`) dan/atau python scripts (`*.py`) berisikan implementasi solusi dari tantangan di atas. Seluruh file utama maupun pendukung (dipersilahkan untuk menyertakan berkas-berkas lain yang dianggap perlu) disimpan dalam file zip dengan format **KELAS_NIM_NAMA LENGKAP_UASML_2026.zip**.

## Waktu Pengerjaan dan Pengumpulan
Tugas ini dikerjakan dalam periode 1 hari, dikumpulkan via platform Google Classroom (14 jam).
- Waktu mulai: **Sabtu, 19 Desember 2026, 09:00 WIB**
- Waktu penutupan: **Sabtu, 19 Desember 2026, 23:59 WIB**

