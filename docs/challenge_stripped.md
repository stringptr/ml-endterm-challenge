# Machine Learning Challenge

- Tugas individu
- Open book/reference. Boleh menggunakan repositori kode dari luar asal disertakan pranala ke sumbernya.

## Tantangan: Creating Robust Classifier

Buatlah sebuah model *deep learning* yang dapat melakukan klasifikasi objek visual pada dataset CIFAR-10. Model tersebut tidak hanya memiliki performa yang baik pada gambar asli pada CIFAR-10, tetapi juga mesti handal dalam mengklasifikasi gambar versi yang sudah agak dirusak (corrupted images).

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

1. [**25 poin**] Implementasi *data preprocessing* (termasuk strategi data augmentation, jika ada) beserta penjelasannya.

2. [**35 poin**/**40**] Implementasi arsitektur dan pelatihan model beserta penjelasannya (Gunakan perbandingan CNN, Vision Transformer dan CNN+Transformer untuk mendapatkan bonus +5).

3. [**10 poin**] Visualisasi progress pelatihan (sumbu $x$: epoch, sumbu $y$: training loss dan accoracy)

4. [**10 poin**] Penyajian/visualisasi hasil evaluasi (*accuracy* atau *error*) keseluruhan

$$\mathrm{error} = 1 - \mathrm{accuracy}$$

1. [**20 poin**] Jika hasil evaluasi pada CIFAR-10-C menghasilkan angka error rata-rata ($\text{avg-error}$) tertentu, berikut kondisi nilai yang didapatkan:
    - [**+10 poin**] $0.30 \leq \text{avg-error} < 0.35$
    - [**+15 poin**] $0.20 \leq \text{avg-error} < 0.3$
    - [**+20 poin**] $\text{avg-error} < 0.20$

    Diagram batang di bawah ini merupakan contoh hasil yang akan mendapatkan skor +10 poin (error rata-rata dari `gaussian_noise` hingga `jpeg_compression` di antara 0.30 dan 0.35).

<figure class="image">
    <img src="results_examples2.png" width="600">
    <figcaption>Contoh hasil evaluasi lengkap CIFAR-10 (`train` dan `original`) dan CIFAR-10-C (`gaussian_noise` - `jpeg_compression`)</figcaption>
</figure>
