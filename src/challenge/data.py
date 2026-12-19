"""Data loading for CIFAR-10 training and CIFAR-10-C evaluation."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from challenge.augmix import AugMix

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

CORRUPTIONS = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
]


# Extra corruptions simulators for the wrnx run (robustness-targeted variant).
# Simulate pixelate: downscale then restore, with bilinear interpolation.
class RandomResize:
    def __init__(self, sizes=(24, 28)):
        self.sizes = sizes

    def __call__(self, pil_img):
        s = np.random.randint(self.sizes[0], self.sizes[1] + 1)
        small = pil_img.resize((s, s), Image.BILINEAR)
        return small.resize(pil_img.size, Image.BILINEAR)


# Simulate noise corruptions: per-image sigma in [0,1] pixel space, clamped.
class GaussianNoise:
    def __init__(self, p=0.5, sigma=(0.05, 0.15)):
        self.p = p
        self.sigma = sigma

    def __call__(self, tensor):
        if np.random.random() >= self.p:
            return tensor
        sigma = np.random.uniform(*self.sigma)
        noise = torch.randn_like(tensor) * sigma
        return (tensor + noise).clamp(0, 1)


def train_transform(use_augmix=True, extra_aug=False):
    """extra_aug: Gaussian noise + random-resize on top of the standard
    pipeline. Used only by the wrnx run (robustness-targeted variant)."""
    ops = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ]
    if extra_aug:
        ops.append(RandomResize(sizes=(24, 28)))
    if use_augmix:
        ops.append(AugMix(severity=3))
    ops += [transforms.ToTensor()]
    if extra_aug:
        ops.append(GaussianNoise(p=0.5, sigma=(0.05, 0.15)))
    ops += [transforms.Normalize(CIFAR_MEAN, CIFAR_STD)]
    return transforms.Compose(ops)


def test_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )


def get_train_loader(
    datadir="data",
    batch_size=64,
    use_augmix=True,
    extra_aug=False,
    num_workers=2,
    subset=None,
    shuffle=True,
):
    ds = datasets.CIFAR10(
        datadir,
        train=True,
        download=True,
        transform=train_transform(use_augmix, extra_aug),
    )
    if subset is not None:
        ds = torch.utils.data.Subset(ds, range(subset))
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )


def get_test_loader(datadir="data", batch_size=1000, num_workers=2, subset=None):
    ds = datasets.CIFAR10(
        datadir, train=False, download=True, transform=test_transform()
    )
    if subset is not None:
        ds = torch.utils.data.Subset(ds, range(subset))
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )


def get_cifar10c_loader(
    corruption,
    severity=5,
    num_examples=10000,
    datadir="data",
    batch_size=1000,
    num_workers=2,
):
    """CIFAR-10-C eval loader. robustbench returns float tensors in [0, 1];
    normalized with the same stats used at training time."""
    from robustbench.data import load_cifar10c

    x, y = load_cifar10c(num_examples, severity, datadir, False, [corruption])
    mean = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)
    x = (x - mean) / std
    return DataLoader(
        TensorDataset(x, y),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )


def unnormalize(t):
    """(C, H, W) normalized tensor -> uint8 HWC for plotting."""
    t = t * torch.tensor(CIFAR_STD).view(3, 1, 1) + torch.tensor(CIFAR_MEAN).view(
        3, 1, 1
    )
    return (t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def checkpoint_dir(name, outdir="runs"):
    d = Path(outdir) / name
    d.mkdir(parents=True, exist_ok=True)
    return d
