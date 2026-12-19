"""Port of AugMix (Hendrycks et al., ICLR 2020).

Source: https://github.com/google-research/augmix (pytorch/augmix.py).
"""

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

MAX_TRANSLATE = 10
MAX_SHEAR = 0.3
MAX_ROTATE = 30


def _int_parameter(level, maxval):
    return int(level * maxval / 10)


def _float_parameter(level, maxval):
    return float(level) * maxval / 10.0


def _sample_level(n):
    return np.random.uniform(low=0.1, high=n)


def _pil(img):
    return Image.fromarray(img)


def _np(pil):
    return np.asarray(pil)


def autocontrast(img, _):
    return _np(ImageOps.autocontrast(_pil(img)))


def equalize(img, _):
    return _np(ImageOps.equalize(_pil(img)))


def rotate(img, level):
    degrees = _int_parameter(level, MAX_ROTATE)
    if np.random.random() < 0.5:
        degrees = -degrees
    return _np(_pil(img).rotate(degrees, resample=Image.BILINEAR))


def solarize(img, level):
    thresh = 256 - _int_parameter(level, 256)
    return _np(ImageOps.solarize(_pil(img), thresh))


def color(img, level):
    factor = 0.1 + _sample_level(1.8)
    if np.random.random() < 0.5:
        factor = _float_parameter(level, 1.8) + 1.0
    return _np(ImageEnhance.Color(_pil(img)).enhance(factor))


def posterize(img, level):
    bits = _int_parameter(level, 4)
    return _np(ImageOps.posterize(_pil(img), 4 - bits))


def contrast(img, level):
    factor = 0.1 + _sample_level(1.8)
    if np.random.random() < 0.5:
        factor = _float_parameter(level, 1.8) + 1.0
    return _np(ImageEnhance.Contrast(_pil(img)).enhance(factor))


def brightness(img, level):
    factor = 0.1 + _sample_level(1.8)
    if np.random.random() < 0.5:
        factor = _float_parameter(level, 1.8) + 1.0
    return _np(ImageEnhance.Brightness(_pil(img)).enhance(factor))


def sharpness(img, level):
    factor = 0.1 + _sample_level(1.8)
    if np.random.random() < 0.5:
        factor = _float_parameter(level, 1.8) + 1.0
    return _np(ImageEnhance.Sharpness(_pil(img)).enhance(factor))


def shear_x(img, level):
    magnitude = _float_parameter(level, MAX_SHEAR)
    if np.random.random() < 0.5:
        magnitude = -magnitude
    return _np(
        _pil(img).transform(
            img.shape[:2],
            Image.AFFINE,
            (1, magnitude, 0, 0, 1, 0),
            resample=Image.BILINEAR,
        )
    )


def shear_y(img, level):
    magnitude = _float_parameter(level, MAX_SHEAR)
    if np.random.random() < 0.5:
        magnitude = -magnitude
    return _np(
        _pil(img).transform(
            img.shape[:2],
            Image.AFFINE,
            (1, 0, 0, magnitude, 1, 0),
            resample=Image.BILINEAR,
        )
    )


def translate_x(img, level):
    magnitude = _int_parameter(level, MAX_TRANSLATE)
    if np.random.random() < 0.5:
        magnitude = -magnitude
    return _np(
        _pil(img).transform(
            img.shape[:2],
            Image.AFFINE,
            (1, 0, magnitude, 0, 1, 0),
            resample=Image.BILINEAR,
        )
    )


def translate_y(img, level):
    magnitude = _int_parameter(level, MAX_TRANSLATE)
    if np.random.random() < 0.5:
        magnitude = -magnitude
    return _np(
        _pil(img).transform(
            img.shape[:2],
            Image.AFFINE,
            (1, 0, 0, 0, 1, magnitude),
            resample=Image.BILINEAR,
        )
    )


AUGMENTATIONS = [
    autocontrast,
    equalize,
    rotate,
    solarize,
    color,
    posterize,
    contrast,
    brightness,
    sharpness,
    shear_x,
    shear_y,
    translate_x,
    translate_y,
]


def augment_and_mix(image, severity=3, width=3, depth=-1, alpha=1.0):
    """Apply AugMix to a numpy uint8 image (H, W, C). Returns uint8."""
    ws = np.float32(np.random.dirichlet([alpha] * width))
    m = np.float32(np.random.beta(alpha, alpha))
    mix = np.zeros_like(image, dtype=np.float32)
    for i in range(width):
        img_aug = image.copy()
        d = depth if depth > 0 else np.random.randint(1, 4)
        for _ in range(d):
            op = np.random.choice(AUGMENTATIONS)
            img_aug = op(img_aug, severity)
        mix += ws[i] * img_aug.astype(np.float32)
    mixed = (1 - m) * image + m * mix
    return np.clip(mixed, 0, 255).astype(np.uint8)


class AugMix:
    """torchvision-compatible transform: PIL in, PIL out. Apply before ToTensor."""

    def __init__(self, severity=3, width=3, depth=-1, alpha=1.0):
        self.args = (severity, width, depth, alpha)

    def __call__(self, pil_img):
        arr = augment_and_mix(np.asarray(pil_img), *self.args)
        return Image.fromarray(arr)
