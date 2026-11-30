"""Image perturbations for the robustness check (ST-08b).

Each perturbation takes a BGR uint8 image and a seed and returns a NEW image of the same size and dtype.
They are deterministic: the same image, level and seed always give the same result, so a robustness run
can be repeated exactly. The levels are plausible shop-floor variations (lighting, soft focus, sensor
noise, a part sitting a little crooked, something in the way), not adversarial attacks.
"""
import math
from collections.abc import Callable

import cv2
import numpy as np

Perturbation = Callable[[np.ndarray, int], np.ndarray]


def _check(img: np.ndarray) -> None:
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("expected a BGR uint8 image of shape (H, W, 3)")
    if img.shape[0] < 2 or img.shape[1] < 2:
        raise ValueError("image is too small")


def _to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def brightness(img: np.ndarray, delta: float) -> np.ndarray:
    """Multiply intensities by (1 + delta). delta=-0.3 is 30% darker."""
    _check(img)
    if not -0.9 <= delta <= 2.0:
        raise ValueError("brightness delta must be in [-0.9, 2.0]")
    return _to_u8(img.astype(np.float32) * (1.0 + delta))


def contrast(img: np.ndarray, factor: float) -> np.ndarray:
    """Stretch (factor > 1) or flatten (factor < 1) intensities around the image mean."""
    _check(img)
    if not 0.1 <= factor <= 3.0:
        raise ValueError("contrast factor must be in [0.1, 3.0]")
    x = img.astype(np.float32)
    return _to_u8((x - x.mean()) * factor + x.mean())


def blur(img: np.ndarray, kernel: int) -> np.ndarray:
    """Gaussian blur with an odd kernel size. kernel=1 changes nothing."""
    _check(img)
    if kernel < 1 or kernel % 2 == 0:
        raise ValueError("blur kernel must be a positive odd number")
    if kernel == 1:
        return img.copy()
    return cv2.GaussianBlur(img, (kernel, kernel), 0)


def noise(img: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    """Add Gaussian noise with standard deviation sigma (in 0-255 intensity units)."""
    _check(img)
    if not 0 <= sigma <= 100:
        raise ValueError("noise sigma must be in [0, 100]")
    if sigma == 0:
        return img.copy()
    rng = np.random.default_rng(seed)
    return _to_u8(img.astype(np.float32) + rng.normal(0.0, sigma, img.shape).astype(np.float32))


def rotate(img: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate about the centre, keeping the image size. Edges are filled by repeating the border pixels."""
    _check(img)
    if abs(degrees) > 45:
        raise ValueError("rotation must be within +-45 degrees")
    if degrees == 0:
        return img.copy()
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def occlude(img: np.ndarray, area_fraction: float, seed: int) -> np.ndarray:
    """Cover a rectangle (same aspect as the image) holding area_fraction of the image with mid-grey.
    The position is chosen from the seed, so it can hide any part of the scene."""
    _check(img)
    if not 0 < area_fraction <= 0.5:
        raise ValueError("occlusion area fraction must be in (0, 0.5]")
    h, w = img.shape[:2]
    s = math.sqrt(area_fraction)
    pw, ph = max(1, round(w * s)), max(1, round(h * s))
    rng = np.random.default_rng(seed)
    x0 = int(rng.integers(0, w - pw + 1))
    y0 = int(rng.integers(0, h - ph + 1))
    out = img.copy()
    out[y0:y0 + ph, x0:x0 + pw] = 127
    return out


# family -> [(label, function(img, seed))]. Labels are used in reports and CSV files.
PERTURBATIONS: dict[str, list[tuple[str, Perturbation]]] = {
    "brightness": [(f"brightness{d:+d}%", (lambda im, s, d=d: brightness(im, d / 100))) for d in (-30, -15, 15, 30)],
    "contrast": [(f"contrast x{f:g}", (lambda im, s, f=f: contrast(im, f))) for f in (0.7, 1.3)],
    "blur": [(f"blur k={k}", (lambda im, s, k=k: blur(im, k))) for k in (5, 9)],
    "noise": [(f"noise sigma={g}", (lambda im, s, g=g: noise(im, g, s))) for g in (5, 15)],
    "rotation": [(f"rotate {d:+g} deg", (lambda im, s, d=d: rotate(im, d))) for d in (-5, -2, 2, 5)],
    "occlusion": [(f"occlude {int(a * 100)}%", (lambda im, s, a=a: occlude(im, a, s))) for a in (0.05, 0.10)],
}


def select(families: list[str] | None) -> list[tuple[str, str, Perturbation]]:
    """(family, label, function) for the chosen families, or all of them."""
    names = families or list(PERTURBATIONS)
    unknown = [n for n in names if n not in PERTURBATIONS]
    if unknown:
        raise ValueError(f"unknown perturbation family {unknown}; choose from {sorted(PERTURBATIONS)}")
    return [(fam, label, fn) for fam in names for label, fn in PERTURBATIONS[fam]]