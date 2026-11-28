from __future__ import annotations

import time
from typing import Callable, TypeVar

import cv2
import numpy as np

T = TypeVar("T")


def compute_mse(reference: np.ndarray, target: np.ndarray) -> float:
    ref_f = reference.astype(np.float64)
    tgt_f = target.astype(np.float64)
    return float(np.mean((ref_f - tgt_f) ** 2))


def compute_psnr(reference: np.ndarray, target: np.ndarray, max_val: float = 255.0) -> float:
    mse_val = compute_mse(reference, target)
    if mse_val == 0.0:
        return float("inf")
    return float(10.0 * np.log10((max_val ** 2) / mse_val))


def compute_ssim(reference: np.ndarray, target: np.ndarray, data_range: int = 255) -> float:
    x = reference.astype(np.float64)
    y = target.astype(np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
    sigma_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
    sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = num / np.where(den == 0.0, 1e-12, den)
    return float(np.mean(ssim_map))


def measure_execution(func: Callable[..., T], *args: object, **kwargs: object) -> tuple[T, float]:
    start = time.perf_counter()
    result = func(*args, **kwargs)
    return result, time.perf_counter() - start