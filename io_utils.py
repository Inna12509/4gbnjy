from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def validate_inputs(
    input_dir: Path,
    output_dir: Path,
    kernel_size: int,
    min_line_height: int,
) -> list[Path]:
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Входной каталог не найден: {input_dir}")

    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(f"Размер ядра должен быть положительным нечётным числом: {kernel_size}")

    if min_line_height <= 0:
        raise ValueError(f"Минимальная высота строки должна быть положительной: {min_line_height}")

    files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"Нет поддерживаемых изображений в каталоге: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    return files


def read_grayscale(path: Path) -> np.ndarray:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Неподдерживаемый формат файла: {path.suffix}")

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Не удалось прочитать изображение: {path}")

    return img


def save_image(path: Path, image: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Не удалось сохранить файл: {path}")
    return path


def append_metrics_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file",
        "method",
        "kernel_size",
        "min_line_height",
        "otsu_threshold",
        "line_count",
        "mse",
        "psnr",
        "ssim",
        "elapsed_sec",
    ]
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)