from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class LineBox:
    index: int
    x: int
    y: int
    w: int
    h: int


@dataclass
class PipelineResult:
    gray: np.ndarray
    blurred: np.ndarray
    binary: np.ndarray
    otsu_threshold: float
    morph: np.ndarray
    annotated: np.ndarray
    lines: list[LineBox]


def segment_and_count_lines(
    gray: np.ndarray,
    method: str = "otsu_morph",
    kernel_size: int = 5,
    min_line_height: int = 12,
) -> PipelineResult:
    if method not in {"otsu_only", "otsu_morph"}:
        raise ValueError(f"Неизвестный метод: {method}")

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    otsu_thresh, binary = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    if method == "otsu_only":
        morph = binary.copy()
    else:
        clean_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, clean_kernel, iterations=1)
        line_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (max(15, kernel_size * 4), kernel_size)
        )
        morph = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, line_kernel, iterations=1)

    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes: list[tuple[int, int, int, int]] = []
    _, img_w = gray.shape[:2]

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if h >= min_line_height and w >= max(10, int(0.05 * img_w)):
            raw_boxes.append((x, y, w, h))

    raw_boxes.sort(key=lambda b: (b[1], b[0]))
    lines = [LineBox(i + 1, x, y, w, h) for i, (x, y, w, h) in enumerate(raw_boxes)]

    annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for box in lines:
        cv2.rectangle(annotated, (box.x, box.y), (box.x + box.w, box.y + box.h), (0, 200, 0), 2)
        cv2.putText(
            annotated,
            str(box.index),
            (box.x, max(15, box.y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

    return PipelineResult(
        gray=gray,
        blurred=blurred,
        binary=binary,
        otsu_threshold=float(otsu_thresh),
        morph=morph,
        annotated=annotated,
        lines=lines,
    )