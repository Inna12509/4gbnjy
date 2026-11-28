from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from io_utils import append_metrics_csv, read_grayscale, save_image, validate_inputs
from metrics import compute_mse, compute_psnr, compute_ssim, measure_execution
from processing import segment_and_count_lines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Вариант 16: порог Оцу, морфология, поиск строк и подсчёт числа строк."
    )
    parser.add_argument("--input", required=True, type=Path, help="Входной каталог с изображениями")
    parser.add_argument("--output", required=True, type=Path, help="Выходной каталог для результатов")
    parser.add_argument("--method", default="otsu_morph", choices=["otsu_only", "otsu_morph"])
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--min-line-height", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    np.random.seed(args.seed)

    try:
        files = validate_inputs(args.input, args.output, args.kernel_size, args.min_line_height)
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    csv_path = args.csv if args.csv is not None else args.output / "metrics.csv"
    rows: list[dict[str, object]] = []
    count = 0

    for src_path in files:
        try:
            gray = read_grayscale(src_path)
            res, elapsed = measure_execution(
                segment_and_count_lines,
                gray,
                method=args.method,
                kernel_size=args.kernel_size,
                min_line_height=args.min_line_height,
            )

            stem = src_path.stem
            stage_dir = args.output / stem
            save_image(stage_dir / f"{stem}_01_gray.png", res.gray)
            save_image(stage_dir / f"{stem}_02_blur.png", res.blurred)
            save_image(stage_dir / f"{stem}_03_otsu_binary.png", res.binary)
            save_image(stage_dir / f"{stem}_04_morph.png", res.morph)
            save_image(stage_dir / f"{stem}_05_lines.png", res.annotated)

            mse_val = compute_mse(gray, res.binary)
            psnr_val = compute_psnr(gray, res.binary)
            ssim_val = compute_ssim(gray, res.binary, data_range=255)

            print(
                f"{src_path.name}: строк={len(res.lines)}, порог={res.otsu_threshold:.1f}, "
                f"PSNR={psnr_val:.2f}, SSIM={ssim_val:.3f}, время={elapsed:.4f}с"
            )

            rows.append(
                {
                    "file": src_path.name,
                    "method": args.method,
                    "kernel_size": args.kernel_size,
                    "min_line_height": args.min_line_height,
                    "otsu_threshold": round(res.otsu_threshold, 2),
                    "line_count": len(res.lines),
                    "mse": round(mse_val, 2),
                    "psnr": round(psnr_val, 2) if np.isfinite(psnr_val) else "inf",
                    "ssim": round(ssim_val, 4),
                    "elapsed_sec": round(elapsed, 5),
                }
            )
            count += 1
        except Exception as exc:
            print(f"Ошибка при обработке {src_path.name}: {exc}", file=sys.stderr)
            return 2

    append_metrics_csv(csv_path, rows)
    print(f"Обработано файлов: {count}. CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())