"""Interactive T1 comparison on saved images."""

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from .debug import PreprocessControls
from .preprocess import apply_filter, apply_threshold, process_stages
from .settings import PreprocessSettings
from .source import IMAGE_EXTENSIONS


WINDOW = "T1 Comparison"


def load_images(source: Path) -> list[Path]:
    if source.is_file():
        images = [source]
    elif source.is_dir():
        images = sorted(
            path for path in source.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
            and not path.stem.endswith("_binary")
        )
    else:
        raise ValueError(f"Image or folder not found: {source}")
    if not images:
        raise ValueError(f"No images found in: {source}")
    return images


def add_noise(image, sigma: int, noise_pattern):
    noisy = image.astype(np.float32) + noise_pattern * sigma
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_motion_blur(image, length: int, angle: int):
    if length <= 1:
        return image
    kernel = np.zeros((length, length), dtype=np.float32)
    center = length // 2
    radius = length // 2
    radians = math.radians(angle)
    dx = round(radius * math.cos(radians))
    dy = round(radius * math.sin(radians))
    cv2.line(kernel, (center - dx, center - dy),
             (center + dx, center + dy), 1, 1)
    kernel /= kernel.sum()
    return cv2.filter2D(image, -1, kernel)


def labeled(image, title: str):
    panel = cv2.resize(image, (320, 320), interpolation=cv2.INTER_AREA)
    if panel.ndim == 2:
        panel = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(panel, (0, 0), (320, 32), (0, 0, 0), -1)
    cv2.putText(panel, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1)
    return panel


def compare(frame, settings: PreprocessSettings, sigma: int, seed: int,
            motion_length: int = 1, motion_angle: int = 0):
    small, reference, _, _, _ = process_stages(frame, settings)
    noise_pattern = np.random.default_rng(seed).standard_normal(
        (*small.shape[:2], 1), dtype=np.float32
    )
    noisy = add_motion_blur(
        add_noise(small, sigma, noise_pattern), motion_length, motion_angle
    )
    noisy_gray = cv2.cvtColor(noisy, cv2.COLOR_BGR2GRAY)
    start = time.perf_counter()
    filtered = apply_filter(noisy_gray, settings)
    filter_ms = (time.perf_counter() - start) * 1000
    binary = apply_threshold(filtered, settings)
    elapsed_ms = (time.perf_counter() - start) * 1000
    psnr = cv2.PSNR(reference, filtered)
    psnr = psnr if math.isfinite(psnr) else None
    return reference, noisy_gray, filtered, binary, elapsed_ms, filter_ms, psnr


def save_result(output: Path, source: Path, settings: PreprocessSettings,
                sigma: int, motion_length: int, motion_angle: int,
                elapsed_ms: float, filter_ms: float, psnr, filtered, binary):
    output.mkdir(parents=True, exist_ok=True)
    stem = f"{source.stem}_{time.time_ns()}"
    filtered_path = output / f"{stem}_filtered.png"
    binary_path = output / f"{stem}_binary.png"
    if not cv2.imwrite(str(filtered_path), filtered):
        raise OSError(f"Failed to save {filtered_path}")
    if not cv2.imwrite(str(binary_path), binary):
        raise OSError(f"Failed to save {binary_path}")
    record = {
        "source": str(source),
        "settings": asdict(settings),
        "noise_sigma": sigma,
        "motion_length": motion_length,
        "motion_angle": motion_angle,
        "processing_ms": elapsed_ms,
        "filter_ms": filter_ms,
        "psnr_db": psnr,
    }
    (output / f"{stem}.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(f"Saved comparison: {stem}")


def run_batch(images: list[Path], output: Path, noise_sigma: int,
              motion_length: int, motion_angle: int):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "comparison.csv"
    rows = []
    scenarios = (("clean", 0, 1), ("noise", noise_sigma, 1),
                 ("motion", 0, motion_length))
    for index, image_path in enumerate(images):
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Cannot read image: {image_path}")
        for scenario, sigma, length in scenarios:
            for filter_name in PreprocessControls.FILTERS:
                for threshold in PreprocessControls.THRESHOLDS:
                    settings = PreprocessSettings(filter_name=filter_name,
                                                  threshold=threshold)
                    runs = [compare(frame, settings, sigma, index,
                                    length, motion_angle) for _ in range(3)]
                    rows.append({
                        "image": str(image_path),
                        "scenario": scenario,
                        "filter": filter_name,
                        "threshold": threshold,
                        "kernel_size": settings.kernel_size,
                        "bilateral_sigma": settings.bilateral_sigma,
                        "noise_sigma": sigma,
                        "motion_length": length,
                        "motion_angle": motion_angle,
                        "psnr_db": runs[0][6],
                        "filter_ms_median": median(run[5] for run in runs),
                        "processing_ms_median": median(run[4] for run in runs),
                    })
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} comparisons to {path}")


def main():
    parser = argparse.ArgumentParser(prog="ar_wordsearch.experiments")
    parser.add_argument("--source", type=Path, default=Path("snapshots"),
                        help="saved image or folder of images")
    parser.add_argument("--output", type=Path, default=Path("results/t1"),
                        help="folder for selected comparison results")
    parser.add_argument("--batch", action="store_true",
                        help="measure every image with every filter and threshold")
    parser.add_argument("--noise-sigma", type=int, default=20,
                        help="synthetic noise strength for batch mode")
    parser.add_argument("--motion-length", type=int, default=9,
                        help="odd motion blur length for batch mode")
    parser.add_argument("--motion-angle", type=int, default=0,
                        help="motion blur angle in degrees for batch mode")
    args = parser.parse_args()

    images = load_images(args.source)
    if args.batch:
        if not 0 <= args.noise_sigma <= 50:
            parser.error("--noise-sigma must be between 0 and 50")
        if args.motion_length < 1 or args.motion_length % 2 == 0:
            parser.error("--motion-length must be a positive odd number")
        if not 0 <= args.motion_angle <= 180:
            parser.error("--motion-angle must be between 0 and 180")
        run_batch(images, args.output, args.noise_sigma,
                  args.motion_length, args.motion_angle)
        return

    controls = PreprocessControls(PreprocessSettings(), include_noise=True)
    index = 0
    loaded_index = None
    frame = None

    try:
        while True:
            if index != loaded_index:
                frame = cv2.imread(str(images[index]))
                if frame is None:
                    raise ValueError(f"Cannot read image: {images[index]}")
                loaded_index = index

            settings = controls.read()
            sigma = controls.noise_sigma()
            motion_length, motion_angle = controls.motion()
            reference, noisy, filtered, binary, elapsed_ms, filter_ms, psnr = compare(
                frame, settings, sigma, index, motion_length, motion_angle
            )
            top = cv2.hconcat((labeled(reference, "Original"),
                               labeled(noisy, f"Noise sigma={sigma}")))
            bottom = cv2.hconcat((labeled(filtered, settings.filter_name),
                                  labeled(binary, settings.threshold)))
            view = cv2.vconcat((top, bottom))
            score = "inf" if psnr is None else f"{psnr:.1f} dB"
            cv2.putText(view, f"{index + 1}/{len(images)}  "
                        f"filter {filter_ms:.1f} ms  total {elapsed_ms:.1f} ms  "
                        f"PSNR {score}", (8, 606),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.47, (0, 255, 0), 1)
            cv2.putText(view, f"Motion length={motion_length} "
                        f"angle={motion_angle}  N next  B back  S save  Q quit",
                        (8, 627), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 255, 0), 1)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n"):
                index = min(index + 1, len(images) - 1)
            elif key == ord("b"):
                index = max(index - 1, 0)
            elif key == ord("s"):
                save_result(args.output, images[index], settings, sigma,
                            motion_length, motion_angle, elapsed_ms,
                            filter_ms, psnr, filtered, binary)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
