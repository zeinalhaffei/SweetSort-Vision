"""Flag suspicious potato polygons without modifying dataset files."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sweetsort.config import DATA_ROOT, SPLIT_MANIFEST, OUTPUTS_DIR


def inspect_polygon(points, warm_pixels, gray, min_warm_ratio, max_mean_gray):
    height, width = warm_pixels.shape
    points = np.asarray(points, dtype=np.float64)

    if (
        points.ndim != 2 or points.shape[1] != 2
        or len(points) < 3 or not np.isfinite(points).all()
    ):
        return "invalid_polygon", None, None, 0

    # Pillow clips drawing at the frame boundaries.
    mask_image = Image.new("1", (width, height))
    ImageDraw.Draw(mask_image).polygon(
        [tuple(point) for point in points],
        fill=1,
    )

    mask = np.asarray(mask_image, dtype=bool)
    area = int(mask.sum())

    if area == 0:
        return "empty_polygon", None, None, 0

    warm_ratio = float(warm_pixels[mask].mean())
    mean_gray = float(gray[mask].mean())

    # Conservative, scene-specific candidate flag. This is NOT a segmentation
    # mask, and dark potato varieties may produce false positives.
    suspicious = (
        warm_ratio < min_warm_ratio and mean_gray < max_mean_gray
    )
    status = "review_dark_polygon" if suspicious else "not_flagged"

    return status, warm_ratio, mean_gray, area


def audit_row(row, data_root, min_warm_ratio, max_mean_gray):
    image_path = data_root / row["image_path"]
    annotation_path = data_root / row["annotation_path"]

    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
        gray = np.asarray(image.convert("L"), dtype=np.float32)

    annotation = json.loads(
        annotation_path.read_text(encoding="utf-8-sig")
    )

    r, g, b = rgb.transpose(2, 0, 1)
    warm_pixels = (r > 55) & ((r - g) > 8) & ((r - b) > 8)

    results = []

    for index, shape in enumerate(annotation["shapes"]):
        if shape.get("shape_type") != "polygon":
            status, warm_ratio, mean_gray, area = (
                "invalid_shape_type", None, None, 0
            )
        else:
            status, warm_ratio, mean_gray, area = inspect_polygon(
                shape.get("points", []),
                warm_pixels,
                gray,
                min_warm_ratio,
                max_mean_gray,
            )

        results.append({
            "split": row["split"],
            "subset": row["subset"],
            "image_path": row["image_path"],
            "annotation_path": row["annotation_path"],
            "polygon_index": index,
            "grade": shape.get("label", ""),
            "polygon_area": area,
            "warm_ratio": (
                round(warm_ratio, 4) if warm_ratio is not None else ""
            ),
            "mean_gray": (
                round(mean_gray, 2) if mean_gray is not None else ""
            ),
            "status": status,
        })

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Flag suspicious annotation crops for manual review."
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=SPLIT_MANIFEST)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUTS_DIR / "annotation_audit",
    )
    parser.add_argument("--min-warm-ratio", type=float, default=0.15)
    parser.add_argument("--max-mean-gray", type=float, default=40.0)
    args = parser.parse_args()

    if not 0 <= args.min_warm_ratio <= 1:
        parser.error("--min-warm-ratio must be between 0 and 1.")
    if not 0 <= args.max_mean_gray <= 255:
        parser.error("--max-mean-gray must be between 0 and 255.")

    with args.manifest.open(encoding="utf-8", newline="") as file:
        frames = list(csv.DictReader(file))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for index, row in enumerate(frames, start=1):
        records.extend(
            audit_row(
                row,
                args.data_root,
                args.min_warm_ratio,
                args.max_mean_gray,
            )
        )

        if index % 100 == 0:
            print(f"Audited {index}/{len(frames)} frames", flush=True)

    fieldnames = [
        "split", "subset", "image_path", "annotation_path",
        "polygon_index", "grade", "polygon_area",
        "warm_ratio", "mean_gray", "status",
    ]

    flagged = [
        row for row in records if row["status"] != "not_flagged"
    ]

    for name, rows in (
        ("all_annotations.csv", records),
        ("suspected_annotations.csv", flagged),
    ):
        with (args.output_dir / name).open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"Frames audited: {len(frames)}")
    print(f"Annotations audited: {len(records)}")
    print(f"Flagged annotations: {len(flagged)}")
    print(
        "Flagged frames:",
        len({row["image_path"] for row in flagged}),
    )
    print("Flagged annotations by split:")

    for split, count in sorted(
        Counter(row["split"] for row in flagged).items()
    ):
        print(f"  {split}: {count}")

    print(f"Reports: {args.output_dir.resolve()}")
    print("Flags are review candidates, not proven annotation errors.")


if __name__ == "__main__":
    main()
