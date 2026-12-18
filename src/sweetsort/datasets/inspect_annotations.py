import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from sweetsort.config import (
    DATA_ROOT,
    OUTPUTS_DIR,
    RAW_MANIFEST,
)


# def select_frame(manifest_path, subset, index):
#     with manifest_path.open("r", encoding="utf-8", newline="") as file:
#         reader = csv.DictReader(file)
#         rows = [row for row in reader if row["subset"] == subset]
#
#     if not 0 <= index < len(rows):
#         raise SystemExit(
#             f"Index {index} is invalid. Subset {subset} has {len(rows)} frames."
#         )
#
#     return rows[index]


def select_frame(manifest_path, subset, index, split=None):
    with manifest_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = [
            row for row in reader
            if row["subset"] == subset
            and (split is None or row.get("split") == split)
        ]

    if not 0 <= index < len(rows):
        raise SystemExit(
            f"Index {index} is invalid: subset={subset}, split={split}, "
            f"available frames={len(rows)}."
        )

    return rows[index]


def draw_annotations(image, annotation):
    height, width = image.shape[:2]

    overlay = image.copy()
    mask = np.zeros((height, width), dtype=np.uint8)
    grade_counts = Counter()

    for shape in annotation["shapes"]:
        if shape.get("shape_type") != "polygon":
            raise ValueError(f"Expected a polygon, got {shape.get('shape_type')!r}.")

        label = shape["label"]
        points = np.asarray(shape["points"], dtype=np.float64)

        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError(f"Invalid polygon for {label!r}.")

        x_coords = points[:, 0]
        y_coords = points[:, 1]
        inside_image = (
            (x_coords >= 0) & (x_coords < width)
            & (y_coords >= 0) & (y_coords < height)
        )

        if not inside_image.all():
            raise ValueError(f"Polygon for {label!r} has points outside the image.")

        polygon = np.rint(points).astype(np.int32)
        polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
        polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)

        cv2.polylines(overlay, [polygon], True, (0, 255, 0), 2)
        cv2.fillPoly(mask, [polygon], 255)

        x, y, _, _ = cv2.boundingRect(polygon)
        cv2.putText(
            overlay,
            label,
            (x, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        grade_counts[label] += 1

    return overlay, mask, grade_counts


def main():
    parser = argparse.ArgumentParser(description="Inspect one annotated frame.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=RAW_MANIFEST)
    parser.add_argument("--subset", choices=["A", "B"], default="A")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    row = select_frame(args.manifest, args.subset, args.index)
    image_path = args.data_root / row["image_path"]
    annotation_path = args.data_root / row["annotation_path"]

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {image_path}")

    annotation = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    overlay, mask, grade_counts = draw_annotations(image, annotation)

    output_dir = OUTPUTS_DIR / "inspection" / args.subset / image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, result in (("overlay.png", overlay), ("mask.png", mask)):
        output_path = output_dir / name
        if not cv2.imwrite(str(output_path), result):
            raise SystemExit(f"Could not save: {output_path}")

    print(f"Image: {image_path}")
    print(f"Group: {row['group_id']}")
    print(f"Grades: {dict(grade_counts)}")
    print(f"Saved results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
