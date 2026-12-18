import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from sweetsort.config import (
    DATA_ROOT,
    OUTPUTS_DIR,
    SPLIT_MANIFEST,
)


def load_foreground_mask(annotation_path, height, width):
    annotation = json.loads(annotation_path.read_text(encoding="utf-8-sig"))

    annotated_width = annotation.get("imageWidth")
    annotated_height = annotation.get("imageHeight")

    if annotated_width is not None and annotated_height is not None:
        if (annotated_width, annotated_height) != (width, height):
            raise ValueError(
                f"Image and annotation dimensions differ in {annotation_path}: "
                f"image={width}x{height}, "
                f"annotation={annotated_width}x{annotated_height}"
            )


    mask = np.zeros((height, width), dtype=np.uint8)

    for shape in annotation["shapes"]:
        if shape.get("shape_type") != "polygon":
            raise ValueError(f"Expected a polygon in: {annotation_path}")

        points = np.asarray(shape["points"], dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError(f"Invalid polygon in: {annotation_path}")

        x, y = points.T
        epsilon = 1e-6  # One millionth of a pixel

        within_bounds = (
            (x >= -epsilon) & (x <= width + epsilon)
            & (y >= -epsilon) & (y <= height + epsilon)
        )

        if not within_bounds.all():
            bad_points = points[~within_bounds][:5].tolist()
            raise ValueError(
                f"Polygon outside {width}x{height} image in {annotation_path}. "
                f"Invalid points (x, y): {bad_points}"
            )

        polygon = np.rint(points).astype(np.int32)
        polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
        polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)

        cv2.fillPoly(mask, [polygon], color=1)

    return mask


class SweetPotatoSegmentationDataset(Dataset):
    def __init__(
        self,
        manifest_path,
        data_root,
        split="train",
        image_size=(256, 384),
        subset=None,
    ):
        self.data_root = Path(data_root)
        self.height, self.width = image_size

        with Path(manifest_path).open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            self.rows = [
                row for row in reader
                if row["split"] == split
                and (subset is None or row["subset"] == subset)
            ]

        if not self.rows:
            raise ValueError(f"No frames found for split={split!r}, subset={subset!r}.")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = self.data_root / row["image_path"]
        annotation_path = self.data_root / row["annotation_path"]

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        original_height, original_width = image.shape[:2]
        mask = load_foreground_mask(
            annotation_path,
            original_height,
            original_width,
        )

        target_size = (self.width, self.height)
        image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()

        return image_tensor, mask_tensor


def main():
    parser = argparse.ArgumentParser(description="Preview the segmentation dataset.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=SPLIT_MANIFEST)
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--subset", choices=["A", "B"])
    args = parser.parse_args()

    dataset = SweetPotatoSegmentationDataset(
        manifest_path=args.manifest,
        data_root=args.data_root,
        split=args.split,
        subset=args.subset,
    )

    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    images, masks = next(iter(loader))

    print(f"Frames in dataset: {len(dataset)}")
    print(f"First frame: {dataset.rows[0]['image_path']}")
    print(f"Images: {tuple(images.shape)}, {images.dtype}")
    print(f"Masks:  {tuple(masks.shape)}, {masks.dtype}")
    print(f"Mask values in this batch: {torch.unique(masks).tolist()}")

    image = (images[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    mask = (masks[0, 0].numpy() * 255).astype(np.uint8)

    output_dir = OUTPUTS_DIR / "dataset_preview" / args.split / (args.subset or "all")
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, result in (("image.png", image), ("mask.png", mask)):
        path = output_dir / name
        if not cv2.imwrite(str(path), result):
            raise OSError(f"Could not save: {path}")

    print(f"Preview saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
