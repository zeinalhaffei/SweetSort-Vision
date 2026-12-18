import argparse
import csv
import json
from collections import Counter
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


CLASS_NAMES = ("Grade1", "Grade2", "Grade3")
CLASS_TO_INDEX = {
    name.casefold(): index
    for index, name in enumerate(CLASS_NAMES)
}


def preprocess_crop(
    crop_bgr,
    image_size=(128, 128),
    resize_mode="stretch"
):

    target_height, target_width = image_size

    if resize_mode == "stretch":

        resized = cv2.resize(
            crop_bgr,
            (target_width, target_height),
            interpolation=cv2.INTER_LINEAR
        )

    elif resize_mode == "letterbox":

        original_height, original_width = (
            crop_bgr.shape[:2]
        )

        scale = min(
            target_width / original_width,
            target_height / original_height
        )

        new_width = max(
            1,
            min(target_width, round(original_width * scale))
        )

        new_height = max(
            1,
            min(target_height, round(original_height * scale))
        )

        interpolation = (
            cv2.INTER_AREA
            if scale < 1
            else cv2.INTER_LINEAR
        )

        resized = cv2.resize(
            crop_bgr,
            (new_width, new_height),
            interpolation=interpolation
        )

        # Calculate padding.
        top = (target_height - new_height) // 2

        bottom = (
            target_height - new_height - top
        )

        left = (target_width - new_width) // 2

        right = (
            target_width - new_width - left
        )

        # Complete the required input dimensions.
        resized = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0)
        )

    else:
        raise ValueError(
            f"Unknown resize mode: {resize_mode}"
        )

    rgb = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
    )

    return (
        torch.from_numpy(rgb)
        .permute(2, 0, 1)
        .float() / 255.0
    )


def crop_from_polygon(image, points, annotation_path):
    height, width = image.shape[:2]
    points = np.asarray(points, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError(f"Invalid polygon: {annotation_path}")

    x_coords, y_coords = points.T
    epsilon = 1e-6

    within_bounds = (
        (x_coords >= -epsilon) & (x_coords <= width + epsilon)
        & (y_coords >= -epsilon) & (y_coords <= height + epsilon)
    )
    if not within_bounds.all():
        bad_points = points[~within_bounds][:5].tolist()
        raise ValueError(f"Polygon outside image: {annotation_path}: {bad_points}")

    polygon = np.rint(points).astype(np.int32)
    polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
    polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)

    if cv2.contourArea(polygon) == 0:
        raise ValueError(f"Polygon has zero area: {annotation_path}")

    x, y, box_width, box_height = cv2.boundingRect(polygon)
    return image[y:y + box_height, x:x + box_width]


class SweetPotatoClassificationDataset(Dataset):
    def __init__(
        self,
        manifest_path,
        data_root,
        split="train",
        image_size=(128, 128),
        subset=None,
        transform=None,
        resize_mode="stretch",
    ):
        self.image_size = image_size
        self.samples = []
        self.class_counts = Counter()
        self.transform = transform
        self.resize_mode = resize_mode
        data_root = Path(data_root)

        with Path(manifest_path).open("r", encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                if row["split"] != split:
                    continue
                if subset is not None and row["subset"] != subset:
                    continue

                image_path = data_root / row["image_path"]
                annotation_path = data_root / row["annotation_path"]
                annotation = json.loads(
                    annotation_path.read_text(encoding="utf-8-sig")
                )

                for shape in annotation["shapes"]:
                    if shape.get("shape_type") != "polygon":
                        raise ValueError(f"Expected a polygon: {annotation_path}")

                    label = shape["label"]
                    class_id = CLASS_TO_INDEX.get(label.strip().casefold())
                    if class_id is None:
                        raise ValueError(
                            f"Unknown grade {label!r} in {annotation_path}. "
                            f"Expected one of: {CLASS_NAMES}"
                        )

                    self.samples.append(
                        (image_path, annotation_path, shape["points"], class_id)
                    )
                    self.class_counts[CLASS_NAMES[class_id]] += 1

        if not self.samples:
            raise ValueError(f"No potatoes found for split={split!r}, subset={subset!r}.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, annotation_path, points, class_id = self.samples[index]

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        crop = crop_from_polygon(image, points, annotation_path)
        image_tensor = preprocess_crop(
            crop,
            self.image_size,
            resize_mode=self.resize_mode
        )
        if self.transform is not None:
            image_tensor = self.transform(image_tensor)
        target = torch.tensor(class_id, dtype=torch.long)

        return image_tensor, target


def main():
    parser = argparse.ArgumentParser(description="Preview the quality dataset.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=SPLIT_MANIFEST)
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--subset", choices=["A", "B"])
    parser.add_argument(
        "--image-size",
        type=int,
        default=128
    )

    parser.add_argument(
        "--resize-mode",
        choices=["stretch", "letterbox"],
        default="stretch"
    )
    args = parser.parse_args()

    dataset = SweetPotatoClassificationDataset(
        manifest_path=args.manifest,
        data_root=args.data_root,
        split=args.split,
        subset=args.subset,
        image_size=(args.image_size, args.image_size),
        resize_mode=args.resize_mode,
    )

    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    images, targets = next(iter(loader))

    print(f"Potato crops: {len(dataset)}")
    for grade in CLASS_NAMES:
        print(f"  {grade}: {dataset.class_counts[grade]}")
    print(f"Image batch: {tuple(images.shape)}, {images.dtype}")
    print(f"Target batch: {tuple(targets.shape)}, {targets.dtype}")
    print(f"Labels in batch: {[CLASS_NAMES[index] for index in targets.tolist()]}")

    output_dir = OUTPUTS_DIR / "classification_preview" / args.split / (args.subset or "all")
    output_dir = output_dir / (
        f"{args.resize_mode}_{args.image_size}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    for number, (image, target) in enumerate(zip(images, targets), start=1):
        rgb = (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        path = output_dir / f"crop_{number:02d}_{CLASS_NAMES[target.item()]}.png"

        if not cv2.imwrite(str(path), bgr):
            raise OSError(f"Could not save: {path}")

    print(f"Preview saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
