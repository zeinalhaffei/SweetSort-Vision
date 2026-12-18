import argparse
from pathlib import Path
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from sweetsort.config import (
    DATA_ROOT,
    DEFAULT_UNET,
    OUTPUTS_DIR,
    SPLIT_MANIFEST,
)
from sweetsort.datasets.segmentation_dataset import SweetPotatoSegmentationDataset
from sweetsort.models.segmentation_model import SmallUNet
from sweetsort.inference.instance_separation import (
    split_touching_component,
    assign_priors_to_components,
    partition_tracked_component,
)


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save image: {path}")


def extract_boxes(mask, min_area, track_boxes=()):
    track_boxes = tuple(track_boxes)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    boxes = []
    for component_id in range(1, count):
        x, y, width, height, area = map(int, stats[component_id])

        if area < min_area:
            continue

        separated = []
        if len(track_boxes) >= 2:
            component = labels[y:y + height, x:x + width] == component_id
            separated = split_touching_component(
                component, (x, y), track_boxes, min_area
            )

        if separated:
            boxes.extend(separated)
        else:
            boxes.append((x, y, width, height))

    return boxes



@dataclass(frozen=True)
class PotatoRegion:
    box: tuple[int, int, int, int]
    track_id_hint: int | None = None
    merged_ids: tuple[int, ...] = ()


def extract_tracked_regions(mask, min_area, track_priors):
    """Keep track identity metadata for merged or inferred regions."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    groups = assign_priors_to_components(labels, track_priors, min_area)
    regions = []
    for component_id in range(1, count):
        x, y, w, h, area = map(int, stats[component_id])
        if area < min_area:
            continue
        priors = groups.get(component_id, [])
        if len(priors) < 2:
            regions.append(PotatoRegion((x, y, w, h)))
            continue

        component = labels[y:y + h, x:x + w] == component_id
        separated = partition_tracked_component(
            component, (x, y), priors, min_area
        )
        if separated:
            regions.extend(
                PotatoRegion(box, track_id_hint=track_id)
                for track_id, box in separated
            )
        else:
            # An unresolved merged region is evidence of occlusion, not a
            # reliable potato crop or a new track.
            regions.append(PotatoRegion(
                (x, y, w, h),
                merged_ids=tuple(track_id for track_id, _ in priors),
            ))
    return regions

def main():
    parser = argparse.ArgumentParser(
        description="Extract potato crops from a validation frame."
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=SPLIT_MANIFEST)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_UNET,
    )
    parser.add_argument("--subset", choices=["A", "B"], default="A")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--min-area", type=int, default=100)
    args = parser.parse_args()

    if args.min_area < 1:
        parser.error("--min-area must be at least 1.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)

    dataset = SweetPotatoSegmentationDataset(
        manifest_path=args.manifest,
        data_root=args.data_root,
        split="val",
        image_size=tuple(checkpoint["image_size"]),
        subset=args.subset,
    )

    if not 0 <= args.index < len(dataset):
        parser.error(f"--index must be between 0 and {len(dataset) - 1}.")

    row = dataset.rows[args.index]
    image_path = args.data_root / row["image_path"]
    frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    image_tensor, target_tensor = dataset[args.index]

    model = SmallUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.inference_mode():
        logits = model(image_tensor.unsqueeze(0).to(device))
        predicted_small = (logits[0, 0] >= 0).cpu().numpy()

    target = target_tensor[0].numpy() >= 0.5
    intersection = np.count_nonzero(predicted_small & target)
    union = np.count_nonzero(predicted_small | target)

    height, width = frame.shape[:2]
    mask = cv2.resize(
        predicted_small.astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )

    boxes = extract_boxes(mask, args.min_area)
    overlay = frame.copy()

    output_dir = OUTPUTS_DIR / "extraction" / args.subset / image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    for number, (x, y, box_width, box_height) in enumerate(boxes, start=1):
        right = x + box_width
        bottom = y + box_height

        crop = frame[y:bottom, x:right]
        save_image(output_dir / f"crop_{number:03d}.png", crop)

        cv2.rectangle(
            overlay, (x, y), (right - 1, bottom - 1), (0, 255, 0), 2
        )
        cv2.putText(
            overlay, str(number), (x, max(20, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
        )

    save_image(output_dir / "predicted_mask.png", mask * 255)
    save_image(output_dir / "overlay.png", overlay)

    print(f"Frame: {image_path}")
    print(f"Regions kept: {len(boxes)}")
    if union:
        print(f"Frame foreground IoU: {intersection / union:.4f}")
    else:
        print("Frame foreground IoU: undefined (empty union)")
    print(f"Saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
