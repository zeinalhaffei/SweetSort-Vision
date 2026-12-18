import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import torch

from torch.utils.data import DataLoader

from sweetsort.config import (
    DATA_ROOT,
    SPLIT_MANIFEST,
    OUTPUTS_DIR,
)

from sweetsort.datasets.classification_dataset import (
    CLASS_NAMES,
    SweetPotatoClassificationDataset,
    crop_from_polygon,
)

from sweetsort.models.classification_model import (
    build_classifier,
)


def main():

    # -------------------------------------------------
    # 1. Command-line arguments
    # -------------------------------------------------

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=SPLIT_MANIFEST
    )

    parser.add_argument(
        "--classifier",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUTS_DIR / "evaluation" / "classification_errors"
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # -------------------------------------------------
    # 2. Device and checkpoint
    # -------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        args.classifier,
        map_location="cpu",
        weights_only=True
    )

    architecture = checkpoint.get(
        "architecture",
        "small_cnn"
    )

    image_size = tuple(
        checkpoint["image_size"]
    )

    if tuple(checkpoint["class_names"]) != CLASS_NAMES:
        raise ValueError("Unexpected checkpoint class order.")

    model = build_classifier(
        architecture=architecture,
        pretrained=False
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # -------------------------------------------------
    # 3. Validation dataset
    # -------------------------------------------------

    dataset = SweetPotatoClassificationDataset(
        manifest_path=args.manifest,
        data_root=args.data_root,
        split="val",
        image_size=image_size,
        resize_mode=checkpoint.get(
            "resize_mode",
            "stretch"
        ),
    )

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    rows = []
    error_counts = Counter()

    sample_index = 0

    # -------------------------------------------------
    # 4. Inference
    # -------------------------------------------------

    with torch.inference_mode():

        for images, targets in loader:

            logits = model(images.to(device))

            probabilities = logits.softmax(
                dim=1
            ).cpu()

            predictions = probabilities.argmax(
                dim=1
            )

            # -----------------------------------------
            # 5. Analyze each prediction
            # -----------------------------------------

            for i in range(len(targets)):

                actual_id = targets[i].item()
                predicted_id = predictions[i].item()

                if actual_id != predicted_id:

                    actual = CLASS_NAMES[actual_id]
                    predicted = CLASS_NAMES[predicted_id]

                    confidence = probabilities[
                        i, predicted_id
                    ].item()

                    group = f"{actual}_as_{predicted}"

                    error_counts[group] += 1

                    group_dir = args.output_dir / group

                    group_dir.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    # Original dataset sample
                    (
                        image_path,
                        annotation_path,
                        points,
                        class_id
                    ) = dataset.samples[sample_index]

                    # ---------------------------------
                    # 6. Save original potato crop
                    # ---------------------------------

                    frame = cv2.imread(
                        str(image_path)
                    )

                    if frame is None:
                        raise FileNotFoundError(image_path)

                    original_crop = crop_from_polygon(
                        frame,
                        points,
                        annotation_path
                    )

                    height, width = original_crop.shape[:2]

                    filename = f"sample_{sample_index:04d}"

                    original_path = (
                        group_dir / f"{filename}_original.png"
                    )

                    if not cv2.imwrite(
                        str(original_path),
                        original_crop
                    ):
                        raise OSError(original_path)

                    # ---------------------------------
                    # 7. Save actual model input
                    # ---------------------------------

                    input_rgb = (
                        images[i]
                        .permute(1, 2, 0)
                        .mul(255)
                        .round()
                        .clamp(0, 255)
                        .byte()
                        .numpy()
                    )

                    input_bgr = cv2.cvtColor(
                        input_rgb,
                        cv2.COLOR_RGB2BGR
                    )

                    input_path = (
                        group_dir / f"{filename}_input.png"
                    )

                    if not cv2.imwrite(
                        str(input_path),
                        input_bgr
                    ):
                        raise OSError(input_path)

                    # ---------------------------------
                    # 8. Record error information
                    # ---------------------------------

                    rows.append({
                        "sample_index": sample_index,
                        "actual": actual,
                        "predicted": predicted,
                        "confidence": round(confidence, 4),

                        "grade1_probability": round(
                            probabilities[i, 0].item(), 4
                        ),

                        "grade2_probability": round(
                            probabilities[i, 1].item(), 4
                        ),

                        "grade3_probability": round(
                            probabilities[i, 2].item(), 4
                        ),

                        "original_width": width,
                        "original_height": height,
                        "aspect_ratio": round(width / height, 4),
                        "image_path": str(image_path),
                        "annotation_path": str(annotation_path),
                        "original_crop": str(original_path),
                        "model_input": str(input_path),
                    })

                sample_index += 1

    # -------------------------------------------------
    # 9. Save CSV report
    # -------------------------------------------------

    csv_path = args.output_dir / "errors.csv"

    fieldnames = [
        "sample_index",
        "actual",
        "predicted",
        "confidence",
        "grade1_probability",
        "grade2_probability",
        "grade3_probability",
        "original_width",
        "original_height",
        "aspect_ratio",
        "image_path",
        "annotation_path",
        "original_crop",
        "model_input",
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    # -------------------------------------------------
    # 10. Summary
    # -------------------------------------------------

    total = len(dataset)
    errors = len(rows)
    correct = total - errors

    print(f"\nArchitecture: {architecture}")
    print(f"Device: {device}")
    print(f"Total samples: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Misclassified samples: {errors}")
    print(f"Accuracy: {correct / total:.4f}")

    print("\nError distribution:")

    for group, count in sorted(error_counts.items()):
        print(f"{group}: {count}")

    print(f"\nCSV report: {csv_path.resolve()}")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()