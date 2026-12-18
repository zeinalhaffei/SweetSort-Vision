import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from sweetsort.config import (
    DATA_ROOT,
    DEFAULT_CLASSIFIER,
    DEFAULT_EVALUATION_OUTPUT,
    DEFAULT_UNET,
    SPLIT_MANIFEST,
)
from sweetsort.datasets.classification_dataset import CLASS_NAMES, SweetPotatoClassificationDataset
from sweetsort.models.classification_model import build_classifier
from sweetsort.datasets.segmentation_dataset import SweetPotatoSegmentationDataset
from sweetsort.models.segmentation_model import SmallUNet

from sweetsort.training.train_classification import classification_metrics
from sweetsort.training.train_classification import validate as validate_classification
from sweetsort.training.train_segmentation import validate as validate_segmentation


def main():
    parser = argparse.ArgumentParser(description="Evaluate SweetSort models on test.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--manifest", type=Path, default=SPLIT_MANIFEST
    )
    parser.add_argument(
        "--unet", type=Path, default=DEFAULT_UNET
    )
    parser.add_argument(
        "--classifier",
        type=Path,
        default=DEFAULT_CLASSIFIER,
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_EVALUATION_OUTPUT
    )
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()

    for path in (args.manifest, args.unet, args.classifier):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    unet_checkpoint = torch.load(
        args.unet, map_location="cpu", weights_only=True
    )
    classifier_checkpoint = torch.load(
        args.classifier, map_location="cpu", weights_only=True
    )

    class_names = tuple(classifier_checkpoint["class_names"])
    if class_names != CLASS_NAMES:
        raise ValueError(f"Unexpected checkpoint class order: {class_names}")

    segmentation_test = SweetPotatoSegmentationDataset(
        manifest_path=args.manifest,
        data_root=args.data_root,
        split=args.split,
        image_size=tuple(unet_checkpoint["image_size"]),
    )
    classification_test = SweetPotatoClassificationDataset(
        manifest_path=args.manifest,
        data_root=args.data_root,
        split=args.split,
        image_size=tuple(classifier_checkpoint["image_size"]),
        resize_mode=classifier_checkpoint.get(
            "resize_mode",
            "stretch"
        ),
    )

    segmentation_loader = DataLoader(
        segmentation_test, batch_size=4, shuffle=False, num_workers=0
    )
    classification_loader = DataLoader(
        classification_test, batch_size=16, shuffle=False, num_workers=0
    )

    unet = SmallUNet().to(device)
    unet.load_state_dict(unet_checkpoint["model_state_dict"])

    classifier = build_classifier(
        architecture=classifier_checkpoint.get(
            "architecture",
            "small_cnn"
        ),
        pretrained=False
    ).to(device)

    classifier.load_state_dict(classifier_checkpoint["model_state_dict"])

    segmentation_loss, foreground_iou = validate_segmentation(
        unet, segmentation_loader, nn.BCEWithLogitsLoss(), device
    )
    classification_loss, confusion = validate_classification(
        classifier, classification_loader, nn.CrossEntropyLoss(), device
    )
    accuracy, macro_f1, f1, support = classification_metrics(confusion)

    per_grade = {
        grade: {"support": count, "f1": score if count else None}
        for grade, count, score in zip(
            class_names, support.tolist(), f1.tolist()
        )
    }

    report = {
        "split": args.split,
        "segmentation": {
            "checkpoint": str(args.unet),
            "frames": len(segmentation_test),
            "loss": segmentation_loss,
            "foreground_iou": foreground_iou,
        },
        "classification": {
            "checkpoint": str(args.classifier),
            "crops": len(classification_test),
            "loss": classification_loss,
            "accuracy": accuracy,
            "macro_f1_present_grades": macro_f1,
            "class_order": list(class_names),
            "confusion_matrix": confusion.tolist(),
            "per_grade": per_grade,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"{args.split.upper()} frames: {len(segmentation_test)}")
    print(f"U-Net foreground IoU: {foreground_iou:.4f}")
    print(f"{args.split.upper()} potato crops: {len(classification_test)}")
    print(f"Grade accuracy: {accuracy:.4f} | Macro F1: {macro_f1:.4f}")

    print("\nActual     " + " ".join(f"{grade:>8}" for grade in class_names))
    for grade, row in zip(class_names, confusion.tolist()):
        print(f"{grade:<10} " + " ".join(f"{count:>8}" for count in row))

    for grade, metrics in per_grade.items():
        score = metrics["f1"]
        score_text = f"{score:.4f}" if score is not None else "n/a"
        print(f"{grade}: F1={score_text} | test crops={metrics['support']}")

    print(f"\nReport saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
