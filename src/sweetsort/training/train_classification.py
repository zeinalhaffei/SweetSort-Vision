import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from sweetsort.config import (
    CLASSIFICATION_OUTPUT_DIR,
    CLASSIFIER_FILENAME,
    DATA_ROOT,
    SPLIT_MANIFEST,
    RESNET18_FILENAME,
)
from sweetsort.datasets.classification_dataset import CLASS_NAMES, SweetPotatoClassificationDataset
from sweetsort.models.classification_model import build_classifier


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    loss_sum = 0.0

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_fn(logits, targets)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * targets.size(0)

    return loss_sum / len(loader.dataset)


@torch.inference_mode()
def validate(model, loader, loss_fn, device):
    model.eval()
    num_classes = len(CLASS_NAMES)
    confusion = torch.zeros(
        (num_classes, num_classes), dtype=torch.long, device=device
    )
    loss_sum = 0.0

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        logits = model(images)
        loss_sum += loss_fn(logits, targets).item() * targets.size(0)

        predictions = logits.argmax(dim=1)
        pair_ids = targets * num_classes + predictions
        pair_counts = torch.bincount(
            pair_ids, minlength=num_classes * num_classes
        )
        confusion += pair_counts.reshape(num_classes, num_classes)

    return loss_sum / len(loader.dataset), confusion.cpu()


def classification_metrics(confusion):
    correct = confusion.diag().float()
    support = confusion.sum(dim=1)
    predicted_counts = confusion.sum(dim=0)

    accuracy = correct.sum().item() / confusion.sum().item()
    f1 = 2 * correct / (support + predicted_counts).clamp_min(1)

    present = support > 0
    macro_f1 = f1[present].mean().item()

    return accuracy, macro_f1, f1, support


def main():
    parser = argparse.ArgumentParser(description="Train the potato grade CNN.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--manifest", type=Path, default=SPLIT_MANIFEST
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--output-dir", type=Path, default=CLASSIFICATION_OUTPUT_DIR
    )
    parser.add_argument(
        "--weighted-loss",
        action="store_true",
        help="Weight each grade by the inverse of its training frequency.",
    )

    parser.add_argument(
        "--architecture",
        choices=["small_cnn", "resnet18"],
        default="small_cnn",
        help="Select classification architecture."
    )

    parser.add_argument(
        "--augment",
        action="store_true",
        help="Enable training data augmentation."
    )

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

    if args.epochs < 1 or args.batch_size < 1 or not args.learning_rate > 0:
        parser.error("Use positive epochs, batch size, and learning rate.")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image_size = (
        args.image_size,
        args.image_size
    )

    train_transform = None

    if args.augment:
        from torchvision import transforms

        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),

            transforms.RandomVerticalFlip(p=0.5),

            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.1,
                        contrast=0.1
                    )
                ], p=0.5
            )
        ])

    train_dataset = SweetPotatoClassificationDataset(
        args.manifest,
        args.data_root,
        split="train",
        image_size=image_size,
        transform=train_transform,
        resize_mode=args.resize_mode
    )
    val_dataset = SweetPotatoClassificationDataset(
        args.manifest,
        args.data_root,
        split="val",
        image_size=image_size,
        resize_mode=args.resize_mode
    )

    for grade in CLASS_NAMES:
        print(
            f"{grade}: train={train_dataset.class_counts[grade]}, "
            f"val={val_dataset.class_counts[grade]}"
        )

    missing_train = [
        grade for grade in CLASS_NAMES if train_dataset.class_counts[grade] == 0
    ]
    if missing_train:
        raise SystemExit(f"No training samples for: {', '.join(missing_train)}")

    missing_val = [
        grade for grade in CLASS_NAMES if val_dataset.class_counts[grade] == 0
    ]
    if missing_val:
        print(f"Macro F1 excludes grades absent from val: {', '.join(missing_val)}")

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = build_classifier(
        architecture=args.architecture,
        pretrained=(args.architecture == "resnet18")
    ).to(device)

    print(f"Architecture: {args.architecture}")

    # loss_fn = nn.CrossEntropyLoss()

    train_loss_fn = nn.CrossEntropyLoss()
    val_loss_fn = nn.CrossEntropyLoss()

    if args.weighted_loss:
        counts = torch.tensor(
            [train_dataset.class_counts[grade] for grade in CLASS_NAMES],
            dtype=torch.float32,
            device=device,
        )

        weights = counts.sum() / (len(CLASS_NAMES) * counts)
        train_loss_fn = nn.CrossEntropyLoss(weight=weights)

        print("Training class weights:")
        for grade, weight in zip(CLASS_NAMES, weights.tolist()):
            print(f"  {grade}: {weight:.3f}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_filename = (
        RESNET18_FILENAME
        if args.architecture == "resnet18"
        else CLASSIFIER_FILENAME
    )

    checkpoint_path = args.output_dir / checkpoint_filename
    best_macro_f1 = -1.0

    print(f"Device: {device}")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, train_loss_fn, optimizer, device
        )
        val_loss, confusion = validate(
            model, val_loader, val_loss_fn, device
        )
        accuracy, macro_f1, _, _ = classification_metrics(confusion)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train loss={train_loss:.4f} | val loss={val_loss:.4f} | "
            f"val accuracy={accuracy:.4f} | val macro F1={macro_f1:.4f}",
            flush=True,
        )

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_confusion = confusion
            torch.save(
                {
                    "architecture": args.architecture,
                    "model_state_dict": model.state_dict(),
                    "class_names": list(CLASS_NAMES),
                    "image_size": image_size,
                    "resize_mode": args.resize_mode,
                    "augmentation": args.augment,
                    "epoch": epoch,
                    "val_macro_f1": macro_f1,
                },
                checkpoint_path,
            )
    _, _, best_f1, best_support = classification_metrics(best_confusion)

    print("\nConfusion matrix: rows=actual, columns=predicted")
    print("Actual     " + " ".join(f"{grade:>8}" for grade in CLASS_NAMES))
    for grade, row in zip(CLASS_NAMES, best_confusion.tolist()):
        print(f"{grade:<10} " + " ".join(f"{count:>8}" for count in row))

    for grade, score, count in zip(
        CLASS_NAMES, best_f1.tolist(), best_support.tolist()
    ):
        score_text = f"{score:.4f}" if count else "n/a"
        print(f"{grade}: F1={score_text} | validation crops={count}")

    print(f"Best validation macro F1: {best_macro_f1:.4f}")
    print(f"Checkpoint: {checkpoint_path.resolve()}")


if __name__ == "__main__":
    main()