import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from sweetsort.config import (
    DATA_ROOT,
    UNET_FILENAME,
    SEGMENTATION_OUTPUT_DIR,
    SPLIT_MANIFEST,
)
from sweetsort.datasets.segmentation_dataset import SweetPotatoSegmentationDataset
from sweetsort.models.segmentation_model import SmallUNet

def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    loss_sum = 0.0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = loss_fn(logits, masks)

        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * images.size(0)

    return loss_sum / len(loader.dataset)


@torch.inference_mode()
def validate(model, loader, loss_fn, device):
    model.eval()
    loss_sum = 0.0
    intersection = 0
    union = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = loss_fn(logits, masks)
        loss_sum += loss.item() * images.size(0)

        predictions = logits >= 0
        targets = masks >= 0.5

        intersection += (predictions & targets).sum().item()
        union += (predictions | targets).sum().item()

    if union == 0:
        raise ValueError("Validation IoU is undefined: foreground union is empty.")

    return loss_sum / len(loader.dataset), intersection / union


@torch.inference_mode()
def save_preview(model, sample, device, output_path):
    model.eval()
    image, target = sample

    logits = model(image.unsqueeze(0).to(device))
    prediction = (logits[0, 0] >= 0).cpu().numpy()

    image_rgb = (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    target_gray = (target[0].numpy() * 255).astype(np.uint8)
    prediction_gray = prediction.astype(np.uint8) * 255

    panels = [
        ("Input", image_bgr),
        ("Ground truth", cv2.cvtColor(target_gray, cv2.COLOR_GRAY2BGR)),
        ("Prediction", cv2.cvtColor(prediction_gray, cv2.COLOR_GRAY2BGR)),
    ]

    labeled_panels = []
    for title, panel in panels:
        panel = cv2.copyMakeBorder(
            panel, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30)
        )
        cv2.putText(
            panel, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 255, 255), 1, cv2.LINE_AA
        )
        labeled_panels.append(panel)

    preview = np.hstack(labeled_panels)
    if not cv2.imwrite(str(output_path), preview):
        raise OSError(f"Could not save preview: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train U-Net on SweetSort.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=SPLIT_MANIFEST)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--output-dir", type=Path, default=SEGMENTATION_OUTPUT_DIR)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or not args.learning_rate > 0:
        parser.error("Use positive epochs, batch size, and learning rate.")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = (256, 384)

    train_dataset = SweetPotatoSegmentationDataset(
        args.manifest, args.data_root, split="train", image_size=image_size
    )
    val_dataset = SweetPotatoSegmentationDataset(
        args.manifest, args.data_root, split="val", image_size=image_size
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = SmallUNet().to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / UNET_FILENAME
    preview_path = args.output_dir / "best_preview.png"

    preview_sample = val_dataset[0]
    best_iou = -1.0

    print(f"Device: {device}")
    print(f"Train frames: {len(train_dataset)} | Validation frames: {len(val_dataset)}")
    print(f"Preview frame: {val_dataset.rows[0]['image_path']}")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_iou = validate(model, val_loader, loss_fn, device)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train loss={train_loss:.4f} | val loss={val_loss:.4f} | "
            f"val IoU={val_iou:.4f}",
            flush=True,
        )

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "image_size": image_size,
                    "epoch": epoch,
                    "val_iou": val_iou,
                },
                checkpoint_path,
            )
            save_preview(model, preview_sample, device, preview_path)

    print(f"Best validation IoU: {best_iou:.4f}")
    print(f"Checkpoint: {checkpoint_path.resolve()}")
    print(f"Preview:    {preview_path.resolve()}")


if __name__ == "__main__":
    main()
