import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from sweetsort.config import (
    DATA_ROOT,
    SPLIT_MANIFEST,
)
from sweetsort.datasets.segmentation_dataset import SweetPotatoSegmentationDataset


def double_conv(in_channels, out_channels):
    """Apply two convolutions while preserving height and width."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
    )


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Downsampling path
        self.encoder1 = double_conv(3, 16)
        self.encoder2 = double_conv(16, 32)
        self.pool = nn.MaxPool2d(kernel_size=2)

        # Lowest-resolution feature maps
        self.bottleneck = double_conv(32, 64)

        # Upsampling path. Each decoder also receives an encoder feature map.
        self.decoder2 = double_conv(64 + 32, 32)
        self.decoder1 = double_conv(32 + 16, 16)

        # One foreground logit per pixel
        self.output_layer = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, image):
        features1 = self.encoder1(image)
        features2 = self.encoder2(self.pool(features1))
        center = self.bottleneck(self.pool(features2))

        up2 = F.interpolate(
            center,
            size=features2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        decoded2 = self.decoder2(torch.cat((up2, features2), dim=1))

        up1 = F.interpolate(
            decoded2,
            size=features1.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        decoded1 = self.decoder1(torch.cat((up1, features1), dim=1))

        return self.output_layer(decoded1)


def main():
    parser = argparse.ArgumentParser(description="Test U-Net on a real frame.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=SPLIT_MANIFEST)
    parser.add_argument("--subset", choices=["A", "B"], default="A")
    args = parser.parse_args()

    dataset = SweetPotatoSegmentationDataset(
        manifest_path=args.manifest,
        data_root=args.data_root,
        split="train",
        subset=args.subset,
    )

    image, target = dataset[0]
    images = image.unsqueeze(0)
    targets = target.unsqueeze(0)

    model = SmallUNet()
    model.eval()

    with torch.inference_mode():
        logits = model(images)

        if logits.shape != targets.shape:
            raise RuntimeError(
                f"Output shape {logits.shape} differs from target {targets.shape}."
            )

        loss = nn.BCEWithLogitsLoss()(logits, targets)
        probabilities = torch.sigmoid(logits)

    print(f"Frame:        {dataset.rows[0]['image_path']}")
    print(f"Input:        {tuple(images.shape)}")
    print(f"Target:       {tuple(targets.shape)}")
    print(f"Logits:       {tuple(logits.shape)}")
    print(f"Initial loss: {loss.item():.4f}")
    print(f"Probability range: {probabilities.min().item():.3f} "
          f"to {probabilities.max().item():.3f}")


if __name__ == "__main__":
    main()
