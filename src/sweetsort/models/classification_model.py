import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from sweetsort.config import (
    DATA_ROOT,
    SPLIT_MANIFEST,
)
from sweetsort.datasets.classification_dataset import (
    CLASS_NAMES,
    SweetPotatoClassificationDataset,
)


class PotatoGradeCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(start_dim=1),
            nn.Linear(64 * 2 * 2, len(CLASS_NAMES)),
        )

    def forward(self, images):
        features = self.features(images)
        return self.classifier(features)

def build_classifier(
    architecture="small_cnn",
    pretrained=False
):

    if architecture == "small_cnn":
        return PotatoGradeCNN()

    elif architecture == "resnet18":
        from sweetsort.models.resnet18_model import (
            PotatoGradeResNet18
        )

        return PotatoGradeResNet18(
            pretrained=pretrained
        )

    else:
        raise ValueError(
            f"Unknown architecture: {architecture}"
        )


def main():
    parser = argparse.ArgumentParser(description="Test the grade CNN on real crops.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=SPLIT_MANIFEST,
    )
    parser.add_argument("--subset", choices=["A", "B"])
    args = parser.parse_args()

    dataset = SweetPotatoClassificationDataset(
        manifest_path=args.manifest,
        data_root=args.data_root,
        split="train",
        subset=args.subset,
    )

    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    images, targets = next(iter(loader))

    model = PotatoGradeCNN()
    model.eval()
    loss_fn = nn.CrossEntropyLoss()

    with torch.inference_mode():
        logits = model(images)
        loss = loss_fn(logits, targets)
        probabilities = logits.softmax(dim=1)
        predicted_ids = logits.argmax(dim=1)

    print(f"Input shape:  {tuple(images.shape)}")
    print(f"Target shape: {tuple(targets.shape)} | dtype: {targets.dtype}")
    print(f"Logits shape: {tuple(logits.shape)}")
    print(f"Initial loss: {loss.item():.4f}")

    for number, (target, prediction, scores) in enumerate(
        zip(targets.tolist(), predicted_ids.tolist(), probabilities.tolist()),
        start=1,
    ):
        score_text = ", ".join(
            f"{grade}={score:.3f}" for grade, score in zip(CLASS_NAMES, scores)
        )
        print(
            f"Crop {number}: actual={CLASS_NAMES[target]}, "
            f"predicted={CLASS_NAMES[prediction]} | {score_text}"
        )


if __name__ == "__main__":
    main()
