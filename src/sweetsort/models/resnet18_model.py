import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

from sweetsort.datasets.classification_dataset import CLASS_NAMES


class PotatoGradeResNet18(nn.Module):

    def __init__(self, pretrained=False):
        super().__init__()

        # Load pretrained ImageNet weights if requested.
        weights = (
            ResNet18_Weights.DEFAULT
            if pretrained
            else None
        )

        self.backbone = resnet18(weights=weights)

        # Replace the original ImageNet classifier.
        in_features = self.backbone.fc.in_features

        self.backbone.fc = nn.Linear(
            in_features,
            len(CLASS_NAMES)
        )

        # ImageNet RGB normalization.
        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1)
        )

    def forward(self, images):

        # Input images are RGB tensors in [0, 1].
        images = (images - self.mean) / self.std

        logits = self.backbone(images)

        return logits


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = PotatoGradeResNet18(
        pretrained=True
    ).to(device)

    model.eval()

    images = torch.rand(
        4, 3, 128, 128, device=device
    )

    with torch.inference_mode():
        logits = model(images)
        probabilities = logits.softmax(dim=1)

    print("Device:", device)
    print("Input shape:", tuple(images.shape))
    print("Logits shape:", tuple(logits.shape))
    print("Probabilities:")
    print(probabilities)


if __name__ == "__main__":
    main()