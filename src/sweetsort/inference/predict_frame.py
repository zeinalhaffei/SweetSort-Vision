import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from sweetsort.config import (
    DATA_ROOT,
    DEFAULT_CLASSIFIER,
    DEFAULT_UNET,
    OUTPUTS_DIR,
    SPLIT_MANIFEST,
)
from sweetsort.datasets.classification_dataset import CLASS_NAMES, preprocess_crop
from sweetsort.models.classification_model import build_classifier
from sweetsort.inference.extract_potatoes import (
    PotatoRegion, extract_boxes, extract_tracked_regions, save_image,
)
from sweetsort.datasets.inspect_annotations import select_frame
from sweetsort.models.segmentation_model import SmallUNet


@dataclass
class PotatoPrediction:
    box: tuple[int, int, int, int]
    grade: str
    score: float
    grade_scores: tuple[float, ...]
    track_id_hint: int | None = None
    merged_ids: tuple[int, ...] = ()


class SweetSortPredictor:
    def __init__(self, unet_path, classifier_path, device, min_area=100):
        self.device = device
        self.min_area = min_area

        unet_checkpoint = torch.load(
            unet_path, map_location="cpu", weights_only=True
        )
        classifier_checkpoint = torch.load(
            classifier_path, map_location="cpu", weights_only=True
        )

        self.segmentation_size = tuple(unet_checkpoint["image_size"])
        self.classification_size = tuple(classifier_checkpoint["image_size"])
        self.classification_resize_mode = (
            classifier_checkpoint.get(
                "resize_mode",
                "stretch"
            )
        )
        self.class_names = tuple(classifier_checkpoint["class_names"])

        if self.class_names != CLASS_NAMES:
            raise ValueError(f"Unexpected checkpoint class order: {self.class_names}")

        self.unet = SmallUNet().to(device)
        self.unet.load_state_dict(unet_checkpoint["model_state_dict"])
        self.unet.eval()

        architecture = classifier_checkpoint.get(
            "architecture",
            "small_cnn"
        )

        self.classifier = build_classifier(
            architecture=architecture,
            pretrained=False
        ).to(device)

        self.classifier.load_state_dict(classifier_checkpoint["model_state_dict"])
        self.classifier.eval()

    @torch.inference_mode()
    def predict(self, frame, track_boxes=(), *, track_priors=None):
        original_height, original_width = frame.shape[:2]
        model_height, model_width = self.segmentation_size

        resized = cv2.resize(
            frame, (model_width, model_height), interpolation=cv2.INTER_AREA
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        image = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        logits = self.unet(image.unsqueeze(0).to(self.device))
        mask_small = (logits[0, 0] >= 0).cpu().numpy().astype(np.uint8)

        mask = cv2.resize(
            mask_small,
            (original_width, original_height),
            interpolation=cv2.INTER_NEAREST,
        )

        if track_priors is None:
            regions = [
                PotatoRegion(box)
                for box in extract_boxes(mask, self.min_area, track_boxes)
            ]
        else:
            regions = extract_tracked_regions(mask, self.min_area, track_priors)

        # Exclude partial entry/exit crops, but still pass inferred or merged
        # regions to the tracker as evidence about already-known tracks.
        edge_margin = round(original_width * 0.02)
        predictions = []
        clean_boxes = []
        for region in regions:
            x, y, width, height = region.box
            if region.merged_ids or region.track_id_hint is not None:
                # The crop can contain pixels of another instance. Do not
                # update classification probabilities from this region.
                predictions.append(PotatoPrediction(
                    box=region.box, grade="", score=0.0, grade_scores=(),
                    track_id_hint=region.track_id_hint,
                    merged_ids=region.merged_ids,
                ))
            elif x >= edge_margin and x + width <= original_width - edge_margin:
                clean_boxes.append(region.box)

        if not clean_boxes:
            return mask, predictions

        crops = []
        for x, y, width, height in clean_boxes:
            crop = frame[y:y + height, x:x + width]
            crops.append(
                preprocess_crop(
                    crop,
                    self.classification_size,
                    resize_mode=self.classification_resize_mode
                )
            )
        crop_batch = torch.stack(crops).to(self.device)
        grade_scores = self.classifier(crop_batch).softmax(dim=1).cpu()
        best_scores, best_ids = grade_scores.max(dim=1)

        for box, class_id, score, scores in zip(
            clean_boxes, best_ids.tolist(), best_scores.tolist(), grade_scores.tolist()
        ):
            predictions.append(PotatoPrediction(
                box=box,
                grade=self.class_names[class_id],
                score=score,
                grade_scores=tuple(scores),
            ))

        return mask, predictions


def draw_predictions(frame, predictions):
    overlay = frame.copy()

    for prediction in predictions:
        x, y, width, height = prediction.box
        color = (0, 255, 0)
        text = f"{prediction.grade} {prediction.score:.0%}"

        cv2.rectangle(
            overlay, (x, y), (x + width - 1, y + height - 1), color, 2
        )
        cv2.putText(
            overlay, text, (x, max(20, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA,
        )

    return overlay


def main():
    parser = argparse.ArgumentParser(description="Run SweetSort on one validation frame.")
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
    parser.add_argument("--subset", choices=["A", "B"], default="A")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--min-area", type=int, default=100)
    args = parser.parse_args()

    if args.min_area < 1:
        parser.error("--min-area must be at least 1.")

    row = select_frame(args.manifest, args.subset, args.index, split="val")
    image_path = args.data_root / row["image_path"]
    frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(f"Could not read: {image_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = SweetSortPredictor(
        args.unet, args.classifier, device, min_area=args.min_area
    )
    mask, predictions = predictor.predict(frame)

    output_dir = OUTPUTS_DIR / "pipeline_preview" / args.subset / image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    save_image(output_dir / "predicted_mask.png", mask * 255)
    save_image(output_dir / "graded_frame.png", draw_predictions(frame, predictions))

    print(f"Frame: {image_path}")
    print(f"Regions classified: {len(predictions)}")
    for number, prediction in enumerate(predictions, start=1):
        print(f"{number}: {prediction.grade} | score={prediction.score:.3f}")

    print(f"Saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
