"""Default paths, relative to the project root (working directory).

Explicit CLI paths continue to override these defaults.
Run the commands from the repository root.
"""

from pathlib import Path

DATA_ROOT = Path("data") / "SP_MVDataset"
OUTPUTS_DIR = Path("outputs")
RAW_MANIFEST = OUTPUTS_DIR / "manifest.csv"
SPLIT_MANIFEST = OUTPUTS_DIR / "manifest_split.csv"

SEGMENTATION_OUTPUT_DIR = OUTPUTS_DIR / "segmentation"
CLASSIFICATION_OUTPUT_DIR = OUTPUTS_DIR / "classification"

UNET_FILENAME = "best_unet.pt"
CLASSIFIER_FILENAME = "best_grade_cnn.pt"

DEFAULT_UNET = SEGMENTATION_OUTPUT_DIR / UNET_FILENAME
DEFAULT_CLASSIFIER = CLASSIFICATION_OUTPUT_DIR / CLASSIFIER_FILENAME

DEFAULT_VIDEO_OUTPUT = OUTPUTS_DIR / "video" / "graded.mp4"
DEFAULT_EVALUATION_OUTPUT = OUTPUTS_DIR / "evaluation" / "test_metrics.json"

RESNET18_FILENAME = "best_grade_resnet18.pt"
