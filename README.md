# SweetSort Vision — v1

An industrial computer vision prototype for automated sweet-potato inspection, three-grade quality classification, multi-object tracking, and virtual sorting on conveyor videos.

Built with Python, PyTorch, torchvision, OpenCV, and NumPy.

## Demo

![SweetSort tracking two touching potatoes and recording their final grades](assets/demo.gif)

*Real inference on Subset B, Batch 19. Cyan boxes mark track-guided observations; the yellow line triggers a frozen grade decision. The excerpt is illustrative, and its displayed grades are model predictions.*

[Full 20-second video](assets/demo.mp4) · [Annotated stills and source attribution](assets/README.md)


## What it does

- Segment sweet potatoes from conveyor backgrounds using a compact U-Net.
- Extract individual potato regions using connected components, with optional track-guided separation of touching objects.
- Classify each crop with a lightweight CNN or a transfer-learning ResNet18 model.
- Maintain object identities using Kalman filtering and IoU association.
- Aggregate predictions across multiple views of each rotating potato before crossing a configurable sorting line.
- Export annotated video, crossing events, and grade-fusion diagnostics.

This is a software inspection and sorting prototype. It records `GRADE_ONLY` events, rather than controlling a physical sorting actuator.

## Processing pipeline

```mermaid
flowchart TD
    A["Conveyor RGB video"] --> B["U-Net foreground segmentation"]
    B --> C["Component extraction / track-guided separation"]
    C --> D["Potato crops"]
    D --> E["ResNet18 grade prediction"]
    E --> F["Kalman tracking + IoU association"]
    F --> G["Temporal grade fusion"]
    G --> H["Virtual line crossing"]
    H --> I["Annotated video + CSV reports"]
    F -. "Predicted track centers" .-> C
```

Grades: **Grade1** (normal), **Grade2** (moderate defects), and **Grade3** (severe defects).

## Results

The selected models are U-Net and ResNet18 with data augmentation (128 × 128 classification inputs).

| Metric | Validation | Test |
| --- | ---: | ---: |
| Foreground IoU | 89.05% | 80.20% |
| Crop classification accuracy | 75.00% | 68.13% |
| Crop classification macro F1 | 70.68% | 62.90% |

On three Subset B test videos, the observed aggregate crossing count matched the manual count: **49 / 49**. Each video's total was also correct. The delayed-line, severity-fusion runs processed 10,837 frames at approximately **32.81 FPS** aggregate throughput on the original CUDA-enabled test machine (1280 × 720, 30 FPS input). This is offline video-processing throughput, not a measured physical actuator deadline.

A delayed sorting line nearly doubled the number of classification observations per crossing. The recommended demo uses the delayed line and mean fusion; the severity policy remains available for comparison. See [experiment results and limitations](docs/experiments.md) for the actual video-grade evaluation, comparisons, coverage, and methodology.

## Repository layout

```text
sweetsort-vision-v1/
├── src/sweetsort/
│   ├── config.py          # Local path defaults
│   ├── datasets/          # Indexing, annotations, splitting, datasets
│   ├── models/            # U-Net, CNN, ResNet18
│   ├── training/          # Model training and validation
│   ├── inference/         # Region separation, frame/video inference
│   ├── tracking/          # Kalman tracking and association
│   ├── sorting/           # Crossing events and temporal grade fusion
│   └── evaluation/        # Model, crossing and video-grade evaluation
├── tests/                # Synthetic unit and smoke tests
├── docs/                 # Experiment documentation
├── assets/               # Optional licensed demo media
├── data/                 # Local dataset; not committed
├── outputs/              # Local checkpoints and results; not committed
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

The experiments were run on Python 3.11 in a Conda environment. Python 3.10+ is the declared project requirement. Run the following commands from the **repository root**.

```bash
conda create -n sweetsort python=3.11
conda activate sweetsort
python -m pip install -e .
```

For GPU use, install matching PyTorch and torchvision builds for your platform and NVIDIA driver first, following the [PyTorch installation instructions](https://pytorch.org/get-started/locally/). In an existing, working SweetSort environment, use:

```bash
conda activate sweetsort
python -m pip install -e . --no-deps
python -c "import torch, torchvision, cv2; print(torch.__version__, torchvision.__version__); print('CUDA:', torch.cuda.is_available())"
```

`requirements.txt` is an alternative editable-install entry point; dependencies are declared in `pyproject.toml`. CUDA is selected when available, otherwise inference and training use CPU. Install the matching framework versions for your machine rather than copying a GPU-specific wheel URL from another system.

## Dataset

This project uses the public **SP_MVDataset**:

- [Dataset record (Zenodo)](https://doi.org/10.5281/zenodo.18100484)
- [Data descriptor: Zhang, Lu & Xu, Data in Brief (2026)](https://doi.org/10.1016/j.dib.2026.112628)

Extract the archive locally, preserving the original folder and filename structure:

```text
data/SP_MVDataset/
├── Subset A/
│   ├── Images/    # PNG frames
│   ├── Labels/    # JSON polygon annotations
│   └── Videos/    # Original videos
└── Subset B/
    ├── Images/
    ├── Labels/
    └── Videos/
```

The dataset index expects paired frame and JSON filenames such as `Batch_01_Frame_001.png` and `Batch_01_Frame_001.json`. The two subsets contain 1,400 annotated frames and 3,700 grade annotations in total. The Zenodo dataset record specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The demonstration footage is credited in [assets/README.md](assets/README.md) with the modifications identified. This does not assign a license to project code or trained weights.

On a **fresh** installation with no existing manifests, generate the index and split:

```bash
python -m sweetsort.datasets.prepare_data
python -m sweetsort.datasets.split_dataset
```

The split uses batch groups, separately within each subset, with seed 42. This avoids assigning frames from the same batch to different splits. It does not establish that physical samples are unique across all separate batches.

If reproducing an existing training run, preserve the original `outputs/manifest.csv` and `outputs/manifest_split.csv` rather than replacing them.

## Training the selected models

Model weights are not included. Skip training if you already have the selected local checkpoints. The commands below reproduce the training configuration; use a different output directory to avoid overwriting existing checkpoints.

```bash
python -u -m sweetsort.training.train_segmentation \
  --epochs 10 \
  --batch-size 4 \
  --learning-rate 0.001 \
  --output-dir outputs/segmentation

python -u -m sweetsort.training.train_classification \
  --architecture resnet18 \
  --epochs 10 \
  --batch-size 8 \
  --learning-rate 0.0001 \
  --augment \
  --output-dir outputs/classification_resnet18_aug
```

Selected checkpoint files:

| Model | Checkpoint |
| --- | --- |
| U-Net | `outputs/segmentation/best_unet.pt` |
| ResNet18 | `outputs/classification_resnet18_aug/best_grade_resnet18.pt` |

The segmentation input is 256 × 384 (height × width). The selected classifier uses the original 128 × 128 crop preprocessing. The best checkpoints are chosen using validation foreground IoU and validation macro F1, respectively. Training may not reproduce identical metrics across hardware and software versions.

## Video inference

Recommended prototype operating configuration (explicit checkpoint paths, track-guided separation, a line at 30% of image width from the left, and mean temporal fusion):

```bash
python -u -m sweetsort.inference.predict_video \
  --video "data/SP_MVDataset/Subset B/Videos/Batch_17.avi" \
  --unet outputs/segmentation/best_unet.pt \
  --classifier outputs/classification_resnet18_aug/best_grade_resnet18.pt \
  --split-touching \
  --line-position 0.30 \
  --grade-fusion mean \
  --output outputs/video/demo_batch17.mp4
```

Use a new output name to preserve earlier results. Change `--video` to process another compatible right-to-left conveyor recording.

The command writes:

- `demo_batch17.mp4`: annotated video with tracking IDs, running grades, the sorting line and frozen crossing grades.
- `demo_batch17.csv`: one record per reported crossing, including frame number, track ID, grade and sorting decision.
- `demo_batch17_fusion.csv`: temporal-fusion diagnostics.

Optional arguments:

| Argument | Purpose |
| --- | --- |
| `--max-frames 120` | Short smoke-test run |
| `--split-touching` | Enable track-guided separation |
| `--line-position 0.30` | Delay the decision on right-to-left motion |
| `--grade-fusion mean` | Average model scores over the track |
| `--grade-fusion severity` | Experimental persistent-defect scoring |

For backward compatibility, the code's default line remains 0.60, default fusion is mean, and track-guided separation is opt-in. The legacy checkpoint default points to the CNN; explicitly pass the ResNet18 checkpoint as above.

## Evaluation

### Segmentation and crop grading

```bash
python -m sweetsort.evaluation.evaluate_models \
  --unet outputs/segmentation/best_unet.pt \
  --classifier outputs/classification_resnet18_aug/best_grade_resnet18.pt \
  --split test \
  --output outputs/evaluation/final_test_metrics.json
```

The classifier is evaluated on crops derived from annotated polygons, independently of tracking and segmentation errors.

### Video-grade fusion

```bash
python -u -m sweetsort.evaluation.compare_grade_fusion
```

This experiment compares line positions and fusion policies on validation groups. For a test-video evaluation using the recommended configuration:

```bash
python -u -m sweetsort.evaluation.evaluate_video_grades \
  --batches 11 12 17 \
  --line-position 0.30 \
  --grade-fusion mean \
  --reference-policy worst-view \
  --previous-prefix demo_batch \
  --output-dir outputs/evaluation/demo_video_grades
```

The evaluator aligns annotated frames to video frames and matches annotated potatoes to tracks. The worst-view reference uses the highest matched grade with at least two observations in the track. It is an imperfect reference proxy, not an independent full-surface quality inspection. See the [experiment notes](docs/experiments.md). The optional previous-prefix comparison checks against existing per-video CSVs if present; generate matching demo CSVs for all requested batches to compare all events.

Other tools include annotation auditing, classification error analysis, dataset previews and crossing-event evaluation. Use `--help` on CLI modules such as `predict_video` and `evaluate_models` to inspect arguments. The fixed-seed split script runs directly without a CLI.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover group splits, model shapes, region extraction, crossing events, touching-object tracking, and temporal grade fusion. Synthetic tests do not require the dataset or trained weights. The final local verification run passed all 31 tests; `python -m pip check` reported no broken requirements in the recorded environment.

## Limitations and future work

- Grade2 is difficult to separate from neighboring categories. Test macro F1 and per-class scores are more informative than accuracy alone.
- Rotating potatoes expose different visible defects over time. Mean fusion can dilute brief defects, whereas severity fusion can overestimate damage.
- Connected regions can remain unresolved, and aggregate crossing-count agreement alone does not establish object-level tracking accuracy.
- Real-world lighting, camera geometry, belt speed, unseen produce, and full-surface coverage need additional validation.
- Physical actuation, timing guarantees and production safety are outside the current scope.
- Data, checkpoints and generated outputs are intentionally not committed. Redistribution rights should be verified before publishing any media or weights.

## Dataset attribution

Jiaming Zhang, Yuzhen Lu, Jiajun Xu. *A machine vision dataset for automated quality inspection and grading of sweetpotatoes*. Data in Brief, 65, 112628 (2026). [Article DOI](https://doi.org/10.1016/j.dib.2026.112628); [dataset DOI](https://doi.org/10.5281/zenodo.18100484).

## Docker Deployment

SweetSort-Vision supports both CPU and NVIDIA GPU inference
using a single configurable Dockerfile.

### Build CPU Image

```bash
docker build -t sweetsort:cpu .
```

### Build GPU Image

Requires an NVIDIA driver and NVIDIA Container Toolkit.

```bash
docker build \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 \
  -t sweetsort:gpu .
```

### Verify GPU Access

```bash
docker run --rm --gpus all sweetsort:gpu \
  python -c "import torch; print(torch.cuda.is_available())"
```

### Validation

Docker CPU and GPU inference produced identical crossing
events, grade predictions and temporal fusion diagnostics
on a 450-frame test clip from Batch 17.

Tested GPU: NVIDIA GeForce GTX 1050 Ti (4 GB).
CUDA: 12.6.
