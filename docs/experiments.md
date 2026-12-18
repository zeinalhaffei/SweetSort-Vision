# SweetSort Vision v1 — Experimental results

These are measurements from the recorded development runs, not a claim of production-level accuracy. The repository excludes the dataset, model weights, and raw generated output files.

## Data partition

Group-aware partition with seed 42; separate splits within Subset A and B.

| Split | Subset A frames | Subset B frames | Total frames | Annotated potato crops |
| --- | ---: | ---: | ---: | ---: |
| Train | 156 | 756 | 912 | 2,516 |
| Validation | 37 | 223 | 260 | 660 |
| Test | 39 | 189 | 228 | 524 |
| Total | 232 | 1,168 | 1,400 | 3,700 |

Subset B validation batches: 04, 09, 15. Subset B test batches: 11, 12, 17.

## Model training and selection

U-Net: 10 epochs, batch size 4, learning rate 0.001. Best validation foreground IoU: 0.8905.

| Classification experiment | Best validation macro F1 |
| --- | ---: |
| Compact CNN, 10 epochs | 0.6613 |
| Compact CNN, 30 epochs | 0.6571 |
| Compact CNN, weighted loss, 10 epochs | 0.6412 |
| ResNet18, 10 epochs | 0.6839 |
| ResNet18 + augmentation, 128 × 128 | **0.7068** |
| ResNet18 + augmentation, 224 × 224 letterbox | 0.7049 |

Selected ResNet18 run: 10 epochs, batch size 8, learning rate 0.0001, with augmentation. The checkpoint was selected at epoch 5 by validation macro F1. It achieved 75.00% validation crop accuracy.

## Selected model test results

Checkpoints:
- `outputs/segmentation/best_unet.pt`
- `outputs/classification_resnet18_aug/best_grade_resnet18.pt`

Test foreground IoU: **0.8020** (228 frames).

Test crop classification accuracy: **0.6813** (357/524 annotated crops).
Test crop classification macro F1: **0.6290**.

Confusion matrix (rows: annotated grade; columns: predicted grade):

| Actual / predicted | Grade1 | Grade2 | Grade3 | Support | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Grade1 | 68 | 46 | 8 | 122 | 0.5887 |
| Grade2 | 37 | 65 | 39 | 141 | 0.4561 |
| Grade3 | 4 | 33 | 224 | 261 | 0.8421 |

These are crop-level metrics on annotated polygon-derived crops, not end-to-end video grades. Grade2 remains the weakest category.

## Track-guided separation and crossing counts

The following totals were confirmed against manual video counts. Track-guided separation was enabled for both line positions.

| Test batch | Manual count | 60% line | 30% line | Guided-separation frames (30%, severity) | Unresolved merge frames (30%, severity) | Processing FPS (30%, severity) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 14 | 14 | 14 | 43 | 6 | 31.39 |
| 12 | 20 | 20 | 20 | 0 | 0 | 34.03 |
| 17 | 15 | 15 | 15 | 0 | 0 | 32.80 |
| Total | 49 | 49 | 49 | 43 | 6 | 32.81 |

Aggregate FPS = total processed frames (10,837) divided by estimated total processing time, using the reported per-video speeds. Video input was 1280 × 720 at 30 FPS; CUDA was available. This throughput was measured for the severity-fusion runs, not for the recommended mean-fusion configuration. GPU hardware was not recorded here.

The crossing track-ID sets were unchanged between line positions on these runs. Matching totals do not prove zero false positives, false negatives, identity switches or crossing-time errors.

## Temporal grade fusion

Mean fusion uses aggregate model scores. Experimental severity fusion prioritizes persistent high-severity evidence over single spikes. The sorting line is normalized along image width from the left; a smaller value gives the right-to-left moving potatoes more time to rotate before the decision.

### Validation comparison

The reference is the worst grade among matched human-annotated views, with at least two matched observations per track. Identical duplicate annotated frames were counted once; conflicting duplicates were excluded. Batch 15 had 42 unique accepted frames out of 84 annotation files.

Comparison on 52 common referenced tracks (Grade1/2/3 support: 18/4/30):

| Line position | Fusion | Correct | Accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| 60% | Mean | 41/52 | 78.85% | 0.5567 |
| 60% | Severity | 42/52 | 80.77% | 0.5735 |
| 30% | Mean | 45/52 | 86.54% | 0.6919 |
| 30% | Severity | 44/52 | 84.62% | 0.7317 |

There were 58 crossing events at the earlier line and 57 at the later line on validation videos. Four track IDs appeared only at the early line, and three only at the late line. This comparison therefore uses the common cohort, not all events.

### Test-video comparison (exploratory)

Both line positions recorded 49 crossings with identical track-ID sets. Among these, 45 had at least two matched annotated observations suitable for the worst-view proxy. Reference coverage was 45/49 (91.84%); reference class support was 1/8/36.

| Batch | Referenced / crossings | 60% mean correct | 30% mean correct | 30% severity correct |
| --- | ---: | ---: | ---: | ---: |
| 11 | 14/14 | 14 | 14 | 14 |
| 12 | 16/20 | 16 | 16 | 16 |
| 17 | 15/15 | 9 | 9 | 8 |
| Total | 45/49 | 39 | 39 | 38 |

| Configuration | Proxy agreement | Macro F1 (fixed three grades) |
| --- | ---: | ---: |
| 60% mean | 86.67% | 0.5292 |
| 30% mean | 86.67% | 0.5146 |
| 30% severity | 84.44% | 0.4609 |

These calculations use matched annotation evidence across the track and saved per-crossing CSVs. The delayed mean grades are also recorded in the severity-run fusion diagnostic CSVs; they were compared without requiring a second inference pass.

Across all 49 crossings, mean available prediction observations increased from 142.14 to 274.35, a 93.0% increase. The later decision occurred approximately 4.41 seconds later on average. This does not establish that a specific number of full rotations or full-surface views occurred.

**Recommended prototype setting:** 30% line, mean fusion, and track-guided separation. It allows longer observation while preserving counts in the three test videos, with the same proxy accuracy as the early mean baseline. It has not demonstrated better test macro F1. Severity fusion achieved higher validation macro F1 but performed worse against the explored test proxy, especially for Grade2.

The reference is not an independent human assessment of whole-potato quality. Class imbalance is severe, the video-level numbers are proxy agreement only, and the test comparisons informed this recommendation; a new independent dataset is needed to validate the chosen operating configuration.

## Reproducibility and environment

Original training/inference runs: Linux, Conda, Python 3.11, PyTorch with CUDA, OpenCV, NumPy and torchvision. Keep the original `manifest_split.csv` and selected checkpoints locally. Training seeds, platform dependencies and nondeterministic GPU operations can affect exact reproduction. No claims are made about production deployment or generalization to different imaging systems.
