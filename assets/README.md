# Demonstration media

This folder contains a short real inference demonstration, not synthetic or simulated model output.

The recording is from Subset B, `Videos/Batch_19.avi`, processed using SweetSort Vision with the selected U-Net and augmented ResNet18 checkpoints, track-guided separation enabled, a sorting line at 30% of frame width, and mean temporal grade fusion.

- [Full annotated 20-second clip (MP4)](demo.mp4): 600 frames, 1280 × 720, 30 FPS; recompressed for distribution.
- [Animated README preview (GIF)](demo.gif): approximately 0.8–4.8 seconds of the clip, downscaled to 720 × 405 at 8 FPS.
- The images below are extracted from the original annotated inference video at the indicated times.

## Tracking before contact — 0.9 s

![Two separately tracked potatoes before they touch](tracking.jpg)

Two objects have distinct track identities (ID 1 and ID 2), with running grade predictions displayed above their boxes.

## Track-guided separation — 2.2 s

![Touching potatoes with two cyan guided bounding boxes](guided-separation.jpg)

While the two objects touch, the cyan `GUIDED` boxes indicate track-guided updates. Both track IDs remain visible.

## Virtual sorting decision — 4.6 s

![Two detected crossings and frozen final grade predictions](final-grades.jpg)

The overlay shows two recorded crossings, with frozen model decisions: Grade3 for ID 1 and Grade2 for ID 2. These are **predictions**, not verified whole-potato ground-truth grades.

The original 20-second demo finishes with four recorded crossings on the overlay. Batch 19 is used here for illustration; this selected excerpt is not a quantitative tracking or grading benchmark. The full clip is available above so the behavior outside the selected GIF can also be inspected. For quantitative results, see [experiment notes](../docs/experiments.md).

## Attribution and license

Source footage: Zhang, J., Lu, Y., & Xu, J. (2025). *A machine vision dataset for automated quality inspection and grading of sweetpotatoes* [Data set]. Zenodo. Version v1. [DOI: 10.5281/zenodo.18100484](https://doi.org/10.5281/zenodo.18100484). Michigan State University.

The source dataset record identifies its license as [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

The demonstration media in this folder are adapted from that footage: SweetSort's inferred bounding boxes, tracking identifiers, running grades, final grade labels, sorting line and counter have been overlaid. The MP4 was re-encoded, the GIF was trimmed, resized and reduced in frame rate, and the still images were extracted and JPEG-encoded. The original footage remains subject to CC BY 4.0, with its source and modifications identified here. No endorsement by the dataset authors is implied. This attribution notice does not grant a separate license for the added overlays, project source code or model weights.
