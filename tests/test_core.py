"""Small smoke tests that require no dataset or trained checkpoints."""

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sweetsort import config
from sweetsort.datasets import prepare_data, split_dataset
from sweetsort.evaluation.evaluate_crossings import match_events


class TestManifestAndSplits(unittest.TestCase):
    def test_group_integrity_and_reproducibility(self):
        rows = [
            {"subset": subset, "group_id": f"{subset}/batch_{batch}"}
            for subset in ("A", "B")
            for batch in range(10)
            for _frame in range(3)
        ]
        assignment = split_dataset.assign_groups(rows, seed=42)
        self.assertEqual(assignment, split_dataset.assign_groups(rows, 42))
        self.assertEqual(len(assignment), 20)
        for subset in ("A", "B"):
            self.assertEqual(
                {assignment[row["group_id"]] for row in rows
                 if row["subset"] == subset},
                {"train", "val", "test"},
            )

    def test_manifest_paths_and_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            raw_manifest = root / "outputs" / "manifest.csv"
            split_manifest = raw_manifest.with_name("manifest_split.csv")
            # Indexing checks filenames only; real image content isn't needed.
            for subset in ("A", "B"):
                images = data / f"Subset {subset}" / "Images"
                labels = data / f"Subset {subset}" / "Labels"
                images.mkdir(parents=True)
                labels.mkdir(parents=True)
                for batch in range(3):
                    name = f"Batch_{batch:02d}_Frame_001"
                    (images / f"{name}.png").touch()
                    (labels / f"{name}.json").write_text("{}")
            with patch.object(prepare_data, "RAW_MANIFEST", raw_manifest):
                with patch("sys.argv", ["prepare_data", "--data-root", str(data)]):
                    prepare_data.main()
            with patch.object(split_dataset, "INPUT_PATH", raw_manifest), \
                 patch.object(split_dataset, "OUTPUT_PATH", split_manifest):
                split_dataset.main()
            with split_manifest.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            self.assertEqual({row["split"] for row in rows}, {"train", "val", "test"})
            for row in rows:
                self.assertFalse(Path(row["image_path"]).is_absolute())
                self.assertTrue((data / row["image_path"]).is_file())


class TestEvaluationAndDefaults(unittest.TestCase):
    def test_crossing_matching(self):
        reference = [(10, ""), (20, ""), (30, "")]
        predicted = [(9, "a"), (23, "b"), (40, "c")]
        self.assertEqual(match_events(reference, predicted, 3), [(0, 0), (1, 1)])

    def test_checkpoint_defaults_match_training(self):
        self.assertEqual(
            config.DEFAULT_UNET,
            config.SEGMENTATION_OUTPUT_DIR / config.UNET_FILENAME,
        )
        self.assertEqual(
            config.DEFAULT_CLASSIFIER,
            config.CLASSIFICATION_OUTPUT_DIR / config.CLASSIFIER_FILENAME,
        )


CV_AVAILABLE = all(importlib.util.find_spec(m) is not None for m in ("cv2", "numpy"))
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(CV_AVAILABLE, "OpenCV/NumPy not installed")
class TestTrackingAndSorting(unittest.TestCase):
    def test_iou_and_crossing_once(self):
        from types import SimpleNamespace
        from sweetsort.tracking.tracker import PotatoTracker, box_iou
        from sweetsort.sorting.sort_events import LineSorter

        self.assertEqual(box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(box_iou((0, 0, 10, 10), (20, 0, 10, 10)), 0.0)
        tracker = PotatoTracker(fps=25)
        sorter = LineSorter(50, ("Grade1", "Grade2", "Grade3"))
        events = []
        for frame, x in enumerate([55, 53, 51, 47, 43, 39, 38, 37, 36, 35, 34]):
            detection = SimpleNamespace(box=(x, 20, 20, 20),
                                        grade_scores=(.1, .2, .7))
            visible = tracker.update([detection])
            events.extend(sorter.update(visible, {t.track_id for t in tracker.tracks},
                                        frame_number=frame, fps=25))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].grade, "Grade3")
        self.assertEqual(events[0].decision, "GRADE_ONLY")


@unittest.skipUnless(CV_AVAILABLE and TORCH_AVAILABLE, "PyTorch/OpenCV/NumPy not installed")
class TestModels(unittest.TestCase):
    def test_components_and_forward_shapes(self):
        import numpy as np
        import torch
        from sweetsort.inference.extract_potatoes import extract_boxes
        from sweetsort.models.segmentation_model import SmallUNet
        from sweetsort.models.classification_model import PotatoGradeCNN

        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[2:6, 3:8] = 1
        self.assertEqual(extract_boxes(mask, 10), [(3, 2, 5, 4)])
        with torch.inference_mode():
            self.assertEqual(tuple(SmallUNet()(torch.zeros(1, 3, 32, 48)).shape),
                             (1, 1, 32, 48))
            self.assertEqual(tuple(PotatoGradeCNN()(torch.zeros(1, 3, 32, 32)).shape),
                             (1, 3))


if __name__ == "__main__":
    unittest.main()
