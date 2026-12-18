"""Synthetic geometry tests; no dataset or checkpoints required."""
import importlib.util
import unittest

import numpy as np

from sweetsort.inference.instance_separation import split_touching_component


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    intersection = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0, min(ay + ah, by + bh) - max(ay, by)
    )
    return intersection / (aw * ah + bw * bh - intersection)


class TestTouchingInstances(unittest.TestCase):
    def setUp(self):
        yy, xx = np.indices((180, 240))
        left = ((xx - 65) / 29) ** 2 + ((yy - 95) / 65) ** 2 <= 1
        right = ((xx - 140) / 47) ** 2 + ((yy - 91) / 35) ** 2 <= 1
        self.mask = left | right
        self.boxes = [(36, 30, 59, 131), (93, 56, 95, 71)]

    def test_merge_two_different_shapes(self):
        boxes = split_touching_component(self.mask, (0, 0), self.boxes, 100)
        self.assertEqual(len(boxes), 2)
        for actual, expected in zip(boxes, self.boxes):
            self.assertGreater(iou(actual, expected), 0.8)

    def test_global_coordinate_offset(self):
        origins = (400, 200)
        prior = [(x + 400, y + 200, w, h) for x, y, w, h in self.boxes]
        result = split_touching_component(self.mask, origins, prior, 100)
        expected = split_touching_component(self.mask, (0, 0), self.boxes, 100)
        self.assertEqual(result, [(x + 400, y + 200, w, h) for x, y, w, h in expected])

    def test_no_prior_tracks(self):
        self.assertEqual(split_touching_component(self.mask, (0, 0), [], 100), [])

    def test_one_track_no_split(self):
        self.assertEqual(split_touching_component(self.mask, (0, 0), self.boxes[:1], 100), [])

    def test_duplicate_seed_no_split(self):
        prior = [self.boxes[0], self.boxes[0]]
        self.assertEqual(split_touching_component(self.mask, (0, 0), prior, 100), [])

    def test_unrelated_track_ignored(self):
        prior = self.boxes + [(200, 150, 30, 20)]
        result = split_touching_component(self.mask, (0, 0), prior, 100)
        self.assertEqual(len(result), 2)

    def test_reject_tiny_result(self):
        self.assertEqual(split_touching_component(self.mask, (0, 0), self.boxes, 10000), [])

    def test_single_component_with_two_separate_nearby_tracks(self):
        yy, xx = np.indices((180, 240))
        single = ((xx - 65) / 29) ** 2 + ((yy - 95) / 65) ** 2 <= 1
        self.assertEqual(split_touching_component(single, (0, 0), self.boxes, 100), [])


CV_PIPELINE_AVAILABLE = all(
    importlib.util.find_spec(name) is not None for name in ("cv2", "torch")
)


@unittest.skipUnless(CV_PIPELINE_AVAILABLE, "OpenCV and PyTorch required")
class TestExtractionIntegration(unittest.TestCase):
    def test_baseline_and_guided_extraction(self):
        from sweetsort.inference.extract_potatoes import extract_boxes

        sample = TestTouchingInstances()
        sample.setUp()
        mask = sample.mask.astype(np.uint8)

        self.assertEqual(len(extract_boxes(mask, 100)), 1)
        self.assertEqual(len(extract_boxes(mask, 100, sample.boxes)), 2)
        self.assertEqual(len(extract_boxes(mask, 100, sample.boxes[:1])), 1)

    def test_separate_instances_stay_separate(self):
        from sweetsort.inference.extract_potatoes import extract_boxes

        yy, xx = np.indices((180, 260))
        mask = (
            (((xx - 65) / 29) ** 2 + ((yy - 95) / 65) ** 2 <= 1)
            | (((xx - 180) / 47) ** 2 + ((yy - 91) / 35) ** 2 <= 1)
        ).astype(np.uint8)
        prior = [(36, 30, 59, 131), (133, 56, 95, 71)]
        self.assertEqual(extract_boxes(mask, 100, prior), extract_boxes(mask, 100))


if __name__ == "__main__":
    unittest.main()
