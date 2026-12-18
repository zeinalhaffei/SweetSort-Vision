import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sweetsort.sorting.grade_fusion import GradeFusion, severity_fusion
from sweetsort.evaluation import evaluate_video_grades as audit


@dataclass
class Event:
    frame_number: int
    track_id: int
    grade: str
    score: float
    observations: int
    decision: str = "GRADE_ONLY"


class Track:
    def __init__(self, track_id=1):
        self.track_id = track_id
        self.observations = 0
        self.grade_sum = np.zeros(3, dtype=np.float64)

    def update(self, scores):
        self.observations += 1
        self.grade_sum += scores

    def mean_grade_scores(self):
        return self.grade_sum / self.observations


class GradeFusionTests(unittest.TestCase):
    def setUp(self):
        self.normal = np.array([.88, .08, .04])
        self.moderate = np.array([.10, .80, .10])
        self.severe = np.array([.08, .12, .80])

    def history(self, values):
        return list(enumerate(values))

    def test_persistent_severity_and_single_spike(self):
        self.assertEqual(severity_fusion(
            self.history([self.normal] * 24 + [self.severe]), 30, "Grade1"
        )[0], "Grade1")
        self.assertEqual(severity_fusion(
            self.history([self.normal] * 16 + [self.severe] * 16), 30, "Grade1"
        )[0], "Grade3")
        self.assertEqual(severity_fusion(
            self.history([self.normal] * 16 + [self.moderate] * 16), 30, "Grade1"
        )[0], "Grade2")

    def test_insufficient_observations_fallback(self):
        self.assertEqual(severity_fusion([(0, self.severe)], 30, "Grade2")[:2],
                         ("Grade2", "FALLBACK_MEAN"))

    def test_mean_preserves_original_event(self):
        event = Event(100, 1, "Grade2", .7, 7)
        fusion = GradeFusion("mean")
        selected, detail = fusion.finalize(event, None, 30)
        self.assertIs(selected, event)
        self.assertEqual(detail["reason"], "MEAN")

    def test_severity_changes_grade_not_crossing_and_freezes_record(self):
        track = Track()
        fusion = GradeFusion("severity")
        for frame, scores in enumerate([self.normal] * 40 + [self.severe] * 16):
            track.update(scores)
            fusion.observe([track], frame)
        mean = track.mean_grade_scores()
        event = Event(55, 1, "Grade1", round(float(mean[0]), 4), 56)
        selected, detail = fusion.finalize(event, track, 30)
        self.assertEqual(selected.grade, "Grade3")
        self.assertEqual(selected.frame_number, event.frame_number)
        self.assertEqual(selected.track_id, event.track_id)
        self.assertEqual(selected.observations, event.observations)
        self.assertEqual(selected.score, round(float(mean[2]), 4))
        self.assertEqual(detail["reason"], "REPEATED_SEVERE")
        for frame in range(56, 68):
            track.update(self.normal)
            fusion.observe([track], frame)
        self.assertEqual(selected.grade, "Grade3")
        self.assertEqual(selected.observations, 56)

    def test_guided_observation_is_not_added_and_expired_history_removed(self):
        track = Track()
        fusion = GradeFusion("severity")
        track.update(self.normal)
        fusion.observe([track], 0)
        fusion.observe([track], 1)  # guided/missed: tracker does not increment
        self.assertEqual(len(fusion.histories[1]), 1)
        track.update(self.severe)
        fusion.observe([track], 2)
        self.assertEqual(len(fusion.histories[1]), 2)
        np.testing.assert_allclose(fusion.histories[1][1][1], self.severe)
        fusion.observe([], 3)
        self.assertNotIn(1, fusion.histories)

    def test_reference_policies(self):
        self.assertEqual(audit.resolve_grade(["Grade1", "Grade2"], 2), ("", "CONFLICT"))
        self.assertEqual(audit.resolve_grade(["Grade1", "Grade2"], 2, "worst-view"),
                         ("Grade2", "VERIFIED"))
        self.assertEqual(audit.resolve_grade(["Grade3"], 2, "worst-view"),
                         ("Grade3", "INSUFFICIENT"))

    def test_agreeing_duplicate_retained_once_conflicting_duplicates_excluded(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "Labels").mkdir()
            (root / "Images").mkdir()
            for i, g in enumerate(["Grade1", "Grade1", "Grade1", "Grade2"], 1):
                data = {"imageWidth": 100, "imageHeight": 100,
                        "shapes": [{"shape_type":"polygon","label":g,
                                    "points":[[20,20],[40,20],[40,40],[20,40]]}]}
                (root/"Labels"/f"Batch_15_Frame_{i:03d}.json").write_text(json.dumps(data))
            cv2 = SimpleNamespace(imread=lambda _: object())
            args = SimpleNamespace(max_align_error=.10, min_align_gap=.005)
            matches = [(0, 0., .1, True), (0, 0., .1, True),
                       (100, 0., .1, True), (100, 0., .1, True)]
            with patch.object(audit, "read_video_features", return_value=None), \
                 patch.object(audit, "feature", return_value=None), \
                 patch.object(audit, "foreground_weights", return_value=None), \
                 patch.object(audit, "match_frame", side_effect=matches):
                aligned, rows = audit.align_annotations(root, 15, root/"test.avi", args, cv2)
            self.assertEqual(list(aligned), [0])
            self.assertEqual(len(aligned[0]), 1)
            self.assertEqual([r["status"] for r in rows],
                             ["ACCEPTED", "DUPLICATE_SKIPPED",
                              "DUPLICATE_CONFLICT", "DUPLICATE_CONFLICT"])


if __name__ == "__main__":
    unittest.main()
