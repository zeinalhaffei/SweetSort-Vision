"""Regression tests for the stage-two tracking path."""
import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np

from sweetsort.inference.instance_separation import (
    assign_priors_to_components,
    partition_tracked_component,
)


class TestPredictedPriors(unittest.TestCase):
    def setUp(self):
        yy, xx = np.indices((180, 260))
        self.left = ((xx - 65) / 29) ** 2 + ((yy - 95) / 65) ** 2 <= 1
        self.right = ((xx - 140) / 47) ** 2 + ((yy - 91) / 35) ** 2 <= 1
        self.component = self.left | self.right
        self.priors = [(1, (36, 30, 59, 131)), (2, (93, 56, 95, 71))]

    def test_group_two_moving_priors(self):
        labels = self.component.astype(np.int32)
        groups = assign_priors_to_components(labels, self.priors, 100)
        self.assertEqual(groups, {1: self.priors})
        result = partition_tracked_component(self.component, (0, 0), groups[1], 100)
        self.assertEqual([track_id for track_id, _ in result], [1, 2])

    def test_center_in_small_background_gap(self):
        labels = self.component.astype(np.int32)
        labels[94:97, 63:68] = 0
        groups = assign_priors_to_components(labels, self.priors, 100)
        self.assertEqual(groups, {1: self.priors})
        self.assertEqual(len(partition_tracked_component(labels > 0, (0, 0), groups[1], 100)), 2)

    def test_choose_one_component_per_track(self):
        labels = np.zeros((180, 260), dtype=np.int32)
        labels[self.left] = 1
        labels[:, 180:220] = 2
        priors = [(1, (36, 30, 59, 131)), (2, (180, 20, 40, 100))]
        groups = assign_priors_to_components(labels, priors, 100)
        self.assertEqual(groups, {1: [priors[0]], 2: [priors[1]]})

    def test_ambiguous_prior_not_forced(self):
        duplicate = [self.priors[0], (2, self.priors[0][1])]
        self.assertEqual(partition_tracked_component(self.component, (0, 0), duplicate, 100), [])


def detection(box, grade_scores=(.1, .2, .7), hint=None, merged=()):
    return SimpleNamespace(
        box=box, grade_scores=grade_scores,
        track_id_hint=hint, merged_ids=merged,
    )


@unittest.skipUnless(importlib.util.find_spec("cv2") is not None, "OpenCV required")
class TestMergeTracking(unittest.TestCase):
    def setUp(self):
        from sweetsort.tracking.tracker import PotatoTracker
        self.tracker = PotatoTracker(fps=30, max_missed=5)
        for _ in range(3):
            visible = self.tracker.update([
                detection((20, 20, 30, 80)),
                detection((65, 20, 40, 60), (.8, .1, .1)),
            ])
        self.assertEqual({track.track_id for track in visible}, {1, 2})

    def test_guided_update_keeps_ids_and_freezes_class_scores(self):
        first, second = self.tracker.tracks
        grades = [track.mean_grade_scores().copy() for track in (first, second)]
        sizes = [track.clean_size for track in (first, second)]
        seen = self.tracker.update([
            detection((20, 20, 44, 80), (), hint=1),
            detection((64, 20, 30, 60), (), hint=2),
        ])
        self.assertEqual({track.track_id for track in seen}, {1, 2})
        for i, track in enumerate((first, second)):
            np.testing.assert_array_equal(track.mean_grade_scores(), grades[i])
            self.assertEqual(track.clean_size, sizes[i])
            self.assertEqual(track.observations, 3)
        self.assertEqual(self.tracker.next_id, 3)

    def test_unresolved_merge_does_not_create_new_track_or_count(self):
        from sweetsort.sorting.sort_events import LineSorter
        sorter = LineSorter(50, ("Grade1", "Grade2", "Grade3"))
        sorter.update(self.tracker.tracks, {1, 2}, 0, 30)
        for frame in range(1, 13):
            visible = self.tracker.update([detection((20, 20, 85, 80), (), merged=(1, 2))])
            self.assertEqual(visible, [])
            self.assertEqual({track.track_id for track in self.tracker.tracks}, {1, 2})
            self.assertTrue(all(track.occluded for track in self.tracker.tracks))
            self.assertEqual(sorter.update(visible, {1, 2}, frame, 30), [])
        visible = self.tracker.update([
            detection((20, 20, 30, 80), (), hint=1),
            detection((26, 20, 40, 60), (), hint=2),
        ])
        self.assertEqual({track.track_id for track in visible}, {1, 2})
        events = sorter.update(visible, {1, 2}, 13, 30)
        self.assertEqual([event.track_id for event in events], [2])
        self.assertEqual(self.tracker.next_id, 3)

    def test_ordinary_missing_tracks_expire(self):
        for _ in range(6):
            self.tracker.update([])
        self.assertEqual(self.tracker.tracks, [])

    def test_predictions_do_not_advance_filter_twice(self):
        a = self.tracker.separation_priors()
        b = self.tracker.separation_priors()
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
