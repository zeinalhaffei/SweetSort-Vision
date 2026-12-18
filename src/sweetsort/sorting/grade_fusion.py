"""Reusable multi-view grading policy from the validation experiment.

The severity rule uses uncalibrated softmax scores in temporal windows.
A grade is committed only at a crossing; no future observations are used.
"""
import csv
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

CLASSES = ("Grade1", "Grade2", "Grade3")
WINDOW_SECONDS = 0.25
MIN_WINDOW_OBS = 3
MIN_SUPPORT_WINDOWS = 2
SEVERE_THRESHOLD = 0.65
DEFECT_THRESHOLD = 0.75
NORMAL_THRESHOLD = 0.60

def severity_fusion(history, fps, baseline_grade):
    """Ordinal thresholds over distinct time bins, not maxima over frames.

    Only clean observations are used. Fallback to baseline when there is
    insufficient confident evidence. The reported counts are not probabilities.
    """
    window_frames = max(1, round(fps * WINDOW_SECONDS))
    bins = defaultdict(list)
    for frame, scores in history:
        bins[frame // window_frames].append(scores)
    means = np.asarray([
        np.mean(samples, axis=0)
        for _, samples in sorted(bins.items())
        if len(samples) >= MIN_WINDOW_OBS
    ])
    if means.size == 0:
        return baseline_grade, "FALLBACK_MEAN", 0, 0, 0, 0
    normal = int(np.sum(means[:, 0] >= NORMAL_THRESHOLD))
    defect = int(np.sum(means[:, 1] + means[:, 2] >= DEFECT_THRESHOLD))
    severe = int(np.sum(means[:, 2] >= SEVERE_THRESHOLD))
    if severe >= MIN_SUPPORT_WINDOWS:
        grade, reason = "Grade3", "REPEATED_SEVERE"
    elif defect >= MIN_SUPPORT_WINDOWS:
        grade, reason = "Grade2", "REPEATED_DEFECT"
    elif normal >= MIN_SUPPORT_WINDOWS and defect == 0 and severe == 0:
        grade, reason = "Grade1", "REPEATED_NORMAL"
    else:
        grade, reason = baseline_grade, "FALLBACK_MEAN"
    return grade, reason, len(means), normal, defect, severe


def add_observations(tracks, frame, last, histories):
    """Recover each clean probability vector from the existing running sum.

    Since the current tracker appends exactly one observation on a clean hit
    (and freezes it for guided/occluded tracks), this avoids altering tracker.py.
    """
    active = {t.track_id for t in tracks}
    for tid in tuple(last):
        if tid not in active:
            del last[tid]
            histories.pop(tid, None)
    for t in tracks:
        tid = t.track_id
        n = int(t.observations)
        total = np.asarray(t.grade_sum, dtype=np.float64).copy()
        old_n, old_sum = last.get(tid, (0, np.zeros(3, dtype=np.float64)))
        if n == old_n:
            continue
        if n != old_n + 1:
            raise RuntimeError(f"Track {tid}: unexpected observation increment {old_n}->{n}")
        scores = total - old_sum
        if scores.shape != (3,) or np.min(scores) < -1e-5 or not np.isclose(scores.sum(), 1, atol=1e-4):
            raise RuntimeError(f"Track {tid}: grade history incompatible with current tracker")
        scores = np.maximum(scores, 0)
        scores /= scores.sum()
        histories[tid].append((frame, scores))
        last[tid] = (n, total)


class GradeFusion:
    """Collect history only for severity mode, preserving the mean baseline."""

    def __init__(self, policy="mean", class_names=CLASSES):
        if policy not in ("mean", "severity"):
            raise ValueError(f"Unknown grade fusion policy: {policy}")
        if tuple(class_names) != CLASSES:
            raise ValueError(f"Expected ordered classes {CLASSES}")
        self.policy = policy
        self.last = {}
        self.histories = defaultdict(list)

    def observe(self, active_tracks, frame_number):
        if self.policy == "severity":
            add_observations(active_tracks, frame_number, self.last, self.histories)

    def finalize(self, event, track, fps, reject_grades=()):
        """Return the committed event and a separate diagnostic row."""
        selected = event
        reason = "MEAN"
        windows = normal = defect = severe = 0
        if self.policy == "severity":
            history = self.histories.get(event.track_id, [])
            if len(history) != event.observations:
                raise RuntimeError(f"Incomplete probability history for track {event.track_id}")
            grade, reason, windows, normal, defect, severe = severity_fusion(
                history, fps, event.grade
            )
            # Preserve the CSV score semantics: mean network score of selected
            # class. It is not a calibrated probability of product quality.
            mean_score = round(float(track.mean_grade_scores()[CLASSES.index(grade)]), 4)
            decision = "GRADE_ONLY"
            if reject_grades:
                decision = "REJECT" if grade in reject_grades else "ACCEPT"
            selected = replace(event, grade=grade, score=mean_score, decision=decision)
        diagnostic = {
            "frame_number": selected.frame_number,
            "track_id": selected.track_id,
            "policy": self.policy,
            "observations": selected.observations,
            "mean_grade": event.grade,
            "mean_score": event.score,
            "selected_grade": selected.grade,
            "selected_mean_score": selected.score,
            "reason": reason,
            "valid_windows": windows,
            "normal_windows": normal,
            "defect_windows": defect,
            "severe_windows": severe,
        }
        return selected, diagnostic


def save_fusion_diagnostics(path, rows):
    columns = [
        "frame_number", "track_id", "line_position", "policy", "observations",
        "mean_grade", "mean_score", "selected_grade", "selected_mean_score",
        "reason", "valid_windows", "normal_windows", "defect_windows",
        "severe_windows",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
