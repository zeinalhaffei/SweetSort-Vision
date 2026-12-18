import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import cv2

from sweetsort.tracking.tracker import box_center


@dataclass
class SortEvent:
    frame_number: int
    time_seconds: float
    track_id: int
    grade: str
    score: float
    observations: int
    decision: str


class LineSorter:
    def __init__(self, line_x, class_names, reject_grades=()):
        self.line_x = line_x
        self.class_names = tuple(class_names)
        self.reject_grades = set(reject_grades)

        self.previous_x = {}
        self.recorded_ids = set()

    def update(self, tracks, active_ids, frame_number, fps):
        # Forget positions only when the tracker has expired a track.
        self.previous_x = {
            track_id: position
            for track_id, position in self.previous_x.items()
            if track_id in active_ids
        }

        events = []

        for track in tracks:
            track_id = track.track_id
            current_x, _ = box_center(track.box)

            previous_x = self.previous_x.get(track_id)
            self.previous_x[track_id] = current_x

            if previous_x is None or track_id in self.recorded_ids:
                continue

            crossed_left = current_x <= self.line_x < previous_x
            if not crossed_left:
                continue

            scores = track.mean_grade_scores()
            class_id = int(scores.argmax())
            grade = self.class_names[class_id]

            decision = "GRADE_ONLY"
            if self.reject_grades:
                decision = "REJECT" if grade in self.reject_grades else "ACCEPT"

            events.append(
                SortEvent(
                    frame_number=frame_number,
                    time_seconds=round(frame_number / fps, 3),
                    track_id=track_id,
                    grade=grade,
                    score=round(float(scores[class_id]), 4),
                    observations=track.observations,
                    decision=decision,
                )
            )
            self.recorded_ids.add(track_id)

        return events

    def draw_line(self, frame):
        height = frame.shape[0]
        cv2.line(
            frame,
            (self.line_x, 0),
            (self.line_x, height - 1),
            (0, 255, 255),
            2,
        )


def save_sort_events(path, events):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    column_names = [field.name for field in fields(SortEvent)]

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=column_names)
        writer.writeheader()
        writer.writerows(asdict(event) for event in events)
