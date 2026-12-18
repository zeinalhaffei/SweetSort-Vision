import cv2
import numpy as np


def box_iou(first_box, second_box):
    ax, ay, aw, ah = first_box
    bx, by, bw, bh = second_box

    overlap_width = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    overlap_height = max(0, min(ay + ah, by + bh) - max(ay, by))

    intersection = overlap_width * overlap_height
    union = aw * ah + bw * bh - intersection

    return intersection / union if union > 0 else 0.0


def box_center(box):
    x, y, width, height = box
    return x + width / 2, y + height / 2


class PotatoTrack:
    def __init__(self, track_id, detection, dt):
        self.track_id = track_id
        self.box = detection.box
        self.missed = 0
        self.clean_size = detection.box[2:]
        self.guided = False
        self.occluded = False

        self.hit_streak = 1
        self.confirmed = False

        self.grade_sum = np.array(detection.grade_scores, dtype=np.float64)
        self.observations = 1

        # State: [center_x, center_y, velocity_x, velocity_y]
        # Measurement: [center_x, center_y]
        self.kalman = cv2.KalmanFilter(4, 2)

        self.kalman.transitionMatrix = np.array(
            [
                [1, 0, dt, 0],
                [0, 1, 0, dt],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        self.kalman.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32
        )

        # Initial tuning values for pixel coordinates and time in seconds.
        self.kalman.processNoiseCov = np.diag(
            [1.0, 1.0, 25.0, 25.0]
        ).astype(np.float32)
        self.kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 9.0
        self.kalman.errorCovPost = np.diag(
            [16.0, 16.0, 10_000.0, 10_000.0]
        ).astype(np.float32)

        cx, cy = box_center(detection.box)
        self.kalman.statePost = np.array(
            [[cx], [cy], [0.0], [0.0]], dtype=np.float32
        )

    def predict_box(self):
        state = self.kalman.predict()
        cx, cy = float(state[0, 0]), float(state[1, 0])
        width, height = self.clean_size

        return cx - width / 2, cy - height / 2, width, height

    def separation_prior(self):
        # Peek without advancing the Kalman filter a second time.
        state = self.kalman.transitionMatrix @ self.kalman.statePost
        cx, cy = float(state[0, 0]), float(state[1, 0])
        width, height = self.clean_size
        return self.track_id, (cx - width / 2, cy - height / 2, width, height)

    def update(self, detection):
        cx, cy = box_center(detection.box)
        measurement = np.array([[cx], [cy]], dtype=np.float32)
        self.kalman.correct(measurement)

        self.box = detection.box
        self.clean_size = detection.box[2:]
        self.guided = False
        self.occluded = False
        self.missed = 0

        self.hit_streak += 1
        if self.hit_streak >= 3:
            self.confirmed = True

        self.grade_sum += detection.grade_scores
        self.observations += 1

    def update_guided(self, detection):
        # An inferred box is weaker evidence: limit the center correction
        # and preserve the last clean dimensions and class observations.
        cx, cy = box_center(detection.box)
        predicted = self.kalman.statePre
        px, py = float(predicted[0, 0]), float(predicted[1, 0])
        w, h = self.clean_size
        cx = px + float(np.clip(cx - px, -0.15 * w, 0.15 * w))
        cy = py + float(np.clip(cy - py, -0.15 * h, 0.15 * h))
        old_noise = self.kalman.measurementNoiseCov.copy()
        try:
            self.kalman.measurementNoiseCov = old_noise * 16.0
            self.kalman.correct(np.array([[cx], [cy]], dtype=np.float32))
        finally:
            self.kalman.measurementNoiseCov = old_noise
        self.box = detection.box
        self.missed = 0
        self.guided = True
        self.occluded = False

    def mean_grade_scores(self):
        return self.grade_sum / self.observations


class PotatoTracker:
    def __init__(self, fps, iou_threshold=0.25, max_missed=5, occlusion_seconds=2.5):
        self.dt = 1.0 / fps
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.max_occluded = max(max_missed, round(fps * occlusion_seconds))
        self.tracks = []
        self.next_id = 1

    def separation_priors(self):
        return [
            track.separation_prior() for track in self.tracks
            if track.confirmed
        ]

    def update(self, detections):
        predicted_boxes = [track.predict_box() for track in self.tracks]
        candidates = []
        matched_tracks = set()
        matched_detections = set()
        visible_tracks = []
        protected_ids = {
            track_id for detection in detections
            for track_id in getattr(detection, "merged_ids", ())
        }

        # Track-guided regions already have an identity. They cannot create
        # new tracks or compete with clean crops via greedy IoU.
        index_by_id = {track.track_id: i for i, track in enumerate(self.tracks)}
        for detection_index, detection in enumerate(detections):
            hint = getattr(detection, "track_id_hint", None)
            if getattr(detection, "merged_ids", ()):
                matched_detections.add(detection_index)
                continue
            if hint is None:
                continue
            matched_detections.add(detection_index)
            index = index_by_id.get(hint)
            if index is None or index in matched_tracks or hint in protected_ids:
                continue
            track = self.tracks[index]
            if not track.confirmed:
                continue
            track.update_guided(detection)
            matched_tracks.add(index)
            visible_tracks.append(track)

        for track_index, predicted_box in enumerate(predicted_boxes):
            track = self.tracks[track_index]
            if track_index in matched_tracks or track.track_id in protected_ids:
                continue
            for detection_index, detection in enumerate(detections):
                if detection_index in matched_detections:
                    continue
                iou = box_iou(predicted_box, detection.box)
                if iou >= self.iou_threshold:
                    candidates.append((iou, track_index, detection_index))

        candidates.sort(key=lambda candidate: candidate[0], reverse=True)

        for _, track_index, detection_index in candidates:
            if track_index in matched_tracks or detection_index in matched_detections:
                continue
            track = self.tracks[track_index]
            track.update(detections[detection_index])
            matched_tracks.add(track_index)
            matched_detections.add(detection_index)
            visible_tracks.append(track)

        survivors = []
        for track_index, track in enumerate(self.tracks):
            if track_index not in matched_tracks:
                track.missed += 1
                track.hit_streak = 0
                track.guided = False
                track.occluded = track.track_id in protected_ids and track.confirmed
                if track.occluded:
                    x, y, w, h = predicted_boxes[track_index]
                    track.box = tuple(int(round(v)) for v in (x, y, w, h))
            limit = self.max_occluded if track.occluded else self.max_missed
            if track.missed <= limit:
                survivors.append(track)

        self.tracks = survivors

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue
            track = PotatoTrack(self.next_id, detection, self.dt)
            self.next_id += 1
            self.tracks.append(track)
            visible_tracks.append(track)

        # Predicted-only (occluded) tracks are not sent to the LineSorter.
        return [track for track in visible_tracks if track.confirmed]


def draw_tracks(frame, tracks, class_names):
    overlay = frame.copy()

    for track in tracks:
        x, y, width, height = track.box
        scores = track.mean_grade_scores()
        class_id = int(np.argmax(scores))
        label = f"ID {track.track_id} | {class_names[class_id]} {scores[class_id]:.0%}"

        color = (0, 255, 0)
        if track.occluded:
            color = (0, 165, 255)
            label += " OCCLUDED"
        elif track.guided:
            color = (255, 200, 0)
            label += " GUIDED"
        cv2.rectangle(
            overlay, (x, y), (x + width - 1, y + height - 1), color, 2
        )
        cv2.putText(
            overlay, label, (x, max(20, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA,
        )

    return overlay
