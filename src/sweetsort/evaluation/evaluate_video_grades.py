"""Conservative track-level grading audit for SweetSort v1.

Matches annotated stills to source video frames, matches annotation boxes to
observed track boxes, and compares consistent ground truth votes with grades
recorded at the crossing line. Does not change the model or tracker.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CLASSES = ("Grade1", "Grade2", "Grade3")
SIZE = (64, 36)  # width, height


def save_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def feature(image, cv2):
    return cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA).astype(
        np.float32
    ) / 255.0


def read_video_features(path, cv2):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {path}")
    result = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result.append(feature(frame, cv2))
    finally:
        cap.release()
    if not result:
        raise ValueError(f"No frames: {path}")
    return np.stack(result)


def annotation_boxes(annotation, width, height):
    aw, ah = annotation["imageWidth"], annotation["imageHeight"]
    if aw <= 0 or ah <= 0:
        raise ValueError("Invalid annotation image dimensions")
    result = []
    for shape in annotation["shapes"]:
        grade = shape["label"].strip()
        if grade not in CLASSES or shape.get("shape_type") != "polygon":
            continue
        p = np.asarray(shape["points"], dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
            continue
        x1, y1 = p.min(axis=0) * (width / aw, height / ah)
        x2, y2 = p.max(axis=0) * (width / aw, height / ah)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 > x1 and y2 > y1:
            result.append(((x1, y1, x2 - x1, y2 - y1), grade))
    return result


def foreground_weights(annotation):
    """Emphasize annotated foreground while retaining the whole scene."""
    w, h = SIZE
    mask = np.zeros((h, w), dtype=np.float32)
    for (x, y, bw, bh), _ in annotation_boxes(annotation, w, h):
        x1, y1 = int(np.floor(x)), int(np.floor(y))
        x2, y2 = int(np.ceil(x + bw)), int(np.ceil(y + bh))
        mask[y1:y2, x1:x2] = 1.0
    weights = np.full((h, w), 0.40 / (h * w), dtype=np.float32)
    if mask.sum():
        weights += 0.60 * mask / mask.sum()
    else:
        weights.fill(1 / (h * w))
    return np.broadcast_to(weights[..., None] / 3, (h, w, 3))


def match_frame(frames, image, weights, max_error=0.10, min_gap=0.005,
                ambiguity_window=8):
    """Find closest frame and nearest alternative outside a short time window."""
    n = len(frames)
    errors = np.empty(n, dtype=np.float32)
    # Chunk to bound temporary memory even for long clips.
    for i in range(0, n, 128):
        chunk = frames[i:i + 128] - image
        errors[i:i + len(chunk)] = np.sqrt(
            np.sum(chunk * chunk * weights, axis=(1, 2, 3))
        )
    best = int(np.argmin(errors))
    alternatives = errors.copy()
    alternatives[max(0, best - ambiguity_window):best + ambiguity_window + 1] = np.inf
    error = float(errors[best])
    second = float(alternatives.min())
    gap = second - error
    accepted = error <= max_error and gap >= min_gap
    return best, error, gap, accepted


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    overlap = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0, min(ay + ah, by + bh) - max(ay, by)
    )
    union = aw * ah + bw * bh - overlap
    return overlap / union if union > 0 else 0.0


def match_boxes(tracks, boxes, threshold=0.5, margin=0.15):
    """Mutual best IoU, with an ambiguity margin on both sides."""
    if not tracks or not boxes:
        return []
    matrix = np.array([[iou(t.box, box) for box, _ in boxes] for t in tracks])
    out = []
    for i, t in enumerate(tracks):
        j = int(np.argmax(matrix[i]))
        score = float(matrix[i, j])
        if score < threshold or int(np.argmax(matrix[:, j])) != i:
            continue
        other_t = np.delete(matrix[:, j], i)
        other_b = np.delete(matrix[i], j)
        if len(other_t) and score - float(other_t.max()) < margin:
            continue
        if len(other_b) and score - float(other_b.max()) < margin:
            continue
        out.append((t.track_id, boxes[j][1], score))
    return out


def resolve_grade(votes, min_votes, reference_policy="consistent"):
    counts = Counter(votes)
    if not counts:
        return "", "NO_MATCH"
    if reference_policy == "worst-view":
        grade = max(counts, key=CLASSES.index)
        if sum(counts.values()) < min_votes:
            return grade, "INSUFFICIENT"
        return grade, "VERIFIED"
    if len(counts) != 1:
        return "", "CONFLICT"
    grade, n = counts.most_common(1)[0]
    if n < min_votes:
        return grade, "INSUFFICIENT"
    return grade, "VERIFIED"


def align_annotations(root, batch, video, args, cv2):
    label_paths = sorted((root / "Labels").glob(f"Batch_{batch:02d}_Frame_*.json"))
    if not label_paths:
        raise FileNotFoundError(f"No labels for Batch_{batch:02d}")
    frames = read_video_features(video, cv2)
    aligned = defaultdict(list)
    report = []
    chosen = Counter()
    for path in label_paths:
        annotation = json.loads(path.read_text(encoding="utf-8-sig"))
        # The manifest indexes stills by shared stem, not by video frame number.
        image_path = root / "Images" / (path.stem + ".png")
        image = cv2.imread(str(image_path))
        if image is None:
            raise OSError(f"Cannot read annotated image: {image_path}")
        info = match_frame(frames, feature(image, cv2), foreground_weights(annotation),
                           args.max_align_error, args.min_align_gap)
        frame, error, gap, accepted = info
        if accepted:
            chosen[frame] += 1
        report.append({"annotation": path.name, "video_frame": frame,
                       "rmse": round(error, 6), "alternative_gap": round(gap, 6),
                       "status": "ACCEPTED" if accepted else "REVIEW"})
        if accepted:
            aligned[frame].append((path.name, annotation))
    # Keep one representative only if the duplicate annotations agree on
    # their normalized graded boxes, as the evaluator uses boxes for pairing.
    def signature(annotation):
        return tuple(sorted(
            (grade, *[round(float(v), 6) for v in box])
            for box, grade in annotation_boxes(annotation, 1, 1)
        ))

    report_by_name = {row["annotation"]: row for row in report}
    for frame, items in list(aligned.items()):
        if len(items) <= 1:
            continue
        if len({signature(annotation) for _, annotation in items}) == 1:
            aligned[frame] = [items[0]]
            for name, _ in items[1:]:
                report_by_name[name]["status"] = "DUPLICATE_SKIPPED"
        else:
            for name, _ in items:
                report_by_name[name]["status"] = "DUPLICATE_CONFLICT"
            aligned.pop(frame, None)
    print(f"Alignment: {len(aligned)}/{len(label_paths)} unique accepted frames", flush=True)
    return aligned, report



def save_alignment_preview(video, root, report, destination, cv2):
    """Sample matches from both accepted and review sets for visual inspection."""
    def sample(rows, count):
        if len(rows) <= count:
            return rows
        return [rows[i] for i in np.linspace(0, len(rows) - 1, count, dtype=int)]

    good = [r for r in report if r["status"] == "ACCEPTED"]
    other = [r for r in report if r["status"] != "ACCEPTED"]
    selected = sample(good, 4) + sample(other, 3)
    if not selected:
        return
    cap = cv2.VideoCapture(str(video))
    panels = []
    try:
        for row in selected:
            still = cv2.imread(str(root / "Images" /
                                    (Path(row["annotation"]).stem + ".png")))
            cap.set(cv2.CAP_PROP_POS_FRAMES, row["video_frame"])
            ok, frame = cap.read()
            if still is None or not ok:
                continue
            left = cv2.resize(still, (480, 270), interpolation=cv2.INTER_AREA)
            right = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
            banner = np.zeros((36, 960, 3), dtype=np.uint8)
            caption = (f'{row["annotation"]} | video #{row["video_frame"]} | '
                       f'{row["status"]} | RMSE {row["rmse"]:.3f}')
            cv2.putText(banner, caption, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.53, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(np.vstack([banner, np.hstack([left, right])]))
    finally:
        cap.release()
    if panels:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), np.vstack(panels)):
            print(f"Warning: could not write {destination}")


def run_pipeline(video, aligned, args, cv2):
    import torch
    from sweetsort.inference.predict_frame import SweetSortPredictor
    from sweetsort.tracking.tracker import PotatoTracker
    from sweetsort.sorting.sort_events import LineSorter
    from sweetsort.sorting.grade_fusion import GradeFusion

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = SweetSortPredictor(args.unet, args.classifier, device)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise OSError(f"Cannot open video: {video}")
    fusion = GradeFusion(args.grade_fusion, predictor.class_names)
    diagnostics = []
    votes = defaultdict(list)
    evidence = []
    events = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid frame rate for {video}")
        tracker = PotatoTracker(fps=fps, iou_threshold=0.25, max_missed=5)
        sorter = None
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if sorter is None:
                sorter = LineSorter(round((w - 1) * args.line_position), predictor.class_names)
            _, predictions = predictor.predict(frame, track_priors=tracker.separation_priors())
            tracks = tracker.update(predictions)
            fusion.observe(tracker.tracks, index)
            active_by_id = {t.track_id: t for t in tracker.tracks}
            new_events = sorter.update(
                tracks=tracks, active_ids=set(active_by_id),
                frame_number=index, fps=fps,
            )
            for event in new_events:
                committed, detail = fusion.finalize(
                    event, active_by_id[event.track_id], fps, sorter.reject_grades
                )
                detail["line_position"] = args.line_position
                events.append(committed)
                diagnostics.append(detail)
            if index in aligned:
                clean = [t for t in tracks if not t.guided and not t.occluded]
                for filename, annotation in aligned[index]:
                    boxes = annotation_boxes(annotation, w, h)
                    # A clipped boundary object is not clean ground truth for matching.
                    boxes = [(b, g) for b, g in boxes
                             if b[0] > 1 and b[1] > 1
                             and b[0] + b[2] < w - 1 and b[1] + b[3] < h - 1]
                    for tid, grade, overlap in match_boxes(clean, boxes, args.min_iou):
                        votes[tid].append(grade)
                        evidence.append({"frame": index, "annotation": filename,
                                         "track_id": tid, "actual_grade": grade,
                                         "iou": round(overlap, 4)})
            index += 1
            if index % 600 == 0:
                print(f"  Processed {index} frames", flush=True)
    finally:
        capture.release()
    return events, votes, evidence, diagnostics


def previous_match(path, events):
    if not path.is_file():
        return "NO_PREVIOUS_CSV"
    with path.open(newline="", encoding="utf-8-sig") as f:
        before = [(int(r["frame_number"]), int(r["track_id"]), r["grade"])
                  for r in csv.DictReader(f)]
    now = [(e.frame_number, e.track_id, e.grade) for e in events]
    return "IDENTICAL_EVENTS" if now == before else "EVENTS_CHANGED"


def print_metrics(rows):
    verified = [r for r in rows if r["status"] == "VERIFIED"]
    total = len(rows)
    correct = sum(r["actual_grade"] == r["predicted_grade"] for r in verified)
    print(f"Crossings: {total} | Verified: {len(verified)} | Correct: {correct}")
    print("Status:", dict(Counter(r["status"] for r in rows)))
    if total:
        print(f"Verification coverage: {len(verified) / total:.2%}")
    if verified:
        print(f"Grade accuracy on verified crossings ONLY: {correct / len(verified):.2%}")
        print("Confusion matrix (rows actual, columns predicted):")
        print(" " * 10 + " ".join(f"{g:>8}" for g in CLASSES))
        matrix = np.array([[sum(r["actual_grade"] == g and r["predicted_grade"] == p
                                for r in verified) for p in CLASSES] for g in CLASSES])
        f1_values = []
        for i, g in enumerate(CLASSES):
            print(f"{g:>10}" + "".join(f"{v:8d}" for v in matrix[i]))
            denom = matrix[i, :].sum() + matrix[:, i].sum()
            f1 = float(2 * matrix[i, i] / denom) if denom else 0.0
            f1_values.append(f1)
        print(f"Macro F1 (fixed three classes): {np.mean(f1_values):.4f}")
        for i, g in enumerate(CLASSES):
            print(f"  {g}: F1={f1_values[i]:.4f} | support={matrix[i, :].sum()}")
    else:
        print("Grade accuracy: not established")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[11, 12, 17])
    parser.add_argument("--data-root", type=Path, default=Path("data/SP_MVDataset"))
    parser.add_argument("--unet", type=Path, default=Path("outputs/segmentation/best_unet.pt"))
    parser.add_argument("--classifier", type=Path, default=Path("outputs/classification_resnet18_aug/best_grade_resnet18.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation/video_grades"))
    parser.add_argument("--previous-dir", type=Path, default=Path("outputs/video"))
    parser.add_argument("--max-align-error", type=float, default=0.10)
    parser.add_argument("--min-align-gap", type=float, default=0.005)
    parser.add_argument("--min-iou", type=float, default=0.50)
    parser.add_argument("--min-votes", type=int, default=2)
    parser.add_argument("--line-position", type=float, default=0.60)
    parser.add_argument("--grade-fusion", choices=("mean", "severity"), default="mean")
    parser.add_argument("--reference-policy", choices=("consistent", "worst-view"),
                        default="consistent",
                        help="worst-view uses the highest observed grade as a proxy.")
    parser.add_argument("--previous-prefix", default="test_batch",
                        help="CSV name prefix before the two-digit batch number")
    parser.add_argument("--align-only", action="store_true")
    args = parser.parse_args()
    if not (0 < args.max_align_error <= 1 and args.min_align_gap >= 0
            and 0 < args.min_iou <= 1 and args.min_votes >= 1):
        parser.error("Invalid evaluation thresholds")
    if not 0 < args.line_position < 1:
        parser.error("--line-position must be strictly between 0 and 1")
    from sweetsort.sorting.grade_fusion import save_fusion_diagnostics
    import cv2
    print(f"Line: {args.line_position:.2f} | Fusion: {args.grade_fusion} | Reference: {args.reference_policy}")
    if args.reference_policy == "worst-view":
        print("REFERENCE: maximum matched annotation grade across the track; proxy only.")
    root = args.data_root / "Subset B"
    all_rows = []
    columns = ["batch", "frame_number", "track_id", "predicted_grade", "score",
               "actual_grade", "annotation_votes", "status"]
    for batch in args.batches:
        print(f"\n=== Batch_{batch:02d} ===", flush=True)
        video = root / "Videos" / f"Batch_{batch:02d}.avi"
        folder = args.output_dir / f"batch{batch:02d}"
        aligned, alignment = align_annotations(root, batch, video, args, cv2)
        save_csv(folder / "alignment.csv", alignment,
                 ["annotation", "video_frame", "rmse", "alternative_gap", "status"])
        save_alignment_preview(video, root, alignment,
                               folder / "alignment_preview.jpg", cv2)
        if args.align_only:
            continue
        if not aligned:
            print("No reliable aligned annotations: crossing labels not established.")
        events, votes, evidence, diagnostics = run_pipeline(video, aligned, args, cv2)
        save_fusion_diagnostics(folder / "fusion_diagnostics.csv", diagnostics)
        previous = args.previous_dir / f"{args.previous_prefix}{batch:02d}.csv"
        if batch == 19 and args.previous_prefix == "test_batch":
            previous = args.previous_dir / "resnet18_full_batch19.csv"
        print("Comparison with previous inference:", previous_match(previous, events))
        rows = []
        for e in events:
            grade, status = resolve_grade(votes[e.track_id], args.min_votes, args.reference_policy)
            rows.append({"batch": batch, "frame_number": e.frame_number,
                         "track_id": e.track_id, "predicted_grade": e.grade,
                         "score": e.score, "actual_grade": grade,
                         "annotation_votes": "|".join(f"{g}:{n}" for g, n in
                                                      sorted(Counter(votes[e.track_id]).items())),
                         "status": status})
        save_csv(folder / "grade_report.csv", rows, columns)
        save_csv(folder / "evidence.csv", evidence,
                 ["frame", "annotation", "track_id", "actual_grade", "iou"])
        print_metrics(rows)
        all_rows.extend(rows)
    if not args.align_only:
        save_csv(args.output_dir / "all_grade_reports.csv", all_rows, columns)
        print("\n=== ALL SELECTED BATCHES ===")
        print_metrics(all_rows)


if __name__ == "__main__":
    main()
