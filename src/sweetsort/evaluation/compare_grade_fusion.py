"""Validation-only ablation of crossing position and multi-view grade fusion.

No modifications to SweetSort's trained models, predictor, tracker or sorter.
Reference is the worst annotated view matched to a track (>=2 matches), an
exploratory proxy, not independently established full-surface product grade.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from sweetsort.sorting.grade_fusion import CLASSES, GradeFusion

POSITIONS = (0.60, 0.30)


def validation_batches(manifest):
    with open(manifest, newline="", encoding="utf-8-sig") as f:
        groups = {r["group_id"] for r in csv.DictReader(f)
                  if r["subset"] == "B" and r["split"] == "val"}
    batches = []
    for group in sorted(groups):
        m = re.fullmatch(r"B/Batch_(\d+)", group)
        if not m:
            raise ValueError(f"Unrecognized validation group: {group}")
        batches.append(int(m.group(1)))
    if not batches:
        raise ValueError("No Subset B validation groups in manifest.")
    return batches


def run_batch(video, aligned, args, cv2):
    import torch
    from sweetsort.inference.predict_frame import SweetSortPredictor
    from sweetsort.tracking.tracker import PotatoTracker
    from sweetsort.sorting.sort_events import LineSorter
    from sweetsort.evaluation.evaluate_video_grades import annotation_boxes, match_boxes

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = SweetSortPredictor(args.unet, args.classifier, device)
    if tuple(predictor.class_names) != CLASSES:
        raise ValueError("Unexpected class order")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise OSError(f"Cannot open video: {video}")
    fusion = GradeFusion("severity", predictor.class_names)
    actual_votes = defaultdict(list)
    evidence = []
    output = []
    sorters = {}
    i = 0
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")
        tracker = PotatoTracker(fps=fps, iou_threshold=0.25, max_missed=5)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if not sorters:
                sorters = {p: LineSorter(round((w - 1) * p), CLASSES)
                           for p in POSITIONS}
            _, predictions = predictor.predict(frame, track_priors=tracker.separation_priors())
            tracks = tracker.update(predictions)
            fusion.observe(tracker.tracks, i)
            active_by_id = {t.track_id: t for t in tracker.tracks}
            active_ids = set(active_by_id)
            for p, sorter in sorters.items():
                events = sorter.update(tracks=tracks, active_ids=active_ids,
                                       frame_number=i, fps=fps)
                for e in events:
                    selected, detail = fusion.finalize(e, active_by_id[e.track_id], fps)
                    output.append({
                        "line": f"{p:.2f}", "track_id": e.track_id, "frame_number": i,
                        "time_seconds": e.time_seconds, "observations": e.observations,
                        "mean_grade": e.grade, "mean_score": e.score,
                        "severity_grade": selected.grade, "severity_reason": detail["reason"],
                        "valid_windows": detail["valid_windows"], "normal_windows": detail["normal_windows"],
                        "defect_windows": detail["defect_windows"], "severe_windows": detail["severe_windows"],
                    })
            if i in aligned:
                clean = [t for t in tracks if not t.guided and not t.occluded]
                for filename, annotation in aligned[i]:
                    boxes = [(b, g) for b, g in annotation_boxes(annotation, w, h)
                             if b[0] > 1 and b[1] > 1
                             and b[0] + b[2] < w - 1 and b[1] + b[3] < h - 1]
                    for tid, grade, overlap in match_boxes(clean, boxes, args.min_iou):
                        actual_votes[tid].append(grade)
                        evidence.append({"frame": i, "annotation": filename,
                                         "track_id": tid, "actual_grade": grade,
                                         "iou": round(overlap, 4)})
            i += 1
            if i % 600 == 0:
                print(f"  Processed {i} frames", flush=True)
    finally:
        capture.release()
    # Full-track proxy is fixed across all positions and policies, including
    # matched annotated views observed after an early decision.
    for row in output:
        counts = Counter(actual_votes[row["track_id"]])
        row["reference_votes"] = "|".join(f"{g}:{counts[g]}" for g in CLASSES if counts[g])
        row["reference_grade"] = (
            max(counts, key=CLASSES.index) if sum(counts.values()) >= 2 else ""
        )
    return output, evidence


def metrics(rows, policy):
    n = len(rows)
    matrix = np.zeros((3, 3), dtype=int)
    for row in rows:
        matrix[CLASSES.index(row["reference_grade"]),
               CLASSES.index(row[policy + "_grade"])] += 1
    f1 = []
    support = matrix.sum(axis=1)
    for i in range(3):
        tp = matrix[i, i]
        denom = matrix[i, :].sum() + matrix[:, i].sum()
        # Macro-F1 over the fixed three classes; absent classes get zero.
        f1.append(float(2 * tp / denom) if denom else 0.0)
    return {
        "evaluated": n,
        "correct": int(matrix.trace()),
        "accuracy": round(float(matrix.trace() / n), 4) if n else "",
        "macro_f1": round(float(np.mean(f1)), 4) if n else "",
        "grade1_support": int(support[0]), "grade2_support": int(support[1]),
        "grade3_support": int(support[2]),
        "confusion_matrix": json.dumps(matrix.tolist(), separators=(",", ":")),
    }


def summarize(rows, name):
    key = lambda r: (r["batch"], r["track_id"])
    grouped = {f"{p:.2f}": [r for r in rows if r["line"] == f"{p:.2f}"] for p in POSITIONS}
    early, late = grouped["0.60"], grouped["0.30"]
    early_keys, late_keys = {key(r) for r in early}, {key(r) for r in late}
    paired_refs = {key(r) for r in early if r["reference_grade"]} & {
        key(r) for r in late if r["reference_grade"]
    }
    print(f"\n=== {name} ===")
    print(f"Crossings 60%={len(early)} 30%={len(late)} | "
          f"early-only={len(early_keys - late_keys)} late-only={len(late_keys - early_keys)}")
    print(f"Common reference tracks: {len(paired_refs)}")
    result = []
    for line, subset in grouped.items():
        reference = [r for r in subset if r["reference_grade"]]
        paired = [r for r in reference if key(r) in paired_refs]
        mean_obs = round(float(np.mean([r["observations"] for r in subset])), 2) if subset else ""
        for cohort, selected in [("available", reference), ("paired", paired)]:
            for policy in ("mean", "severity"):
                stats = metrics(selected, policy)
                result.append({"scope": name, "line": line, "policy": policy, "cohort": cohort,
                               "crossings": len(subset), "mean_observations": mean_obs,
                               **stats})
                if cohort == "paired":
                    print(f"{line} | {policy:8s} | {stats['correct']}/{stats['evaluated']}"
                          f" | accuracy={stats['accuracy']} | macro_F1={stats['macro_f1']}"
                          f" | support=({stats['grade1_support']},"
                          f"{stats['grade2_support']},{stats['grade3_support']})")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/SP_MVDataset"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/manifest_split.csv"))
    parser.add_argument("--unet", type=Path, default=Path("outputs/segmentation/best_unet.pt"))
    parser.add_argument("--classifier", type=Path, default=Path("outputs/classification_resnet18_aug/best_grade_resnet18.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation/fusion_validation"))
    args = parser.parse_args()
    args.max_align_error, args.min_align_gap, args.min_iou = 0.10, 0.005, 0.50
    from sweetsort.evaluation.evaluate_video_grades import align_annotations, save_csv, save_alignment_preview
    import cv2

    batches = validation_batches(args.manifest)
    print("Validation groups only:", batches, flush=True)
    root = args.data_root / "Subset B"
    all_rows, summary = [], []
    columns = ["batch", "line", "track_id", "frame_number", "time_seconds", "observations",
               "mean_grade", "mean_score", "severity_grade", "severity_reason",
               "valid_windows", "normal_windows", "defect_windows", "severe_windows",
               "reference_grade", "reference_votes"]
    for batch in batches:
        print(f"\n--- Batch_{batch:02d} ---", flush=True)
        video = root / "Videos" / f"Batch_{batch:02d}.avi"
        folder = args.output_dir / f"batch{batch:02d}"
        aligned, alignment = align_annotations(root, batch, video, args, cv2)
        save_csv(folder / "alignment.csv", alignment,
                 ["annotation", "video_frame", "rmse", "alternative_gap", "status"])
        save_alignment_preview(video, root, alignment, folder / "alignment_preview.jpg", cv2)
        rows, evidence = run_batch(video, aligned, args, cv2)
        for row in rows:
            row["batch"] = batch
        save_csv(folder / "fusion_comparison.csv", rows, columns)
        save_csv(folder / "evidence.csv", evidence,
                 ["frame", "annotation", "track_id", "actual_grade", "iou"])
        summary.extend(summarize(rows, f"Batch_{batch:02d}"))
        all_rows.extend(rows)
    summary.extend(summarize(all_rows, "VALIDATION_TOTAL"))
    save_csv(args.output_dir / "fusion_comparison.csv", all_rows, columns)
    save_csv(args.output_dir / "fusion_summary.csv", summary,
             ["scope", "line", "policy", "cohort", "crossings", "mean_observations",
              "evaluated", "correct", "accuracy", "macro_f1", "grade1_support",
              "grade2_support", "grade3_support", "confusion_matrix"])
    print(f"\nReports: {args.output_dir.resolve()}")
    print("REFERENCE: worst matched annotated view, >=2 observations; proxy only.")
    print("Macro F1 uses all 3 grades (zero for absent grades).")
    print("Compare paired cohorts and check crossing counts/coverage before choosing.")


if __name__ == "__main__":
    main()
