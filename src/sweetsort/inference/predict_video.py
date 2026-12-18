import argparse
import math
from pathlib import Path
from time import perf_counter

import cv2
import torch

from sweetsort.config import (
    DEFAULT_CLASSIFIER,
    DEFAULT_UNET,
    DEFAULT_VIDEO_OUTPUT,
)
from sweetsort.inference.predict_frame import SweetSortPredictor
from sweetsort.tracking.tracker import PotatoTracker, draw_tracks
from sweetsort.sorting.sort_events import LineSorter, save_sort_events
from sweetsort.sorting.grade_fusion import GradeFusion, save_fusion_diagnostics

def main():
    parser = argparse.ArgumentParser(description="Run SweetSort on a conveyor video.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_VIDEO_OUTPUT)
    parser.add_argument(
        "--unet", type=Path, default=DEFAULT_UNET
    )
    parser.add_argument(
        "--classifier",
        type=Path,
        default=DEFAULT_CLASSIFIER,
    )
    parser.add_argument("--min-area", type=int, default=100)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument(
        "--split-touching", action="store_true",
        help="Use predicted track centers to separate touching potatoes.",
    )
    parser.add_argument(
        "--line-position", type=float, default=0.60,
        help="Normalized line x position: 0=left edge, 1=right edge (default: 0.60).",
    )
    parser.add_argument(
        "--grade-fusion", choices=("mean", "severity"), default="mean",
        help="Crossing grade policy (default: mean, original behavior).",
    )
    args = parser.parse_args()

    if not 0.0 < args.line_position < 1.0:
        parser.error("--line-position must be strictly between 0 and 1.")

    if args.min_area < 1:
        parser.error("--min-area must be at least 1.")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be at least 1.")
    if args.video.resolve() == args.output.resolve():
        parser.error("Choose a different path for the output video.")
    if args.output.suffix.lower() != ".mp4":
        parser.error("Use an .mp4 output path.")

    for path in (args.video, args.unet, args.classifier):
        if not path.is_file():
            raise SystemExit(f"File not found: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = SweetSortPredictor(
        args.unet, args.classifier, device, min_area=args.min_area
    )

    capture = cv2.VideoCapture(str(args.video))
    writer = None
    processed = 0
    guided_frames = 0
    unresolved_frames = 0

    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video: {args.video}")

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise OSError(f"Could not read the video FPS: {args.video}")

        tracker = PotatoTracker(fps=fps, iou_threshold=0.25, max_missed=5)

        ok, frame = capture.read()
        if not ok:
            raise OSError(f"Could not read the first frame: {args.video}")

        height, width = frame.shape[:2]

        sorter = LineSorter(
            line_x=round((width - 1) * args.line_position),
            class_names=predictor.class_names,
        )
        fusion = GradeFusion(args.grade_fusion, predictor.class_names)
        sort_events = []
        fusion_records = []
        final_grades = {}

        args.output.parent.mkdir(parents=True, exist_ok=True)

        writer = cv2.VideoWriter(
            str(args.output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise OSError(f"Could not create the output video: {args.output}")

        print(f"Device: {device} | Video: {width}x{height} at {fps:.2f} FPS")
        print(f"Track-guided separation: {'enabled' if args.split_touching else 'disabled'}")
        print(f"Line position: {args.line_position:.2f} | Grade fusion: {args.grade_fusion}")
        start = perf_counter()

        while ok:
            priors = tracker.separation_priors() if args.split_touching else None
            _, predictions = predictor.predict(frame, track_priors=priors)
            guided_frames += int(any(p.track_id_hint is not None for p in predictions))
            unresolved_frames += int(any(p.merged_ids for p in predictions))
            tracks = tracker.update(predictions)

            fusion.observe(tracker.tracks, processed)

            new_events = sorter.update(
                tracks=tracks,
                active_ids={track.track_id for track in tracker.tracks},
                frame_number=processed,
                fps=fps,
            )
            active_by_id = {track.track_id: track for track in tracker.tracks}
            for event in new_events:
                committed, diagnostic = fusion.finalize(
                    event, active_by_id[event.track_id], fps, sorter.reject_grades
                )
                diagnostic["line_position"] = args.line_position
                sort_events.append(committed)
                fusion_records.append(diagnostic)
                final_grades[committed.track_id] = committed.grade
            # Keep final-grade labels only while their track is active.
            final_grades = {tid: grade for tid, grade in final_grades.items()
                            if tid in active_by_id}

            # Draw predicted-only occluded tracks for diagnosis, but never
            # pass them to the sorter as reliable observed crossings.
            occluded_tracks = [track for track in tracker.tracks if track.occluded]
            annotated_frame = draw_tracks(
                frame, tracks + occluded_tracks, predictor.class_names
            )
            sorter.draw_line(annotated_frame)
            # Original box labels remain the running mean. Show an explicitly
            # frozen crossing decision separately, so a later mean cannot
            # visually change the already-recorded sort grade.
            for track in tracks + occluded_tracks:
                if track.track_id in final_grades:
                    x, y, bw, bh = track.box
                    text = f"FINAL: {final_grades[track.track_id]}"
                    tx = max(0, min(int(x), width - 190))
                    ty = max(22, min(int(y + bh + 20), height - 8))
                    cv2.putText(annotated_frame, text, (tx, ty),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(annotated_frame, text, (tx, ty),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2, cv2.LINE_AA)

            cv2.putText(
                annotated_frame,
                f"Crossings: {len(sort_events)}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2,
            )

            writer.write(annotated_frame)
            processed += 1

            if processed % 30 == 0:
                print(f"Processed {processed} frames", flush=True)

            if args.max_frames is not None and processed >= args.max_frames:
                break

            ok, frame = capture.read()

        elapsed = perf_counter() - start

    finally:
        if writer is not None:
            writer.release()
        capture.release()

    print(f"Frames written: {processed}")
    if args.split_touching:
        print(f"Guided separation frames: {guided_frames}")
        print(f"Unresolved merge frames: {unresolved_frames}")
    print(f"Processing speed: {processed / elapsed:.2f} frames/s")
    print(f"Output video: {args.output.resolve()}")

    csv_path = args.output.with_suffix(".csv")
    save_sort_events(csv_path, sort_events)

    print(f"Crossings recorded: {len(sort_events)}")
    print(f"CSV: {csv_path.resolve()}")
    diagnostics_path = args.output.with_name(args.output.stem + "_fusion.csv")
    save_fusion_diagnostics(diagnostics_path, fusion_records)
    print(f"Fusion diagnostics: {diagnostics_path.resolve()}")


if __name__ == "__main__":
    main()
