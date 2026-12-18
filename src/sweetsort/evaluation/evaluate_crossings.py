import argparse
import csv
from pathlib import Path


def load_events(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if "frame_number" not in (reader.fieldnames or []):
            raise ValueError(f"Missing frame_number column: {path}")

        events = []
        for row in reader:
            frame = int(row["frame_number"])
            if frame < 0:
                raise ValueError(f"Negative frame number in {path}: {frame}")
            events.append((frame, row.get("track_id", "")))

    return sorted(events, key=lambda event: event[0])


def match_events(reference, predicted, tolerance):
    n, m = len(reference), len(predicted)

    # Each score is (number of matches, negative total frame error).
    scores = [[(0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    actions = [["" for _ in range(m + 1)] for _ in range(n + 1)]

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = [
                (scores[i - 1][j], "skip_reference"),
                (scores[i][j - 1], "skip_prediction"),
            ]

            gap = abs(reference[i - 1][0] - predicted[j - 1][0])
            if gap <= tolerance:
                matched_count, negative_error = scores[i - 1][j - 1]
                options.append(((matched_count + 1, negative_error - gap), "match"))

            scores[i][j], actions[i][j] = max(options, key=lambda option: option[0])

    matches = []
    i, j = n, m

    while i > 0 and j > 0:
        action = actions[i][j]
        if action == "match":
            matches.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif action == "skip_reference":
            i -= 1
        else:
            j -= 1

    return list(reversed(matches))


def main():
    parser = argparse.ArgumentParser(description="Evaluate SweetSort crossing events.")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--predicted", type=Path, required=True)
    parser.add_argument("--tolerance", type=int, default=5)
    args = parser.parse_args()

    if args.tolerance < 0:
        parser.error("--tolerance must be zero or greater.")

    reference = load_events(args.reference)
    predicted = load_events(args.predicted)
    matches = match_events(reference, predicted, args.tolerance)

    matched_reference = {i for i, _ in matches}
    matched_predictions = {j for _, j in matches}

    for i, j in matches:
        actual_frame = reference[i][0]
        predicted_frame, track_id = predicted[j]
        print(
            f"MATCH | actual={actual_frame} | predicted={predicted_frame} "
            f"| track={track_id} | delta={predicted_frame - actual_frame:+d}"
        )

    for i, (frame, _) in enumerate(reference):
        if i not in matched_reference:
            print(f"MISSED | actual={frame}")

    for j, (frame, track_id) in enumerate(predicted):
        if j not in matched_predictions:
            print(f"EXTRA | predicted={frame} | track={track_id}")

    count = len(matches)
    precision = f"{count / len(predicted):.3f}" if predicted else "n/a"
    recall = f"{count / len(reference):.3f}" if reference else "n/a"

    print(f"\nManual crossings: {len(reference)}")
    print(f"Recorded crossings: {len(predicted)}")
    print(f"Matched: {count}")
    print(f"Missed: {len(reference) - count}")
    print(f"Extra: {len(predicted) - count}")
    print(f"Precision: {precision} | Recall: {recall}")


if __name__ == "__main__":
    main()
