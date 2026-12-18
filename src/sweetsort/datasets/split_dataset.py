import csv
import random
from collections import Counter
from pathlib import Path

from sweetsort.config import (
    RAW_MANIFEST,
    SPLIT_MANIFEST,
)


INPUT_PATH = RAW_MANIFEST
OUTPUT_PATH = SPLIT_MANIFEST
SEED = 42


def assign_groups(rows, seed):
    rng = random.Random(seed)
    split_by_group = {}

    for subset in ("A", "B"):
        groups = sorted({
            row["group_id"]
            for row in rows
            if row["subset"] == subset
        })

        if len(groups) < 3:
            raise SystemExit(
                f"Subset {subset} needs at least 3 groups for train, val, and test."
            )

        rng.shuffle(groups)

        holdout_count = max(1, round(len(groups) * 0.15))
        val_end = holdout_count
        test_end = 2 * holdout_count

        for group_id in groups[:val_end]:
            split_by_group[group_id] = "val"

        for group_id in groups[val_end:test_end]:
            split_by_group[group_id] = "test"

        for group_id in groups[test_end:]:
            split_by_group[group_id] = "train"

    return split_by_group


def main():
    with INPUT_PATH.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    required_columns = {"subset", "group_id", "image_path", "annotation_path"}
    if not required_columns.issubset(fieldnames):
        raise SystemExit("The manifest is missing required columns.")

    split_by_group = assign_groups(rows, SEED)
    frame_counts = Counter()
    group_sets = {}

    for row in rows:
        split = split_by_group[row["group_id"]]
        row["split"] = split

        key = (row["subset"], split)
        frame_counts[key] += 1
        group_sets.setdefault(key, set()).add(row["group_id"])

    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[*fieldnames, "split"])
        writer.writeheader()
        writer.writerows(rows)

    for subset in ("A", "B"):
        print(f"Subset {subset}")
        for split in ("train", "val", "test"):
            key = (subset, split)
            print(f"  {split:5} {len(group_sets[key])} groups, {frame_counts[key]} frames")

    print(f"Saved to: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
