import argparse
import csv
from pathlib import Path

from sweetsort.config import (
    DATA_ROOT,
    RAW_MANIFEST,
)


def main():
    parser = argparse.ArgumentParser(description="Index the SweetSort dataset.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
    )
    args = parser.parse_args()
    data_root = args.data_root

    fieldnames = ["subset", "group_id", "image_path", "annotation_path"]
    rows = []

    for subset in ("A", "B"):
        subset_dir = data_root / f"Subset {subset}"

        image_paths = sorted((subset_dir / "Images").glob("*.png"))
        annotation_paths = sorted((subset_dir / "Labels").glob("*.json"))

        if not image_paths:
            raise SystemExit(f"No PNG images found in {subset_dir / 'Images'}")

        images_by_name = {path.stem: path for path in image_paths}
        annotations_by_name = {path.stem: path for path in annotation_paths}

        missing_labels = sorted(images_by_name.keys() - annotations_by_name.keys())
        labels_without_images = sorted(
            annotations_by_name.keys() - images_by_name.keys()
        )

        if missing_labels or labels_without_images:
            raise SystemExit(
                f"Subset {subset} has unmatched files.\n"
                f"Images without labels: {missing_labels[:5]}\n"
                f"Labels without images: {labels_without_images[:5]}"
            )

        for image_name, image_path in images_by_name.items():
            annotation_path = annotations_by_name[image_name]

            batch_id, separator, frame_id = image_name.partition("_Frame_")

            if not separator or not batch_id or not frame_id.isdigit():
                raise SystemExit(f"Unexpected image name: {image_path.name}")

            rows.append(
                {
                    "subset": subset,
                    "group_id": f"{subset}/{batch_id}",
                    "image_path": image_path.relative_to(data_root).as_posix(),
                    "annotation_path": annotation_path.relative_to(data_root).as_posix(),
                }
            )

        print(f"Subset {subset}: {len(image_paths)} matched image-label pairs")

    output_path = RAW_MANIFEST
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Total images: {len(rows)}")
    print(f"Manifest saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
