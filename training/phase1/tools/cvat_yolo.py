"""Validate CVAT Ultralytics YOLO segmentation export and convert to training layout."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path

import cv2

EXPECTED_CLASSES = ["tray", "human"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _find_classes(root: Path) -> list[str] | None:
    for name in ("obj.names", "classes.txt"):
        path = root / name
        if path.exists():
            return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    data_yaml = root / "data.yaml"
    if data_yaml.exists():
        text = data_yaml.read_text(encoding="utf-8-sig")
        for line in text.splitlines():
            if line.strip().startswith("names:"):
                value = line.split(":", 1)[1].strip()
                if value.startswith("[") and value.endswith("]"):
                    return [part.strip().strip("'\"") for part in value[1:-1].split(",")]
    return None


def _image_label_pairs(root: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for image in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES):
        candidates = [
            image.with_suffix(".txt"),
            root / "obj_train_data" / f"{image.stem}.txt",
            root / "labels" / f"{image.stem}.txt",
            root / "labels" / "train" / f"{image.stem}.txt",
        ]
        label = next((path for path in candidates if path.exists()), None)
        if label is not None:
            pairs.append((image, label))
    return pairs


def validate_export(export_dir: Path) -> list[str]:
    errors: list[str] = []
    classes = _find_classes(export_dir)
    if classes is None:
        return ["Missing class names (expected obj.names, classes.txt, or names in data.yaml)"]
    if classes != EXPECTED_CLASSES:
        errors.append(f"Class order must be exactly {EXPECTED_CLASSES}, got {classes}")
    pairs = _image_label_pairs(export_dir)
    if not pairs:
        return errors + ["No image/label pairs found; export Ultralytics YOLO Segmentation format"]
    for image_path, label_path in pairs:
        image = cv2.imread(str(image_path))
        if image is None:
            errors.append(f"Unreadable image: {image_path}")
            continue
        rows = label_path.read_text(encoding="utf-8-sig").splitlines()
        if not rows:
            errors.append(f"Empty label file: {label_path}")
        for line_number, row in enumerate(rows, 1):
            fields = row.split()
            if len(fields) < 7:
                errors.append(f"{label_path}:{line_number}: segmentation row needs class id and >=3 xy points")
                continue
            try:
                class_id = int(fields[0])
                coords = [float(value) for value in fields[1:]]
            except ValueError:
                errors.append(f"{label_path}:{line_number}: nonnumeric label value")
                continue
            if class_id not in (0, 1):
                errors.append(f"{label_path}:{line_number}: class id must be 0 or 1, got {class_id}")
            if len(coords) % 2:
                errors.append(f"{label_path}:{line_number}: polygon coordinate count must be even")
            if any(not 0.0 <= value <= 1.0 for value in coords):
                errors.append(f"{label_path}:{line_number}: normalized coordinates must be within [0, 1]")
            points = list(zip(coords[::2], coords[1::2]))
            if len(set(points)) < 3:
                errors.append(f"{label_path}:{line_number}: polygon needs at least three distinct points")
    return errors


def convert(export_dir: Path, output_dir: Path, manifest_path: Path | None) -> None:
    errors = validate_export(export_dir)
    if errors:
        raise ValueError("Export validation failed:\n- " + "\n- ".join(errors))
    pairs = _image_label_pairs(export_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels").mkdir(parents=True, exist_ok=True)
    for image, label in pairs:
        shutil.copy2(image, output_dir / "images" / image.name)
        shutil.copy2(label, output_dir / "labels" / f"{image.stem}.txt")
    (output_dir / "classes.txt").write_text("\n".join(EXPECTED_CLASSES) + "\n", encoding="utf-8")
    if manifest_path and manifest_path.exists():
        shutil.copy2(manifest_path, output_dir / "manifest.csv")
    (output_dir / "dataset.yaml").write_text(
        "# TODO: make train/val/test lists or directories by recording before training.\n"
        "# Do not randomly split frames. See training/phase1/README.md.\n"
        "path: .\ntrain: images\nval: images\nnames:\n  0: tray\n  1: human\n",
        encoding="utf-8",
    )
    (output_dir / "conversion.json").write_text(json.dumps({
        "format": "Ultralytics YOLO segmentation",
        "classes": EXPECTED_CLASSES,
        "images": len(pairs),
        "warning": "dataset.yaml paths are placeholders; create recording-level split before training.",
    }, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="Unzipped CVAT export directory or ZIP archive")
    parser.add_argument("--output", type=Path, help="Output directory; defaults to <export>-converted")
    parser.add_argument("--manifest", type=Path, default=Path("training/phase1/manifest.csv"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    cleanup = None
    export_dir = args.export
    if export_dir.is_file() and zipfile.is_zipfile(export_dir):
        cleanup = export_dir.parent / f".{export_dir.stem}-validation"
        if cleanup.exists():
            shutil.rmtree(cleanup)
        cleanup.mkdir(parents=True)
        with zipfile.ZipFile(export_dir) as archive:
            archive.extractall(cleanup)
        export_dir = cleanup
    errors = validate_export(export_dir)
    if errors:
        print("Validation failed:")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print("CVAT export validation passed.")
    if not args.validate_only:
        output = args.output or args.export.with_name(args.export.stem + "-converted")
        convert(export_dir, output, args.manifest)
        print(f"Converted dataset: {output}")
    if cleanup and cleanup.exists():
        shutil.rmtree(cleanup)


if __name__ == "__main__":
    main()
