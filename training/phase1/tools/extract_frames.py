"""Extract diverse RGB frames for Phase 1 segmentation annotation."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

DEFAULT_RECORDINGS = ("TrayTwoHandHold", "TrayHoldInOut", "TrayOneHandHold")


def read_video(path: Path) -> tuple[list[np.ndarray], float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise ValueError(f"Video contains no decodable frames: {path}")
    return frames, fps


def frame_signature(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, (32, 24), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()


def select_diverse_frames(frames: list[np.ndarray], count: int, min_distance: int) -> list[int]:
    """Select temporally distributed frames with a greedy visual diversity filter."""
    total = len(frames)
    # Candidate grid spans the whole video; greedy farthest-point selection favors
    # pose/appearance change while min_distance prevents adjacent near-duplicates.
    candidate_count = min(total, max(count * 12, 120))
    candidates = np.unique(np.linspace(0, total - 1, candidate_count, dtype=int))
    signatures = {int(i): frame_signature(frames[int(i)]) for i in candidates}
    chosen = [int(candidates[len(candidates) // 2])]
    while len(chosen) < count:
        options = [int(i) for i in candidates if all(abs(int(i) - j) >= min_distance for j in chosen)]
        if not options:
            break
        # Normalize appearance distance and modestly reward timeline coverage.
        def score(idx: int) -> float:
            appearance = min(float(np.mean((signatures[idx] - signatures[j]) ** 2)) for j in chosen)
            temporal = min(abs(idx - j) for j in chosen) / max(total, 1)
            return appearance + temporal * 120.0
        chosen.append(max(options, key=score))
    return sorted(chosen)


def extract_dataset(recordings_root: Path, output: Path, names: tuple[str, ...], count: int, min_distance: int) -> None:
    image_dir = output / "cvat" / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, object]] = []
    existing = list(image_dir.glob("*.jpg"))
    if existing:
        raise FileExistsError(f"Output contains images already: {image_dir}; remove or choose a new output")

    for name in names:
        video_path = recordings_root / name / "color.mp4"
        frames, fps = read_video(video_path)
        indices = select_diverse_frames(frames, count, min_distance)
        if len(indices) < count:
            raise ValueError(f"Selected only {len(indices)} frames from {video_path}; reduce min-distance")
        for index in indices:
            filename = f"{name}_frame_{index:06d}.jpg"
            destination = image_dir / filename
            if not cv2.imwrite(str(destination), frames[index], [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Could not write {destination}")
            manifest_rows.append({
                "image": f"images/{filename}",
                "source_recording": name,
                "source_video": str(video_path.as_posix()),
                "source_frame_index": index,
                "source_fps": fps,
                "timestamp_seconds": index / fps if fps else None,
                "width": int(frames[index].shape[1]),
                "height": int(frames[index].shape[0]),
            })

    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    (output / "classes.txt").write_text("tray\nhuman\n", encoding="utf-8")
    (output / "dataset_info.json").write_text(json.dumps({
        "description": "Phase 1 OpenArm tray/human instance segmentation annotation set",
        "classes": ["tray", "human"],
        "annotation_format": "CVAT for images; export Ultralytics YOLO segmentation 1.1",
        "frame_count": len(manifest_rows),
        "selection": {"method": "timeline-spanning greedy visual diversity", "min_frame_distance": min_distance},
    }, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings-root", type=Path, default=Path("sample_data/rgbd/raw"))
    parser.add_argument("--output", type=Path, default=Path("training/phase1"))
    parser.add_argument("--recordings", nargs="+", default=list(DEFAULT_RECORDINGS))
    parser.add_argument("--frames-per-recording", type=int, default=12)
    parser.add_argument("--min-frame-distance", type=int, default=15)
    args = parser.parse_args()
    if not 10 <= args.frames_per_recording <= 15:
        parser.error("--frames-per-recording must be between 10 and 15")
    extract_dataset(args.recordings_root, args.output, tuple(args.recordings), args.frames_per_recording, args.min_frame_distance)
    print(f"Prepared {args.frames_per_recording * len(args.recordings)} images under {args.output / 'cvat'}")


if __name__ == "__main__":
    main()
