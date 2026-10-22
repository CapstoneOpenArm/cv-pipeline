"""Validate the Phase 1 CVAT YOLO segmentation conversion helpers."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np

MODULE_PATH = Path(__file__).parent / "cvat_yolo.py"
SPEC = importlib.util.spec_from_file_location("cvat_yolo", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
cvat_yolo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cvat_yolo)


def test_valid_export_passes_and_converts(tmp_path: Path) -> None:
    root = tmp_path / "export"
    data = root / "obj_train_data"
    data.mkdir(parents=True)
    (root / "obj.names").write_text("tray\nhuman\n", encoding="utf-8")
    cv2.imwrite(str(data / "sample.jpg"), np.zeros((32, 48, 3), dtype=np.uint8))
    (data / "sample.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n", encoding="utf-8")

    assert cvat_yolo.validate_export(root) == []
    output = tmp_path / "converted"
    cvat_yolo.convert(root, output, None)
    assert (output / "images" / "sample.jpg").exists()
    assert (output / "labels" / "sample.txt").exists()
    assert "0: tray" in (output / "dataset.yaml").read_text(encoding="utf-8")


def test_wrong_class_order_fails(tmp_path: Path) -> None:
    root = tmp_path / "export"
    root.mkdir()
    (root / "classes.txt").write_text("human\ntray\n", encoding="utf-8")
    errors = cvat_yolo.validate_export(root)
    assert any("Class order" in error for error in errors)


def test_out_of_range_polygon_fails(tmp_path: Path) -> None:
    root = tmp_path / "export"
    data = root / "obj_train_data"
    data.mkdir(parents=True)
    (root / "obj.names").write_text("tray\nhuman\n", encoding="utf-8")
    cv2.imwrite(str(data / "sample.jpg"), np.zeros((32, 48, 3), dtype=np.uint8))
    (data / "sample.txt").write_text("1 -0.1 0.1 0.9 0.1 0.9 0.9\n", encoding="utf-8")
    assert any("within [0, 1]" in error for error in cvat_yolo.validate_export(root))
