"""Ultralytics evaluation adapter. Only module (with train.py) importing ``ultralytics``."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ultralytics import YOLO

from futbol_eye.config import PitchConfig
from futbol_eye.domain.types import XY_DIMS, FloatArray
from futbol_eye.pitch.model import NUM_KEYPOINTS, PitchModel
from futbol_eye.training.metrics import (
    ClassMetrics,
    DetectionMetrics,
    EvalTask,
    PitchMetrics,
    build_detection_metrics,
    homography_error_on_split,
    per_keypoint_error_m,
    write_metrics_json,
)

METRICS_FILENAME = "metrics.json"
TEST_SPLIT = "test"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
# YOLO pose label: class, 4 box values, then (x, y, visibility) per keypoint.
_BOX_FIELDS = 5
_KPT_FIELDS = 3
# Visibility flag: 0 = not labelled, 1 = labelled but occluded, 2 = visible. Any labelled
# keypoint has a trustworthy position, so flags above this value count as visible.
_NOT_LABELLED = 0


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _detection_metrics(results: Any) -> DetectionMetrics:
    box = results.box
    per_class = {
        str(results.names[int(cls)]): ClassMetrics(
            map50=float(box.ap50[i]),
            map50_95=float(box.ap[i]),
            precision=float(box.p[i]),
            recall=float(box.r[i]),
        )
        for i, cls in enumerate(box.ap_class_index)
    }
    return build_detection_metrics(float(box.map50), float(box.map), per_class)


def _split_images(data_yaml: Path) -> list[Path]:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(data.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = data_yaml.parent / root
    images_dir = root / data[TEST_SPLIT]
    return sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def _read_gt(
    image: Path, width: int, height: int
) -> tuple[FloatArray, np.ndarray[Any, np.dtype[np.bool_]]]:
    """Ground-truth keypoints (pixels) and visibility from the YOLO label of ``image``."""
    label = image.parents[1] / "labels" / f"{image.stem}.txt"
    kpts = np.zeros((NUM_KEYPOINTS, XY_DIMS))
    visible = np.zeros(NUM_KEYPOINTS, dtype=bool)
    lines = label.read_text(encoding="utf-8").splitlines() if label.is_file() else []
    if not lines:
        return kpts, visible
    values = np.asarray(lines[0].split()[_BOX_FIELDS:], dtype=np.float64)
    triples = values.reshape(NUM_KEYPOINTS, _KPT_FIELDS)
    kpts = triples[:, :XY_DIMS] * np.array([width, height])
    visible = triples[:, XY_DIMS] > _NOT_LABELLED
    return kpts, visible


def _pitch_metrics(model: Any, results: Any, data_yaml: Path) -> PitchMetrics:
    cfg = PitchConfig()
    pitch = PitchModel(cfg.length_m, cfg.width_m)
    pred_kpts: list[FloatArray] = []
    pred_conf: list[FloatArray] = []
    gt_kpts: list[FloatArray] = []
    gt_visible: list[np.ndarray[Any, np.dtype[np.bool_]]] = []
    images = _split_images(data_yaml)
    for image, pred in zip(
        images,
        model.predict(
            source=[str(p) for p in images], imgsz=cfg.keypoint_imgsz, stream=True, verbose=False
        ),
        strict=True,
    ):
        height, width = pred.orig_shape
        gt, visible = _read_gt(image, width, height)
        gt_kpts.append(gt)
        gt_visible.append(visible)
        if pred.keypoints is None or len(pred.boxes) == 0:
            pred_kpts.append(np.zeros((NUM_KEYPOINTS, XY_DIMS)))
            pred_conf.append(np.zeros(NUM_KEYPOINTS))
            continue
        best = int(pred.boxes.conf.argmax())  # one pitch per frame: most confident instance
        pred_kpts.append(pred.keypoints.xy[best].cpu().numpy().astype(np.float64))
        pred_conf.append(pred.keypoints.conf[best].cpu().numpy().astype(np.float64))
    error, share = homography_error_on_split(pred_kpts, pred_conf, gt_kpts, gt_visible, pitch, cfg)
    per_kp = per_keypoint_error_m(pred_kpts, pred_conf, gt_kpts, gt_visible, pitch, cfg)
    return PitchMetrics(
        pose_map50=float(results.pose.map50),
        pose_map50_95=float(results.pose.map),
        mean_reprojection_error_m=_finite(error),
        frames_with_homography=share,
        per_keypoint_error_m=[_finite(float(v)) for v in per_kp],
    )


def evaluate(weights: Path, data_yaml: Path, task: EvalTask) -> DetectionMetrics | PitchMetrics:
    """Evaluate ``weights`` on the test split and write ``metrics.json`` next to them."""
    model = YOLO(str(weights))
    results = model.val(data=str(data_yaml), split=TEST_SPLIT)
    metrics: DetectionMetrics | PitchMetrics = (
        _detection_metrics(results)
        if task == "detect"
        else _pitch_metrics(model, results, data_yaml)
    )
    write_metrics_json(metrics, weights.parent / METRICS_FILENAME)
    return metrics
