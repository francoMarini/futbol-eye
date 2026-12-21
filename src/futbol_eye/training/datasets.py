"""Dataset plumbing that needs no Roboflow SDK."""

from pathlib import Path

import yaml

from futbol_eye.pitch.model import NUM_KEYPOINTS, PitchModel

# Roboflow exports use these split folders.
_TRAIN_DIR = "train/images"
_VAL_DIR = "valid/images"
_TEST_DIR = "test/images"
_KEYPOINT_DIMS = 3  # x, y, visibility
_DEFAULT_CLASS = "pitch"
POSE_DATA_FILE = "pose_data.yaml"
DOWNLOAD_MARKER = ".download-complete"


def needs_download(dest: Path) -> bool:
    """True until a download into ``dest`` finished and was marked with ``mark_downloaded``."""
    return not (dest / DOWNLOAD_MARKER).is_file()


def mark_downloaded(dest: Path) -> None:
    """Record that the dataset in ``dest`` is complete."""
    dest.mkdir(parents=True, exist_ok=True)
    (dest / DOWNLOAD_MARKER).touch()


def _class_names(dataset_dir: Path) -> dict[int, str]:
    source = dataset_dir / "data.yaml"
    if source.is_file():
        loaded = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"{source} must contain a YAML mapping, got {type(loaded).__name__}")
        names = loaded.get("names")
        if isinstance(names, list) and names:
            return {i: str(n) for i, n in enumerate(names)}
        if isinstance(names, dict) and names:
            return {int(k): str(v) for k, v in names.items()}
    return {0: _DEFAULT_CLASS}


def write_pose_data_yaml(dataset_dir: Path, pitch: PitchModel) -> Path:
    """Write the Ultralytics pose data file with ``kpt_shape`` and ``flip_idx``.

    We always write our own ``pose_data.yaml``, whatever Roboflow's export contains: the
    keypoint layout and ``flip_idx`` come from ``PitchModel``, and Ultralytics needs
    ``flip_idx`` for horizontal-flip augmentation of keypoints.
    """
    data = {
        "path": str(dataset_dir.resolve()),
        "train": _TRAIN_DIR,
        "val": _VAL_DIR,
        "test": _TEST_DIR,
        "kpt_shape": [NUM_KEYPOINTS, _KEYPOINT_DIMS],
        "flip_idx": list(pitch.flip_index()),
        "names": _class_names(dataset_dir),
    }
    out = dataset_dir / POSE_DATA_FILE
    out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return out
