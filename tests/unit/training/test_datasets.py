from pathlib import Path

import pytest
import yaml

from futbol_eye.pitch.model import NUM_KEYPOINTS, PitchModel
from futbol_eye.training.datasets import (
    DOWNLOAD_MARKER,
    mark_downloaded,
    needs_download,
    write_pose_data_yaml,
)


def test_pose_yaml_has_kpt_shape_and_flip_idx(tmp_path: Path) -> None:
    pitch = PitchModel()
    out = write_pose_data_yaml(tmp_path, pitch)
    data = yaml.safe_load(out.read_text())
    assert data["kpt_shape"] == [NUM_KEYPOINTS, 3]
    assert data["flip_idx"] == list(pitch.flip_index())
    assert data["train"] == "train/images"
    assert data["val"] == "valid/images"
    assert out.parent == tmp_path


def test_pose_yaml_has_test_split(tmp_path: Path) -> None:
    data = yaml.safe_load(write_pose_data_yaml(tmp_path, PitchModel()).read_text())
    assert data["test"] == "test/images"


def test_flip_idx_is_an_involution(tmp_path: Path) -> None:
    data = yaml.safe_load(write_pose_data_yaml(tmp_path, PitchModel()).read_text())
    flip = data["flip_idx"]
    assert [flip[i] for i in flip] == list(range(NUM_KEYPOINTS))


def test_names_come_from_existing_data_yaml(tmp_path: Path) -> None:
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"names": ["field"], "nc": 1}))
    data = yaml.safe_load(write_pose_data_yaml(tmp_path, PitchModel()).read_text())
    assert data["names"] == {0: "field"}


def test_names_default_without_data_yaml(tmp_path: Path) -> None:
    data = yaml.safe_load(write_pose_data_yaml(tmp_path, PitchModel()).read_text())
    assert data["names"] == {0: "pitch"}


def test_names_mapping_in_existing_data_yaml(tmp_path: Path) -> None:
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"names": {0: "field"}}))
    data = yaml.safe_load(write_pose_data_yaml(tmp_path, PitchModel()).read_text())
    assert data["names"] == {0: "field"}


def test_non_mapping_data_yaml_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "data.yaml").write_text("- a\n- b\n")
    with pytest.raises(ValueError, match="YAML mapping"):
        write_pose_data_yaml(tmp_path, PitchModel())


def test_needs_download_until_marked(tmp_path: Path) -> None:
    dest = tmp_path / "ds"
    assert needs_download(dest)
    dest.mkdir()
    assert needs_download(dest), "an existing but unmarked folder is a partial download"
    mark_downloaded(dest)
    assert not needs_download(dest)


def test_mark_downloaded_creates_missing_dir(tmp_path: Path) -> None:
    dest = tmp_path / "a" / "b"
    mark_downloaded(dest)
    assert (dest / DOWNLOAD_MARKER).is_file()
