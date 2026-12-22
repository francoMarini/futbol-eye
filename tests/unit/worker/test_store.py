from __future__ import annotations

import os
from pathlib import Path

import pytest

from futbol_eye.worker.store import ArtifactName, ArtifactStore, LocalArtifactStore

JOB = "a" * 32
OTHER = "b" * 32


def _age(path: Path, mtime: float) -> None:
    os.utime(path, (mtime, mtime))


def test_artifact_names_match_pipeline_filenames() -> None:
    assert {n.value for n in ArtifactName} == {
        "annotated.mp4",
        "radar.json",
        "stats.json",
        "heatmap.png",
    }


def test_is_an_artifact_store(tmp_path: Path) -> None:
    store: ArtifactStore = LocalArtifactStore(tmp_path)
    assert store.job_dir(JOB) == tmp_path / JOB


def test_artifact_none_when_missing(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    assert store.artifact(JOB, ArtifactName.STATS) is None
    store.job_dir(JOB).mkdir(parents=True)
    assert store.artifact(JOB, ArtifactName.STATS) is None
    (store.job_dir(JOB) / "stats.json").mkdir()
    assert store.artifact(JOB, ArtifactName.STATS) is None


def test_artifact_returns_existing_file(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    store.job_dir(JOB).mkdir(parents=True)
    file = store.job_dir(JOB) / "stats.json"
    file.write_text("{}")
    assert store.artifact(JOB, ArtifactName.STATS) == file


def test_upload_path_creates_job_dir(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "nested" / "root")
    path = store.upload_path(JOB)
    assert path == tmp_path / "nested" / "root" / JOB / "upload"
    assert path.parent.is_dir()
    assert not path.exists()


@pytest.mark.parametrize(
    "bad", ["../etc", "", "A" * 32, "a" * 31, "a" * 33, "a" * 31 + "/", "..", "a" * 32 + "\n"]
)
def test_rejects_path_traversal_job_id(tmp_path: Path, bad: str) -> None:
    store = LocalArtifactStore(tmp_path)
    for call in (
        lambda: store.upload_path(bad),
        lambda: store.job_dir(bad),
        lambda: store.artifact(bad, ArtifactName.RADAR),
        lambda: store.delete(bad),
    ):
        with pytest.raises(ValueError, match="job id"):
            call()


def test_delete_removes_job_dir(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    (store.upload_path(JOB)).write_bytes(b"x")
    store.upload_path(OTHER)
    store.delete(JOB)
    assert not store.job_dir(JOB).exists()
    assert store.job_dir(OTHER).exists()


def test_delete_missing_job_is_noop(tmp_path: Path) -> None:
    LocalArtifactStore(tmp_path).delete(JOB)
    LocalArtifactStore(tmp_path / "absent").delete(JOB)


def test_delete_does_not_follow_symlink_out_of_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    (root / JOB).symlink_to(outside, target_is_directory=True)
    LocalArtifactStore(root).delete(JOB)
    assert (outside / "keep.txt").exists()


def test_purge_older_than(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    old, new, mixed = "1" * 32, "2" * 32, "3" * 32
    for job in (old, new, mixed):
        (store.upload_path(job)).write_bytes(b"x")
    now = 1_000_000.0
    for job, mtime in ((old, now - 200), (new, now - 10)):
        _age(store.job_dir(job) / "upload", mtime)
        _age(store.job_dir(job), mtime)
    # directory looks old but a file inside was touched recently
    _age(store.job_dir(mixed) / "upload", now - 10)
    _age(store.job_dir(mixed), now - 200)
    (tmp_path / "not-a-job").mkdir()
    (tmp_path / "stray.txt").write_text("x")

    assert store.purge_older_than(100, now) == 1
    assert not store.job_dir(old).exists()
    assert store.job_dir(new).exists()
    assert store.job_dir(mixed).exists()
    assert (tmp_path / "not-a-job").exists()
    assert (tmp_path / "stray.txt").exists()


def test_purge_on_missing_root_is_zero(tmp_path: Path) -> None:
    assert LocalArtifactStore(tmp_path / "absent").purge_older_than(1, 10.0) == 0


def test_purge_skips_symlinked_job_dir(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _age(outside, 0.0)
    (root / JOB).symlink_to(outside, target_is_directory=True)
    assert LocalArtifactStore(root).purge_older_than(1, 1e6) == 0
    assert outside.exists()
