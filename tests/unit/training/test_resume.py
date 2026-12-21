from pathlib import Path

from futbol_eye.training.resume import is_complete, mark_complete, resolve_resume


def _weights(run: Path, *names: str) -> None:
    (run / "weights").mkdir(parents=True)
    for n in names:
        (run / "weights" / n).write_bytes(b"x")


def test_resume_none_for_empty_dir(tmp_path: Path) -> None:
    assert resolve_resume(tmp_path / "missing") is None
    assert resolve_resume(tmp_path) is None


def test_resume_returns_last_pt(tmp_path: Path) -> None:
    _weights(tmp_path, "last.pt")
    assert resolve_resume(tmp_path) == tmp_path / "weights" / "last.pt"


def test_resume_none_when_complete(tmp_path: Path) -> None:
    _weights(tmp_path, "last.pt", "best.pt")
    mark_complete(tmp_path)
    assert resolve_resume(tmp_path) is None


def test_resume_continues_when_best_without_marker(tmp_path: Path) -> None:
    _weights(tmp_path, "last.pt", "best.pt")
    assert resolve_resume(tmp_path) == tmp_path / "weights" / "last.pt"


def test_is_complete_needs_best_and_marker(tmp_path: Path) -> None:
    _weights(tmp_path, "last.pt", "best.pt")
    assert not is_complete(tmp_path)
    mark_complete(tmp_path)
    assert is_complete(tmp_path)
    (tmp_path / "weights" / "best.pt").unlink()
    assert not is_complete(tmp_path)
