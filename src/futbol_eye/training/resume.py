"""Resume bookkeeping for training runs. Pure stdlib: no heavy imports."""

from pathlib import Path

COMPLETE_MARKER = ".complete"


def is_complete(run_dir: Path) -> bool:
    """A run is finished when both ``weights/best.pt`` and the ``.complete`` marker exist."""
    return (run_dir / "weights" / "best.pt").is_file() and (run_dir / COMPLETE_MARKER).is_file()


def resolve_resume(run_dir: Path) -> Path | None:
    """Return ``run_dir/weights/last.pt`` if the run can be resumed, else ``None``.

    A run is finished when both ``weights/best.pt`` and the ``.complete`` marker exist.
    """
    last = run_dir / "weights" / "last.pt"
    if not last.is_file() or is_complete(run_dir):
        return None
    return last


def mark_complete(run_dir: Path) -> None:
    """Write the ``.complete`` marker; call it only once ``best.pt`` exists."""
    (run_dir / COMPLETE_MARKER).touch()
