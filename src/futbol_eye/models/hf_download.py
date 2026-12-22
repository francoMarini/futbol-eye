"""Hugging Face Hub downloads (imports ``huggingface_hub``, ``ml`` extra)."""

from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


def hub_download(repo_id: str, filename: str, revision: str, cache_dir: Path) -> Path:
    """Download one public Hub file at a pinned revision. No token is used."""
    return Path(
        hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, cache_dir=cache_dir)
    )


def hub_snapshot(
    repo_id: str, revision: str | None, patterns: Sequence[str], cache_dir: Path
) -> None:
    """Download the files of a public Hub repo that match `patterns`. No token is used."""
    snapshot_download(
        repo_id=repo_id, revision=revision, allow_patterns=list(patterns), cache_dir=cache_dir
    )
