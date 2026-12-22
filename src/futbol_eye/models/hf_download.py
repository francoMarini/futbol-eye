"""Hugging Face Hub downloader (imports ``huggingface_hub``, ``ml`` extra)."""

from pathlib import Path

from huggingface_hub import hf_hub_download


def hub_download(repo_id: str, filename: str, revision: str, cache_dir: Path) -> Path:
    """Download one public Hub file at a pinned revision. No token is used."""
    return Path(
        hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, cache_dir=cache_dir)
    )
