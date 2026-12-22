"""Hugging Face Hub downloads (imports ``huggingface_hub``, ``ml`` extra)."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from httpx2 import HTTPError
from huggingface_hub import hf_hub_download, snapshot_download

from futbol_eye.models.registry import WeightsDownloadError

# What a download can raise in huggingface_hub 2.8.0: `HTTPError` is the base of its HTTP status
# errors and of the transport errors of httpx2; `OSError` covers a file that is not cached while the
# Hub is unreachable, offline mode and a full disk; hf_xet reports a failed transfer as `OSError`
# or `RuntimeError`.
_DOWNLOAD_ERRORS = (HTTPError, OSError, RuntimeError)


@contextmanager
def _one_line_errors(repo_id: str, revision: str | None) -> Iterator[None]:
    try:
        yield
    except _DOWNLOAD_ERRORS as exc:
        reason = next(iter(str(exc).splitlines()), "")
        raise WeightsDownloadError(
            f"cannot download {repo_id}@{revision}: {type(exc).__name__}: {reason}"
        ) from exc


def hub_download(repo_id: str, filename: str, revision: str, cache_dir: Path) -> Path:
    """Download one public Hub file at a pinned revision. No token is used."""
    with _one_line_errors(repo_id, revision):
        return Path(
            hf_hub_download(
                repo_id=repo_id, filename=filename, revision=revision, cache_dir=cache_dir
            )
        )


def hub_snapshot(
    repo_id: str, revision: str | None, patterns: Sequence[str], cache_dir: Path
) -> None:
    """Download the files of a public Hub repo that match `patterns`. No token is used."""
    with _one_line_errors(repo_id, revision):
        snapshot_download(
            repo_id=repo_id, revision=revision, allow_patterns=list(patterns), cache_dir=cache_dir
        )
