"""Confirmed upload of a weights folder. The Hub client is injected."""

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

VISIBILITY = "public"
COMMIT_MESSAGE = "Upload weights and model card"


class HubClient(Protocol):
    def upload_folder(self, repo_id: str, folder: Path, commit_message: str) -> str:
        """Upload ``folder`` to ``repo_id`` and return the commit SHA."""
        ...


def publish(
    folder: Path, repo_id: str, client: HubClient, confirm: Callable[[str], bool]
) -> str | None:
    """Upload only after ``confirm`` says yes; return the commit SHA, or ``None`` if declined."""
    if not folder.exists():
        raise FileNotFoundError(f"folder to publish does not exist: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"folder to publish is not a directory: {folder}")
    prompt = f"Publish {folder} to Hugging Face repo {repo_id}? This repo is {VISIBILITY}."
    if not confirm(prompt):
        return None
    return client.upload_folder(repo_id=repo_id, folder=folder, commit_message=COMMIT_MESSAGE)
