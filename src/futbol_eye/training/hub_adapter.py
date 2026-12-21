"""Hugging Face Hub adapter. Only module importing ``huggingface_hub``."""

import os
from pathlib import Path

from huggingface_hub import HfApi

TOKEN_ENV = "HF_TOKEN"


class HfHubClient:
    """``HubClient`` backed by ``HfApi``. The token comes from ``HF_TOKEN`` only."""

    def __init__(self) -> None:
        token = os.environ.get(TOKEN_ENV)
        if not token:
            # Fail before any Hub call, so a cached local login is never used silently.
            raise RuntimeError(f"{TOKEN_ENV} is not set")
        self._api = HfApi(token=token)

    def upload_folder(self, repo_id: str, folder: Path, commit_message: str) -> str:
        # Portfolio models are public on purpose (see publish.VISIBILITY).
        self._api.create_repo(repo_id=repo_id, private=False, exist_ok=True)
        info = self._api.upload_folder(
            repo_id=repo_id, folder_path=folder, commit_message=commit_message
        )
        return str(info.oid)
