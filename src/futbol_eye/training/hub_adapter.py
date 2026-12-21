"""Hugging Face Hub adapter. Only module importing ``huggingface_hub``."""

from pathlib import Path

from huggingface_hub import HfApi


class HfHubClient:
    """``HubClient`` backed by ``HfApi``. The token is read from ``HF_TOKEN`` by the library."""

    def __init__(self) -> None:
        self._api = HfApi()

    def upload_folder(self, repo_id: str, folder: Path, commit_message: str) -> str:
        self._api.create_repo(repo_id=repo_id, exist_ok=True)
        info = self._api.upload_folder(
            repo_id=repo_id, folder_path=folder, commit_message=commit_message
        )
        return str(info.oid)
