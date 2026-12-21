from pathlib import Path

import pytest

from futbol_eye.training.publish import COMMIT_MESSAGE, VISIBILITY, publish

REPO = "futbol-eye/detector"


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Path, str]] = []

    def upload_folder(self, repo_id: str, folder: Path, commit_message: str) -> str:
        self.calls.append((repo_id, folder, commit_message))
        return "deadbeef"


def test_publish_requires_confirmation(tmp_path: Path) -> None:
    client = FakeClient()
    assert publish(tmp_path, REPO, client, lambda _prompt: False) is None
    assert client.calls == []


def test_publish_returns_commit_sha(tmp_path: Path) -> None:
    client = FakeClient()
    assert publish(tmp_path, REPO, client, lambda _prompt: True) == "deadbeef"
    assert client.calls == [(REPO, tmp_path, COMMIT_MESSAGE)]


def test_confirmation_prompt_names_repo_and_folder(tmp_path: Path) -> None:
    prompts: list[str] = []

    def confirm(prompt: str) -> bool:
        prompts.append(prompt)
        return False

    publish(tmp_path, REPO, FakeClient(), confirm)
    assert REPO in prompts[0]
    assert str(tmp_path) in prompts[0]
    assert VISIBILITY in prompts[0]


def test_missing_folder_is_rejected_before_confirming(tmp_path: Path) -> None:
    asked: list[str] = []
    with pytest.raises(FileNotFoundError):
        publish(tmp_path / "nope", REPO, FakeClient(), lambda p: asked.append(p) is None)
    assert asked == []


def test_file_instead_of_folder_is_rejected(tmp_path: Path) -> None:
    f = tmp_path / "f.txt"
    f.write_text("x")
    with pytest.raises(NotADirectoryError):
        publish(f, REPO, FakeClient(), lambda _p: True)
