"""Error handling of the Hub adapter, with a stand-in for `huggingface_hub` (`ml` extra)."""

import importlib
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx2
import pytest

from futbol_eye.models.registry import WeightsDownloadError

ADAPTER = "futbol_eye.models.hf_download"
SHA = "a" * 40


class _HubStatusError(httpx2.HTTPError, OSError):
    """Same bases as `huggingface_hub.errors.HfHubHTTPError`."""


@pytest.fixture
def adapter_raising(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[Exception], Any]]:
    """Import the adapter over a fake Hub client whose downloads raise the given error."""

    def make(error: Exception) -> Any:
        def fail(**_: Any) -> str:
            raise error

        hub = ModuleType("huggingface_hub")
        vars(hub).update(hf_hub_download=fail, snapshot_download=fail)
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
        sys.modules.pop(ADAPTER, None)
        return importlib.import_module(ADAPTER)

    yield make
    sys.modules.pop(ADAPTER, None)


@pytest.mark.parametrize(
    "error",
    [
        _HubStatusError("404 Client Error.\n\nEntry Not Found for url: https://hub/x"),
        httpx2.ConnectError("connection refused"),
        httpx2.ReadTimeout("timed out"),
        FileNotFoundError("cannot find the requested files in the local cache"),
        ConnectionError("offline mode is enabled"),
        RuntimeError("xet task failed"),
    ],
    ids=lambda e: type(e).__name__,
)
def test_hub_and_network_errors_become_one_short_error(
    adapter_raising: Callable[[Exception], Any], tmp_path: Path, error: Exception
) -> None:
    adapter = adapter_raising(error)
    for download in (
        lambda: adapter.hub_download("user/repo", "best.pt", SHA, tmp_path),
        lambda: adapter.hub_snapshot("user/repo", SHA, ["*.json"], tmp_path),
    ):
        with pytest.raises(WeightsDownloadError) as caught:
            download()
        message = str(caught.value)
        assert message.startswith(f"cannot download user/repo@{SHA}: {type(error).__name__}: ")
        assert "\n" not in message
        assert caught.value.__cause__ is error


def test_an_invalid_argument_is_not_reported_as_a_download_failure(
    adapter_raising: Callable[[Exception], Any], tmp_path: Path
) -> None:
    adapter = adapter_raising(ValueError("invalid repo id"))
    with pytest.raises(ValueError, match="invalid repo id"):
        adapter.hub_download("user/repo", "best.pt", SHA, tmp_path)
