import os
import subprocess
import sys

import pytest

from futbol_eye.components import download_weights
from futbol_eye.config import Settings

pytestmark = pytest.mark.integration

pytest.importorskip("huggingface_hub")
pytest.importorskip("ultralytics")

LOAD_TIMEOUT_S = 180
LOAD_COMPONENTS = """
from futbol_eye.components import build_components
from futbol_eye.config import load_settings
assert build_components(load_settings()).keypoints is not None
"""


def test_a_job_process_needs_nothing_beyond_the_downloaded_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the worker fetches at start-up is all that a new process needs to load the models.

    With the pitch model on, to load every model; the end-to-end tests run the default without it.

    Strict only with a cold cache, as after a change of revision: later the cache also holds the
    files that the other tests fetched.
    """
    monkeypatch.setenv("FUTBOL_EYE_MODELS__PITCH_ENABLED", "true")
    download_weights(Settings())
    result = subprocess.run(
        [sys.executable, "-c", LOAD_COMPONENTS],
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=LOAD_TIMEOUT_S,
        check=False,
    )
    assert result.returncode == 0, result.stdout
