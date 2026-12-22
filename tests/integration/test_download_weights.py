import os
import subprocess
import sys

import pytest

from futbol_eye.components import download_weights
from futbol_eye.config import load_settings

pytestmark = pytest.mark.integration

pytest.importorskip("huggingface_hub")
pytest.importorskip("ultralytics")

LOAD_TIMEOUT_S = 180
LOAD_COMPONENTS = """
from futbol_eye.components import build_components
from futbol_eye.config import load_settings
build_components(load_settings())
"""


def test_a_job_process_needs_nothing_beyond_the_downloaded_weights() -> None:
    """What the worker fetches at start-up is all that a new process needs to load the models.

    Strict only with a cold cache, as after a change of revision: later the cache also holds the
    files that the other tests fetched.
    """
    download_weights(load_settings())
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
