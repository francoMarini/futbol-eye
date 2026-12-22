"""The worker loads the models once and RQ forks a process per job: inference must survive it.

PyTorch's Linux wheels use GNU OpenMP, whose thread pool does not survive a fork: if the parent
ran a parallel region, the first one in the child waits forever. The preload is safe only while
it stays single-threaded, which today follows from Ultralytics defaulting OMP_NUM_THREADS to 1.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

pytest.importorskip("torch")
pytest.importorskip("ultralytics")

PROBE = Path(__file__).with_name("fork_probe.py")
HANG_AFTER_S = 60
LOAD_TIMEOUT_S = 240


def _probe(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [sys.executable, str(PROBE), str(HANG_AFTER_S)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=HANG_AFTER_S + LOAD_TIMEOUT_S,
        check=False,
    )
    print(result.stdout)
    return result


def test_inference_in_a_fork_after_preload() -> None:
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    result = _probe(env)
    assert result.returncode == 0, result.stdout


@pytest.mark.xfail(
    strict=False, reason="a multi-threaded preload may leave GNU OpenMP unusable after the fork"
)
def test_inference_in_a_fork_after_multithreaded_preload() -> None:
    """What happens if an operator sets OMP_NUM_THREADS, for example in .env. Recorded only."""
    result = _probe({**os.environ, "OMP_NUM_THREADS": "4"})
    assert result.returncode == 0, result.stdout
