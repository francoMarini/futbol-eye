"""The worker loads the models once and RQ forks a process per job: inference must survive it.

PyTorch's Linux wheels use GNU OpenMP, whose thread pool does not survive a fork: if the parent
ran a parallel region, the first one in the child waits forever. `preload_components` therefore
limits torch to one thread before it loads the models. See ADR 0004.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

pytest.importorskip("torch")
pytest.importorskip("ultralytics")

FORK_PROBE = Path(__file__).with_name("fork_probe.py")
STARTUP_PROBE = Path(__file__).with_name("startup_probe.py")
HANG_AFTER_S = 120  # includes numba compiling UMAP
LOAD_TIMEOUT_S = 180


def _run_probe(script: Path, omp_threads: str | None) -> subprocess.CompletedProcess[str]:
    # Importing Ultralytics sets the variable in this process too: drop it for the default case.
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    if omp_threads is not None:
        env["OMP_NUM_THREADS"] = omp_threads
    result = subprocess.run(
        [sys.executable, str(script), str(HANG_AFTER_S)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=HANG_AFTER_S + LOAD_TIMEOUT_S,
        check=False,
    )
    print(result.stdout)
    return result


@pytest.mark.parametrize("omp_threads", [None, "4"], ids=["default", "OMP_NUM_THREADS=4"])
def test_models_run_in_a_fork_after_preload(omp_threads: str | None) -> None:
    """The variable is what an operator might set, for example in .env."""
    result = _run_probe(FORK_PROBE, omp_threads)
    assert result.returncode == 0, result.stdout
    assert "parent: torch threads 1," in result.stdout


def test_temporary_measure_fresh_process_load_time() -> None:
    """TEMPORARY, never fails: the cost per job of RQ's SpawnWorker, from a warm cache.

    Runs after the fork tests, which have filled the cache. Remove once the fork is settled.
    """
    try:
        result = _run_probe(STARTUP_PROBE, None)
    except subprocess.TimeoutExpired as exc:
        print(f"startup: no measurement, {exc}")
    else:
        print(f"startup: exit code {result.returncode}")
