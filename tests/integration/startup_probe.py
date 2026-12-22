"""TEMPORARY: measures what `SpawnWorker` would add to every job. Remove with its test.

Also shows where torch gets its default thread count, without the worker's limit.
"""

import os
import time

START = time.perf_counter()


def _elapsed() -> str:
    return f"{time.perf_counter() - START:.1f} s"


def main() -> None:
    import sys  # noqa: PLC0415

    from futbol_eye.components import build_components  # noqa: PLC0415
    from futbol_eye.config import load_settings  # noqa: PLC0415
    from futbol_eye.worker import jobs  # noqa: F401, PLC0415

    def omp() -> str | None:
        return os.environ.get("OMP_NUM_THREADS")

    print(f"startup: core imported at {_elapsed()}, OMP_NUM_THREADS={omp()}", flush=True)
    print(f"startup: torch already imported: {'torch' in sys.modules}", flush=True)
    import ultralytics  # noqa: F401, PLC0415

    print(f"startup: ultralytics imported, OMP_NUM_THREADS={omp()}", flush=True)
    print(f"startup: torch already imported: {'torch' in sys.modules}", flush=True)
    import torch  # noqa: PLC0415

    print(f"startup: torch imported, threads {torch.get_num_threads()}", flush=True)
    print(torch.__config__.parallel_info(), flush=True)
    build_components(load_settings())
    print(f"startup: components built, torch threads {torch.get_num_threads()}", flush=True)
    print(f"startup: FRESH PROCESS TO LOADED COMPONENTS: {_elapsed()}", flush=True)


if __name__ == "__main__":
    main()
