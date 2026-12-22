"""Load the models, fork, and run them in the child, as `futbol-eye worker` does with RQ.

Run as a script in a fresh process by `test_worker_fork.py`. Exits 0 when the child finished;
a hung child prints its Python stacks and exits 1.
"""

import faulthandler
import os
import sys
from pathlib import Path

import cv2

from futbol_eye.config import load_settings
from futbol_eye.worker import jobs

FRAME = Path(__file__).parents[1] / "fixtures" / "frames" / "frame_1.jpg"


def _child(hang_after_s: float) -> None:
    faulthandler.dump_traceback_later(hang_after_s, exit=True)
    components = jobs._get_components(load_settings())  # the instance inherited from the parent
    frame = cv2.imread(str(FRAME))
    assert frame is not None
    found = len(components.detector.detect(frame))
    components.keypoints.detect(frame)
    components.embedder.embed([frame[:64, :64]])
    print(f"child: {found} detections", flush=True)


def main() -> int:
    jobs.preload_components()
    # After the preload on purpose: the import order must be the worker's own.
    import torch  # noqa: PLC0415

    os_threads = len(os.listdir("/proc/self/task"))
    print(f"parent: torch threads {torch.get_num_threads()}, OS threads {os_threads}", flush=True)
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            _child(float(sys.argv[1]))
            code = 0
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


if __name__ == "__main__":
    sys.exit(main())
