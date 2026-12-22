"""Load the models, fork, and run them in the child, as `futbol-eye worker` does with RQ.

Run as a script in a fresh process by `test_worker_fork.py`. Exits 0 when the child finished;
a hung child prints its Python stacks and exits 1.
"""

import faulthandler
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans

from futbol_eye.config import load_settings
from futbol_eye.teams.clustering import TeamClusterer
from futbol_eye.worker import jobs

FRAME = Path(__file__).parents[1] / "fixtures" / "frames" / "frame_1.jpg"
N_TRACKS = 8
CROPS_PER_TRACK = 5
CROP_SHAPE = (64, 64, 3)
# Large enough for scikit-learn to use several threads: it works in chunks of 256 rows.
KMEANS_ROWS = 4096
# From this many CPUs, Ultralytics gives torch more than one thread (CPUs - 1).
MIN_CPUS_FOR_THREADS = 3


def _child(hang_after_s: float) -> None:
    import torch  # noqa: PLC0415

    faulthandler.dump_traceback_later(hang_after_s, exit=True)
    settings = load_settings()
    components = jobs._get_components(settings)  # the instance inherited from the parent
    frame = cv2.imread(str(FRAME))
    assert frame is not None
    print(f"child: torch threads {torch.get_num_threads()} before the first predict", flush=True)
    found = len(components.detector.detect(frame))
    threads = torch.get_num_threads()
    print(f"child: {found} detections, torch threads {threads}", flush=True)
    if len(os.sched_getaffinity(0)) >= MIN_CPUS_FOR_THREADS:
        assert threads > 1, "jobs would run inference on a single thread"
    components.keypoints.detect(frame)
    print("child: keypoints done", flush=True)

    rng = np.random.default_rng(0)
    crops = {
        track: [rng.integers(0, 256, CROP_SHAPE, dtype=np.uint8) for _ in range(CROPS_PER_TRACK)]
        for track in range(N_TRACKS)
    }
    teams = settings.pipeline.teams
    clusterer = TeamClusterer(components.embedder, components.reducer, teams.n_teams, teams.seed)
    assert set(clusterer.fit_predict_tracks(crops)) == set(crops)
    print("child: SigLIP, UMAP and KMeans done", flush=True)
    KMeans(n_clusters=2, n_init=1, random_state=0).fit(rng.normal(size=(KMEANS_ROWS, 3)))
    print("child: multi-threaded KMeans done", flush=True)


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
        except BaseException:
            sys.excepthook(*sys.exc_info())
        finally:
            sys.stderr.flush()
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


if __name__ == "__main__":
    sys.exit(main())
