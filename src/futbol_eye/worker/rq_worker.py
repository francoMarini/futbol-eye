"""The RQ worker: every job runs in a new Python process (see ADR 0004)."""

from __future__ import annotations

from rq import Queue, SpawnWorker
from rq.job import Job
from rq.logutils import setup_loghandlers

from futbol_eye.config import load_settings
from futbol_eye.logging import configure_logging


class JobWorker(SpawnWorker):
    """`SpawnWorker` whose job processes log like the worker itself.

    A job process inherits the environment but no Python state, so the logging set up by
    `futbol-eye worker` does not reach it.
    """

    def main_work_horse(self, job: Job, queue: Queue) -> None:
        """Entry point of the job process: set up logging, then run the job."""
        level = load_settings().log_level
        configure_logging(level)
        # RQ sets this logger to INFO on import; our handler is on the root logger already.
        setup_loghandlers(level, name="rq.worker")
        super().main_work_horse(job, queue)
