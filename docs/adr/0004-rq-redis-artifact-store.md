# 0004. RQ on Redis with a shared-volume artifact store

## Status

Accepted

## Context

Analysing a clip takes minutes, so the API cannot do it inside a request. It must enqueue the
work, return a job id and let the client poll. The service runs on a laptop with little free
disk, so uploads and outputs (an annotated MP4 is the large one) must not pile up.

## Decision

- Jobs run on RQ with Redis as the broker. Job state and progress live in Redis with a TTL
  (`QueueConfig.job_ttl_s`, 24 h by default): it applies to a job still queued (`ttl`) and to a
  finished or failed one (`result_ttl`, `failure_ttl`). The timeout comes from
  `QueueConfig.job_timeout_s`.
- The API and the worker share one volume, rooted at `StorageConfig.root`. Redis carries only
  the job id and small status data, never video bytes.
- `ArtifactStore` is a small protocol and `LocalArtifactStore` implements it on that volume.
  Another backend (for example S3) can replace it later without touching the callers.
- Layout: `<root>/<job_id>/upload` for the uploaded video and `<root>/<job_id>/<name>` for each
  `ArtifactName`. The upload has no extension because the container format is not known and
  the pipeline probes the file content, not its name.
- A job id is exactly 32 lowercase hex characters (a UUID4 hex). Every method validates it and
  raises `ValueError` otherwise, so an id can never escape the root through `..` or a separator.
- `artifact()` returns a path only for an existing regular file.
- `delete()` removes the job directory and ignores a missing job. A job directory that is a
  symlink is unlinked, never followed.
- `purge_older_than(seconds, now)` removes job directories whose newest modification time
  (the directory or any file inside) is older than `now - seconds`, and returns the count. It
  skips entries that are not valid job ids, so a stray file in the root is never deleted.
  The caller passes `now`, which keeps the purge deterministic in tests.
- Artifacts are deleted when the job TTL expires and when a job fails. The purge runs with
  `QueueConfig.job_ttl_s` as its age limit in the API lifespan, once at start-up and then every
  `QueueConfig.purge_interval_s`, and once more when a worker starts. A job directory can
  therefore outlive the TTL by up to one purge interval.
- Deleting a job removes its directory at once. A queued or finished job is also deleted from
  Redis. A running job is not: the stop command reaches the worker asynchronously, and the
  worker then still writes progress and the `stopped` status to the job hash. Writes after a
  delete would recreate the hash with no expiry, an orphan key per deleted running job. So the
  API instead marks the hash with a `futbol_eye_deleted` field and sets its expiry to
  `job_ttl_s`. Later writes from the worker keep that expiry (RQ's failure handling sets
  `failure_ttl` again), and the API treats a marked job as unknown: GET answers 404, a second
  DELETE answers 404. The cost is one small hash per deleted running job (plus RQ's
  failed-job registry entry), kept until the TTL, and the job stays visible as `stopped` in
  RQ's own tools until then. The worker may also recreate the job directory with partial
  outputs before it is killed; the purge removes it after the TTL.
- The worker loads the models once, then RQ's `Worker` forks a process per job. Torch is limited
  to one thread in the worker process before any model is loaded (`preload_components`).
  - Cause: torch's Linux wheels use GNU OpenMP, whose thread pool does not survive a fork. If the
    parent has run a parallel region, the first one in the child waits forever.
  - Evidence: in the CI run of 2026-12-22 the first job of the compose stack stayed at progress 0.
    A separate probe that preloads and forks in the same way had 2 torch threads before the fork
    and hung in the same place, a tensor copy in the first Ultralytics predict.
  - The limit is explicit code, not `OMP_NUM_THREADS`: Ultralytics defaults that variable to 1, yet
    the probe still had 2 threads.
  - Jobs keep their speed: Ultralytics sets the thread count from the CPUs at its first predict,
    in the job process. `analyze` on the command line does not fork and is not limited.
  - `tests/integration/test_worker_fork.py` runs every model in a forked child and guards this.

## Alternatives considered

- RQ's `SpawnWorker` starts a fresh interpreter per job, so no thread state is inherited, but it
  reloads the models for every job. It is the fallback if the thread limit is not enough.
- RQ's `SimpleWorker` runs jobs in the worker process. There is no job process to kill, so stopping
  a running job (`DELETE`) would not work.

## Consequences

Disk use is bounded by roughly the TTL times the submission rate. A client must fetch its
results within 24 h. With a shared volume the API and worker must run on the same host or on
a network filesystem. The artifact names are defined once, in `domain/artifacts.py`
(`ArtifactName`), which both the pipeline and the store use.
