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
- The worker is RQ's `SpawnWorker`: every job runs in a new Python process, which loads the models
  itself. The worker process never loads them. At start-up it checks that the `ml` extra is
  installed and downloads the pinned weights, so a bad setup fails at once and no job waits for a
  download. The COCO fallback detector is the exception: Ultralytics fetches that small file when a
  job first loads it.
  - Cause: RQ's default `Worker` forks a process per job, and the first design loaded the models
    before the fork to share them. The OpenMP runtimes behind torch and numba do not support that:
    their thread pools do not survive a fork.
  - Evidence, both from CI on 2026-12-22. In the first run the job process hung at progress 0, in
    a tensor copy in the first Ultralytics predict. In the second, with torch limited to one thread
    before the fork, detection and keypoints worked. Then numba, which UMAP uses, ended the process
    at 69.9 % with `fork() called from a process already using GNU OpenMP, this is unsafe`.
  - Cost: every job loads the models again. A new process took 7.5 s to do so from a warm cache on
    the CI runner, against minutes for the analysis. In return an idle worker holds no models in
    memory.
  - Numba compiles UMAP's code on first use. With numba's default cache, inside the container, the
    first job of each container spent 50 to 75 s before the analysis began, against 6 s for later
    jobs (CI, 2026-12-22). `NUMBA_CACHE_DIR` is therefore on the models volume, which the workers
    share: only the first job after an install or an update should compile.
  - A job process inherits the environment but no Python state. It reads the settings again from
    the same variables, and `JobWorker` sets up logging in it before the job runs.

## Alternatives considered

- Keep the fork and limit the threads of each library before it. This was tried for torch, and numba
  failed next. Every new or updated dependency could bring the problem back.
- RQ's `SimpleWorker` runs jobs in the worker process. There is no job process to kill, so stopping
  a running job (`DELETE`) would not work.

## Consequences

Disk use is bounded by roughly the TTL times the submission rate. A client must fetch its
results within 24 h. With a shared volume the API and worker must run on the same host or on
a network filesystem. The artifact names are defined once, in `domain/artifacts.py`
(`ArtifactName`), which both the pipeline and the store use.

## Known limitations

- `SpawnWorker` passes the Redis connection settings to the job process in its command line. A
  password in `FUTBOL_EYE_QUEUE__REDIS_URL` is therefore visible in `ps` and `docker top` while a job
  runs, to anyone who can list processes in the container or on its host. The Redis of the compose
  stack has no password and is not published. Check this before pointing the worker at a shared
  Redis.
- A model file that downloads but cannot be used, such as one with unexpected classes, fails the
  first job and not the start of the worker.
