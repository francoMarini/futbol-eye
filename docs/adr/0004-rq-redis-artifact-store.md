# 0004. RQ on Redis with a shared-volume artifact store

## Status

Accepted

## Context

Analysing a clip takes minutes, so the API cannot do it inside a request. It must enqueue the
work, return a job id and let the client poll. The service runs on a laptop with little free
disk, so uploads and outputs (an annotated MP4 is the large one) must not pile up.

## Decision

- Jobs run on RQ with Redis as the broker. Job state and progress live in Redis with a TTL
  (`QueueConfig.job_ttl_s`, 24 h by default); the timeout comes from `QueueConfig.job_timeout_s`.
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
- Artifacts are deleted when the job TTL expires, by calling the purge with
  `QueueConfig.job_ttl_s`, and when a job fails.

## Consequences

Disk use is bounded by roughly the TTL times the submission rate. A client must fetch its
results within 24 h. With a shared volume the API and worker must run on the same host or on
a network filesystem. The artifact names are duplicated in `pipeline/run.py`; they must stay
equal to `ArtifactName`.
