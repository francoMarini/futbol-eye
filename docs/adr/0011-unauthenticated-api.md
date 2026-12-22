# 0011. Unauthenticated API

## Status

Accepted

## Context

FutbolEye exposes a small HTTP API to upload a clip, poll a job and download its results. The
owner decided it has no authentication: it is meant for local or private-network use through
`docker compose`, and is never exposed to the public internet. The public demo is a Static
Space of pre-rendered clips and does not call this API.

Without authentication anyone who can reach the port can submit work, which costs CPU and
disk, and can read or delete any job whose id they know.

## Decision

- The API has no authentication, no authorisation and no rate limiting.
- The compose stack binds the API to the loopback interface of the host only, so other machines
  cannot reach it. It must never be published on a public address.
- The exposure is limited by design:
  - input limits before any work is queued: media type, size, clip duration, resolution and a
    constant frame rate, with the upload streamed to disk and cut off as soon as it passes the
    size limit;
  - a hard per-job timeout, and a TTL that purges jobs and their files after 24 hours;
  - job ids are 32 random hex characters (UUID4), so they cannot be guessed; any other id is
    answered with 404 before it reaches the store;
  - artifacts are served from a fixed allow-list of names and only for succeeded jobs, so
    user input never becomes a file path;
  - errors are `application/problem+json` without internals, tracebacks or server paths.
- A public deployment would need, at least:
  - API keys or another authentication scheme, with per-user job ownership;
  - rate limiting and per-client quotas;
  - a reverse proxy that terminates TLS and enforces a request body limit before the app;
  - a bounded queue length, and storage quotas.

## Consequences

The service is simple to run and to test, with nothing to configure for local use. It is not
safe to expose as is: operators must keep it on a trusted network. Moving to a public
deployment is a new decision and needs the items above.

## Known limitations

- Variable frame rate (VFR) input is rejected, not converted. The pipeline places frame `i` at
  `i / fps`, so uploads and `futbol-eye analyze` compare the packet timestamps read by `ffprobe`
  with those places, and refuse a clip where one is off by more than
  `VideoConfig.max_timestamp_drift_frames` (1.5 frame periods; the API answers 422).
  - One dropped frame passes, and so does any jitter within the tolerance. The timestamps of an
    accepted clip can therefore be off by up to 1.5 frame periods.
  - A long clip with several dropped frames is refused, as is one whose timestamps are missing or
    cannot be read within `VideoConfig.ffprobe_timeout_s`.
  - A VP8 file with hidden alternate reference frames may be refused at a constant frame rate,
    because each of those frames is a packet of its own.
  - Without `ffprobe` nothing is accepted: the API answers 500 and logs the cause, and the CLI
    exits with an error. The Docker image always has it.
