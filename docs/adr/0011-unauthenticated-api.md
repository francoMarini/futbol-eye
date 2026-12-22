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
- The compose stack binds the API to the local network only. It must never be published on a
  public address.
- The exposure is limited by design:
  - input limits before any work is queued: media type, size, clip duration and resolution,
    with the upload streamed to disk and cut off as soon as it passes the size limit;
  - a hard per-job timeout, and a TTL that purges jobs and their files after 24 hours;
  - job ids are 32 random hex characters (UUID4), so they cannot be guessed; any other id is
    answered with 404 before it reaches the store;
  - artifacts are served from a fixed allow-list of names and only for succeeded jobs, so
    user input never becomes a file path;
  - errors are `application/problem+json` without internals or tracebacks.
- A public deployment would need, at least:
  - API keys or another authentication scheme, with per-user job ownership;
  - rate limiting and per-client quotas;
  - a reverse proxy that terminates TLS and enforces a request body limit before the app;
  - a bounded queue length, and storage quotas.

## Consequences

The service is simple to run and to test, with nothing to configure for local use. It is not
safe to expose as is: operators must keep it on a trusted network. Moving to a public
deployment is a new decision and needs the items above.
