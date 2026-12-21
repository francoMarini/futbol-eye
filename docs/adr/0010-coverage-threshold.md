# 0010. Coverage threshold

## Status

Accepted

## Context

The deterministic core (geometry, tracking logic, metrics) must be trustworthy and cheap to
refactor. Thin adapters around heavy or external libraries are costly to unit test and are better
exercised end to end.

## Decision

CI enforces a minimum of 90 % coverage, measuring both line and branch coverage, via
`fail_under = 90` with `branch = true` in `pyproject.toml`. Only the thin adapters around
Ultralytics, SigLIP, UMAP, `trackers`, Roboflow, W&B and the Hugging Face Hub client are omitted
from the measurement, through `[tool.coverage.run] omit`, each entry carrying a `# reason:`
comment. They are covered by integration and e2e tests instead. Video I/O, the UI and all other
code stay measured.

## Consequences

The core stays under a hard quality gate and regressions in it fail CI. Adding an adapter
requires an explicit, reviewed omit entry, which keeps exclusions visible. Branch coverage makes
the gate somewhat stricter than line coverage alone.
