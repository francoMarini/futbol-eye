# 0010. Coverage threshold

## Status

Accepted

## Context

The deterministic core (geometry, tracking logic, metrics) must be trustworthy and cheap to
refactor. Adapters wrapping heavy or external dependencies (models, video I/O, UI) are costly
to unit test and are better exercised end to end.

## Decision

CI enforces a minimum of 90 % coverage, measuring both line and branch coverage, via
`fail_under = 90` with `branch = true` in `pyproject.toml`. Adapters are omitted from the
measurement through `[tool.coverage.run] omit`, each entry carrying a `# reason:` comment, and
are covered by integration and e2e tests instead.

## Consequences

The core stays under a hard quality gate and regressions in it fail CI. Adding an adapter
requires an explicit, reviewed omit entry, which keeps exclusions visible. Branch coverage makes
the gate somewhat stricter than line coverage alone.
