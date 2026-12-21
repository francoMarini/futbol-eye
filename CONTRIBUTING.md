# Contributing

## Setup

Requirements: [uv](https://docs.astral.sh/uv/) and ffmpeg.

```bash
make setup   # uv sync and install the pre-commit hooks
```

## Make targets

| Target           | What it does                                  |
| ---------------- | --------------------------------------------- |
| `make lint`      | ruff check and format check                   |
| `make format`    | ruff autofix and format                       |
| `make typecheck` | mypy (strict)                                 |
| `make test`      | pytest                                        |
| `make cov`       | pytest with coverage (fails under 90 %)       |

## Test-driven development

Write a failing test first, make it pass with the smallest change, then refactor.
Core code is covered by the 90 % line and branch gate (see ADR 0010).

## Commits

Use [Conventional Commits](https://www.conventionalcommits.org/), for example
`feat(core): add homography estimator` or `fix(config): reject negative fps`.

## Pull request flow

1. Branch from `main`.
2. Keep the change focused and run `make lint typecheck test` locally.
3. Open a PR; the `lint`, `typecheck` and `test` checks must pass.
4. Address review comments, then the owner merges.
