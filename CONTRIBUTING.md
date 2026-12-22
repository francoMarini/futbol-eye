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
| `make docker`    | build the image as the local tag `dev`        |
| `make e2e`       | start the compose stack and test it           |

The last two need Docker. `make e2e` tests the image that is already built, so run both to test your
changes. It leaves the stack up: before you run it again, remove the stack and its volumes, which
also deletes the downloaded models.

```bash
make docker e2e
docker compose down -v
```

The smoke test of the static demo page (`space/`) needs a browser and is not part of `make test`:

```bash
uv run --group space playwright install chromium
uv run --group space pytest -m space tests/space
```

To use an installed Chrome, skip the first command and set `FUTBOL_EYE_SPACE_CHANNEL=chrome`.

## Test-driven development

Write a failing test first, make it pass with the smallest change, then refactor.
Core code is covered by the 90 % line and branch gate (see ADR 0010).

## Commits

Use [Conventional Commits](https://www.conventionalcommits.org/), for example
`feat(core): add homography estimator` or `fix(config): reject negative fps`.

## Pull request flow

1. Branch from `main`.
2. Keep the change focused and run `make lint typecheck test` locally.
3. Open a PR; all the checks must pass: `lint`, `typecheck`, `test`, `test-py313`, `space`,
   `docker`, `integration` and `e2e`.
4. Address review comments, then the owner merges.
