.PHONY: setup lint format typecheck test cov docker e2e

setup:
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy

test:
	uv run pytest

cov:
	uv run pytest --cov --cov-report=term-missing

# The image tag for `docker` and `e2e`: one that is never published, so the tests cannot pull a
# published image instead of testing this tree. It wins over IMAGE_TAG in .env; the environment
# (CI) and the command line win over it.
docker e2e: export IMAGE_TAG ?= dev

# Needs Docker, like e2e.
docker:
	docker compose build

# Tests the image that `make docker` built. Leaves the stack up; `docker compose down -v` stops it
# and deletes its volumes.
e2e: export COMPOSE_FILE = docker-compose.yml:tests/e2e/compose.yml
e2e:
	docker compose up --detach --wait
	uv run pytest -m e2e tests/e2e -x -s
