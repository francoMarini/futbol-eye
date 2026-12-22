.PHONY: setup lint format typecheck test cov e2e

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

# Needs Docker. Leaves the stack up; stop it with `docker compose down`.
e2e: export COMPOSE_FILE = docker-compose.yml:tests/e2e/compose.yml
e2e:
	docker compose up --detach --wait
	uv run pytest -m e2e tests/e2e -x -s
