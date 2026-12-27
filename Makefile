.PHONY: lint test test-data fetch run report demo

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run pyright

test:
	uv run pytest

test-data:
	uv run pytest -m data

fetch:
	uv run bikeshare-forecast fetch

run:
	uv run bikeshare-forecast run

report:
	uv run bikeshare-forecast report

demo:
	uv run bikeshare-forecast demo
