.PHONY: run demo test lint install

run:
	uv run menage

demo:
	uv run menage demo

test:
	uv run pytest

lint:
	uv lock --check
	uv run ruff format --check .
	uv run ruff check .
	uv run ty check src

install:
	uv tool install --editable .
