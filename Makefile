LIMIT ?= 5
# Optional folder to process instead of the configured folders, e.g. make run DIRECTORY=~/Documents/wikipedia
DIRECTORY ?=
DIRECTORY_FLAG = $(if $(DIRECTORY),--directory $(DIRECTORY))
# Set RECURSIVE=1 to index the files in subfolders too, e.g. make run DIRECTORY=~/notes RECURSIVE=1
RECURSIVE ?=
RECURSIVE_FLAG = $(if $(RECURSIVE),--recursive)
# Optional label of make evals, the change that the runs try, e.g. make evals potion-chunk128 LABEL=new-chunker
LABEL ?=
LABEL_FLAG = $(if $(LABEL),--label $(LABEL))
# The run folder of make evals, e.g. make evals potion-chunk128. The word after evals is the run, not a target.
ifeq (evals,$(firstword $(MAKECMDGOALS)))
  RUN ?= $(word 2,$(MAKECMDGOALS))
  ifneq ($(word 2,$(MAKECMDGOALS)),)
    $(eval $(word 2,$(MAKECMDGOALS)):;@:)
  endif
endif

.DEFAULT_GOAL := help

.PHONY: help install uninstall run reindex search evals datasets report test lint format typecheck complexity check hooks

help: ## Show the available targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-11s %s\n", $$1, $$2}'

install: ## Install the ostra commands for your user
	uv tool install --editable --reinstall .

uninstall: ## Remove the installed ostra commands
	uv tool uninstall ostra

run: ## Index the configured files, or DIRECTORY when set. RECURSIVE=1 scans subfolders
	uv run ostra index $(DIRECTORY_FLAG) $(RECURSIVE_FLAG)

reindex: ## Embed every chunk again, or DIRECTORY when set
	uv run ostra index --reindex $(DIRECTORY_FLAG) $(RECURSIVE_FLAG)

search: ## Browse the chunks closest to QUERY and open their files, e.g. make search QUERY="solar system" LIMIT=3
	@test -n "$(QUERY)" || { echo 'Set QUERY, e.g. make search QUERY="solar system"'; exit 1; }
	uv run ostra search "$(QUERY)" --limit $(LIMIT)

evals: ## Run an eval run folder, e.g. make evals potion-chunk128 LABEL=new-chunker. Without a name, run every folder
	@runs="$(RUN)"; \
	test -n "$$runs" || runs=$$(ls evals/runs); \
	failed=""; \
	for run in $$runs; do \
		echo "== $$run"; \
		uv run python -m evals.runner $$run $(LABEL_FLAG) || failed="$$failed $$run"; \
	done; \
	uv run python -m evals.report; \
	test -z "$$failed" || { echo "Failed runs:$$failed"; exit 1; }

report: ## Put the newest result of every eval run in one table: evals/RESULTS.md, results.json and results.csv
	uv run python -m evals.report

datasets: ## Download the eval datasets that are not committed, such as multihop-rag-v1
	uv run python -m evals.download

test: ## Run the test suite
	uv run pytest

lint: ## Check the code with ruff
	uv run ruff check .

format: ## Format the code with ruff
	uv run ruff format .

typecheck: ## Check the types with mypy
	uv run mypy

complexity: ## Check the cognitive complexity of each function with complexipy
	uv run complexipy

check: ## Run the lint, format check, type check, complexity check and tests
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy
	uv run complexipy
	uv run pytest

hooks: ## Install the git hooks (checks on commit, tests on push)
	uv run pre-commit install --hook-type pre-commit --hook-type pre-push
