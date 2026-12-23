# CLAUDE.md — pg-retrieve-agent

The general agent service on top of pg-retrieve: the loop of model and tool calls,
conversation state, context rules, citations and an output guard, behind an
OpenAI-compatible API. Used by `pg-retrieve-chat` and by the evaluation.

- Spec: `docs/spec.md`. It is a draft; its section 14 lists the open points.
- The core is `../pg-retrieve` (its `docs/spec.md` 1.13, 4, 8.6 and 15 matter here).
- Corpus and institution specifics (prompts, collections, MCP servers, guard policy) are
  configuration from a deployment package (`pg-retrieve-delphi`, `pg-retrieve-mbi`).

Status: scaffold only. The service is not implemented.

## Rules

- **Spec first.** Update `docs/spec.md` before implementing a component. Ask when it is
  ambiguous instead of guessing.
- **This repository is public.** No host names, credentials, internal documents or corpus
  text, in tests and examples either.
- **Nothing site-specific in code.** Endpoints, model names and limits are configuration.
- **The core's public contract only:** MCP and the documented HTTP API, never its database
  or its Python modules.
- **Tokens.** The caller's token goes to the core, and to another server only when
  configured. Never to an external server, a log, a trace or the database.
- **External MCP servers** are a way out for content. Every one is named in the
  configuration, with an allow-list of tools and checked arguments (spec 5.2).
- **Rules in code, not in the prompt:** collection limits, rights, citations, context.
- **Keep it small.** Ask before adding a dependency.
- **Tests** are functional, with a scripted model and local MCP servers. No network.
  Quality is measured in the evaluation repository.

## Development

- Python ≥ 3.12 with `uv`; direnv (`.envrc`) syncs `.venv`. ruff, mypy (strict), pytest,
  pre-commit, commitizen; conventional commit messages.
- Checks: `uv run ruff check`, `uv run ruff format --check`, `uv run mypy`, `uv run pytest`.
- Releases: `scripts/release.sh [--dry-run] [patch|minor|major|<version>]` on a clean,
  pushed `main`. There is no container image yet.
