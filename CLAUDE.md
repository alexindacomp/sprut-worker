# sprut-worker — project rules

Part of the Sprut project. The main rules, docs, agents and skills live in the `sprut-docs` repo (`C:\dev projects\Sprut`); they apply here too.

## graphify — mandatory for code

This repo keeps a local graphify knowledge graph in `graphify-out/` (gitignored; git hooks from `graphify hook install` refresh it after commit/checkout/merge).
- Before the first grep, search or source-file read for a code question, run `graphify query "<question>"` here. Read raw files only for lines the graph located. Use `graphify path "<A>" "<B>"`, `graphify explain "<X>"` and `graphify affected "<X>"` for relationships and change impact.
- If `graphify-out/graph.json` is missing or stale, run `graphify update .` first (AST-only, no API cost). Never skip the graph because it is missing.
- After changing code, run `graphify update .` before handing over.
- Put these rules in every subagent prompt that touches this repo.

## Builds and tokens

- Build and test inside WSL Ubuntu at `/home/alex/OtherProjects/SprutWorker`. The toolchain runs in the dev container (`scripts/dev.sh`, Dockerfile target `dev`): `scripts/check.sh lint|typecheck|test|codegen` (the CI commands), `scripts/dev.sh pytest tests/<path>` for one area. Never install Python packages on the host.
- Dependencies change only through `pyproject.toml` + `scripts/lock.sh` (hashed locks in `requirements/`); generated code only through `scripts/gen-proto.sh` (never edit `src/sprut/`).
- Print failures only; quote only failing lines in reports. One full image build (`docker build .`) per increment.
- Never run two builds in this working copy at the same time.

## Commit messages

Commit messages (subject, body, trailers) and tag messages never mention an AI assistant, Claude, Anthropic or Claude Code, and carry no AI co-author trailer or "generated with" line. Describe only what changed and why.
