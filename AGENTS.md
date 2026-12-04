# NeuralPrometheus

A hand-written Llama-style model in Python and PyTorch that runs SmolLM2 and reproduces Hugging Face's outputs. This file is the project memory for coding assistants.

## Project setup

<!-- senior-standards:setup v1 -->
- Goal: Hand-written Llama-style inference in Python/PyTorch that runs SmolLM2 and matches Hugging Face's outputs, built by the author to learn how the model works.
- Docs: basic
- Tests: standard
- Public repository: yes
- Maintained over time: no
- Versioned releases: no
- Overrides: no ADRs, CONTRIBUTING.md, linters or GitHub settings unless the author asks (author's choice: keep the process minimal)
- Recorded: 2026-11-30

## The rule

The author writes the code (model, tokenizer, weight loading, generation) by hand. Assistants do not write or rewrite it. They may explain, review and point out bugs, and they write tests and docs when asked. The exception is `src/prometheus/config.py`, written by an assistant at the author's request. Any other exception needs the author's explicit request. The README states this at the top, listing every assistant-written part; keep it true.

## Stack

- Python 3.15 and uv (`.python-version`, `uv.lock` committed). The project is an installable package built with `uv_build`: `uv sync` installs `src/prometheus` into `.venv` in editable mode, so `import prometheus` works in scripts and tests.
- `torch` 2.15: the CUDA 13.2 build on Windows, the CPU build on Linux, selected per platform in `pyproject.toml`.
- Development only: `transformers` (the parity reference) and `pytest`.

## Commands

- `uv sync`: create or update the environment.
- `uv run python -m prometheus`: run the package's `__main__.py`.
- `uv run pytest`: run the tests. Tests marked `slow` need SmolLM2 files in `models/`.

## Layout

- `src/prometheus/`: the author's hand-written code, one package.
- `tests/`: tests, written by the assistant against `transformers`.
- `models/`, `runs/`: downloaded model files and outputs. Git-ignored; never commit them.

## Conventions

- Conventional Commits, English everywhere.
- Never load weights with pickle (`torch.load`); use safetensors.
