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

The author writes the code (model, tokenizer, weight loading, generation) by hand. Assistants do not write or rewrite it. They may explain, review and point out bugs, and they write tests and docs when asked. The exceptions are the file parsers `src/prometheus/model_config.py` and `src/prometheus/tokenizer_data.py`, written by an assistant at the author's request, and `src/prometheus/tokenizer.py`, `src/prometheus/sampler.py` and `src/prometheus/generator.py`, written with an assistant's help (the README says who did what). Any other exception needs the author's explicit request. The README states this at the top, listing every assistant-written part; keep it true.

Hand-written means built from tensor primitives. Code in `src/prometheus/` uses from `torch.nn` only `Module`, `Parameter` and `ModuleList`, never `torch.nn.functional`, another `torch.nn` member, torch's top-level layer functions (`torch.rms_norm`, `torch.layer_norm`, `torch.embedding`, `torch.dropout` and the like), `torch.ops` or `torch._C`, and never imports `transformers` or `tokenizers`. Tensor operations (`@`, `exp`, `rsqrt`, `softmax`, `cat`, indexing, `topk`, `multinomial`, ...) are allowed. `tests/test_handwritten.py` enforces this.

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
