# NeuralPrometheus

> **Hand-written model, not AI-generated.** The model in this repository is written by hand by the author, to learn how it works by building it. The tokenizer (`src/prometheus/tokenizer.py`), sampler (`src/prometheus/sampler.py`) and generator (`src/prometheus/generator.py`) were made with AI help: the author worked through the tokenizer algorithm and built the generator around the model, and an AI assistant wrote much of the tokenizer, the sampling code and the generation loop. Other AI assistance is limited to supporting parts: tests, some documentation (including parts of this README) and the parsers for Hugging Face's `config.json` (`src/prometheus/model_config.py`) and `tokenizer.json` (`src/prometheus/tokenizer_data.py`).

## Results

SmolLM2-135M in float32 on a laptop CPU (Intel i7-11800H), compared with Hugging Face `transformers` 5.24.1:

| Check | Result |
| --- | --- |
| Logit difference | at most 1.4e-4, 6.4e-6 on average (the logits reach about 44) |
| Most likely next token | the same at all 1,279 positions of 4 texts (prose, code, French, Markdown) |
| Generated text, always taking the most likely token | identical on 5 of 5 prompts, 50 new tokens each |
| Speed | 13.5 tokens per second over 100 new tokens, without a KV cache (Hugging Face: 14.5 without its cache, 28.4 with it) |
| Automated tests | 170 pass: config parsing (43), tokenizer file parsing (36), sampler against `transformers` (55), hand-written rule (36) |

The automated tests run with `uv run pytest`, and in CI on every push to `main` and every pull request. The other rows were measured separately on 2026-12-28 and are not part of the test suite.

## About

A Llama-style language model written in Python and PyTorch that runs the SmolLM2 models and reproduces Hugging Face's outputs. It is the sequel to [NeuralTitan](https://github.com/titanfrigel/NeuralTitan), a from-scratch C++/CUDA LLM stack.

## Next step

A KV cache: keep the keys and values of past tokens, so that each new token no longer recomputes the whole text.

## License

[MIT](LICENSE)
