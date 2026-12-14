# NeuralPrometheus

> **Hand-written model, not AI-generated.** The model in this repository is written by hand by the author, to learn how it works by building it. The tokenizer (`src/prometheus/tokenizer.py`), sampler (`src/prometheus/sampler.py`) and generator (`src/prometheus/generator.py`) were made with AI help: the author worked through the tokenizer algorithm and built the generator around the model, and an AI assistant wrote much of the tokenizer, the sampling code and the generation loop. Other AI assistance is limited to supporting parts: tests, some documentation (including parts of this README) and the parsers for Hugging Face's `config.json` (`src/prometheus/model_config.py`) and `tokenizer.json` (`src/prometheus/tokenizer_data.py`).

A Llama-style language model written in Python and PyTorch that runs the SmolLM2 models and reproduces Hugging Face's outputs. It is the sequel to [NeuralTitan](https://github.com/titanfrigel/NeuralTitan), a from-scratch C++/CUDA LLM stack.
