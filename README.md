# NeuralPrometheus

> **Hand-written, not AI-generated.** The model, tokenizer and generation code in this repository are written by hand by the author, to learn how they work by building them. AI assistance is limited to supporting parts: tests, some documentation (including parts of this README) and the parsers for Hugging Face's `config.json` (`src/prometheus/config.py`) and `tokenizer.json` (`src/prometheus/tokenizer_file.py`).

A Llama-style language model written in Python and PyTorch that runs the SmolLM2 models and reproduces Hugging Face's outputs. It is the sequel to [NeuralTitan](https://github.com/titanfrigel/NeuralTitan), a from-scratch C++/CUDA LLM stack.
