import argparse

from prometheus.generator import Generator

def main() -> None:
    parser = argparse.ArgumentParser(prog="prometheus")
    parser.add_argument("--path", required=True, help="Path to the model config.json, tokenizer.json and model.safetensors")
    parser.add_argument("--prompt", required=True, help="Prompt")
    args = parser.parse_args()

    generator = Generator(args.path)

    print(generator.generate(args.prompt))

if __name__ == "__main__":
    main()