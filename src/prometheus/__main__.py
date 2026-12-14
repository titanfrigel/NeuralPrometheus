import argparse

from prometheus.generator import Generator
from prometheus.sampler import Sampler

def main() -> None:
    parser = argparse.ArgumentParser(prog="prometheus")
    parser.add_argument("--path", required=True, help="Path to the model config.json, tokenizer.json and model.safetensors")
    parser.add_argument("--prompt", required=True, help="Prompt")
    parser.add_argument("--max-new-tokens", type=int, default=100, help="Maximum number of tokens to generate (default: %(default)s)")
    parser.add_argument("--temperature", type=float, default=0.8, help="0 always takes the most likely token, higher is more varied (default: %(default)s)")
    parser.add_argument("--top-k", type=int, default=50, help="Keep only the k most likely tokens (default: %(default)s)")
    parser.add_argument("--top-p", type=float, default=0.9, help="Keep the most likely tokens that add up to this probability, 1 to turn off (default: %(default)s)")
    parser.add_argument("--seed", type=int, help="Same seed, same text (default: random)")
    args = parser.parse_args()

    sampler = Sampler(args.temperature, args.top_k, args.top_p, args.seed)
    generator = Generator(args.path)

    print(generator.generate(args.prompt, sampler, args.max_new_tokens))

if __name__ == "__main__":
    main()