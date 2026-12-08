import argparse

def main() -> None:
    parser = argparse.ArgumentParser(prog="prometheus")
    parser.add_argument("--config", required=True, help="Path to the model config.json file")
    args = parser.parse_args()
    print(args.config)

if __name__ == "__main__":
    main()