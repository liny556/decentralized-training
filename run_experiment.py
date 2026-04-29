from dsgd_research.config import apply_overrides, load_config, parse_args
from dsgd_research.runner import run_experiment


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config = apply_overrides(config, args)
    output_dir = run_experiment(config)
    print(f"Saved outputs to {output_dir}")


if __name__ == "__main__":
    main()
