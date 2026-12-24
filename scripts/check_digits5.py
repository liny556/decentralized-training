"""Check the two local Digits-5 domains without loading data or downloading files."""

from __future__ import annotations

import argparse
from pathlib import Path

from dsgd_research.datasets import _digits5_search_roots, _preprocessed_domain_directory
from dsgd_research.utils import resolve_project_path


def domain_available(domain: str, root: Path) -> bool:
    # Prefer the same pickle release as the dataset loader when both formats exist.
    directory = _preprocessed_domain_directory(domain, root)
    if directory is not None:
        return (directory / "train.pkl").is_file() or any(
            (directory / "partitions").glob("train_part*.pkl")
        )
    return any(
        (base / domain / "train").is_dir() and (base / domain / "test").is_dir()
        for base in _digits5_search_roots(root)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default="./data")
    args = parser.parse_args()
    root = resolve_project_path(args.data_path)
    missing = [
        domain for domain in ("mnist_m", "synthdigits") if not domain_available(domain, root)
    ]
    if missing:
        raise SystemExit(f"Missing Digits-5 training or test data for {', '.join(missing)} under {root}")


if __name__ == "__main__":
    main()
