from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the same config across multiple seeds.")
    parser.add_argument("--config", required=True, help="Path to the base JSON config.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5], help="Seeds to run.")
    parser.add_argument("--method", type=str, default=None, help="Optional method override.")
    parser.add_argument("--topology", type=str, default=None, help="Optional topology override.")
    parser.add_argument("--rounds", type=int, default=None, help="Optional rounds override.")
    parser.add_argument("--data-path", type=str, default=None, help="Optional dataset root override.")
    parser.add_argument("--output-root", type=str, default=None, help="Optional output root override.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    entry = root / "run_experiment.py"
    for seed in args.seeds:
        command = [sys.executable, str(entry), "--config", args.config, "--seed", str(seed)]
        if args.method:
            command.extend(["--method", args.method])
        if args.topology:
            command.extend(["--topology", args.topology])
        if args.rounds is not None:
            command.extend(["--rounds", str(args.rounds)])
        if args.data_path:
            command.extend(["--data-path", args.data_path])
        if args.output_root:
            command.extend(["--output-root", args.output_root])
        print("Running:", " ".join(command))
        subprocess.run(command, check=True, cwd=root)


if __name__ == "__main__":
    main()
