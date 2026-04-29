"""Research utilities for decentralized FL theory experiments."""

from .config import load_config
from .runner import run_experiment

__all__ = ["load_config", "run_experiment"]
