"""Shared CLI for reproducible round-two runs in fresh directories."""

import argparse
import os
from pathlib import Path
import tempfile


def run_options(name: str, *, model=True, timing=False) -> argparse.Namespace:
    """Reserve a new output directory. Never write into an old experiment."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, help="new directory, defaults to a temporary one")
    if model:
        parser.add_argument("--model", type=Path, default=os.getenv("M20_MJCF"))
    if timing:
        parser.add_argument("--repeats", type=int, default=30, help="cold starts for timing only")
    args = parser.parse_args()
    if model and (not args.model or not args.model.is_file()):
        parser.error("provide --model or M20_MJCF pointing to an existing M20 MJCF")
    if timing and args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.output is None:
        args.output = Path(tempfile.mkdtemp(prefix=name + "-"))
    else:
        try:
            args.output.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error("choose a fresh output directory")
    print("Output", args.output, flush=True)
    return args
