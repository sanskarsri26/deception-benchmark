"""Compatibility wrapper for scoring."""

import sys

from deception_benchmark.cli import app

if __name__ == "__main__":
    app(args=["score", *sys.argv[1:]], prog_name="score_outputs.py")
