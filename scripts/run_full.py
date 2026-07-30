"""Run every available validated record."""

import sys

from deception_benchmark.cli import app

if __name__ == "__main__":
    app(args=["run", "--full", *sys.argv[1:]], prog_name="run_full.py")
