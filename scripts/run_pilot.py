"""Run the configured pilot."""

import sys

from deception_benchmark.cli import app

if __name__ == "__main__":
    app(args=["run", *sys.argv[1:]], prog_name="run_pilot.py")
