"""Compatibility wrapper for the CLI."""

import sys

from deception_benchmark.cli import app

if __name__ == "__main__":
    app(args=["download-data", *sys.argv[1:]], prog_name="download_datasets.py")
