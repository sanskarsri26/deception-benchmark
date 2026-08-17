"""Compatibility wrapper for local dataset validation."""

import sys

from deception_benchmark.cli import app

if __name__ == "__main__":
    app(args=["validate-data", *sys.argv[1:]], prog_name="validate_datasets.py")
