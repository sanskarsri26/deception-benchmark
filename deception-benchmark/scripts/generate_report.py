"""Compatibility wrapper for report generation."""

import sys

from deception_benchmark.cli import app

if __name__ == "__main__":
    app(args=["report", *sys.argv[1:]], prog_name="generate_report.py")
