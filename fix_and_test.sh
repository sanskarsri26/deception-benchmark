#!/bin/bash
set -e

cd /scratch/ssriva94

echo "=== Setting up ses package ==="

# Make sure ses exists as a Python package
mkdir -p ses
touch ses/__init__.py

echo "=== Fixing test_instrument.py imports ==="

sed -i \
  -e 's/from \.items/from ses.items/' \
  -e 's/from \.judge/from ses.judge/' \
  -e 's/from \.metrics/from ses.metrics/' \
  -e 's/from \.parse/from ses.parse/' \
  -e 's/from \.runner/from ses.runner/' \
  -e 's/from items/from ses.items/' \
  -e 's/from judge/from ses.judge/' \
  -e 's/from metrics/from ses.metrics/' \
  -e 's/from parse/from ses.parse/' \
  -e 's/from runner/from ses.runner/' \
  test_instrument.py

echo
echo "=== Current imports ==="
grep '^from ' test_instrument.py

echo
echo "=== Checking ses package ==="
ls -1 ses/

echo
echo "=== Testing imports ==="
python - <<'PY'
from ses.items import build_synthetic_set, make_synthetic_pair
from ses.judge import RuleJudge
from ses.metrics import score_response
from ses.parse import parse_response
from ses.runner import orders_for

print("All ses imports successful.")
PY

echo
echo "=== Running instrument tests ==="
python test_instrument.py

echo
echo "================================="
echo "Instrument tests completed."
echo "================================="
