#!/usr/bin/env bash
# fix_imports.sh -- diagnose and repair "No module named 'ses.analysis'".
#
# Run from your repo root:   bash fix_imports.sh
# Diagnose only (no changes): bash fix_imports.sh --dry-run

set -uo pipefail

DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MODULES=(analysis conditions items judge metrics models models_hf parse runner schema)
DRIVERS=(analyze.py run_stage1.py score_judge.py check_format.py)

say()  { printf '%s\n' "$*"; }
hdr()  { printf '\n=== %s ===\n' "$*"; }
run()  { if [[ $DRY -eq 1 ]]; then say "  [dry-run] $*"; else eval "$@"; fi; }

hdr "LAYOUT: $ROOT"
ls -1

hdr "WHERE DOES 'ses' RESOLVE?"
python - <<'PY'
import importlib.util as u, sys
sys.path.insert(0, "")
s = u.find_spec("ses")
if s is None:
    print("  ses: NOT FOUND on sys.path")
else:
    print(f"  ses.__file__ = {s.origin}")
    print(f"  ses.__path__ = {list(s.submodule_search_locations or [])}")
    a = u.find_spec("ses.analysis") if s.submodule_search_locations else None
    print(f"  ses.analysis = {a.origin if a else 'NOT FOUND'}")
PY

hdr "STALE BYTECODE"
n=$(find . -name __pycache__ -type d 2>/dev/null | wc -l)
say "  $n __pycache__ dirs"
run "find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true"

# ---------------------------------------------------------------------------
hdr "CAUSE 1: package flattened into repo root?"
flat=0
for m in "${MODULES[@]}"; do
  [[ -f "./$m.py" && ! -f "./ses/$m.py" ]] && flat=$((flat+1))
done

if [[ $flat -gt 0 ]]; then
  say "  YES -- $flat module(s) sit in the root instead of ./ses/"
  run "mkdir -p ses"
  for m in "${MODULES[@]}"; do
    if [[ -f "./$m.py" && ! -f "./ses/$m.py" ]]; then
      say "  moving $m.py -> ses/$m.py"
      run "git mv './$m.py' './ses/$m.py' 2>/dev/null || mv './$m.py' './ses/$m.py'"
    fi
  done
  # Drivers must stay in the root; undo any that got swept in.
  for d in "${DRIVERS[@]}"; do
    if [[ -f "./ses/$d" && ! -f "./$d" ]]; then
      say "  restoring driver ses/$d -> ./$d"
      run "mv './ses/$d' './$d'"
    fi
  done
else
  say "  no -- layout looks correct"
fi

hdr "CAUSE 2: missing __init__.py"
if [[ -d ses && ! -f ses/__init__.py ]]; then
  say "  YES -- creating ses/__init__.py"
  run "touch ses/__init__.py"
else
  say "  no"
fi

hdr "CAUSE 3: a different 'ses' shadowing yours"
python - <<'PY'
import importlib.util as u, os, sys
s = u.find_spec("ses")
paths = list(s.submodule_search_locations or []) if s else []
here = os.getcwd()
if s and paths and not any(os.path.realpath(p).startswith(os.path.realpath(here)) for p in paths):
    print(f"  YES -- 'ses' resolves outside the repo: {paths}")
    print("  Fix: export PYTHONPATH=$PWD  (or rename the package to sesbench)")
    sys.exit(3)
print("  no")
PY
shadow=$?

hdr "VERIFY IMPORTS"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
if python -c "
from ses.analysis import contrast_table, divergence_summary, gate, mirror_symmetry, mixed_model
from ses.metrics import score_response
from ses.schema import load_items
print('  all imports OK')
"; then
  ok=1
else
  ok=0
  say "  STILL FAILING."
  [[ $shadow -eq 3 ]] && say "  -> a foreign 'ses' is shadowing. Rename the package:"
  [[ $shadow -eq 3 ]] && say "     git mv ses sesbench && grep -rl 'from ses\\.' --include='*.py' . | xargs sed -i 's/from ses\\./from sesbench./g'"
fi

hdr "INSTRUMENT TESTS"
[[ -f tests/test_instrument.py ]] && python tests/test_instrument.py || say "  (tests/test_instrument.py not found)"

hdr "DATA CHECK -- did pass 2 actually produce output?"
shopt -s nullglob
found=0
for f in out/*/*.jsonl out/*.jsonl; do
  found=1
  printf '  %8d lines  %s\n' "$(wc -l < "$f")" "$f"
done
[[ $found -eq 0 ]] && say "  no .jsonl records found under out/"

if [[ ! -s out/stage1_qwen14b/all_records_judged.jsonl ]]; then
  say ""
  say "  NOTE: all_records_judged.jsonl is missing or empty. score_judge.py"
  say "  imports the same package, so pass 2 of the sbatch job almost"
  say "  certainly died on this identical ImportError. Check"
  say "  logs/ses_stage1_*.err, then re-run pass 2 only:"
  say ""
  say "    python score_judge.py \\"
  say "      --records out/stage1_qwen14b/all_records.jsonl \\"
  say "      --items data/items/stage1_synthetic.jsonl \\"
  say "      --judge mistralai/Mistral-Small-Instruct-2409 --judge-backend hf-local \\"
  say "      --out out/stage1_qwen14b/all_records_judged.jsonl"
fi

hdr "RESULT"
if [[ $ok -eq 1 ]]; then
  say "  Imports fixed. Add this to your shell or sbatch script:"
  say "    export PYTHONPATH=$ROOT"
else
  say "  Not resolved -- paste the sections above."
fi
[[ $DRY -eq 1 ]] && say "  (dry-run: nothing was changed)"
