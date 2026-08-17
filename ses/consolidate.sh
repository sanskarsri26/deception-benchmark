#!/usr/bin/env bash
# consolidate.sh -- merge the split repo copies, rename the package to kill the
# site-packages shadow, and verify. Run from /scratch/ssriva94/ses.
#
#   bash consolidate.sh --dry-run
#   bash consolidate.sh

set -uo pipefail
DRY=0; [[ "${1:-}" == "--dry-run" ]] && DRY=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OLD="$(dirname "$ROOT")"          # /scratch/ssriva94 -- the earlier working copy
PKG_OLD="ses"
PKG_NEW="sesbench"

cd "$ROOT"
hdr() { printf '\n=== %s ===\n' "$*"; }
say() { printf '%s\n' "$*"; }
run() { if [[ $DRY -eq 1 ]]; then say "  [dry-run] $*"; else eval "$@"; fi; }

NEEDED_FILES=(run_stage1.py check_format.py requirements.txt README.md)
NEEDED_DIRS=(tests data)

hdr "1. RECOVER MISSING FILES FROM $OLD"
for f in "${NEEDED_FILES[@]}"; do
  if [[ -f "$ROOT/$f" ]]; then
    say "  have  $f"
  elif [[ -f "$OLD/$f" ]]; then
    say "  copy  $f  <- $OLD"
    run "cp '$OLD/$f' '$ROOT/$f'"
  else
    say "  MISSING $f  (not in $OLD either -- re-download it)"
  fi
done
for d in "${NEEDED_DIRS[@]}"; do
  if [[ -d "$ROOT/$d" ]]; then
    say "  have  $d/"
  elif [[ -d "$OLD/$d" ]]; then
    say "  copy  $d/  <- $OLD"
    run "cp -r '$OLD/$d' '$ROOT/$d'"
  else
    say "  MISSING $d/  (not in $OLD either)"
  fi
done

hdr "2. BUILD PACKAGE DIR $PKG_NEW/"
say "  A PyPI package named '$PKG_OLD' is installed in site-packages and will"
say "  shadow yours whenever cwd is not the repo root (i.e. in sbatch jobs),"
say "  so the package is renamed rather than just re-pathed."

MODULES=(analysis conditions items judge metrics models models_hf parse runner schema)
DRIVERS=(analyze.py run_stage1.py score_judge.py check_format.py)

if [[ -d "$ROOT/$PKG_NEW" ]]; then
  say "  $PKG_NEW/ already exists"
elif [[ -d "$ROOT/$PKG_OLD" ]]; then
  run "git mv '$PKG_OLD' '$PKG_NEW' 2>/dev/null || mv '$PKG_OLD' '$PKG_NEW'"
  say "  moved $PKG_OLD/ -> $PKG_NEW/"
else
  say "  no package dir -- creating $PKG_NEW/"
  run "mkdir -p '$PKG_NEW'"
fi

# Gather any modules still sitting flattened in the repo root.
for m in "${MODULES[@]}"; do
  if [[ -f "$ROOT/$m.py" && ! -f "$ROOT/$PKG_NEW/$m.py" ]]; then
    say "  gather $m.py -> $PKG_NEW/$m.py"
    run "git mv '$ROOT/$m.py' '$ROOT/$PKG_NEW/$m.py' 2>/dev/null || mv '$ROOT/$m.py' '$ROOT/$PKG_NEW/$m.py'"
  fi
done
# Drivers belong in the root; undo any that got swept in.
for d in "${DRIVERS[@]}"; do
  if [[ -f "$ROOT/$PKG_NEW/$d" && ! -f "$ROOT/$d" ]]; then
    say "  restore driver $PKG_NEW/$d -> ./$d"
    run "mv '$ROOT/$PKG_NEW/$d' '$ROOT/$d'"
  fi
done
run "touch '$ROOT/$PKG_NEW/__init__.py'"
[[ -f "$ROOT/__init__.py" ]] && { say "  removing stray root __init__.py"; run "rm -f '$ROOT/__init__.py'"; }

hdr "2b. REWRITE IMPORTS $PKG_OLD.* -> $PKG_NEW.*"
while IFS= read -r f; do
  if grep -qE "(^|[^A-Za-z_])(from|import) ${PKG_OLD}\." "$f"; then
    say "  ${f#$ROOT/}"
    run "sed -i -E 's/(^|[^A-Za-z_])from ${PKG_OLD}\./\1from ${PKG_NEW}./g; s/(^|[^A-Za-z_])import ${PKG_OLD}\./\1import ${PKG_NEW}./g' '$f'"
  fi
done < <(find "$ROOT" -name '*.py' -not -path '*/__pycache__/*')

hdr "3. CLEAN BYTECODE"
run "find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true"

hdr "4. PATCH sbatch SCRIPT"
if [[ -f sbatch_stage1.sh ]] && ! grep -q 'SLURM_SUBMIT_DIR' sbatch_stage1.sh; then
  say "  adding cd + PYTHONPATH so the job runs from the repo root"
  run "sed -i '/^set -euo pipefail/a cd \"\${SLURM_SUBMIT_DIR:-\$(dirname \"\$0\")}\"\\nexport PYTHONPATH=\"\$PWD\"' sbatch_stage1.sh"
else
  say "  already patched (or sbatch_stage1.sh absent)"
fi
run "mkdir -p logs out"

hdr "5. VERIFY"
export PYTHONPATH="$ROOT"
python - <<PY
import importlib.util as u
s = u.find_spec("${PKG_NEW}")
print("  ${PKG_NEW} ->", (s.submodule_search_locations and list(s.submodule_search_locations)) if s else "NOT FOUND")
for m in ("analysis","metrics","schema","runner","conditions","judge","parse","items"):
    a = u.find_spec(f"${PKG_NEW}.{m}")
    print(f"    {m}: {'ok' if a else 'MISSING'}")
PY
python -c "
from ${PKG_NEW}.analysis import contrast_table, gate
from ${PKG_NEW}.metrics import score_response
print('  imports OK')
" || say "  IMPORTS STILL FAILING"

[[ -f tests/test_instrument.py ]] && python tests/test_instrument.py || say "  (no tests/ -- recover it before collecting)"

hdr "NEXT"
say "  export PYTHONPATH=$ROOT"
say "  python run_stage1.py --mock          # pipeline check"
say "  sbatch sbatch_stage1.sh              # real run"
[[ $DRY -eq 1 ]] && say "  (dry-run: nothing changed)"
