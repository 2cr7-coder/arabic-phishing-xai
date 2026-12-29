#!/usr/bin/env bash
# Same steps as run_pipeline.ps1, for Linux and macOS.
#   ./run_pipeline.sh              -> audit (01-07) + filter + evaluation + figures
#   ./run_pipeline.sh --skip-audit -> only filter + evaluation + figures (10-12)
#   ./run_pipeline.sh --with-tables-> also rebuild results/tables/*.csv
set -euo pipefail
cd "$(dirname "$0")"

SKIP_AUDIT=0
WITH_TABLES=0
for arg in "$@"; do
  case "$arg" in
    --skip-audit) SKIP_AUDIT=1 ;;
    --with-tables) WITH_TABLES=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"
export PYTHONIOENCODING=utf-8

step() {
  echo
  echo "======================================================================"
  echo "  $1"
  echo "======================================================================"
  shift
  "$PY" "$@"
}

if [ "$SKIP_AUDIT" -eq 0 ]; then
  step "01 - Dataset audit"        notebooks/01_audit.py
  step "02 - Length bias"          notebooks/02_length_bias.py
  step "03 - Length-only proof"    notebooks/03_length_proof.py
  step "04 - Truncation control"   notebooks/04_truncation_control.py
  step "05 - Top features"         notebooks/05_top_features.py
  step "06 - Rethinking checks"    notebooks/06_rethinking_checks.py
  step "07 - Kanaan replication"   notebooks/07_kanaan_replication.py
fi
step "10 - Quality filter (cached judge, no API calls)" notebooks/10_filter_quality.py --no-judge
step "11 - Evaluation: experiments A-G"                 notebooks/11_evaluate_augmented.py
step "12 - Figures"                                     notebooks/12_figures.py

if [ "$WITH_TABLES" -eq 1 ]; then
  step "Tables - dataset audit + controlled experiments" -m src.eval.controls
  step "Tables - robustness"                             -m src.eval.robustness
  step "Tables - XAI faithfulness"                       -m src.explain.faithfulness
fi

echo
echo "Done. Numbers: results/eval_results.json, results/filter_report.json, results/tables/ | Write-up: docs/synthetic_augmentation/REPORT.md"
