#!/usr/bin/env bash
# task migration module, runs everything for it. needs the XGBoost wait model (models/wait_xgb.json),
# so run pipeline.sh first if starting from zero. about 25 min on 6 workers (git bash)
set -e
cd "$(dirname "$0")"
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8
W="--workers 6"
$PY -u src/migration/check_migration.py                                   # 0. sanity checks
$PY -u src/migration/run_migration_experiments.py $W                      # 1. all scenarios x approaches
$PY -u src/migration/run_migration_experiments.py $W --approaches proposed \
      --scenarios mixed --dt 10 50 100 200                                # 2. monitoring period sweep
$PY -u src/migration/demo_migration.py > results/migration/demo_output.txt   # 3. demo output + gantt
$PY -u src/migration/analyze_migration.py                                 # 4. tables and figures
