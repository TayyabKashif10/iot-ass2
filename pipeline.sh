#!/usr/bin/env bash
# Full pipeline (Git Bash). Runs everything from scratch, ~30 min on a 16-thread laptop.
set -e
cd "$(dirname "$0")"
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8
W="--workers 6"
$PY -u src/run_experiments.py $W --policies nearest                 # 1. baseline first
$PY -u src/generate_training_data.py                                 # 2. ML training data (round 1)
$PY -u src/train_predictor.py                                        #    -> round-1 model
$PY -u src/generate_training_data.py --round 2                       # 3. feedback round
$PY -u src/train_predictor.py                                        #    -> final model
$PY -u src/run_experiments.py $W --policies least_loaded round_robin proposed proposed_no_ml \
      proposed_no_split proposed_no_mobility proposed_round1        # 4. all other policies
$PY -u src/demo.py > results/demo_output.txt                         # 5. demo trace
$PY -u src/analyze.py                                                # 6. tables + figures
