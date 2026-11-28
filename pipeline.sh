#!/usr/bin/env bash
# runs everything from scratch, takes like 30 min on my laptop (git bash)
set -e
cd "$(dirname "$0")"
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8
W="--workers 6"
$PY -u src/run_experiments.py $W --policies nearest                 # 1. baseline first
$PY -u src/generate_training_data.py                                 # 2. training data, round 1
$PY -u src/train_predictor.py                                        #    round 1 model
$PY -u src/generate_training_data.py --round 2                       # 3. round 2 feedback
$PY -u src/train_predictor.py                                        #    final model
$PY -u src/run_experiments.py $W --policies least_loaded round_robin proposed proposed_no_ml \
      proposed_no_split proposed_no_mobility proposed_round1        # 4. rest of the policies
$PY -u src/demo.py > results/demo_output.txt                         # 5. demo output
$PY -u src/analyze.py                                                # 6. tables and figures
