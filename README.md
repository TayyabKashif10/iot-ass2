# CS335 Assignment 2: Latency-aware fog scheduling

Start here: [docs/00_README.md](docs/00_README.md). It has the headline result (68.2 % average latency reduction vs the nearest-node baseline), the document index and the commands to reproduce.

- `src/`: Python implementation (simulator, baseline, proposed scheduler, ML predictor, experiments, analysis)
- `docs/`: report-ready documentation with figures
- `results/`: experiment outputs (`summary.md`, `runs.csv`, per-request logs in `raw/`)
- `data/`, `models/`: ML training data and trained XGBoost models
- `pipeline.sh`: runs everything from scratch

**Assignment 3 (latency-aware task migration):** an extension module in `src/migration/`, with its own docs in [docs/migration/00_README.md](docs/migration/00_README.md). `pipeline_migration.sh` runs it (it needs the A2 model in `models/`).
