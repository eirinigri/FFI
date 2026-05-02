# Repository Guide

This repository is arranged for quick reviewer navigation.

- `thesis.pdf` and `thesis.tex` are the main deliverables.
- `figures/` contains the visual assets referenced in the thesis.
- `results/` contains the CSV/JSON outputs that support the thesis claims.
- `models/` contains the saved CatBoost and residual models used for prediction.
- `scripts/` contains the runnable experiment entry points.
- `src/` contains helper modules used by the scripts.
- `data/processed/` contains the feature tables used by the experiments.
- `data/splits/` contains the official dataset split folders required for feature extraction.

The repo root intentionally avoids virtual environments, CatBoost dump folders,
and LaTeX build noise.
