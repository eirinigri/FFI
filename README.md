# Personality Detection from Speech

This repository is the reviewer-facing package for a bachelor's thesis on
audio-only apparent personality prediction on the ChaLearn First Impressions V2
benchmark. The project uses `openSMILE` eGeMAPSv02 acoustic features, CatBoost
regression, and split conformal prediction to study trait predictability,
uncertainty, and failure modes from short speech clips.

## Thesis at a glance

- Thesis PDF: [thesis.pdf](/Users/pswmi64/Desktop/kaf10/FFI/thesis.pdf)
- Thesis source: [thesis.tex](/Users/pswmi64/Desktop/kaf10/FFI/thesis.tex)
- Main figures: [figures/](/Users/pswmi64/Desktop/kaf10/FFI/figures)
- Main results tables: [results/main_models/](/Users/pswmi64/Desktop/kaf10/FFI/results/main_models)
- Robustness checks: [results/robustness/](/Users/pswmi64/Desktop/kaf10/FFI/results/robustness)
- Trained models: [models/final_catboost/](/Users/pswmi64/Desktop/kaf10/FFI/models/final_catboost)

## Main findings

This repository implements three result tracks to identify and control for same-video data leakage:
1. **Official Split (clip-level):** Audio-only CatBoost reaches trait-wise test CCC values of `0.328-0.501`, with a macro CCC of `0.448`.
2. **Video-Disjoint Split (leakage-controlled):** Re-partitioning the dataset to prevent clips from the same YouTube video from crossing splits lowers performance to a macro validation CCC of `0.360` (test CCC `0.366`). This drop confirms official-split optimism due to same-video context leakage, while demonstrating that a meaningful speech-only signal survives.
3. **Purged Official Split (leakage-free, comparable to prior work):** The official 2,000-clip test set is kept unchanged and every training/validation clip from a test video is removed (3,114 / 1,052 / 2,000 clips; all 3,060 videos still used). Macro CCC is `0.372` (95% video-cluster CI `[0.344, 0.400]`; 5 seeds `0.374 ± 0.002`), 1-MAE `0.895`. Same-size random subsets that keep the leak reach `0.393-0.405`, so leakage itself costs about `0.025` macro CCC. Outputs: `results/purged_official_split/`; split: `data/manifests/purged_official_manifest.csv`.

Other key findings under the video-disjoint split:
- **Uncertainty Quantification:** Constant-width split conformal prediction achieves an average coverage of `0.901` at a mean width of `0.422` on the dedicated `cp-calibration` split, while the adaptive virtual-ensemble variant achieves `0.895` coverage but pays a large width penalty (`0.571` average width).
- **Multitask Prediction:** Unlike the official split, simple joint multitask CatBoost yields a small macro CCC gain (`0.378` vs. `0.366` single-task) by leveraging the correlated label structure, while the multitask MLP remains weak (`0.140` macro CCC).
- **Failure Modes:** The model remains strongest on moderate labels and degrades at rare low/high extremes.

## Repository map

```text
FFI/
  README.md
  thesis.pdf
  thesis.tex
  references.bib
  requirements.txt
  scripts/              Runnable entry points
  src/                  Helper modules
  data/
    processed/          Feature tables used by the experiments
    splits/             training / validation / testing dataset folders
    manifests/          Clip-to-split assignments (video-disjoint, purged official)
  figures/
    conceptual/         External conceptual figures used in the thesis
    dataset_challenges/ Dataset-level diagnostics
    model_results/      Thesis-ready result figures
  results/
    main_models/        Main CatBoost metrics and summary tables
    tabular_baselines/  CatBoost vs XGBoost comparison outputs
    multitask/          Multitask baseline outputs
    robustness/         Bootstrap and disjoint-conformal checks
    purged_official_split/  Leakage-free results on the official test set
  models/
    final_catboost/     Final CatBoost models and conformal configs
    residual_models/    Residual uncertainty models
    archived_runs/      Non-reviewer-facing training dumps / old run artifacts
  docs/                 Repo guide, notes, overview slides
```

## What to look at first

1. [thesis.pdf](/Users/pswmi64/Desktop/kaf10/FFI/thesis.pdf)
2. [results/main_models/training_results.csv](/Users/pswmi64/Desktop/kaf10/FFI/results/main_models/training_results.csv)
3. [results/robustness/model_ci_summary.csv](/Users/pswmi64/Desktop/kaf10/FFI/results/robustness/model_ci_summary.csv)
4. [results/robustness/error_by_label_band.csv](/Users/pswmi64/Desktop/kaf10/FFI/results/robustness/error_by_label_band.csv)
5. [figures/model_results/](/Users/pswmi64/Desktop/kaf10/FFI/figures/model_results)

For a compact orientation to the layout:
- [docs/repo_guide.md](/Users/pswmi64/Desktop/kaf10/FFI/docs/repo_guide.md)
- [docs/experiment_index.md](/Users/pswmi64/Desktop/kaf10/FFI/docs/experiment_index.md)

## Reproduce the main pipeline

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Extract features from the official splits:

```bash
python scripts/extract_features.py \
  --data_dir data/splits \
  --output data/processed/features.csv
```

Train the main CatBoost pipeline:

```bash
python scripts/train_catboost.py \
  --features data/processed/features.csv \
  --model_dir models/final_catboost \
  --residual_dir models/residual_models \
  --results_dir results/main_models \
  --plots_dir figures/model_results
```

Generate dataset challenge figures:

```bash
python scripts/dataset_challenges.py \
  --input data/processed/features.csv \
  --output_dir figures/dataset_challenges
```

Run the robustness checks:

```bash
python scripts/robustness_checks.py \
  --features data/processed/features.csv \
  --model_dir models/final_catboost \
  --output_dir results/robustness
```

Run the purged official split evaluation (writes `data/manifests/purged_official_manifest.csv` and `results/purged_official_split/`):

```bash
python scripts/purged_official_split.py
```

Predict on one clip:

```bash
python scripts/predict.py \
  data/splits/testing/b8GPFr11adA.003.wav \
  --model_dir models/final_catboost \
  --residual_dir models/residual_models \
  --method adaptive
```

## Notes on data and artifacts

- This repo is optimized for reviewer browsing, not for preserving every raw
  working artifact in the root directory.
- Local virtual environments, CatBoost training dumps, LaTeX aux files, and
  unrelated personal media have been moved out of the main view or archived.
- `models/archived_runs/` contains old run-specific artifacts that are not
  needed to understand the thesis claims.
- The official `training`, `validation`, and `testing` media folders are kept
  under [data/splits/](/Users/pswmi64/Desktop/kaf10/FFI/data/splits) because
  feature extraction depends on them.
