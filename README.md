# Robust Tabular Foundation Models for Small Engineering Datasets with Sensor Corruption

Course project for Advanced Artificial Intelligence (Fall 2026).

## Goal
Study how well a tabular foundation model (TabPFN) holds up when sensor
measurements are corrupted (noise, missing values, spikes), compared with
Random Forest, gradient boosting and an MLP. Test a simple strategy that
flags suspicious values and adjusts prediction uncertainty.

## Status
Clean baselines done. Corruption experiments in progress.

## Notebooks
- `01_baselines.ipynb`
  - Top cells: first exploration on Concrete only (single 5-fold split),
    including the unshuffled-CV pitfall (MAE 8.14 vs 3.42). Kept as a record, not final results.
  - Last cell: final clean baselines, 3 datasets, 5x2 repeated CV, GPU.
    Output saved to `results_clean.csv`.

## Plan
- Datasets: Concrete Compressive Strength, Energy Efficiency, Airfoil Self-Noise (UCI)
- Models: Random Forest, gradient boosting, MLP, TabPFN (pinned release)
- Corruptions: Gaussian noise, missing values, spikes (levels fixed before running experiments)
- Metrics: MAE, degradation under corruption, calibration (interval coverage), runtime
- Evaluation: repeated cross-validation without data leakage

## How to run
1. Open `01_baselines.ipynb` in Google Colab.
2. Runtime > Change runtime type > select a GPU.
3. Run the last two cells (package install, then the main cell). It takes about 1 minute on a GPU.
4. The main cell downloads the three UCI datasets, runs all four models and writes `results_clean.csv`.

## Reproducibility
- Environment: Google Colab, Python 3.13, GPU runtime
- Packages: tabpfn 10.0.0, scikit-learn 1.6.1, ucimlrepo 0.0.7, pandas 2.2.3, numpy 2.4.6, torch 2.14.1+cu130
- TabPFN is pinned to the v2 weights (`ModelVersion.V2`)
- Seeds: `RepeatedKFold(n_splits=5, n_repeats=2, random_state=0)`; all models use `random_state=0`
- Data: UCI Concrete (id 165), Energy Efficiency (id 242, target Y1), Airfoil Self-Noise (id 291), all CC BY 4.0
- Baselines are untuned defaults; equal tuning for all models is planned
- Energy Efficiency is simulated (Ecotect), not real sensor data
- Small numerical differences across runs or hardware are possible

## Reproducibility
TODO: Python version, package versions, TabPFN release, random seeds.# robust-tabpfn-sensor-corruption
