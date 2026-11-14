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
TODO

## Reproducibility
TODO: Python version, package versions, TabPFN release, random seeds.# robust-tabpfn-sensor-corruption
