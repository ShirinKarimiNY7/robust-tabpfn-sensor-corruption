# Robust Tabular Foundation Models for Small Engineering Datasets with Sensor Corruption

Course project for Advanced Artificial Intelligence (Fall 2026).

## Goal
Study how well a tabular foundation model (TabPFN) holds up when sensor
measurements are corrupted (noise, missing values, spikes), compared with
Random Forest, gradient boosting and an MLP. Test a simple strategy that
flags suspicious values and adjusts prediction uncertainty.

## Status
Work in progress.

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
