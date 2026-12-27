# Experimental protocol

Draft v1, 2026-11-14.

**Frozen** items do not change after the first run that uses them. **Open** items are decided and committed before the experiment that needs them; the commit date is the record. Anything changed later is reported as exploratory.

## 1. Question and hypothesis

How much accuracy does TabPFN lose when sensor readings are corrupted, compared with Random Forest, gradient boosting and an MLP, and can flagging suspicious readings win it back?

**H1 (frozen before the spike and censoring runs).** On detectable faults (spikes, censoring), masking suspected cells as missing lowers TabPFN's mean MAE by at least 10% compared with passing the corrupted values unchanged, on the same corrupted test set. It is evaluated separately per fault and per dataset, with MAE averaged over the fault's three severity levels. H1 counts as supported for a fault only if this holds on all three datasets and masking has the lower MAE in at least 8 of 10 folds on each. Otherwise it is reported as not supported. The oracle mask is reported as an upper bound and is not part of H1.

H1 was first written for all faults. It was narrowed to detectable faults after the noise and missing-value runs and before any spike or censoring run.

## 2. Data (frozen)

Three UCI datasets, all CC BY 4.0:

| Dataset | UCI id | Size | Target |
|---|---|---|---|
| Concrete Compressive Strength | 165 | 1030 × 8 | compressive strength (MPa) |
| Energy Efficiency | 242 | 768 × 8 | Y1, heating load (simulated in Ecotect, not real sensor data) |
| Airfoil Self-Noise | 291 | 1503 × 5 | sound pressure level |

No feature engineering. Targets are never corrupted.

## 3. Models

- Random Forest, HistGradientBoosting, MLP (standardised inputs, `TransformedTargetRegressor`), TabPFN v2 pinned with `ModelVersion.V2`. **Frozen.**
- Baselines fill missing values with the training median, fitted on the training fold. **Frozen.**
- Reference: predict the training mean (`DummyRegressor`). Every MAE table shows it. **Frozen.**
- **Tuning (scenario A frozen and run in 03_tuned.ipynb; scenario B open).** Each baseline gets a random search of 30 trials with an inner 3-fold CV inside the training fold, with the same search space in every run. TabPFN uses its defaults, since needing no tuning is part of its design; this is an asymmetry and is stated in the report.
  - Scenario A: hyperparameters are chosen once per outer fold on the clean training fold and reused for every corruption condition.
  - Scenario B: hyperparameters are chosen on the corrupted training fold, so no clean data is used anywhere. The B tuning budget is open: tuning at every level would take about 23 hours on Colab, so a cheaper design (fewer trials or one tuning level per fault) is fixed here before any B run.

## 4. Evaluation (frozen)

- Outer split: `RepeatedKFold(n_splits=5, n_repeats=2, random_state=0)`, giving 10 folds. All models see the same folds and the same corrupted data.
- Primary metric: absolute MAE on the test fold.
- Secondary: relative degradation `100 * (MAE_corrupt / MAE_clean - 1)` per fold, and the MAE of the predict-the-mean reference. Relative degradation penalises models with a low clean MAE, so absolute MAE is shown first.
- Later: prediction-interval coverage (target 90%), mean interval width, runtime.
- Statistics: paired differences per fold; report the mean difference, a paired bootstrap 95% CI over folds (10,000 resamples) and win counts (x of 10). Folds share training data, so the intervals are approximate.

## 5. Scenarios

- **A (run for noise and missing).** Train on clean data, corrupt only the test features.
- **B (open, frozen before it runs).** Corrupt both training and test features with the same fault and level, using independent random draws.

## 6. Faults and levels (frozen)

Let σ_j be the standard deviation of feature j on the clean training fold.

| Fault | Definition | Levels |
|---|---|---|
| Noise (run) | add N(0, (level · σ_j)²) to every cell | 0.05, 0.1, 0.2, 0.5 |
| Missing, MCAR (run) | set a random fraction of cells to NaN | 10%, 20%, 30%, 50% |
| Censoring | clip each feature to the [p, 100 − p] percentiles of the training fold | p = 5, 10, 20 |
| Drift | add a constant offset level · σ_j with a random sign per feature (a sensor bias; rows have no time order) | 0.25, 0.5, 1.0 |
| Spikes | pick a fraction of cells and add ±k · σ_j with k uniform in [5, 10] and a random sign | 1%, 2%, 5% of cells |

Seeding: `np.random.default_rng([dataset_index, fold, fault_index, level_index])`, where `fault_index` is the position in the `FAULTS` dictionary. New faults are appended after noise and missing, in the order censoring, drift, spikes, so the results already produced do not change.

## 7. Strategy and ablation (frozen 2026-12-27, before the first mask run)

Run in `04_faults_and_masking.ipynb`, scenario A only, with the baseline hyperparameters from `best_params.json` (no retuning).

1. **Detector.** Fitted per outer fold on the clean training features only; labels and test folds are never used. For each feature j: median m_j and scale s_j = 1.4826 · MAD_j (if zero: IQR / 1.349, then the standard deviation). Score z = |x − m_j| / s_j. Threshold t_j = max(3.5, 99th percentile of z on the training fold), so at most about 1% of clean training values of a feature would be flagged. A cell is flagged if z > t_j or if it lies outside the training range widened by 10% on each side.
2. **Masking.** Flagged cells are set to NaN. TabPFN reads NaN natively; the baselines fill them with the training median (their frozen imputer).
3. **Variants.** raw (corrupted values unchanged), mask (detector), oracle mask (exactly the corrupted cells; an upper bound, not part of H1). No oracle for drift, because drift changes every cell. The clean test fold is also run with the detector, to measure the cost of false flags.
4. **Detection quality** per condition: precision, recall and false-flag rate against the truly corrupted cells.
5. **H1 test** exactly as in section 1, on spikes and censoring: TabPFN MAE averaged over the three levels, reduction = 100 · (1 − MAE_mask / MAE_raw), paired bootstrap 95% CI over folds, and mask wins out of 10.

Decided before the first run (changes to the draft):
- Calibration (split conformal) and its variants are not run in this project; they are future work.
- Scenario B is not run; future work.
- The missing-value indicator for the baselines is dropped: training folds are clean, so the indicator would be constant in training and carry no information.
- Censoring is expected to be hard to detect, because clipped values stay inside the normal range. H1 for censoring is still tested as frozen.

## 8. Reproducibility

Google Colab, Python 3.13, GPU runtime; package versions are listed in the README. All results are written by the notebooks to CSV files and never edited by hand. AI assistance in writing code and text is disclosed in the report.

## 9. Known limitations (final)

- Three small datasets; Energy Efficiency is simulated, not measured.
- Only scenario A was run (clean training data, corrupted test features). Scenario B is future work.
- The faults are synthetic. Noise is added to every feature, including features that take only a few distinct values.
- TabPFN runs at its defaults while the baselines are tuned.
- Folds share training data, so the bootstrap intervals and win counts are approximate.
- The detector is a simple per-feature rule. It cannot see censoring or small drifts, and its range check also flags rare real extremes (TabPFN's clean MAE rose by 21% on Airfoil).
- Calibration (prediction intervals after masking) was not run.
- TabPFN on a GPU is not exactly repeatable: its clean MAE in notebook 04 differs from notebook 03 by at most 0.033 in one fold.
- The cause of TabPFN's weakness under noise is unknown.
