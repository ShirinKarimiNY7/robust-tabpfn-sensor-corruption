# Experimental protocol

Draft v1, 2026-11-14.

Note (2026-12-28): sections 1 to 9 are kept as they were frozen. Sections 7 and 9 describe the scope at the time of the masking study (notebook 04); prediction intervals were added later, in sections 10C and 12. H1 is unchanged. Section 11 lists later clarifications and corrections.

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

## 10. Supplementary experiments (frozen 2026-12-28, before notebook 05)

Run in `05_supplementary.ipynb`. These experiments do not change H1 or the results of notebooks 03 and 04. No new hypothesis is tested; the results are reported descriptively.

- **Folds, seeds, conditions.** The same 10 row folds and seed rule as notebooks 03 and 04, so the corrupted test sets are identical. Conditions: clean, noise 0.1, missing 0.2, spikes 0.02 raw, and spikes 0.02 masked with the section 7 detector.
- **A. Equal tuning budget.** Every model, TabPFN included, gets the same 4 preset configurations, chosen by inner 3-fold CV (KFold, shuffle, random_state 0) on the clean training fold, scored by MAE; ties go to the first configuration.
  - TabPFN v2: n_estimators 2, 4, 8 (default) or 16.
  - Random Forest: 200 trees; min_samples_leaf 1 or 3, max_features 0.6 or 1.0.
  - HistGradientBoosting: 200 iterations; learning rate 0.05 or 0.1, max_leaf_nodes 15 or 31.
  - MLP: hidden layers (64) or (64, 64), alpha 1e-4 or 1e-3; same pipeline as notebook 03.
  - TabPFN is compared with the best baseline by mean MAE, with a paired bootstrap 95% CI over folds and win counts.
- **B. Runtime.** Wall-clock time of the inner search, the final fit and the prediction of the clean test fold, per model and fold. TabPFN runs on the GPU and the other models on the CPU, so the times are not a controlled hardware comparison.
- **C. Calibration.** Split-conformal 90% intervals. In each training fold, 20% of the rows (seed [dataset, fold, 99]) are held out for calibration and the chosen configuration is refit on the other 80%. Interval = prediction ± q, where q is the ceil(0.9 (n + 1))-th smallest absolute calibration residual. Two calibrations: clean calibration rows, and calibration rows with the same fault drawn independently ("matched"). For the mask variant the detector is fitted on the 80% part. Metrics: coverage, width and interval score (width + 20 × distance outside the interval).
- **D. Unseen designs.** Energy Efficiency only. Groups = building shape (the 12 values of relative compactness, X1). GroupKFold with 4 folds; the inner CV of part A is grouped too (GroupKFold with 3 folds). Conditions: clean, spikes 0.02 raw and masked. The detector's false flags on clean test rows are counted.

## 11. Clarifications (2026-12-28)

- The first version of this protocol was committed after the noise and missing-value runs of notebook 02, so those runs were not pre-registered. Section 7 was committed before notebook 04 was run.
- The "oracle mask" of section 7 is a location oracle: it masks exactly the corrupted cells. It is a diagnostic, not an upper bound on accuracy; on censoring it made TabPFN worse.
- For drift every cell is corrupted, so the detector's false-flag rate is not defined. `detection_04.csv` stores 0 for it; read it as "not defined".
- Notebook 04 ran with tabpfn 10.5.0. Notebook 03 did not log its tabpfn version.
- Drift is a constant offset per feature, not a change over time.
- "Significant" in the README and the report only means that the paired bootstrap 95% interval of the difference excludes zero. These intervals are descriptive: the folds overlap, the best baseline is chosen after seeing the results, and there is no correction for multiple comparisons.
- Resuming notebook 05 after a stop before part D fails, because `run05/group_05.csv` is still empty. Delete that file before resuming. The published run was not interrupted. Notebook 06 does not have this problem.
- Section 9 says that the range check flags rare real extremes. A later check of the two detector rules, which reproduces the per-fold counts of `detection_04.csv`, shows that on clean row splits all flags (39 on Concrete, 46 on Airfoil) come from the z-score rule and none from the range check. On unseen Energy designs (notebook 05 part D) all 320 clean flags come from the range check.
- Notebook 06's resume check compares the (model, condition, calibration) keys of the subgroup table, not each group row. The published `run06` files were checked directly: 72 subgroup rows per fold, no duplicate keys, group sizes that add up to the test-fold size, and size-weighted subgroup coverage equal to the overall coverage.

## 12. Isolated calibration check (frozen 2026-12-28, before notebook 06)

Run in `06_isolated_calibration.ipynb`. This check is post hoc: the problem below was found in a review after the notebook 05 results were known. It does not change H1 or any result of notebooks 01 to 05.

- **Problem.** In section 10C the configuration is chosen by inner CV on the whole training fold, and that fold includes the 20% calibration rows. Split-conformal coverage is only guaranteed when the model, including the choice of its configuration, does not depend on the calibration labels.
- **Change.** The configuration is chosen by inner 3-fold CV (KFold, shuffle, random_state 0) on the 80% fit part only, and the model is fitted on that part. The calibration labels are used only to compute the interval radius. Nothing else changes from section 10C: the folds, the calibration split (seed [dataset, fold, 99]), the corrupted test and calibration inputs, the detector fitted on the fit part, the 4 configurations per model, the clean and matched calibrations, and the metrics. The corruption scale stays the feature standard deviation of the whole training fold, as in notebooks 02 to 05, so the test inputs are identical to notebook 05. The scale uses features only, never labels.
- **Exploratory interval.** For missing 0.2 and spikes 0.02 masked, a count-scaled interval: the matched calibration residuals are divided by (1 + the number of empty cells in the row), and the 90% radius is multiplied by (1 + the number of empty cells) of each test row. It does not need to know which cells are faulty, but it still uses calibration rows with the same fault. All its results are reported, including where it does worse.
- **Reported.** Mean coverage, width, interval score and MAE per dataset, model, condition and calibration over the 10 folds; coverage on test rows with and without empty cells; how many configuration choices differ from notebook 05; and the change in mean coverage relative to notebook 05. Where the choice does not change, the results must equal notebook 05.
