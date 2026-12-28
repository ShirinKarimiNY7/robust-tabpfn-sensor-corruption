# Robust Tabular Foundation Models for Small Engineering Datasets with Sensor Corruption

Course project for Advanced Artificial Intelligence (Fall 2026).

## Goal
Study how well a tabular foundation model (TabPFN) holds up when sensor
measurements are corrupted (noise, missing values, censoring, drift, spikes), compared with
Random Forest, gradient boosting and an MLP. Test a simple strategy that
flags suspicious values and adjusts prediction uncertainty.

## Status
All experiments are done (notebooks 01 to 06). The main findings are in the Results section.

## Notebooks
- `01_baselines.ipynb`
  - Top cells: first exploration on Concrete only (single 5-fold split),
    including the unshuffled-CV pitfall (MAE 8.14 vs 3.42). Kept as a record, not final results.
  - Last cell: final clean baselines, 3 datasets, 5x2 repeated CV, GPU.
    Output saved to `results_clean.csv`.

- `02_corruption.ipynb`: clean-train / corrupted-test experiment. Gaussian noise (0.05–0.5 × feature std) and MCAR missing values (10–50% of cells) are applied to the test features only; 5-fold × 2 repeats, seed 0. Writes `results_corruption.csv`, `degradation.png` and `mae_curves.png`. A small last cell counts distinct values per feature.

- `03_tuned.ipynb`: rerun with tuned baselines (30-trial random search, inner 3-fold CV on the clean training fold), TabPFN v2 at defaults, and a predict-the-mean reference. Same folds, faults, levels and seeds as 02. Takes about 85 minutes on Colab and resumes after an interruption. Writes `results_tuned.csv`, `best_params.json`, `stats_tuned.csv` and `mae_curves_tuned.png`.

- `04_faults_and_masking.ipynb`: censoring, drift and spikes, and the detect-and-mask test of hypothesis H1. Details in the Notebook 04 section below.

- `05_supplementary.ipynb`: the same tuning budget for every model, runtime, 90% prediction intervals, and a test on unseen building designs. Details in the Notebook 05 section below.

- `06_isolated_calibration.ipynb`: post hoc check of the notebook 05 prediction intervals with the calibration rows kept out of model selection, plus an exploratory interval that widens with the number of empty cells. Details in the Notebook 06 section below.

## Plan
- Datasets: Concrete Compressive Strength, Energy Efficiency, Airfoil Self-Noise (UCI)
- Models: Random Forest, gradient boosting, MLP, TabPFN (pinned release)
- Corruptions: Gaussian noise, missing values (MCAR), censoring (saturation), drift (bias), spikes (levels fixed before running experiments)
- Metrics: MAE, degradation under corruption, calibration (interval coverage), runtime
- Evaluation: repeated cross-validation without data leakage

## How to run

### Notebook 01

1. Open `01_baselines.ipynb` in Google Colab.
2. Runtime > Change runtime type > select a GPU.
3. Run the last two cells (package install, then the main cell). It takes about 1 minute on a GPU.
4. The main cell downloads the three UCI datasets, runs all four models and writes `results_clean.csv`.

### Notebook 02

1. Open `02_corruption.ipynb` in Google Colab and select a GPU runtime.
2. Run all cells in order: package install, experiment, tables and plots, distinct-value check.
3. The experiment cell writes `results_corruption.csv`; the plotting cell writes `degradation.png` and `mae_curves.png`.

### Notebook 03

1. Open `03_tuned.ipynb` in Google Colab and select a GPU runtime.
2. Run all cells in order: package install, tuned experiment, analysis.
3. The experiment cell writes `results_tuned.csv` and `best_params.json`; the analysis cell writes `stats_tuned.csv` and `mae_curves_tuned.png`.
4. It takes about 85 minutes on a Colab GPU, mostly for tuning. If the session stops, run the experiment cell again; it continues from the saved folds.

### Notebook 04

1. Open `04_faults_and_masking.ipynb` in Google Colab and select a GPU runtime.
2. Run all cells in order: package install (it also downloads `best_params.json` and `results_tuned.csv` from this repository), experiment, analysis, download.
3. The experiment cell writes `results_04.csv` and `detection_04.csv`; the analysis cell writes `h1_results.csv`, `stats_04.csv` and `mae_curves_04.png`.
4. It takes about 8 minutes on a Colab GPU. If the session stops, run the experiment cell again; it skips the finished dataset/fold pairs.

### Notebook 05

1. Open `05_supplementary.ipynb` in Google Colab and select a GPU runtime.
2. Run all cells in order: package install (it also downloads `results_04.csv` for a consistency check), experiment, analysis, download.
3. The experiment cell writes the six files in `run05/`; the analysis cell writes `budget_stats_05.csv`, `runtime_summary_05.csv`, `calib_summary_05.csv`, `group_summary_05.csv` and `calibration_05.png`.
4. It takes about 22 minutes on a Colab T4 GPU. If the session stops, run the experiment cell again; it skips the finished dataset/fold pairs. If it stops before part D, delete `run05/group_05.csv` first (see `PROTOCOL.md` section 11).

### Notebook 06

1. Open `06_isolated_calibration.ipynb` in Google Colab and select a GPU runtime.
2. Run all cells in order: package install (it also downloads `inner_05.csv` and `calib_05.csv` from a fixed commit of this repository for the comparison), experiment, analysis, download.
3. The experiment cell writes `calib_06.csv`, `inner_06.csv`, `subgroups_06.csv` and `env_06.json` in `run06/`; the analysis cell writes `calib_summary_06.csv`, `compare_05_06.csv`, `subgroup_summary_06.csv` and `calibration_06.png`.
4. It takes about 20 minutes on a Colab T4 GPU. If the session stops, run all cells again; it skips the finished dataset/fold pairs.

## Notebook 04: censoring, drift, spikes and the masking test (H1)

Run on 27 Dec 2026 on a Colab GPU runtime (7.9 minutes). Scenario A only: models trained on clean data, test features corrupted. Same folds and tuned hyperparameters as notebook 03 (no retuning). Rules: `PROTOCOL.md` sections 6 and 7; section 7 was committed before the run.

**H1 result: supported for spikes, not supported for censoring.**

| Fault | Dataset | TabPFN MAE, raw | TabPFN MAE, mask | Reduction (95% CI) | Mask wins | H1 |
|---|---|---|---|---|---|---|
| Spikes | Concrete | 4.07 | 3.00 | 26.3% (23.7 to 28.9) | 10 of 10 | passes |
| Spikes | Energy Y1 | 0.86 | 0.55 | 36.2% (31.2 to 40.7) | 10 of 10 | passes |
| Spikes | Airfoil | 1.70 | 1.12 | 33.7% (28.7 to 38.8) | 10 of 10 | passes |
| Censoring | all three | unchanged | unchanged | 0% (the detector flags no cell) | 0 of 10 | fails |

MAE averaged over the three levels of each fault.

- Without masking, drift is the worst fault for every model; TabPFN has a higher mean MAE than the best tuned baseline in all 9 drift settings (significantly in 8).
- With the same mask for every model, TabPFN is the best model under spikes (significant in 7 of 9 settings).
- On censoring, even a location-oracle mask (masking exactly the clipped cells) makes TabPFN 78% to 157% worse: a clipped value is still close to the true value.
- False flags on clean data are rare (about 0.3% of cells; all from the z-score rule, none from the range check, see `PROTOCOL.md` section 11) but cost TabPFN 4.5% on Concrete and 21% on Airfoil.
- Check against notebook 03: the baselines' clean MAEs match exactly; TabPFN differs by at most 0.033 in one fold (GPU arithmetic is not exactly repeatable).

Files: `04_faults_and_masking.ipynb`, `results_04.csv`, `detection_04.csv`, `h1_results.csv`, `stats_04.csv`, `mae_curves_04.png`.

## Notebook 05: supplementary experiments

Run on 28 Dec 2026 on Colab (Tesla T4, 22 minutes; python 3.13.18, scikit-learn 1.6.1, tabpfn 10.5.0, torch 2.14.1+cu130). Rules: `PROTOCOL.md` section 10. These experiments are supplementary; they do not change H1. Same folds and corrupted test sets as notebooks 03 and 04.

- **Equal tuning budget** (the same 4 preset configurations and inner 3-fold CV for every model, TabPFN included): TabPFN has the lowest clean MAE on all three datasets (10, 9 and 10 fold wins) and still loses every noisy fold (noise 0.1σ: 0 of 30). The clean ranking on Energy depends on the budget: with the 30-trial search of notebook 03, HistGB was slightly better.
- **Runtime** (medians over 30 folds; TabPFN on the GPU, the others on the CPU): prediction of the whole test fold takes, on average, 2.7 ms per row for TabPFN, 0.36 for Random Forest, 0.04 for HistGB and 0.01 for the MLP; the inner search takes 6.3 s for TabPFN and 3.2 to 9.4 s for the baselines.
- **Calibration** (split-conformal 90% intervals): on clean data every model covers 90 to 92%. Calibrated on clean rows, coverage falls under faults, TabPFN's most under noise (35 to 64%). Calibrated on rows with the same fault, every model covers 89 to 93%. Here the configuration was chosen on the whole training fold, which includes the calibration rows; notebook 06 repeats this part with those rows kept out.
- **Unseen designs** (Energy, grouped by the 12 building shapes): on clean data the four models' errors are 9 to 22 times their row-split errors (with raw spikes 2 to 11 times); the detector flags 5.2% of valid clean cells, and masking raises TabPFN's spike error from 3.85 to 5.04 kWh/m².

Files: `05_supplementary.ipynb`, `run05/` (`results_05.csv`, `inner_05.csv`, `runtime_05.csv`, `calib_05.csv`, `group_05.csv`, `env_05.json`), `budget_stats_05.csv`, `runtime_summary_05.csv`, `calib_summary_05.csv`, `group_summary_05.csv`, `calibration_05.png`.

## Notebook 06: isolated calibration check (post hoc)

Run on 28 Dec 2026 on Colab (Tesla T4; python 3.13.18, scikit-learn 1.6.1, tabpfn 10.5.0, torch 2.14.1+cu130). Rules: `PROTOCOL.md` section 12, committed before the run. A review found that in notebook 05 part C the configuration was chosen on the whole training fold, which includes the 20% calibration rows. Notebook 06 changes only that: the configuration is chosen on the 80% fit part, so the calibration rows are used only for the interval radius. Everything else, including the corrupted test inputs, is the same as in notebook 05.

- **The fix changes little.** 47 of 120 configuration choices change. Mean coverage moves by −0.6 to +0.4 points with matched calibration and by −1.0 to +2.1 points with clean calibration. Where the choice does not change, the results equal notebook 05 exactly.
- **The notebook 05 calibration results hold.** With matched calibration every model covers 89 to 93% under each tested fault. With clean calibration TabPFN covers only 37 to 65% under noise.
- **Rows with empty cells are under-covered.** The 90% holds on average, but not for the rows that matter most. With masked spikes, the rows that have masked cells (11 to 16% of the rows) are covered only 52 to 74% of the time by TabPFN (52 to 80% over all models), while complete rows are over-covered.
- **Count-scaled interval (exploratory).** An interval that gets wider with the number of empty cells in the row has a lower interval score in 23 of 24 model, dataset and condition cases (TabPFN: 6 to 16% lower) and raises TabPFN's coverage of rows with masked cells to 64 to 90%. It still needs calibration rows with the same fault, and it does not reach 90% on those rows everywhere.

Files: `06_isolated_calibration.ipynb`, `run06/` (`calib_06.csv`, `inner_06.csv`, `subgroups_06.csv`, `env_06.json`), `calib_summary_06.csv`, `compare_05_06.csv`, `subgroup_summary_06.csv`, `calibration_06.png`.

## Reproducibility
- Environment: Google Colab, Python 3.13, GPU runtime
- Packages: tabpfn 10.5.0 (notebooks 04 to 06; notebook 03 did not log its version), scikit-learn 1.6.1, ucimlrepo 0.0.7, pandas 2.2.3, numpy 2.4.6, torch 2.14.1+cu130
- TabPFN is pinned to the v2 weights (`ModelVersion.V2`)
- Seeds: `RepeatedKFold(n_splits=5, n_repeats=2, random_state=0)`; all models use `random_state=0`
- Data: UCI Concrete (id 165), Energy Efficiency (id 242, target Y1), Airfoil Self-Noise (id 291), all CC BY 4.0
- In notebooks 03 and 04 the baselines are tuned (30-trial random search) and TabPFN uses its defaults; notebook 05 gives every model, TabPFN included, the same budget of 4 configurations. Notebooks 01 and 02 used untuned baselines and are kept as a record
- Energy Efficiency is simulated (Ecotect), not real sensor data
- Small numerical differences across runs or hardware are possible
- Corruption is seeded per dataset, fold, fault and level, so every model sees the same corrupted test set

## Results

- On clean data TabPFN v2 has the lowest mean MAE on Airfoil and Concrete (lower in all 10 folds). On Energy a tuned gradient boosting is slightly better (0.26 vs 0.28).
- Under test-time Gaussian noise TabPFN loses its lead quickly: it has the lowest mean MAE in 1 of 12 settings and the largest of the four models in 8, and a tuned baseline is significantly better in 11 (paired bootstrap 95% CI over folds). At noise 0.5 it is worse than predicting the training mean on Airfoil and Concrete.
- Under MCAR missing values it has the lowest mean MAE on Airfoil and Energy at every level, and never on Concrete.
- Drift is the worst fault for every model; TabPFN has a higher mean MAE than the best tuned baseline in all 9 drift settings (significantly in 8).
- Masking the cells flagged by a simple detector cuts TabPFN's MAE on spikes by 26% to 36% (H1 supported). On censoring the detector flags nothing (H1 not supported). Details are in the Notebook 04 section.
- With the same tuning budget for every model (notebook 05), TabPFN is still the most accurate on clean data and still loses under noise. Prediction intervals calibrated on clean data cover too few test points under faults; calibrating on data with the same fault brings coverage back to about 90%. On unseen building designs the detector flags many clean cells and masking makes TabPFN worse. Details are in the Notebook 05 section.
- With the calibration rows kept out of model selection (notebook 06), coverage changes by at most about 2 points, so these interval results hold. The 90% average hides a weak spot: with masked spikes and matched calibration, the rows with masked cells are covered only 52 to 80% of the time. An interval that widens with the number of empty cells helps (62 to 95%) but does not fix this everywhere. Details are in the Notebook 06 section.

Caveats: "significant" only means that the paired bootstrap 95% interval excludes zero (see `PROTOCOL.md` section 11); in notebooks 03 and 04 TabPFN is used at its defaults while the baselines are tuned (notebook 05 repeats five key conditions with an equal budget); the best baseline is picked per condition after seeing the results; intervals come from 10 overlapping folds; only the clean-training scenario (A) was run; the unseen-design test covers only Energy; and notebook 06 is a post hoc check.
