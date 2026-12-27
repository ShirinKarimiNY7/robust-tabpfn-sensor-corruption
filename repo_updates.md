# Text to paste into the GitHub repo

## 1. README.md: add this section after the notebook 03 section

```markdown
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

- Without masking, drift is the worst fault for every model; TabPFN loses to the best tuned baseline in 8 of 9 drift settings.
- With the same mask for every model, TabPFN is the best model under spikes (significant in 7 of 9 settings).
- On censoring, even an oracle mask makes TabPFN 78% to 157% worse: a clipped value is still close to the true value.
- False flags on clean data are rare (0.3% of cells or less) but cost TabPFN 4.5% on Concrete and 21% on Airfoil.
- Check against notebook 03: the baselines' clean MAEs match exactly; TabPFN differs by at most 0.033 in one fold (GPU arithmetic is not exactly repeatable).

Files: `04_faults_and_masking.ipynb`, `results_04.csv`, `detection_04.csv`, `h1_results.csv`, `stats_04.csv`, `mae_curves_04.png`.
```

If the README has a status line at the top, change it to:

```markdown
**Status:** all experiments are done (notebooks 01 to 04). Calibration and scenario B are future work.
```

## 2. PROTOCOL.md: replace the whole section 9 with this

```markdown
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
```

Commit message: `Add notebook 04 results; final limitations`
