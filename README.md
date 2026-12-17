# How reliable is kinetic model selection for drug release data?

Analysis code and benchmark data for the manuscript

> Soyat SN, Demirel Topel S. *How Reliable Is Kinetic Model Selection for Drug Release Data? A Simulation Study Based on
> Doxorubicin Release from Carboxymethyl Cellulose-Conjugated Iron Oxide Nanoparticles.* (manuscript in preparation)

The code fits nine kinetic models to drug-release curves, ranks them by AICc, simulates how often AICc recovers the
data-generating model (noise, error structure, sampling design, plateau coverage, dialysis membrane) and compares the
simulations with 347 published release curves. A design-check function estimates the reliability of a planned
sampling design before an experiment.

## Contents
| Component | Path | Purpose |
|---|---|---|
| Kinetic fitting | `src/features/kinetics_v2.py` | 9 models, bounded nonlinear least squares, Q(0) = 0, free Q∞, AICc, Akaike weights, bootstrap |
| Fast fitter | `src/simulation/fastfit.py` | Variable-projection fitter for the large simulations (tested against the reference fitter) |
| Model recovery | `src/simulation/model_recovery.py` | How often does AICc recover the true model? |
| Robustness | `src/simulation/robustness.py` | Independent / proportional / AR(1) errors; AICc vs BIC vs R²; plateau fraction |
| Dialysis membrane | `src/simulation/dialysis.py` | Carrier release observed through a first-order membrane |
| Design check | `src/simulation/design.py`, `scripts/design_check.py` | Expected selection reliability of a planned sampling design |
| Data audit | `src/audit/raw_audit.py` | Recomputes the case-study workbook (needs the raw workbook, not included) |
| Runners | `scripts/` | One command per analysis |
| Tests | `tests/` | `python -m pytest tests` |

## Installation
Tested with Python 3.11, NumPy 2.4, SciPy 1.17, pandas 3.0 and Matplotlib 3.10 (`requirements.txt` gives minimum versions).

```bash
pip install -r requirements.txt
python -m pytest tests -q        # tests that need the Dox case-study data are skipped (data not distributed)
```

Exact commands, seeds, input files and output hashes for the manuscript results are in
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Reproducing the manuscript
Every simulation is seeded with fixed integers. Outputs are written to `reports/tables`, `reports/figures` and
`reports/benchmark`. By default the case-study scripts use the **primary data set** (`data/interim/release_long_primary.csv`,
n = 9, 9 and 10 at pH 3.6, 5.5 and 7.4); pass `--data data/interim/release_long_all.csv` where supported to run on all
measured values. Each Dox curve is fitted on its own sampling times.

**Not every result can be reproduced from this repository alone.** Each row says what it needs: *repository* (files
distributed here), *Dox data* (the derived doxorubicin release files `data/interim/release_long_*.csv`, **not
distributed**, see [Data](#data)), *workbook* (the case-study raw workbook, not distributed) or *external* (the original
Bao et al. and Heredia et al. files, available from their publishers). A script that needs the Dox data stops with an
explanatory message when the files are absent. *Verified* means the output was regenerated from a clean
copy and matched the manuscript run (see `REPRODUCIBILITY.md`).

| Manuscript item | Command | Needs | Verified |
|---|---|---|---|
| Table 2: winners, weights, supported set, highest R²; §3.1 sensitivity | `python scripts/run_kinetics_v2.py --B 0` | Dox data | yes |
| Table 2, uncertainty column and 800 nm column; Supplementary Methods | `python scripts/run_measurement_uncertainty.py --primary --draws 4000 --seed 7` | workbook | yes |
| LOD/LOQ and data audit (§2.1) | `python -m src.audit.raw_audit` | workbook | no |
| Model recovery (§3.2), Figure 3 values, Figure 6 values, Table S3, Figure S1 | `python scripts/run_model_recovery.py --R 80`, then `python scripts/summarize_model_recovery.py` | Dox data | yes |
| Equation families and prediction error (Tables S4, S5) | `python scripts/run_family_prediction.py --R 20` (after the model-recovery run) | Dox data | yes |
| Generic scenarios and scenario separation (§3.2) | `python scripts/run_model_recovery_generic.py` | Dox data | yes (selections and summaries) |
| Criteria × error structure (Table S2), plateau fraction (Figure 4, §3.4) | `python scripts/run_robustness.py --R 60` | repository | no |
| Weighted / generalized least squares (Table S6) | `python scripts/run_likelihood.py --R 60` | repository | no |
| Duration × points × placement (Table S7) | `python scripts/run_duration_design.py --R 30` | repository | no |
| Dialysis membrane (Figure 5, §3.5) | `python scripts/run_dialysis.py --R 40` | repository | yes |
| Parametric bootstrap, R² vs weight, boundary checks (Table S8) | `twin.py [--noise ar1] [--truth avg]`, `r2_weight.py`, `boundary_check.py` in `scripts/benchmark/` | repository (`benchmark_long.csv`); `boundary_check.py` also Dox data | no |
| Table 3, Figure 7, Table S1, 60% truncation (174 curves), Q∞ bound at 200% | `bench.py`, then `grouped_bootstrap.py`, `dataset_table.py`, `kp60.py`, `qinf_cap.py`, `plot_validation.py` in `scripts/benchmark/` | external (these scripts read `benchmark_selection.csv`, which `bench.py` writes from the original files); `dataset_table.py` also Dox data | no |
| Design check for a planned experiment | `python scripts/design_check.py --design a=2,4,8,24,48,96 --nsr 0.05` | repository | n/a |

Figures 2, 3 and 6 of the 17.12.2026 manuscript were redrawn for layout from the output tables listed above. That
plotting script is not part of this repository.

## Data
See [`data/README.md`](data/README.md) for provenance, processing and licences.

**The doxorubicin case-study data are not included.** The analyses use two derived files,
`data/interim/release_long_primary.csv` and `release_long_all.csv` (release at pH 3.6, 5.5 and 7.4), which were
recalculated from a workbook supplied by the authors of Gürkan Polat & Demirel Topel (2019). They are not distributed
because permission to redistribute them has not been obtained from the authors of that study. Their SHA-256 hashes are
listed in `REPRODUCIBILITY.md`, so that copies obtained from the authors can be checked.

Included:
* `reports/benchmark/benchmark_long.csv`: all curves extracted from Bao et al. (2025) and Heredia et al. (2022), 321 + 40
  curves. The scripts analyse 347 of them (314 + 33).

Not included:
* the derived Dox case-study data (see above);
* the raw spectra workbook of the case study;
* the original Bao et al. and Heredia et al. source files;
* any generated output (`reports/tables`, `reports/figures`, other files in `reports/benchmark`).

## Conventions
* Time is in hours (sampling at 2–144 h). Model selection is invariant to the time unit (tested); only rate constants change.
* Release is % of the nominal loaded drug amount (0.70 mg), medium volume 50 mL, calibration slope 0.01734 ppm⁻¹ (absorbance per ppm), as in the
  source workbook. Negative measurements are kept as measured.
* Primary data set: the two observations whose spectrum duplicates an earlier one (pH 3.6 at 96 h, pH 5.5 at 144 h) are
  excluded, and the calibration-slope standard error uses the five measured standards only.

## Licence
Code: MIT (see `LICENSE`). Data: see `data/README.md`. If you use this code, please cite the article (see `CITATION.cff`).
