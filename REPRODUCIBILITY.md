# Reproducibility record

Verified on 16.12.2026 from a clean copy of this repository.

## Environment

| Item | Value |
|---|---|
| OS | Windows 10.0.26300 |
| Python | 3.11.0 |
| NumPy | 2.4.4 |
| SciPy | 1.17.1 |
| pandas | 3.0.2 |
| Matplotlib | 3.10.8 |
| openpyxl | 3.1.5 |
| pytest | 9.1.1 |
| Threads | single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`) |

## Inputs (SHA-256)

| File | SHA-256 |
|---|---|
| `data/interim/release_long_primary.csv` (primary data: n = 9, 9, 10; not distributed) | `aab55447bb05beb8989fd6d817e8de4bc56130c838337e336d9830046122d84c` |
| `data/interim/release_long_all.csv` (not distributed) | `5094cf31d1f733bb4ae7f5d6599c1eafa9874f45150fd9445feb9ace747940d8` |
| `reports/benchmark/benchmark_long.csv` | `1dfd64d6a7c76cd1eed7b4b108aefaa119725d3ac81d1887529e21ef03341e37` |
| `reports/benchmark/heredia_study_dois.csv` | `e1c893d0bdb46467743c496e54855199d60d66516478e68cd2b5549ee8f868ba` |
| `data/raw/2-carboxymethylcellulose-CMC.xlsx` (not distributed; needed only for the measurement-uncertainty run) | `340ac4f449469507348cca4a72777c542f23d257df83235f766358e017bfe395` |

## Commands and outputs

| Manuscript item | Command | Seed / configuration | Output | SHA-256 |
|---|---|---|---|---|
| Table 2 (fits, weights, supported set, highest R²) | `python scripts/run_kinetics_v2.py --B 0` | primary data; Peppas–Sahlin m = 0.43 | `reports/tables/kinetics_v2_main.csv` | `468e64d88d610819c623134c15554529d5a54753851c6c84a42b72e4c2e631f2` |
| §3.1 sensitivity checks (m = 0.45, 0.50; negative value removed) | (same run) | | `reports/tables/kinetics_v2_sensitivity.csv` | `b7ef523f504705db0ccc8610449aefb43a60d654a886d8087fe12cf800ca0b99` |
| Table 2, uncertainty column; Supplementary Methods | `python scripts/run_measurement_uncertainty.py --primary --draws 4000 --seed 7` | seed 7, 4,000 draws, slope SE from 5 standards | `measurement_uncertainty_selection.csv` | `96d5fd82639501a7b811715e80ef84e327b68ef36512b8dcc70ebd6f3fac99fe` |
| Table 2, uncertainty (bands) | (same run) | | `measurement_uncertainty_bands.csv` | `1d5014e3237bb21ec488d7b65e921f3fe1f6020e689f8c574f59e4f8c4524fb9` |
| Table 2, 800 nm baseline | (same run) | | `baseline_sensitivity.csv` | `020a84e686600ad77b9eb3b81ac8ef149362dd53e67d70b5033025ac913b1dec` |
| §3.2, Figure 3, Figure 6, Table S3, Figure S1 | `python scripts/run_model_recovery.py --R 80` | seed 2026; R = 80; 18 scenarios × 7 designs × 4 NSR; cell id = position in product(scenarios, designs, NSR) | `reports/tables/model_recovery_raw.csv` (40,320 rows) | `8a6dddf888c296fb9768816b0f5b99863f708bd99c97800b75bf9cd775e758af` |
| Summaries | `python scripts/summarize_model_recovery.py` | | `recovery_accuracy_by_design_nsr.csv` | `2ebde3b8bf49cb60d46d8000cfb670d8000226c4d14cc7f1350308a19e1e9517` |
| | | | `recovery_truth_in_supported_set.csv` | `d665301dd63e57a48a3911f971c3b527ca79814c87f496ed06e358d901c910eb` |
| | | | `recovery_reliability_of_akaike_weight_actual10.csv` | `fd58a16d869a205953ba89af75eb5f6ab896c96ae1b09a9bf1c33c2586dfee68` |
| | | | `recovery_confusion_actual10_nsr0.05.csv` | `062dfabceab919a01c4702fa42ac269403b9dbbdb1ff36a970648bdded381b87` |
| Tables S4, S5 | `python scripts/run_family_prediction.py --R 20` (after the run above) | seed 2026; R = 20 | `family_recovery.csv` | `beec62eca778d93f6a72f31b2aaa2ce7a4a2bd5b91b2b2db7fa0a19951350760` |
| | | | `prediction_error.csv` | `aafbd56c6559ad8cdd0344daf5888637a21438ebf89b39b0064176a7a8eca9b8` |
| §3.2 scenario separation; generic family | `python scripts/run_model_recovery_generic.py` (`--sep-only` for the separation alone) | generic scenarios seed 11; simulation seed 99; R = 60 | `recovery_scenario_separation.csv` | `db897aeb28bdc2da80b7ad0d144431e62c330fcccf04ee975210056fc0130a1e` |
| | | | `model_recovery_generic_raw.csv` | `728655bac8bfdaccc05dd10e6eadfd2da3172c284c335503c57eb6dea9ad5c1a` |
| §3.5, Figure 5 | `python scripts/run_dialysis.py --R 40` | | `dialysis_raw.csv` | `3e2c594035698e0e55dc8053538eb2653567a33751cdcf7cb2a9042517d47948` |

### Check against the analysis behind the manuscript

These outputs were compared with the outputs of the 08.12.2026 analysis (`revised_primary/outputs/tables`) that the manuscript reports.

- **Identical byte for byte:**
  - `model_recovery_raw.csv`, `family_recovery.csv` and `prediction_error.csv`;
  - all 12 `recovery_*` summary tables;
  - the three measurement-uncertainty files;
  - the dialysis outputs.
- **Identical in content:**
  - `kinetics_v2_main.csv` and `kinetics_v2_sensitivity.csv`;
  - `prediction_error_raw.csv`, for the columns both files share;
  - the Dox-derived rows of `recovery_scenario_separation.csv`.
- **`model_recovery_generic_raw.csv`:** the selected models, supported sets and every summary are identical. The Akaike weights differ by at most 1e-7 from the October reference file. This change is not related to the fix: the generic scenarios do not use the Dox data.

## Time vectors per pH

Each Dox curve is fitted on its own sampling times (`src.simulation.model_recovery.scenarios_from_frame`).

- In the primary data the grids differ: pH 3.6 has no 96 h point and pH 5.5 has no 144 h point.
- `build_scenarios` rejects a shared time array with a `TypeError`.
- `tests/test_primary_scenarios.py` checks:
  - the per-pH time vectors and the counts 9/9/10;
  - the simulation configuration;
  - that three simulation cells reproduce the manuscript run exactly;
  - that a complete run gives 63.4 / 48.1 / 37.6 / 19.5% (when `model_recovery_raw.csv` exists).

## Supplementary Material (17.12.2026 version)

- **Tables S3, S4 and S5** were computed from `model_recovery_raw.csv` and `prediction_error_raw.csv`:
  - recovery and coverage are the share of replicates, in %, rounded to integers;
  - prediction errors are medians, rounded to one decimal;
  - all SI tables round exact halves up (half away from zero), computed from exact counts. Exact halves occur in Tables S2 (48.5 → 49), S3 (62.5 → 63) and S7 (2.5, 5.5, 10.5, 27.5, 48.5 → 3, 6, 11, 28, 49); no other SI value is an exact half.
- **Figure S1** is `reports/figures/recovery_weight_reliability.png`, written by `scripts/summarize_model_recovery.py`. It was rendered with the settings of `scripts/render_paper_figures.py` (fonts × 1.35, 450 dpi; SHA-256 `86196de93ace959e…`). The plotted values are those of the 08.12.2026 figure; on 17.12.2026 only the position of the "perfect calibration" label was changed so that it no longer overlaps the NSR 3% line.
- **Supplementary Methods stability checks** (all need the workbook):
  - `run_measurement_uncertainty.py --primary --draws 4000 --seed 101`: at most 0.775 percentage points from seed 7, |z| ≤ 1.47;
  - `--draws 400 --seed 7`, `8` and `9`: pH 5.5 Higuchi 47.75, 53.0 and 54.5%;
  - Monte Carlo standard error at most 0.79 percentage points.

## Inputs that are not distributed

| Input | Needed for | Status |
|---|---|---|
| Derived Dox data `data/interim/release_long_primary.csv`, `release_long_all.csv` | Table 2, model recovery (§3.2, Figures 3 and 6, Tables S3–S5, Figure S1), generic-scenario comparison, `boundary_check.py`, `dataset_table.py` | Not distributed: permission to redistribute has not been obtained from the authors of the original study. Hashes above |
| Case-study workbook `2-carboxymethylcellulose-CMC.xlsx` | Table 2 uncertainty column, Supplementary Methods, LOD/LOQ audit | Held by the authors of the original study; not redistributed |
| Original Bao et al. file `mp_dataset_initial.xlsx` and Heredia et al. S2 file | `bench.py`, which writes `benchmark_selection.csv`, and therefore Table 3, Figure 7, Table S1, the 60% truncation and the Q∞ = 200% check | Available from Mendeley Data (doi:10.17632/zzvtdrcy76.2) and PLoS One (S2 File) |

## Not rerun in this verification

- `run_robustness.py` (Table S2, Figure 4), `run_duration_design.py` (Table S7), `run_likelihood.py` (Table S6):
  - their code is unchanged apart from creating output folders, and they do not read the Dox data;
  - Tables S2, S6, S7 and S8 were checked against the existing output files of the original project, not against a new run.
- All benchmark scripts.
