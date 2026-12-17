# Data

## Case study: doxorubicin release (`data/interim/`, not distributed)

**These files are not included in this repository.** Permission to redistribute the derived Dox values has not been
obtained from the authors of the original study. The description below documents what the analysis scripts expect;
SHA-256 hashes of the files used for the manuscript are in `REPRODUCIBILITY.md`.

| File | Content |
|---|---|
| `release_long_all.csv` | All measured values: pH 3.6, 5.5 and 7.4 at 2–144 h, plus the prescribed t = 0 point |
| `release_long_primary.csv` | Primary data set used in the manuscript: as above without pH 3.6 at 96 h and pH 5.5 at 144 h, whose spectra duplicate an earlier spectrum (n = 9, 9, 10) |

**Columns**
- `pH`, `time_h`
- `release_pct`: % of the nominal loaded amount, author baseline
- `release_pct_alt_baseline`: same, with the spectrum corrected at 800 nm
- `ppm_author`: calculated concentration
- `below_LOD`, `below_LOQ`, `negative_value`: flags. The LOD/LOQ flags are not used by any analysis. All measured values lie below the indicative LOD (1.838 ppm) and LOQ (5.570 ppm); recompute these flags from `ppm_author` if needed.

**Provenance**
- The experiment and its conditions are those reported by Gürkan Polat T, Demirel Topel S. *pH-responsive carboxymethyl
  cellulose conjugated superparamagnetic iron oxide nanocarriers.* J Sci Perspect. 2019;3:99–110.
  doi:10.26900/jsp.3.011. The 2019 article is the authoritative source for the experimental conditions.
- The values in these files were recalculated by `src/audit/raw_audit.py` from a spreadsheet workbook supplied by the
  authors of that study.
  - The workbook contains copied UV–Vis spectra and calibration values, not the instrument-native data files.
  - Its calculation conventions were used: loaded amount 0.70 mg (no weighing record), medium volume 50 mL,
    calibration slope 0.01734 ppm⁻¹ (absorbance per ppm).
- Known limitations:
  - nine of the ten pH 7.4 spectrum files are labelled "pH 5.5 DOX"; the pH assignment follows the workbook;
  - there are no original instrument records;
  - there is no free-drug control;
  - the duplicated spectra are excluded in the primary file.
- The raw workbook is **not** included. It is needed only by `src/audit/raw_audit.py` and
  `scripts/run_measurement_uncertainty.py`.

**Licence: UNRESOLVED.** Redistribution of these derived Dox values requires the approval of the authors of the
original study. They are therefore not distributed, and no licence is granted for them.

## Published release curves (`reports/benchmark/`)

| File | Content |
|---|---|
| `benchmark_long.csv` | All curves extracted from the two sources, one row per curve and time point: 321 Bao curves (113 studies) and 40 Heredia curves (20 study references). The analyses use 314 + 33 curves (109 + 16 studies). The others have fewer than six time points after t = 0 and are excluded by the scripts. Columns: `source`, `curve`, `time_h`, `release_pct`, `study` (DOI for Bao, reference number for Heredia). |
| `heredia_study_dois.csv` | Heredia et al. reference numbers mapped to DOIs |

**Sources**
- **Bao2025:** Bao Z, Kim J, Kwok C, Le Devedec F, Allen C. *A dataset on formulation parameters and characteristics
  of drug-loaded PLGA microparticles.* Sci Data. 2025;12:364. doi:10.1038/s41597-025-04621-9.
  - Dataset: Mendeley Data, doi:10.17632/zzvtdrcy76.2, file `mp_dataset_initial.xlsx`. The dataset page states the
    licence CC BY 4.0 (checked 16.12.2026). The article itself is CC BY-NC-ND 4.0; that licence covers the article
    text, not the dataset.
  - Processing (`scripts/benchmark/bench.py`): time converted from days to hours, release from fraction to %.
- **Heredia2022:** Heredia NS, et al. *Comparative statistical analysis of the release kinetics models for
  nanoprecipitated drug delivery systems based on poly(lactic-co-glycolic acid).* PLoS One. 2022;17:e0264825.
  doi:10.1371/journal.pone.0264825.
  - Release data from Supporting Information S2 File. The article page states the Creative Commons Attribution
    License (CC BY 4.0). No separate licence is stated for the S2 file; it is assumed to be covered by the article
    licence.

The processed curves are shared with attribution to the original authors under the licences above. Exclusion
criteria are applied in the analysis scripts and described in the manuscript (Section 2.6).
