"""
src/audit/raw_audit.py
======================
Audit of the raw UV-Vis workbook that all downstream analysis rests on.

Reproduces the workbook's own arithmetic and tests it:

    ppm  = A480 / slope                    (slope hard-coded in the workbook: 0.01734)
    mg   = ppm * 50 / 1000                 (50 mL medium, hard-coded)
    Q(%) = mg / 0.7 * 100                  (0.7 mg loaded drug, hard-coded)

and checks (i) the baseline correction of every spectrum, (ii) duplicated
spectra, (iii) the calibration (slope, residual SD, LOD/LOQ), (iv) which
measured values lie below LOD/LOQ, (v) time labels.

Run:  python -m src.audit.raw_audit
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/2-carboxymethylcellulose-CMC.xlsx"
OUT = ROOT / "reports/tables"

SLOPE_WB = 0.01734          # hard-coded in the workbook
VOLUME_ML = 50.0            # hard-coded in the workbook
LOADED_MG = 0.7             # hard-coded in the workbook
SHEETS = {3.6: "pH=3.6", 5.5: "pH=5.5", 7.4: "pH=7.4"}
WL_STEP, WL_START, WL_TARGET = 0.05, 800.0, 480.0


def _num(x):
    return np.nan if (x is None or isinstance(x, str)) else float(x)


def read_spectra(wb_values):
    """Return dict pH -> list of dicts (label, column, a480_raw, a800, a480_author, array)."""
    out = {}
    i480 = int(round((WL_START - WL_TARGET) / WL_STEP))
    for ph, sh in SHEETS.items():
        rows = list(wb_values[sh].iter_rows(values_only=True))
        hr = next(i for i, r in enumerate(rows[:12])
                  if sum(isinstance(c, str) and c.lower().endswith(".asc") for c in r) >= 5)
        heads = [(j, c) for j, c in enumerate(rows[hr]) if isinstance(c, str) and c.lower().endswith(".asc")]
        spec = []
        for j, label in heads:
            raw = np.array([_num(r[j + 1]) if len(r) > j + 1 else np.nan for r in rows[hr + 1:hr + 1 + 12001]])
            cor = np.array([_num(r[j + 2]) if len(r) > j + 2 else np.nan for r in rows[hr + 1:hr + 1 + 12001]])
            spec.append(dict(label=label, col=j, raw=raw, a480_raw=raw[i480], a800=raw[0],
                             a480_author=cor[i480],
                             noise_790_800=float(np.nanstd(raw[:200]))))
        out[ph] = spec
    return out


def read_summary(wb_values):
    """'Genel Karsilastirma' sheet: author's summary A480 per time (stored in 't (dk)')."""
    ws = wb_values["Genel Karşılaştırma"]
    rows = list(ws.iter_rows(min_row=3, max_row=13, values_only=True))
    blocks = {3.6: (0, 1, 4), 5.5: (7, 8, 11), 7.4: (14, 15, 18)}  # (t col, A480 col, pct col)
    res = {}
    for ph, (tc, ac, pc) in blocks.items():
        res[ph] = pd.DataFrame({"time": [r[tc] for r in rows],
                                "a480_summary": [r[ac] for r in rows],
                                "pct_summary": [r[pc] for r in rows]})
    return res


def read_calibration(wb_values):
    ws = wb_values["Kalibrasyon"]
    ppm, a = [], []
    for r in ws.iter_rows(min_row=9, max_row=14, min_col=9, max_col=10, values_only=True):
        ppm.append(float(r[0])); a.append(float(r[1]))
    return np.array(ppm), np.array(a)


def calibration_stats(ppm, a):
    """Through-origin (as used by the workbook) and with-intercept regressions."""
    n = len(ppm)
    # through origin
    s0 = float(ppm @ a / (ppm @ ppm))
    r0 = a - s0 * ppm
    sd0 = float(np.sqrt(r0 @ r0 / (n - 1)))
    se_s0 = sd0 / float(np.sqrt(ppm @ ppm))
    # with intercept
    X = np.stack([np.ones(n), ppm], 1)
    beta, *_ = np.linalg.lstsq(X, a, rcond=None)
    r1 = a - X @ beta
    sd1 = float(np.sqrt(r1 @ r1 / (n - 2)))
    rows = [
        dict(model="through origin (workbook)", slope=s0, intercept=0.0, resid_sd_abs=sd0,
             slope_se=se_s0, LOD_ppm=3.3 * sd0 / s0, LOQ_ppm=10 * sd0 / s0),
        dict(model="with intercept", slope=float(beta[1]), intercept=float(beta[0]), resid_sd_abs=sd1,
             slope_se=float(sd1 / np.sqrt(np.sum((ppm - ppm.mean()) ** 2))),
             LOD_ppm=3.3 * sd1 / float(beta[1]), LOQ_ppm=10 * sd1 / float(beta[1])),
    ]
    cal = pd.DataFrame(rows)
    for c in ("LOD_ppm", "LOQ_ppm"):
        cal[c.replace("ppm", "pct_of_loaded")] = cal[c] * VOLUME_ML / 1000.0 / LOADED_MG * 100.0
    return cal


def a_to_pct(a480, slope=SLOPE_WB):
    return a480 / slope * VOLUME_ML / 1000.0 / LOADED_MG * 100.0


def build(write=True):
    wb = openpyxl.load_workbook(RAW, read_only=True, data_only=True)
    spectra = read_spectra(wb)
    summary = read_summary(wb)
    ppm, a = read_calibration(wb)
    cal = calibration_stats(ppm, a)
    lod_ppm = float(cal.loc[0, "LOD_ppm"]); loq_ppm = float(cal.loc[0, "LOQ_ppm"])

    spec_rows, long_rows = [], []
    for ph, spec in spectra.items():
        labels = [s["label"] for s in spec]
        for i, s in enumerate(spec):
            m = re.search(r"(\d+)h", s["label"])
            t_label = float(m.group(1)) if m else np.nan
            # duplicate detection against every other spectrum of this pH
            dup = [spec[k]["label"] + f"@col{spec[k]['col']}" for k in range(len(spec))
                   if k != i and np.allclose(s["raw"], spec[k]["raw"], equal_nan=True)]
            a_alt = s["a480_raw"] - s["a800"]
            spec_rows.append(dict(
                pH=ph, file_label=s["label"], column=s["col"], label_time=t_label,
                A480_raw=s["a480_raw"], A800=s["a800"],
                A480_author_corrected=s["a480_author"], A480_minus_A800=a_alt,
                baseline_author=s["a480_raw"] - s["a480_author"],
                baseline_at_800nm=s["a800"],
                baseline_disagreement=(s["a480_raw"] - s["a480_author"]) - s["a800"],
                noise_sd_790_800nm=s["noise_790_800"],
                identical_raw_spectrum_to=";".join(dup)))
    spec_df = pd.DataFrame(spec_rows)

    for ph, df in summary.items():
        df = df.copy()
        df["time"] = df["time"].astype(float)
        sp = spec_df[spec_df.pH == ph].copy()
        # map by position: the summary uses the first spectrum labelled with that time,
        # except duplicates (pH 3.6: second '72h' column holds the 96 h data)
        for _, r in df.iterrows():
            t = r["time"]
            if t == 0:
                long_rows.append(dict(pH=ph, time=0.0, A480_author=0.0, A480_alt=0.0))
                continue
            cand = sp[(sp.label_time == t)]
            if len(cand) == 0:                      # label missing: fall back to all spectra
                cand = sp
            # among spectra carrying this time label, take the one whose author-corrected
            # A480 equals the summary value (needed for the duplicated '72h' label at pH 3.6)
            idx = (cand.A480_author_corrected - r["a480_summary"]).abs().idxmin()
            long_rows.append(dict(pH=ph, time=t, A480_author=float(r["a480_summary"]),
                                  A480_alt=float(sp.loc[idx, "A480_minus_A800"]),
                                  matched_file=sp.loc[idx, "file_label"]))
    lng = pd.DataFrame(long_rows)
    lng["ppm_author"] = lng.A480_author / SLOPE_WB
    lng["release_pct_author"] = a_to_pct(lng.A480_author)
    lng["release_pct_alt_baseline"] = a_to_pct(lng.A480_alt)
    lng["below_LOD"] = (lng.ppm_author < lod_ppm) & (lng.time > 0)
    lng["below_LOQ"] = (lng.ppm_author < loq_ppm) & (lng.time > 0)
    lng["negative_value"] = lng.release_pct_author < 0
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        spec_df.to_csv(OUT / "data_audit_spectra.csv", index=False)
        cal.to_csv(OUT / "data_audit_calibration.csv", index=False)
        lng.to_csv(OUT / "data_audit_release_points.csv", index=False)
        lng2 = lng[["pH", "time", "release_pct_author", "release_pct_alt_baseline",
                    "ppm_author", "below_LOD", "below_LOQ", "negative_value"]].rename(
            columns={"release_pct_author": "release_pct", "time": "time_h"})
        # hours: Gurkan Polat & Demirel Topel 2019, Sec. 2.2.4 (raw file labels also say 'h')
        lng2.to_csv(ROOT / "data/interim/release_long_v2.csv", index=False)
    return spec_df, cal, lng, (ppm, a)


if __name__ == "__main__":
    spec_df, cal, lng, _ = build()
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(cal.round(4).to_string(index=False))
    print(spec_df[["pH", "file_label", "A480_author_corrected", "A480_minus_A800",
                   "baseline_disagreement", "identical_raw_spectrum_to"]].round(4).to_string(index=False))
    print(lng.round(3).to_string(index=False))
