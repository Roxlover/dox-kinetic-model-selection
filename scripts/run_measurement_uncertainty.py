"""
Propagates the two quantifiable measurement uncertainties of the UV-Vis workflow into
kinetic model selection:
  (1) baseline choice: the workbook subtracts a hand-picked constant per spectrum; the
      alternative defensible choice is the 800 nm value. Each spectrum's baseline is drawn
      uniformly between the two choices (independently per spectrum);
  (2) calibration slope: normal with the through-origin standard error.
Run:  python scripts/run_measurement_uncertainty.py --N 500

Modes (the Monte Carlo logic, seed handling and all other parameters are the same in both):
  default    all ten observations per pH; slope SE from all workbook calibration rows (Kalibrasyon!I9:J14,
             which include an assumed (0, 0) row). Writes to reports/tables and reports/figures.
  --primary  primary data set of the manuscript: slope SE from the five measured standards only (the (0, 0)
             row is dropped), and the two observations whose spectra duplicate an earlier spectrum are
             excluded (pH 3.6, 96 h; pH 5.5, 144 h), giving n = 9, 9 and 10.
             Writes to reports/measurement_uncertainty_primary/.
--draws is an alias of --N; --outdir writes all outputs of either mode to one other folder.
Every run also writes measurement_uncertainty_run_info.json (mode, seed, draws, calibration points,
slope SE, excluded observations, n per pH).
Example (manuscript Table II):  python scripts/run_measurement_uncertainty.py --primary --draws 4000 --seed 7
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audit import raw_audit
from src.audit.raw_audit import SLOPE_WB, VOLUME_ML, LOADED_MG, a_to_pct, build, calibration_stats
from src.simulation.fastfit import rank_models
from src.features.kinetics_v2 import MODEL_ORDER

# (pH, time in h) of the observations whose spectrum duplicates an earlier one (see data_audit_spectra.csv):
# pH 3.6 96 h is byte-identical to a spectrum labelled 72 h; pH 5.5 144 h equals 120 h after baseline correction.
DUPLICATED_OBSERVATIONS = ((3.6, 96.0), (5.5, 144.0))


def select_calibration(ppm, a, primary):
    """Calibration rows used for the slope SE: all workbook rows (default) or measured standards only."""
    ppm, a = np.asarray(ppm, float), np.asarray(a, float)
    if primary:
        keep = ~((ppm == 0) & (a == 0))
        ppm, a = ppm[keep], a[keep]
    return ppm, a


def select_points(pts, primary):
    """Release points used for the draws: all (default) or without the duplicated observations."""
    if not primary:
        return pts, []
    dup = np.zeros(len(pts), dtype=bool)
    for ph, t in DUPLICATED_OBSERVATIONS:
        dup |= ((pts.pH == ph) & (pts.time == t)).values
    excluded = [dict(pH=float(r.pH), time_h=float(r.time)) for r in pts[dup].itertuples()]
    return pts[~dup], excluded


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", "--draws", dest="N", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--primary", action="store_true", help="primary data set (5-standard calibration, duplicates excluded)")
    ap.add_argument("--outdir", default=None, help="write all outputs here instead of the default folders")
    a = ap.parse_args(argv)
    if a.outdir:
        OUT = FIG = Path(a.outdir)
    elif a.primary:
        OUT = FIG = ROOT / "reports/measurement_uncertainty_primary"
    else:
        OUT, FIG = ROOT / "reports/tables", ROOT / "reports/figures"
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

    spec, cal, pts, (cal_ppm, cal_a) = build(write=False)
    cal_ppm, cal_a = select_calibration(cal_ppm, cal_a, a.primary)
    if a.primary:
        cal = calibration_stats(cal_ppm, cal_a)
    slope_se = float(cal.loc[0, "slope_se"])
    pts, excluded = select_points(pts, a.primary)
    rng = np.random.default_rng(a.seed)

    def rank(t, y):
        n, ac, w = rank_models(t, y)
        return n, ac, w

    rows_det, rows_mc, bands = [], [], []
    for ph, g in pts.groupby("pH"):
        g = g[g.time > 0].sort_values("time")
        t = g.time.values.astype(float)
        # deterministic scenarios
        for label, col in (("author baseline", "release_pct_author"), ("A480-A800 baseline", "release_pct_alt_baseline")):
            y = g[col].values
            n, ac, w = rank(t, y); j = int(np.argmin(ac))
            rows_det.append(dict(pH=ph, scenario=label, best=n[j], best_weight=round(float(w[j]), 3),
                                 Q_final_pct=round(float(y[-1]), 2),
                                 second=n[int(np.argsort(ac)[1])]))
        # Monte-Carlo
        a_auth, a_alt = g.A480_author.values, g.A480_alt.values
        wins = {m: 0 for m in MODEL_ORDER}; wsum = {m: 0.0 for m in MODEL_ORDER}; Q = []
        for _ in range(a.N):
            u = rng.uniform(0, 1, size=len(t))
            a480 = a_auth + u * (a_alt - a_auth)
            slope = rng.normal(SLOPE_WB, slope_se)
            y = a_to_pct(a480, slope)
            Q.append(y)
            n, ac, w = rank(t, y)
            wins[n[int(np.argmin(ac))]] += 1
            for nm, wi in zip(n, w): wsum[nm] += wi
        Q = np.array(Q)
        for m in MODEL_ORDER:
            rows_mc.append(dict(pH=ph, model=m, win_frequency=wins[m] / a.N, mean_akaike_weight=wsum[m] / a.N))
        for k, tt in enumerate(t):
            bands.append(dict(pH=ph, time=tt, q05=np.percentile(Q[:, k], 5), q50=np.percentile(Q[:, k], 50),
                              q95=np.percentile(Q[:, k], 95), author=g.release_pct_author.values[k]))
    pd.DataFrame(rows_det).to_csv(OUT / "baseline_sensitivity.csv", index=False)
    mc = pd.DataFrame(rows_mc); mc.to_csv(OUT / "measurement_uncertainty_selection.csv", index=False)
    bd = pd.DataFrame(bands); bd.to_csv(OUT / "measurement_uncertainty_bands.csv", index=False)
    info = dict(mode="primary" if a.primary else "default", seed=a.seed, draws=a.N,
                workbook=str(raw_audit.RAW.name), calibration_points_ppm=[float(x) for x in cal_ppm],
                calibration_slope_used=SLOPE_WB, calibration_slope_se=slope_se,
                volume_ml=VOLUME_ML, loaded_mg=LOADED_MG, excluded_observations=excluded,
                n_points={str(ph): int((g.time > 0).sum()) for ph, g in pts.groupby("pH")})
    (OUT / "measurement_uncertainty_run_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))
    print(pd.DataFrame(rows_det).to_string(index=False))
    for ph, g in mc.groupby("pH"):
        print(f"\npH {ph}:"); print(g.sort_values("win_frequency", ascending=False).head(4).round(3).to_string(index=False))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (ph, g) in zip(axs, bd.groupby("pH")):
        ax.fill_between(g.time, g.q05, g.q95, alpha=.3, label="90% band (baseline + slope)")
        ax.plot(g.time, g.q50, "-", lw=1); ax.plot(g.time, g.author, "ko", ms=4, label="workbook (author) values")
        ax.axhline(0, color="grey", lw=.5); ax.set_title(f"pH {ph}"); ax.set_xlabel("Time (h)")
    axs[0].set_ylabel("Cumulative release (% of loaded)"); axs[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIG / "measurement_uncertainty_bands.png", dpi=200)


if __name__ == "__main__":
    main()
