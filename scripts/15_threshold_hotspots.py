"""Threshold-specific national rankings from the deployed coherent super learner (public-supply depth).

A recalibrated occurrence map keeps one cell ranking for every benchmark. The coherent exceedance
curves can rank cells differently at different thresholds. This script quantifies that on a 2-km
lattice (every second row and column of the 1-km grid):
  * P(Q >= c) on the super-learner grid c = 0.25 ... 5 (13 values);
  * Spearman correlations among thresholds and with the published occurrence map;
  * overlap of the top-decile cells at each threshold with the Q >= 0.25 and occurrence top deciles;
  * the upper-decile quotient q90 (P(Q >= q90) = 0.10, log-interpolated on the grid) and the
    conditional severity P(Q >= 5) / P(Q >= 0.25).
Outputs: results/models/coherent_sl_Q_reg.pkl, results/maps/threshold_lattice_public.npz,
results/threshold_hotspots.csv, results/threshold_spearman.csv
"""
from importlib import import_module

import cloudpickle
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold
from common import FEATURES, RES, ROOT, load
from censored_models import CoherentSuperLearner

coh = import_module("12_coherent_super_learner")
bench = import_module("03_censored_benchmark")
RAS = ROOT / "data_extracted" / "rasters"
STEP = 2
SHOW = [0.25, 0.5, 1.0, 2.5, 5.0]


def inner(X, lo, groups):
    return StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, (lo > 0).astype(int), groups)


def fitted_model():
    f = RES / "models" / "coherent_sl_Q_reg.pkl"
    if f.exists():
        return cloudpickle.loads(f.read_bytes())
    df = load()
    X, Z, groups = df[FEATURES].values, bench.privileged(df), df["network"].values
    lo, hi = bench.bounds(df, "Q_reg")
    thr = np.asarray(bench.THRESH["Q_reg"], float)
    grid = np.unique(np.r_[thr, np.geomspace(thr.min(), thr.max(), 9), 0.25, 1.0, 2.5])
    sl = CoherentSuperLearner(coh.full_library(2024, grid), grid, inner).fit(X, lo, hi, Z, groups=groups)
    f.parent.mkdir(exist_ok=True)
    f.write_bytes(cloudpickle.dumps(sl))
    print("weights", {k: round(v, 3) for k, v in sl.used_.items()}, flush=True)
    return sl


def top_decile(v):
    return v >= np.quantile(v, 0.9)


def main():
    (RES / "maps").mkdir(parents=True, exist_ok=True)
    sl = fitted_model()
    g = np.load(RAS / "inputs_public.npz")
    det = np.load(RAS / "tokranov_prob_public.npz")["prob"]
    lat = np.zeros(det.shape, bool)
    lat[::STEP, ::STEP] = True
    mask = lat & np.isfinite(det)
    Xc = np.column_stack([g[f][mask] for f in FEATURES]).astype(float)
    grid = sl.grid
    P = np.vstack(Parallel(n_jobs=3)(delayed(sl.exceed)(ch, grid) for ch in np.array_split(Xc, 60))).astype(np.float32)
    rows, cols = np.nonzero(mask)
    np.savez_compressed(RES / "maps" / "threshold_lattice_public.npz", P=P, grid=grid, rows=rows, cols=cols,
                        shape=np.array(det.shape), det=det[mask].astype(np.float32))
    d = det[mask]
    idx = {c: int(np.argmin(np.abs(grid - c))) for c in SHOW}
    # rank agreement
    names = ["Occurrence"] + [f"Q>={c:g}" for c in SHOW]
    M = np.column_stack([d] + [P[:, idx[c]] for c in SHOW])
    rho = spearmanr(M).correlation
    pd.DataFrame(rho, index=names, columns=names).to_csv(RES / "threshold_spearman.csv")
    # hotspot overlap
    base_lo, base_det = top_decile(P[:, idx[0.25]]), top_decile(d)
    out = []
    for c in SHOW:
        h = top_decile(P[:, idx[c]])
        out.append(dict(threshold=c, share_in_low_top=float((h & base_lo).sum() / h.sum()),
                        share_in_occ_top=float((h & base_det).sum() / h.sum()),
                        mean_p=float(P[:, idx[c]].mean())))
    hs = pd.DataFrame(out)
    # upper-decile quotient and conditional severity
    lg = np.log(grid)
    q90 = np.full(len(P), np.nan, np.float32)
    above = P[:, -1] >= 0.1
    below = P[:, 0] < 0.1
    mid = ~above & ~below
    Pm = P[mid]
    j = (Pm >= 0.1).sum(1) - 1  # last grid index with P >= 0.1 (curves are non-increasing)
    p0, p1 = Pm[np.arange(len(Pm)), j], Pm[np.arange(len(Pm)), j + 1]
    w = (p0 - 0.1) / np.maximum(p0 - p1, 1e-9)
    q90[mid] = np.exp(lg[j] + w * (lg[j + 1] - lg[j]))
    q90[above], q90[below] = grid[-1], grid[0]
    sev = P[:, idx[5.0]] / np.maximum(P[:, idx[0.25]], 1e-6)
    np.savez_compressed(RES / "maps" / "threshold_derived_public.npz", q90=q90, severity=sev.astype(np.float32),
                        rows=rows, cols=cols, shape=np.array(det.shape))
    hs["share_q90_ge1"] = float(np.mean(q90 >= 1))
    hs.to_csv(RES / "threshold_hotspots.csv", index=False)
    print(pd.DataFrame(rho, index=names, columns=names).round(3).to_string())
    print(hs.round(3).to_string(index=False))
    print("q90 quantiles", np.nanquantile(q90, [0.1, 0.5, 0.9, 0.99]).round(3),
          "severity quantiles", np.quantile(sev, [0.1, 0.5, 0.9, 0.99]).round(3),
          "rho(severity, occurrence)", round(spearmanr(sev, d).correlation, 3))


if __name__ == "__main__":
    main()
