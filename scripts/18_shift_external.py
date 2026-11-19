"""External test of the location-shift rule at benchmarks above the principal one.

UCMR 5 reports PFOA and PFOS from 4 ng/L, so system outcomes can be formed for Q >= 2.5 (PFOA or PFOS
>= 10 ng/L, PFHxS or PFNA >= 25 ng/L) and Q >= 5 (20 and 50 ng/L) as well as Q >= 1.
The occurrence-score replica of 16_single_index_external supplies one ranking. Its probability scale comes
only from the wells, in two label-free ways:
  direct  - logistic calibration of the known-status outcome at the target threshold;
  shifted - the Q >= 1 calibration with its intercept moved by the across-threshold slope estimated in
            17_location_shift (a(c) = a(1) + slope * ln c), so one calibration serves every threshold.
The coherent ensemble is evaluated at the same thresholds on its 2-km lattice, rasterized to the 1-km grid.
Two steps: `python 18_shift_external.py calib` (wells only), then
`python 18_shift_external.py evaluate` (reads the staged UCMR 5 and Census files).
Outputs: results/shift_external_calibration.json, results/shift_external.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import json  # noqa: E402
from importlib import import_module  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RAS = ROOT / "data_extracted" / "rasters"
EPS = 1e-4
THR = [1.0, 2.5, 5.0]


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


def calib():
    from sklearn.base import clone
    from sklearn.linear_model import LogisticRegression
    from common import FEATURES, load, model_zoo, splits
    bench = import_module("03_censored_benchmark")
    df = load()
    X, occ = df[FEATURES].values, df["pfas_sum"].values.astype(int)
    model = model_zoo()["XGBoost"]
    oof = np.zeros(len(df))
    for tr, te in splits(df, occ, "network"):
        oof[te] = clone(model).fit(X[tr], occ[tr]).predict_proba(X[te])[:, 1]
    lo, hi = bench.bounds(df, "Q_reg")
    out = {"direct": {}}
    for c in THR:
        k = (lo >= c) | (hi < c)
        y = (lo[k] >= c).astype(int)
        lr = LogisticRegression(C=1e4, max_iter=2000).fit(logit(oof[k])[:, None], y)
        out["direct"][str(c)] = {"a": float(lr.intercept_[0]), "b": float(lr.coef_[0, 0]),
                                 "n_known": int(k.sum()), "n_pos": int(y.sum())}
    fit = pd.read_csv(RES / "location_shift_fit.csv").set_index("target").loc["Q_reg"]
    out["shift_slope"] = float(fit.a_slope)
    a1, b1 = out["direct"]["1.0"]["a"], out["direct"]["1.0"]["b"]
    out["shifted"] = {str(c): {"a": a1 + out["shift_slope"] * np.log(c), "b": b1} for c in THR}
    (RES / "shift_external_calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


def evaluate():
    import statsmodels.api as sm
    from sklearn.metrics import brier_score_loss, roc_auc_score
    val = import_module("10_ucmr5_validation")
    cal = json.loads((RES / "shift_external_calibration.json").read_text())
    raw = np.load(RES / "maps" / "p_single_index_ge1_public.npz")["raw"]
    lat = np.load(RES / "maps" / "threshold_lattice_public.npz")
    grid = lat["grid"]
    shape = tuple(lat["shape"])
    det = np.load(RAS / "tokranov_prob_public.npz")["prob"]
    maps = {}
    for c in THR:
        maps[("Published occurrence (raw)", c)] = det
        j = int(np.argmin(np.abs(grid - c)))
        assert abs(grid[j] - c) < 1e-6
        arr = np.full(shape, np.nan, np.float32)
        arr[lat["rows"], lat["cols"]] = lat["P"][:, j]
        maps[("Coherent ensemble", c)] = arr
        for kind in ("direct", "shifted"):
            k = cal[kind][str(c)]
            maps[(f"Single index ({kind})", c)] = expit(k["a"] + k["b"] * logit(raw)).astype(np.float32)
    hdr = json.loads((RAS / "grid_header.json").read_text())
    nrows, xll, yll, cs = int(hdr["nrows"]), hdr["xllcorner"], hdr["yllcorner"], hdr["cellsize"]
    fac = val.load_ucmr()
    d = pd.read_csv(val.UC / "UCMR5_All.txt", sep="\t", encoding="latin-1", dtype=str,
                    usecols=["PWSID", "FacilityID", "Contaminant", "AnalyticalResultsSign", "AnalyticalResultValue"])
    d = d[d.Contaminant.isin(val.MCL_UGL)]
    d = d.assign(v=pd.to_numeric(d.AnalyticalResultValue, errors="coerce"), det=d.AnalyticalResultsSign.eq("="))
    d["q"] = np.where(d.det, d.v / d.Contaminant.map(val.MCL_UGL), 0.0)
    qmax = d.groupby(["PWSID", "FacilityID"]).q.max()
    fac = fac.set_index(["PWSID", "FacilityID"])
    for c in THR:
        fac[f"y{c}"] = (qmax.reindex(fac.index).fillna(0) >= c - 1e-9)
    fac = fac.reset_index()
    sysd = val.system_table(fac, ("GW",), True)
    ys = fac.groupby("PWSID")[[f"y{c}" for c in THR]].any()
    sysd = sysd.join(ys)
    assert (sysd["y1.0"] == sysd.y_mcl).all()
    z = val.locate(sysd)
    z["row"] = (nrows - 1 - np.floor((z.y - yll) / cs)).astype(int)
    z["col"] = np.floor((z.x - xll) / cs).astype(int)
    names = [f"{m}|{c}" for m, c in maps]
    for (m, c), arr in maps.items():
        z[f"{m}|{c}"] = val.window_mean(arr, z.row.values, z.col.values)
    s = sysd.join(z.groupby("PWSID")[names].mean(), how="inner").dropna(subset=names)
    single = s.n_fac.values == 1
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, single.sum(), single.sum()) for _ in range(1000)]
    rows = []
    for (m, c) in maps:
        y = s[f"y{c}"].astype(int).values
        p = s[f"{m}|{c}"].values
        yy, pp = y[single], p[single]
        oe = [yy[i].sum() / pp[i].sum() for i in boots]
        slope = float(sm.GLM(y, sm.add_constant(logit(p)), family=sm.families.Binomial()).fit().params[1])
        rows.append(dict(map=m, threshold=c, n=len(y), positives=int(y.sum()), AUC=roc_auc_score(y, p),
                         Brier=brier_score_loss(y, p), calibration_slope=slope, expected=p.sum(),
                         single_n=int(single.sum()), single_positives=int(yy.sum()), single_obs=yy.mean(),
                         single_pred=pp.mean(), single_OE=yy.sum() / pp.sum(),
                         single_OE_lo=np.percentile(oe, 2.5), single_OE_hi=np.percentile(oe, 97.5),
                         single_Brier=brier_score_loss(yy, pp)))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "shift_external.csv", index=False)
    pd.set_option("display.width", 240)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    calib() if sys.argv[1:] == ["calib"] else evaluate()
