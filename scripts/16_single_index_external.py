"""External, label-free test of the single-index map (ranking from occurrence, scale from well concentrations).

1. Occurrence score: XGBoost (the model class of the national occurrence study) fitted to the published
   binary occurrence response of all 1,238 wells and applied to the public-supply-depth grid.
2. Well calibration: network-grouped out-of-fold occurrence scores of the wells, logistic regression of
   the known-status Q >= 1 indicator on the logit score. No UCMR 5 information is used.
3. UCMR 5 evaluation on the primary cohort (4,857 untreated groundwater-only systems), with the same
   service-ZIP location rule and 5 x 5 km window as 10_ucmr5_validation, against the published occurrence
   map, the coherent ensemble (deployed) and the censored ensemble.
Two steps: `python 16_single_index_external.py maps` (model and national map; reads no downloaded files),
then `python 16_single_index_external.py evaluate` (reads the staged UCMR 5 and Census files).
Outputs: results/maps/p_single_index_ge1_public.npz, results/single_index_external.csv,
results/single_index_system_predictions.csv, results/single_index_calibration.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import json  # noqa: E402
from importlib import import_module  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RAS = ROOT / "data_extracted" / "rasters"
EPS = 1e-4


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def single_index_map():
    (RES / "maps").mkdir(parents=True, exist_ok=True)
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
    known = (lo >= 1) | (hi < 1)
    y = (lo[known] >= 1).astype(int)
    cal = LogisticRegression(C=1e4, max_iter=1000).fit(logit(oof[known])[:, None], y)
    full = clone(model).fit(X, occ)
    g = np.load(RAS / "inputs_public.npz")
    det = np.load(RAS / "tokranov_prob_public.npz")["prob"]
    mask = np.isfinite(det)
    Xc = np.column_stack([g[f][mask] for f in FEATURES]).astype(float)
    raw = full.predict_proba(Xc)[:, 1]
    raw_map = np.full(det.shape, np.nan, np.float32)
    cal_map = np.full(det.shape, np.nan, np.float32)
    raw_map[mask] = raw
    cal_map[mask] = cal.predict_proba(logit(raw)[:, None])[:, 1]
    np.savez_compressed(RES / "maps" / "p_single_index_ge1_public.npz", p=cal_map, raw=raw_map)
    info = {"intercept": float(cal.intercept_[0]), "slope": float(cal.coef_[0, 0]), "wells_known": int(known.sum()),
            "wells_positive": int(y.sum()), "oof_auc_occurrence": float(roc_auc_score(occ, oof)),
            "oof_auc_q1": float(roc_auc_score(y, oof[known])),
            "area_mean_raw": float(np.nanmean(raw)), "area_mean_calibrated": float(np.nanmean(cal_map[mask])),
            "corr_raw_vs_published": float(np.corrcoef(raw, det[mask])[0, 1])}
    (RES / "single_index_calibration.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


def slope(y, p):
    lp = logit(p)
    return float(sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1])


def evaluate():
    val = import_module("10_ucmr5_validation")
    z_ = np.load(RES / "maps" / "p_single_index_ge1_public.npz")
    raw_map, cal_map = z_["raw"], z_["p"]
    det = np.load(RAS / "tokranov_prob_public.npz")["prob"]
    maps = {"Published occurrence": det, "Occurrence replica (raw)": raw_map,
            "Single index (well-calibrated)": cal_map,
            "Coherent ensemble": np.load(RES / "maps" / "p_Q_reg_ge1_public.npz")["p"],
            "Censored ensemble": np.load(RES / "maps_sl2" / "p_Q_reg_ge1_public.npz")["p"]}
    hdr = json.loads((RAS / "grid_header.json").read_text())
    nrows, xll, yll, cs = int(hdr["nrows"]), hdr["xllcorner"], hdr["yllcorner"], hdr["cellsize"]
    fac = val.load_ucmr()
    sysd = val.system_table(fac, ("GW",), True)
    z = val.locate(sysd)
    z["row"] = (nrows - 1 - np.floor((z.y - yll) / cs)).astype(int)
    z["col"] = np.floor((z.x - xll) / cs).astype(int)
    for name, arr in maps.items():
        z[name] = val.window_mean(arr, z.row.values, z.col.values)
    s = sysd.join(z.groupby("PWSID")[list(maps)].mean(), how="inner").dropna(subset=list(maps))
    y = s.y_mcl.astype(int).values
    single = s.n_fac.values == 1
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, single.sum(), single.sum()) for _ in range(1000)]
    rows = []
    for name in maps:
        p = s[name].values
        ys, ps = y[single], p[single]
        oe = [ys[i].sum() / ps[i].sum() for i in boots]
        rows.append(dict(map=name, n=len(y), AUC=roc_auc_score(y, p), Brier=brier_score_loss(y, p),
                         calibration_slope=slope(y, p), mean_pred=p.mean(),
                         single_n=int(single.sum()), single_obs=ys.mean(), single_pred=ps.mean(),
                         single_OE=ys.sum() / ps.sum(), single_OE_lo=np.percentile(oe, 2.5),
                         single_OE_hi=np.percentile(oe, 97.5), single_Brier=brier_score_loss(ys, ps),
                         expected_per_system=p.sum(), observed=int(y.sum())))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "single_index_external.csv", index=False)
    s.to_csv(RES / "single_index_system_predictions.csv")
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    single_index_map() if sys.argv[1:] == ["maps"] else evaluate()
