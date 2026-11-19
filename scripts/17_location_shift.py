"""Location-shift test of the single-index decomposition (rank from occurrence, scale from concentrations).

Network-grouped out-of-fold occurrence scores s (XGBoost on the published binary occurrence response, the
model class of the national occurrence study; same folds as 16_single_index_external) are calibrated to each
concentration threshold c by logistic regression on the known-status wells:

    logit P(C >= c | s) = a(c) + b(c) logit(s).

If environmental gradients shift the log-concentration distribution without changing its shape (a location
model, ln C = mu(x) + sigma * eps), the occurrence score is a monotone function of mu(x), a(c) declines
linearly in ln c with slope -1/sigma_L (sigma_L, the logistic scale of the latent error), and b(c) does not
depend on c. Intervals: 1,000 network-cluster bootstrap resamples of the wells (scores held fixed).
Reads only this study's outputs (no downloaded files).
Outputs: results/location_shift_coefficients.csv, results/location_shift_fit.csv,
         results/location_shift_curves.csv
"""
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from common import FEATURES, RES, load, model_zoo, splits  # noqa: E402

bench = import_module("03_censored_benchmark")
EPS = 1e-4
B = 1000
MIN_CLASS = 15
REF = {"Q_reg": 1.0, "PFOA": 4.0, "PFOS": 4.0}          # principal benchmark of each target
GRID = {"Q_reg": np.geomspace(0.15, 8, 15), "PFOA": np.geomspace(0.6, 30, 15), "PFOS": np.geomspace(0.6, 30, 15)}
CURVE_Q = [0.25, 0.5, 1.0, 2.5, 5.0]


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit(z, y):
    lr = LogisticRegression(C=1e4, max_iter=2000).fit(z[:, None], y)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def boot_one(seed, z, lo, hi, groups, thr):
    rng = np.random.default_rng(seed)
    nets = np.unique(groups)
    pick = rng.choice(nets, len(nets), replace=True)
    idx = np.concatenate([np.flatnonzero(groups == g) for g in pick])
    out = []
    for c in thr:
        k = idx[(lo[idx] >= c) | (hi[idx] < c)]
        y = (lo[k] >= c).astype(int)
        out.append(fit(z[k], y) if MIN_CLASS // 3 <= y.sum() <= len(y) - MIN_CLASS // 3 else (np.nan, np.nan))
    return np.array(out)


def line(x, a, w=None):
    w = np.ones_like(x) if w is None else w
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], a * np.sqrt(w), rcond=None)[0]
    pred = X @ beta
    r2 = 1 - np.sum(w * (a - pred) ** 2) / np.sum(w * (a - np.average(a, weights=w)) ** 2)
    return beta, r2


def main():
    df = load()
    X, occ, groups = df[FEATURES].values, df["pfas_sum"].values.astype(int), df["network"].values
    model = model_zoo()["XGBoost"]
    s = np.zeros(len(df))
    for tr, te in splits(df, occ, "network"):
        s[te] = clone(model).fit(X[tr], occ[tr]).predict_proba(X[te])[:, 1]
    z = logit(s)
    print("OOF occurrence AUC", round(roc_auc_score(occ, s), 3))

    coef, fits, curves = [], [], []
    for t, grid in GRID.items():
        lo, hi = bench.bounds(df, t)
        thr = []
        for c in grid:
            k = (lo >= c) | (hi < c)
            npos = int((lo[k] >= c).sum())
            if npos >= MIN_CLASS and k.sum() - npos >= MIN_CLASS:
                thr.append(c)
        thr = np.asarray(thr)
        est = []
        for c in thr:
            k = (lo >= c) | (hi < c)
            y = (lo[k] >= c).astype(int)
            a, b = fit(z[k], y)
            est.append((a, b, int(k.sum()), int(y.sum()), roc_auc_score(y, s[k])))
        est = np.array(est)
        boots = np.stack(Parallel(n_jobs=8)(delayed(boot_one)(i, z, lo, hi, groups, thr) for i in range(B)))
        x = np.log(thr / REF[t])
        for j, c in enumerate(thr):
            ba, bb = boots[:, j, 0], boots[:, j, 1]
            coef.append(dict(target=t, threshold=c, rel_threshold=c / REF[t], a=est[j, 0], b=est[j, 1],
                             a_lo=np.nanpercentile(ba, 2.5), a_hi=np.nanpercentile(ba, 97.5),
                             b_lo=np.nanpercentile(bb, 2.5), b_hi=np.nanpercentile(bb, 97.5),
                             n_known=int(est[j, 2]), n_pos=int(est[j, 3]), auc=est[j, 4]))
        w = 1 / np.nanvar(boots[:, :, 0], axis=0)
        (a0, a1), r2a = line(x, est[:, 0], w)
        (b0, b1), r2b = line(x, est[:, 1], 1 / np.nanvar(boots[:, :, 1], axis=0))
        sl_a, sl_b, cv_b = [], [], []
        for i in range(B):
            ok = np.isfinite(boots[i, :, 0])
            if ok.sum() >= 4:
                sl_a.append(line(x[ok], boots[i, ok, 0], w[ok])[0][1])
                sl_b.append(line(x[ok], boots[i, ok, 1], np.ones(ok.sum()))[0][1])
        fits.append(dict(target=t, n_thresholds=len(thr), a_slope=a1, a_slope_lo=np.percentile(sl_a, 2.5),
                         a_slope_hi=np.percentile(sl_a, 97.5), a_r2=r2a, latent_logistic_scale=-1 / a1,
                         b_mean=float(np.average(est[:, 1], weights=1 / np.nanvar(boots[:, :, 1], axis=0))),
                         b_min=est[:, 1].min(), b_max=est[:, 1].max(), b_slope=b1,
                         b_slope_lo=np.percentile(sl_b, 2.5), b_slope_hi=np.percentile(sl_b, 97.5)))
        if t == "Q_reg":
            sg = np.linspace(0.01, 0.99, 197)
            for c in CURVE_Q:
                k = (lo >= c) | (hi < c)
                y = (lo[k] >= c).astype(int)
                a, b = fit(z[k], y)
                bc = np.array([boot_one(i, z, lo, hi, groups, [c])[0] for i in range(300)])
                pb = 1 / (1 + np.exp(-(bc[:, :1] + bc[:, 1:] * logit(sg)[None, :])))
                p = 1 / (1 + np.exp(-(a + b * logit(sg))))
                for v, pp, l, h in zip(sg, p, np.nanpercentile(pb, 2.5, 0), np.nanpercentile(pb, 97.5, 0)):
                    curves.append(dict(threshold=c, score=v, p=pp, p_lo=l, p_hi=h))
    pd.DataFrame(coef).to_csv(RES / "location_shift_coefficients.csv", index=False)
    pd.DataFrame(fits).to_csv(RES / "location_shift_fit.csv", index=False)
    pd.DataFrame(curves).to_csv(RES / "location_shift_curves.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(coef).round(3).to_string(index=False))
    print(pd.DataFrame(fits).round(3).to_string(index=False))
    cv = pd.DataFrame(curves)
    print(cv[np.isclose(cv.score, 0.5, atol=0.003)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
