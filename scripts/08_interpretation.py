"""Interpretation on the concentration scale and across regulatory thresholds.

1. Hybrid Tobit+monotone-XGB: additive decomposition of the median ln-quotient into the linear
   backbone term per covariate plus TreeSHAP of the boosted residual (exact for both parts).
2. Accumulated local effects (ALE) of the deployed (coherent) super-learner exceedance probability at several
   thresholds (detection-level, MCL, 5 x MCL), showing how covariate effects scale with c.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold
from common import FEATURES, RES, load
from censored_models import CoherentSuperLearner, HybridTobitAFT
from importlib import import_module

coh = import_module("12_coherent_super_learner")
bench = import_module("03_censored_benchmark")


def hybrid_decomposition(X, lo, hi):
    m = HybridTobitAFT(backbone="linear", seed=0).fit(X, lo, hi)
    Xt = m.base.prep.transform(X)
    beta = m.base.th[1:-1]
    k = len(FEATURES)
    # backbone: transformed covariate columns (first k) and missing-indicator columns (rest)
    lin = Xt[:, :k] * beta[:k]
    lin = lin - lin.mean(0)
    d = xgb.DMatrix(X, missing=np.nan)
    d.set_base_margin(m._mu0(X))
    shap_tree = m.bst.predict(d, pred_contribs=True)[:, :k]
    contrib = lin + shap_tree
    tab = pd.DataFrame({
        "feature": FEATURES,
        "linear_coef_std": beta[:k],
        "mean_abs_linear": np.abs(lin).mean(0),
        "mean_abs_tree": np.abs(shap_tree).mean(0),
        "mean_abs_total": np.abs(contrib).mean(0),
        # multiplicative change in median quotient between the 10th and 90th covariate percentiles
        "fold_change_p10_p90": [np.exp(np.nanmedian(contrib[X[:, j] >= np.nanpercentile(X[:, j], 90), j])
                                       - np.nanmedian(contrib[X[:, j] <= np.nanpercentile(X[:, j], 10), j]))
                                for j in range(k)],
        "sigma": m.sigma,
    }).sort_values("mean_abs_total", ascending=False)
    pd.DataFrame(contrib, columns=FEATURES).assign(**{"feature_value_" + f: X[:, j] for j, f in enumerate(FEATURES)}) \
        .to_csv(RES / "interp_hybrid_contributions.csv", index=False)
    return tab


def ale(predict, X, j, bins=20):
    x = X[:, j]
    ok = np.isfinite(x)
    edges = np.unique(np.nanquantile(x[ok], np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, x[ok], side="right") - 1, 0, len(edges) - 2)
    Xo = X[ok]
    n_out = predict(Xo[:1]).shape[1]
    effects, counts = np.zeros((len(edges) - 1, n_out)), np.zeros(len(edges) - 1)
    for b in range(len(edges) - 1):
        rows = Xo[idx == b]
        if len(rows):
            lo_, hi_ = rows.copy(), rows.copy()
            lo_[:, j], hi_[:, j] = edges[b], edges[b + 1]
            effects[b] = (predict(hi_) - predict(lo_)).mean(0)
            counts[b] = len(rows)
    eff = np.cumsum(effects, axis=0)
    eff = eff - (eff * counts[:, None]).sum(0) / counts.sum()
    return edges[1:], eff


def main():
    df = load()
    X, Z, groups = df[FEATURES].values, bench.privileged(df), df["network"].values
    lo, hi = bench.bounds(df, "Q_reg")
    tab = hybrid_decomposition(X, lo, hi)
    tab.to_csv(RES / "interp_hybrid_importance.csv", index=False)
    print(tab.round(3).to_string())

    thr = np.asarray(bench.THRESH["Q_reg"], float)
    grid = np.unique(np.r_[thr, np.geomspace(thr.min(), thr.max(), 9)])
    inner = lambda X_, lo_, g_: StratifiedGroupKFold(5, shuffle=True, random_state=0).split(
        X_, (lo_ > 0).astype(int), g_)
    sl = CoherentSuperLearner(coh.full_library(2024, grid), grid, inner).fit(X, lo, hi, Z, groups=groups)
    print("SL weights", {k: round(v, 3) for k, v in sl.used_.items()})
    ale_thr = np.array([0.25, 1.0, 5.0])
    rows = []
    for j, f in enumerate(FEATURES):
        xs, eff = ale(lambda A: sl.exceed(A, ale_thr), X, j)
        for i, xv in enumerate(xs):
            rows += [dict(feature=f, x=xv, threshold=c, ale=eff[i, k]) for k, c in enumerate(ale_thr)]
    a = pd.DataFrame(rows)
    a.to_csv(RES / "interp_ale_superlearner.csv", index=False)
    rng = a.groupby(["feature", "threshold"]).ale.agg(lambda v: v.max() - v.min()).unstack()
    print("ALE range of exceedance probability by threshold:\n", rng.round(3).to_string())


if __name__ == "__main__":
    main()
