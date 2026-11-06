"""Coherent super learner: censored learners + per-threshold classifiers + monotone rearrangement.

Motivation (11_framework_checks): on the threshold-integrated Brier score (IBS), strong
per-threshold classifiers beat the censored-only super learner by 2-7 % under
leave-network-out CV, while their exceedance curves are non-monotone.

Estimator (same outer folds and inner network-grouped CV as 04_super_learner):
  E_raw(c|x) = sum_k w_k E_k(c|x),  w on the simplex, k over censored learners AND
               per-threshold classifiers (fitted on the SL grid),
  w = argmin  sum_c 1/|K_c| sum_{i in K_c} (1{L_i >= c} - E_raw^(-i)(c|x_i))^2,
  E_SL(.|x) = decreasing rearrangement of E_raw(.|x) over the grid.
Rearrangement restores coherence. For a well whose status is known at every grid threshold
the observed indicator vector is itself non-increasing, so by the rearrangement inequality
sorting cannot increase that well's summed Brier score.

Variants written per fold: SL-censored (censored members only; reproduces 04), SL-mixed-raw,
SL-mixed-R (rearranged), PT-*-R (each classifier rearranged alone) and all base members.
Output: results/sl3_{target}_{scheme}_folds.csv, _weights.csv, _oof_{model}.npy
(per-fold results are cached in results/sl3_cache/ so an interrupted run resumes)
"""
import sys
import time
from importlib import import_module

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from common import FEATURES, RES, load, model_zoo, splits
from censored_models import ThresholdClassifiers, clone_learner

bench = import_module("03_censored_benchmark")
sl2 = import_module("04_super_learner")
bounds, privileged, evaluate, THRESH = bench.bounds, bench.privileged, bench.evaluate, bench.THRESH
PT = ["GAM-spline", "ExtraTrees", "LR-L1", "RF"]


def full_library(seed, grid):
    lib = sl2.library(seed)
    z = model_zoo()
    for n in PT:
        lib[f"PT-{n}"] = ThresholdClassifiers(z[n], grid)
    return lib


def simplex_weights(P, lo, hi, grid):
    known = (lo[:, None] >= grid[None, :]) | (hi[:, None] < grid[None, :])
    Y = (lo[:, None] >= grid[None, :]).astype(float)
    A, b = P[:, known].T, Y[known]
    wt = (1.0 / known.sum(0))[np.nonzero(known)[1]]
    k = P.shape[0]
    res = minimize(lambda w: np.sum(wt * (A @ w - b) ** 2), np.full(k, 1 / k),
                   jac=lambda w: 2 * A.T @ (wt * (A @ w - b)), method="SLSQP", bounds=[(0, 1)] * k,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return np.round(res.x, 4)


def rearrange(P):
    return -np.sort(-P, axis=1)


CACHE = RES / "sl3_cache"


def run_fold(target, scheme, X, Z, lo, hi, groups, tr, te, thr, grid, k):
    import joblib
    cf = CACHE / f"{target}_{scheme}_{k}.pkl"
    if cf.exists():
        return joblib.load(cf)
    t0 = time.time()
    lib = full_library(2024 + k, grid)
    names = list(lib)
    inner = sl2.inner_splitter(scheme, k)
    Xt, lot, hit, Zt, gt = X[tr], lo[tr], hi[tr], Z[tr], groups[tr]
    P = np.zeros((len(names), len(tr), len(grid)))
    for itr, ite in inner(Xt, lot, gt):
        for m, n in enumerate(names):
            mdl = clone_learner(lib[n]).fit(Xt[itr], lot[itr], hit[itr], Zt[itr])
            P[m][ite] = mdl.exceed(Xt[ite], grid)
    cens = [i for i, n in enumerate(names) if not n.startswith("PT-")]
    w_cens = np.zeros(len(names))
    w_cens[cens] = simplex_weights(P[cens], lot, hit, grid)
    w_all = simplex_weights(P, lot, hit, grid)
    fitted = {n: clone_learner(lib[n]).fit(Xt, lot, hit, Zt) for n in names}
    G = {n: fitted[n].exceed(X[te], grid) for n in names}
    col = np.searchsorted(grid, thr)
    combo = lambda w: sum(w[i] * G[n] for i, n in enumerate(names) if w[i] > 0) / w[w > 0].sum()
    preds = {n: G[n][:, col] for n in names}
    preds["SL-censored"] = combo(w_cens)[:, col]
    raw = combo(w_all)
    preds["SL-mixed-raw"] = raw[:, col]
    preds["SL-mixed-R"] = rearrange(raw)[:, col]
    for n in PT:
        preds[f"PT-{n}-R"] = rearrange(G[f"PT-{n}"])[:, col]
    rows = []
    for n, Pt in preds.items():
        r, viol = evaluate(Pt, lo[te], hi[te], thr)
        rows += [dict(x, model=n, fold=k, violation=viol) for x in r]
    W = dict(target=target, scheme=scheme, fold=k, **{f"cens|{n}": w_cens[i] for i, n in enumerate(names)},
             **{f"mixed|{n}": w_all[i] for i, n in enumerate(names)})
    print(f"  {target}|{scheme} fold {k} {time.time() - t0:.0f}s", flush=True)
    out = (target, scheme, rows, W, te, preds)
    CACHE.mkdir(exist_ok=True)
    joblib.dump(out, cf)
    return out


def main():
    df = load()
    X, Z, groups = df[FEATURES].values, privileged(df), df["network"].values
    targets = sys.argv[1:] or ["Q_reg", "PFOA", "PFOS", "sum_det"]
    jobs, meta = [], {}
    for target in targets:
        lo, hi = bounds(df, target)
        thr = np.asarray(THRESH[target], float)
        grid = np.unique(np.r_[thr, np.geomspace(thr.min(), thr.max(), 9)])
        meta[target] = thr
        for scheme in ["network", "random"]:
            folds = splits(df, (lo > 0).astype(int), scheme)
            folds = folds[:10] if scheme == "random" else folds
            jobs += [(target, scheme, X, Z, lo, hi, groups, tr, te, thr, grid, k) for k, (tr, te) in enumerate(folds)]
    out = Parallel(n_jobs=8)(delayed(run_fold)(*j) for j in jobs)
    for target in targets:
        for scheme in ["network", "random"]:
            sel = [o for o in out if o[0] == target and o[1] == scheme]
            tag = f"sl3_{target}_{scheme}"
            met = pd.DataFrame([r for o in sel for r in o[2]])
            met.to_csv(RES / f"{tag}_folds.csv", index=False)
            pd.DataFrame([o[3] for o in sel]).to_csv(RES / f"{tag}_weights.csv", index=False)
            oof = {}
            for o in sel:
                for n, P in o[5].items():
                    acc = oof.setdefault(n, [np.zeros((len(df), len(meta[target]))), np.zeros(len(df))])
                    acc[0][o[4]] += P
                    acc[1][o[4]] += 1
            for n in ["SL-censored", "SL-mixed-raw", "SL-mixed-R"]:
                S, c = oof[n]
                np.save(RES / f"{tag}_oof_{n}.npy", S / np.maximum(c, 1)[:, None])
            tab = met.groupby("model").agg(AUC=("AUC", "mean"), IBS=("Brier", "mean"), viol=("violation", "mean"))
            print(f"\n[{target} | {scheme}]\n", tab.sort_values("IBS").round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
