"""Strongest per-threshold classifiers on exactly the folds used by 03/04 (fair baseline check).

Adds L1-logistic, spline-GAM logistic, ExtraTrees, CatBoost and a per-threshold stack of the four
to the per-threshold XGB/RF of script 03. Output: results/cens2_{target}_{scheme}_folds.csv
"""
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from common import FEATURES, RES, load, model_zoo, splits, stacking
from censored_models import ThresholdClassifiers
from importlib import import_module

bench = import_module("03_censored_benchmark")
BASES = ["LR-L1", "GAM-spline", "ExtraTrees", "CatBoost"]


def zoo():
    z = model_zoo()
    out = {f"Clf-{n}": ThresholdClassifiers(z[n], None) for n in BASES}
    out["Clf-Stack4"] = ThresholdClassifiers(stacking(BASES, z), None)
    return out


def run(name, model, X, lo, hi, tr, te, thr, k):
    model.thr = np.asarray(thr)
    model.fit(X[tr], lo[tr], hi[tr])
    P = model.exceed(X[te], thr)
    rows, viol = bench.evaluate(P, lo[te], hi[te], thr)
    return [dict(r, model=name, fold=k, monotone_violation=viol) for r in rows]


def main():
    df = load()
    X = df[FEATURES].values
    for target in sys.argv[1:] or ["Q_reg", "PFOA", "PFOS", "sum_det"]:
        lo, hi = bench.bounds(df, target)
        thr = bench.THRESH[target]
        for scheme in ["network", "random"]:
            folds = splits(df, (lo > 0).astype(int), scheme)
            folds = folds[:10] if scheme == "random" else folds
            out = Parallel(n_jobs=12)(delayed(run)(n, m, X, lo, hi, tr, te, thr, k)
                                      for k, (tr, te) in enumerate(folds) for n, m in zoo().items())
            met = pd.DataFrame([r for o in out for r in o])
            met.to_csv(RES / f"cens2_{target}_{scheme}_folds.csv", index=False)
            tab = met.pivot_table(index="model", columns="threshold", values="AUC", aggfunc="mean")
            tab["meanAUC"] = tab.mean(axis=1)
            print(f"\n[{target} | {scheme}]\n", tab.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
