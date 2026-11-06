"""Nested evaluation of the censored super learner against its base survival learners.

Outer CV: random (5-fold x 2) or leave-network-out (10 grouped folds); inner CV for the
stacking weights mirrors the outer scheme (grouped by network for the network scheme).
Usage: python scripts/04_super_learner.py [target ...]
"""
import sys
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from common import FEATURES, RES, load, splits
from censored_models import (BoostedCureModel, CensoredSuperLearner, HybridTobitAFT, SurvivalForest,
                             TobitLinear, XGBAFT)
from importlib import import_module

bench = import_module("03_censored_benchmark")
bounds, privileged, evaluate, THRESH = bench.bounds, bench.privileged, bench.evaluate, bench.THRESH


def library(seed):
    return {
        "Tobit-Lin": TobitLinear(),
        "CoxNet": SurvivalForest("coxnet", seed),
        "XGB-AFT-s0.7": XGBAFT(sigma=0.7, seed=seed),
        "XGB-AFT-s1.2": XGBAFT(sigma=1.2, seed=seed),
        "XGB-AFT-logistic": XGBAFT(sigma=0.7, dist="logistic", seed=seed),
        "XGB-AFT-mono": XGBAFT(sigma=1.0, seed=seed, monotone=True),
        "RSF": SurvivalForest("rsf", seed),
        "ExtraSurvTrees": SurvivalForest("est", seed),
        "GBSA-Cox": SurvivalForest("gbsa", seed),
        "Cure-XGB+H3": BoostedCureModel(sigma=1.0, seed=seed, privileged=True),
        "Hybrid-Tobit+monoXGB": HybridTobitAFT(backbone="linear", seed=seed),
    }


def inner_splitter(scheme, seed):
    def f(X, lo, groups):
        y = (lo > 0).astype(int)
        if scheme in ("network", "network-grouped"):
            return StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups)
        return StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)
    return f


def run_fold(X, Z, lo, hi, groups, tr, te, thr, grid, scheme, k, inner="matched"):
    t0 = time.time()
    # inner CV mirrors the outer scheme ("matched") or is forced to random stratified ("random")
    sl = CensoredSuperLearner(library(2024 + k), grid, inner_splitter(scheme if inner == "matched" else "random", k),
                              seed=k)
    sl.fit(X[tr], lo[tr], hi[tr], Z[tr], groups=groups[tr])
    preds = {n: m.exceed(X[te], thr) for n, m in sl.fitted_.items()}
    preds["SuperLearner"] = sl.exceed(X[te], thr)
    rows = []
    for n, P in preds.items():
        r, viol = evaluate(P, lo[te], hi[te], thr)
        for x in r:
            x.update(model=n, fold=k, violation=viol)
        rows += r
    print(f"  fold {k} {time.time() - t0:.0f}s", flush=True)
    return rows, sl.weights_, te, preds


CONFIGS = [("network", "matched"), ("network", "random"), ("random", "matched")]
PREFIX = "sl2"


def main():
    df = load()
    X, Z, groups = df[FEATURES].values, privileged(df), df["network"].values
    # optional "target:scheme-inner" args, e.g. PFOS:random-matched sum_det:network-matched
    jobs = [a.split(":") for a in sys.argv[1:]] if sys.argv[1:] else [[t, None] for t in
                                                                      ["Q_reg", "PFOA", "PFOS", "sum_det"]]
    for target, cfg in jobs:
        lo, hi = bounds(df, target)
        thr = np.asarray(THRESH[target], float)
        grid = np.unique(np.r_[thr, np.geomspace(thr.min(), thr.max(), 9)])
        for scheme, inner in (CONFIGS if cfg is None else [tuple(cfg.split("-"))]):
            folds = splits(df, (lo > 0).astype(int), scheme)
            folds = folds[:10] if scheme == "random" else folds
            out = Parallel(n_jobs=10)(delayed(run_fold)(X, Z, lo, hi, groups, tr, te, thr, grid, scheme, k, inner)
                                      for k, (tr, te) in enumerate(folds))
            tag = f"{PREFIX}_{target}_{scheme}" + ("_innerrandom" if (scheme, inner) == ("network", "random") else "")
            met = pd.DataFrame([r for o in out for r in o[0]])
            met.to_csv(RES / f"{tag}_folds.csv", index=False)
            W = pd.DataFrame([o[1] for o in out])
            W.to_csv(RES / f"{tag}_weights.csv", index=False)
            oof = {}
            for o in out:
                for n, P in o[3].items():
                    acc = oof.setdefault(n, [np.zeros((len(df), len(thr))), np.zeros(len(df))])
                    acc[0][o[2]] += P
                    acc[1][o[2]] += 1
            for n, (S, c) in oof.items():
                np.save(RES / f"{tag}_oof_{n}.npy", S / np.maximum(c, 1)[:, None])
            tab = met.pivot_table(index="model", columns="threshold", values="AUC", aggfunc="mean")
            tab["meanAUC"] = tab.mean(axis=1)
            tab["meanBrier"] = met.groupby("model")["Brier"].mean()
            print(f"\n[{target} | {scheme}]", flush=True)
            print(tab.sort_values("meanAUC", ascending=False).round(3).to_string())
            print("mean SL weights:\n", W.mean().round(3).sort_values(ascending=False).to_string(), flush=True)


if __name__ == "__main__":
    main()
