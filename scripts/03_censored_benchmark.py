"""Multi-threshold exceedance benchmark: per-threshold classifiers vs censored/survival learners.

Usage: python scripts/03_censored_benchmark.py [target ...]   (targets: Q_reg PFOA PFOS sum_det)
"""
import sys
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from common import FEATURES, RES, load, splits
from censored_models import (BoostedCureModel, HurdleModel, SubstitutionRegressor, SurvivalForest,
                             ThresholdClassifiers, TobitLinear, XGBAFT, _xgb_clf)

MCL = {"PFOA": 4.0, "PFOS": 4.0, "PFHxS": 10.0, "PFNA": 10.0}
PFAS = ['PFBA', 'PFPeA', 'PFHxA', 'PFHpA', 'PFOA', 'PFNA', 'PFDA', 'PFUnA', 'PFDoA', 'PFTrDA', 'PFTeDA',
        'PFBS', 'PFPeS', 'PFHxS', 'PFHpS', 'PFOS', 'PFNS', 'PFDS', 'PFOSA', 'N_MeFOSAA', 'N_EtFOSAA',
        '4_2_FTS', '6_2_FTS', '8_2_FTS']
THRESH = {"Q_reg": [0.25, 0.5, 1.0, 2.5, 5.0], "PFOA": [1, 2, 4, 10, 20], "PFOS": [1, 2, 4, 10, 20],
          "sum_det": [1, 4, 10, 20, 30, 70, 100]}


def bounds(df, target):
    if target in ("PFOA", "PFOS"):
        return df[target + "_lo"].values, df[target + "_hi"].values
    if target == "Q_reg":
        lo = np.max([df[a + "_lo"].fillna(0).values / t for a, t in MCL.items()], axis=0)
        nd = np.max([np.where(df[a + "_det"] == 0, df[a + "_hi"].fillna(0).values / t, 0)
                     for a, t in MCL.items()], axis=0)
        return lo, np.maximum(lo, nd)
    if target == "sum_det":
        lo = df["sum_lo"].values
        mins = np.nanmin(np.column_stack([df[a + "_hi"].values for a in PFAS]), axis=1)
        return lo, np.where(lo > 0, lo, mins)
    raise ValueError(target)


def privileged(df):
    tu = np.log1p(df["tritium_tu"].clip(lower=0).values)
    cat = df["trit_cat"]
    oh = np.column_stack([(cat == k).astype(float).where(cat.notna()).values
                          for k in ["Modern", "Mixed", "PreModern"]])
    return np.column_stack([tu, oh])


def zoo(thr, seed):
    rf = make_pipeline(SimpleImputer(strategy="median"),
                       RandomForestClassifier(n_estimators=400, min_samples_leaf=3, random_state=seed, n_jobs=4))
    return {
        "Clf-XGB": ThresholdClassifiers(_xgb_clf(seed), thr),
        "Clf-RF": ThresholdClassifiers(rf, thr),
        "Subst-XGB": SubstitutionRegressor(seed),
        "Hurdle-XGB": HurdleModel(seed),
        "Tobit-Lin": TobitLinear(),
        "XGB-AFT": XGBAFT(sigma=1.0, seed=seed),
        "RSF": SurvivalForest("rsf", seed),
        "GBSA-Cox": SurvivalForest("gbsa", seed),
        "Cure-XGB": BoostedCureModel(sigma=1.0, seed=seed),
        "Cure-XGB+H3": BoostedCureModel(sigma=1.0, seed=seed, privileged=True),
    }


def evaluate(P, lo, hi, thr):
    rows = []
    for k, c in enumerate(thr):
        known = (lo >= c) | (hi < c)
        y = (lo[known] >= c).astype(int)
        p = np.clip(P[known, k], 1e-6, 1 - 1e-6)
        auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
        rows.append(dict(threshold=c, AUC=auc, Brier=brier_score_loss(y, p), n_pos=int(y.sum())))
    viol = np.mean(np.any(np.diff(P, axis=1) > 1e-9, axis=1))
    return rows, viol


def run_fold(name, model, X, Z, lo, hi, tr, te, thr, fold):
    t0 = time.time()
    model.fit(X[tr], lo[tr], hi[tr], Z[tr])
    P = model.exceed(X[te], np.asarray(thr, float))
    rows, viol = evaluate(P, lo[te], hi[te], thr)
    for r in rows:
        r.update(model=name, fold=fold, monotone_violation=viol, sec=time.time() - t0)
    return rows, te, P


def main():
    df = load()
    X = df[FEATURES].values
    Z = privileged(df)
    targets = sys.argv[1:] or ["Q_reg", "PFOA", "PFOS", "sum_det"]
    for target in targets:
        lo, hi = bounds(df, target)
        thr = THRESH[target]
        ystrat = (lo > 0).astype(int)
        for scheme in ["random", "network"]:
            folds = splits(df, ystrat, scheme)
            if scheme == "random":
                folds = folds[:10]  # 5-fold x 2 repeats
            t0 = time.time()
            jobs = [(n, m, k, tr, te) for k, (tr, te) in enumerate(folds) for n, m in zoo(thr, 2024 + k).items()]
            out = Parallel(n_jobs=8)(delayed(run_fold)(n, m, X, Z, lo, hi, tr, te, thr, k)
                                     for n, m, k, tr, te in jobs)
            met = pd.DataFrame([r for o in out for r in o[0]])
            met.to_csv(RES / f"cens_{target}_{scheme}_folds.csv", index=False)
            # pooled out-of-fold predictions (mean over repeats)
            oof = {}
            for (n, *_), (_, te, P) in zip(jobs, out):
                acc = oof.setdefault(n, [np.zeros((len(df), len(thr))), np.zeros(len(df))])
                acc[0][te] += P
                acc[1][te] += 1
            pooled = []
            for n, (S, cnt) in oof.items():
                P = S / np.maximum(cnt, 1)[:, None]
                np.save(RES / f"cens_{target}_{scheme}_oof_{n}.npy", P)
                r, viol = evaluate(P, lo, hi, thr)
                for x in r:
                    x.update(model=n, pooled_violation=viol)
                pooled += r
            pooled = pd.DataFrame(pooled)
            pooled.to_csv(RES / f"cens_{target}_{scheme}_pooled.csv", index=False)
            tab = met.pivot_table(index="model", columns="threshold", values="AUC", aggfunc="mean")
            tab["meanAUC"] = tab.mean(axis=1)
            tab["meanBrier"] = met.groupby("model")["Brier"].mean()
            tab["violation"] = met.groupby("model")["monotone_violation"].mean()
            print(f"\n[{target} | {scheme}] {time.time() - t0:.0f}s  positives per threshold:",
                  [int((lo >= c).sum()) for c in thr], flush=True)
            print(tab.sort_values("meanAUC", ascending=False).round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
