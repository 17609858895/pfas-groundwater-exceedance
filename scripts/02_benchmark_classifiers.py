"""Twenty-classifier benchmark + stacking for PFAS detection and regulatory exceedance.

Fold-level AUC/PR-AUC/Brier/log-loss under random repeated CV and network-grouped CV.
Usage: python scripts/02_benchmark_classifiers.py [target ...]
"""
import sys
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from common import FEATURES, RES, load, model_zoo, splits, stacking

TARGETS = sys.argv[1:] or ["pfas_sum", "regulatory_exceed"]
SCHEMES = ["random", "network"]
SLOW = {"GPC", "SVM-RBF"}  # excluded from stacking candidates for run time


def fold_metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return dict(AUC=roc_auc_score(y, p), PRAUC=average_precision_score(y, p),
                Brier=brier_score_loss(y, p), LogLoss=log_loss(y, p))


def _fit_fold(name, model, X, y, k, tr, te):
    m = clone(model).fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]
    r = fold_metrics(y[te], p)
    r.update(model=name, fold=k, train_AUC=roc_auc_score(y[tr], m.predict_proba(X[tr])[:, 1]))
    return r, te, p


def run_model(name, model, X, y, folds, n_jobs=1):
    rows, oof = [], np.zeros((len(folds), len(y))) * np.nan
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs)(delayed(_fit_fold)(name, model, X, y, k, tr, te)
                                  for k, (tr, te) in enumerate(folds))
    for k, (r, te, p) in enumerate(res):
        oof[k, te] = p
        rows.append(r)
    print(f"  {name:12s} {time.time() - t0:6.1f}s AUC={np.mean([r['AUC'] for r in rows]):.3f}", flush=True)
    return rows, oof


def main():
    df = load()
    X = df[FEATURES].values
    zoo = model_zoo()
    for target in TARGETS:
        y = df[target].values.astype(int)
        for scheme in SCHEMES:
            folds = splits(df, y, scheme)
            print(f"[{target} | {scheme}] n_folds={len(folds)} prevalence={y.mean():.3f}", flush=True)
            out = Parallel(n_jobs=8)(delayed(run_model)(n, m, X, y, folds) for n, m in zoo.items())
            rows = [r for o in out for r in o[0]]
            met = pd.DataFrame(rows)
            summ = met.groupby("model")[["AUC", "PRAUC", "Brier", "LogLoss", "train_AUC"]].mean()
            summ["AUC_sd"] = met.groupby("model")["AUC"].std()
            summ = summ.sort_values("AUC", ascending=False)
            # Stacking over the top-k diverse learners ranked on this scheme
            for k in (5, 10):
                top = [n for n in summ.index if n not in SLOW][:k]
                r, oof = run_model(f"Stack-top{k}", stacking(top, zoo), X, y, folds, n_jobs=8)
                rows += r
                out.append((r, oof))
            met = pd.DataFrame(rows)
            met.to_csv(RES / f"bench_{target}_{scheme}_folds.csv", index=False)
            summ = met.groupby("model")[["AUC", "PRAUC", "Brier", "LogLoss", "train_AUC"]].mean()
            summ["AUC_sd"] = met.groupby("model")["AUC"].std()
            summ = summ.sort_values("AUC", ascending=False)
            summ.to_csv(RES / f"bench_{target}_{scheme}_summary.csv")
            names = list(zoo) + ["Stack-top5", "Stack-top10"]
            oof_mean = {n: np.nanmean(o[1], axis=0) for n, o in zip(names, out)}
            pd.DataFrame(oof_mean, index=df.index).assign(y=y).to_csv(RES / f"bench_{target}_{scheme}_oof.csv")
            print(summ.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
