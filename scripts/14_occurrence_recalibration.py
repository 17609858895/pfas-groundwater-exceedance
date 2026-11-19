"""Does a recalibrated occurrence score carry the threshold-specific information?

For every target and validation scheme, on exactly the outer folds of 12_coherent_super_learner:
  1. fit an occurrence classifier on the published binary response (pfas_sum) in the training wells
     (XGBoost, as in the national occurrence study, and the spline GAM, the best random-CV classifier);
  2. recalibrate it separately for every concentration threshold c by logistic regression of the
     threshold indicator on logit(score), fitted to inner out-of-fold scores of the training wells
     (inner folds grouped by network under the network scheme);
  3. score the test wells with the same known-status rule as every other method.
Any recalibration is a monotone transform, so the occurrence ranking is identical at every threshold;
the comparison with the coherent super learner therefore isolates the value of threshold-specific
ranking (AUC) and probability level (Brier).
Output: results/occ_recal_{target}_{scheme}_folds.csv, results/occ_recal_summary.csv
"""
from importlib import import_module

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from common import FEATURES, RES, load, model_zoo, splits

bench = import_module("03_censored_benchmark")
TARGETS = ["Q_reg", "PFOA", "PFOS", "sum_det"]
SCHEMES = ["network", "random"]
OCC = ["XGBoost", "GAM-spline"]
EPS = 1e-4


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def inner_oof(model, X, y, groups, scheme, seed):
    s = np.zeros(len(y))
    cv = (StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups) if scheme == "network"
          else StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    for tr, te in cv:
        s[te] = clone(model).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return s


def run_fold(target, scheme, k, tr, te, X, occ, lo, hi, groups, thr):
    zoo = model_zoo()
    rows = []
    for name in OCC:
        m = zoo[name]
        s_in = inner_oof(m, X[tr], occ[tr], groups[tr], scheme, k)
        s_te = clone(m).fit(X[tr], occ[tr]).predict_proba(X[te])[:, 1]
        raw, cal = [], []
        for c in thr:
            known = (lo[tr] >= c) | (hi[tr] < c)
            y = (lo[tr][known] >= c).astype(int)
            if 0 < y.sum() < len(y):
                lr = LogisticRegression(C=1e4, max_iter=1000).fit(logit(s_in[known])[:, None], y)
                cal.append(lr.predict_proba(logit(s_te)[:, None])[:, 1])
            else:
                cal.append(np.full(len(te), y.mean()))
            raw.append(s_te)
        for tag, P in [(f"Occ-{name}-raw", np.column_stack(raw)), (f"Occ-{name}-recal", np.column_stack(cal))]:
            r, viol = bench.evaluate(P, lo[te], hi[te], thr)
            rows += [dict(x, model=tag, fold=k, violation=viol) for x in r]
    return target, scheme, rows


def main():
    df = load()
    X, groups = df[FEATURES].values, df["network"].values
    occ = df["pfas_sum"].values.astype(int)
    jobs = []
    for t in TARGETS:
        lo, hi = bench.bounds(df, t)
        thr = np.asarray(bench.THRESH[t], float)
        for s in SCHEMES:
            folds = splits(df, (lo > 0).astype(int), s)
            folds = folds[:10] if s == "random" else folds
            jobs += [(t, s, k, tr, te, X, occ, lo, hi, groups, thr) for k, (tr, te) in enumerate(folds)]
    out = Parallel(n_jobs=6)(delayed(run_fold)(*j) for j in jobs)
    summ = []
    for t in TARGETS:
        for s in SCHEMES:
            occ_rows = pd.DataFrame([r for o in out if o[0] == t and o[1] == s for r in o[2]])
            sl = pd.read_csv(RES / f"sl3_{t}_{s}_folds.csv")
            sl = sl[sl.model.isin(["SL-mixed-R", "SL-censored", "PT-RF-R", "PT-GAM-spline-R"])]
            d = pd.concat([occ_rows, sl], ignore_index=True)
            d.to_csv(RES / f"occ_recal_{t}_{s}_folds.csv", index=False)
            for c, g in d.groupby("threshold"):
                piv_a = g.pivot_table(index="fold", columns="model", values="AUC")
                piv_b = g.pivot_table(index="fold", columns="model", values="Brier")
                for occm in [f"Occ-{n}-recal" for n in OCC]:
                    da = (piv_a["SL-mixed-R"] - piv_a[occm]).dropna()
                    db = (piv_b["SL-mixed-R"] - piv_b[occm]).dropna()
                    summ.append(dict(target=t, scheme=s, threshold=c, occurrence=occm,
                                     n_pos=int(g[g.model == "SL-mixed-R"].n_pos.sum()),
                                     AUC_SL=piv_a["SL-mixed-R"].mean(), AUC_occ=piv_a[occm].mean(),
                                     dAUC=da.mean(), dAUC_se=da.std(ddof=1) / np.sqrt(len(da)),
                                     p_AUC=wilcoxon(da).pvalue if len(da) > 5 and da.abs().sum() > 0 else np.nan,
                                     Brier_SL=piv_b["SL-mixed-R"].mean(), Brier_occ=piv_b[occm].mean(),
                                     Brier_occ_raw=piv_b[occm.replace("recal", "raw")].mean(),
                                     dBrier=db.mean(),
                                     p_Brier=wilcoxon(db).pvalue if len(db) > 5 and db.abs().sum() > 0 else np.nan))
    s = pd.DataFrame(summ)
    s.to_csv(RES / "occ_recal_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
