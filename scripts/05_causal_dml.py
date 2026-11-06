"""Cross-fitted double machine learning for PFAS source proximity and urban land use.

ATE by AIPW (doubly robust) with gradient-boosted nuisances; group effects (GATE) by water
age (tritium category) and well depth tercile from the DR pseudo-outcome; refutation by
placebo treatment, random common cause and data subsets.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from common import RES, load

GB = XGBClassifier(n_estimators=250, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                   min_child_weight=5, reg_lambda=2.0, n_jobs=4, verbosity=0)

TREATMENTS = {
    # name: (definition, confounders)
    "source<=1.5km": (lambda d: (d.dist_pfas_sites <= 1500).astype(int),
                      ["depth_m", "dtw_m", "rech48_mmyr", "avg_clay", "popdensity2000", "n_sep2010",
                       "nwalt2002_pcturb"]),
    "urban>=50%": (lambda d: (d.nwalt2002_pcturb >= 50).astype(int),
                   ["depth_m", "dtw_m", "rech48_mmyr", "avg_clay"]),
    "modern_water": (lambda d: (d.trit_cat == "Modern").astype(int),
                     ["depth_m", "dtw_m", "rech48_mmyr", "avg_clay", "popdensity2000", "n_sep2010",
                      "dist_pfas_sites", "nwalt2002_pcturb"]),
}
OUTCOMES = ["pfas_sum", "regulatory_exceed"]


def aipw(Y, T, X, seed, clip=0.03):
    mu0, mu1, e = np.zeros(len(Y)), np.zeros(len(Y)), np.zeros(len(Y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, T * 2 + Y):
        e[te] = clone(GB).set_params(random_state=seed).fit(X[tr], T[tr]).predict_proba(X[te])[:, 1]
        for t, mu in ((0, mu0), (1, mu1)):
            idx = tr[T[tr] == t]
            mu[te] = clone(GB).set_params(random_state=seed).fit(X[idx], Y[idx]).predict_proba(X[te])[:, 1]
    e = np.clip(e, clip, 1 - clip)
    phi = mu1 - mu0 + T * (Y - mu1) / e - (1 - T) * (Y - mu0) / (1 - e)
    return phi, e


def summarize(phi):
    return phi.mean(), phi.std(ddof=1) / np.sqrt(len(phi))


def main(n_rep=10):
    df = load()
    rows, gates = [], []
    for tname, (tdef, conf) in TREATMENTS.items():
        d = df if tname != "modern_water" else df[df.trit_cat.notna()]
        T = tdef(d).values
        X = d[conf].values
        for out in OUTCOMES:
            Y = d[out].values.astype(int)
            phis, es = [], []
            for r in range(n_rep):
                phi, e = aipw(Y, T, X, seed=r)
                phis.append(phi)
                es.append(e)
            phi = np.mean(phis, axis=0)
            ate, se = summarize(phi)
            ates = [p.mean() for p in phis]
            # refutations
            rng = np.random.default_rng(0)
            plc = [aipw(Y, rng.permutation(T), X, seed=100 + r)[0].mean() for r in range(5)]
            Xr = np.column_stack([X, rng.normal(size=len(X))])
            rcc = np.mean([aipw(Y, T, Xr, seed=200 + r)[0].mean() for r in range(3)])
            sub = []
            for r in range(5):
                idx = rng.choice(len(Y), int(0.8 * len(Y)), replace=False)
                sub.append(aipw(Y[idx], T[idx], X[idx], seed=300 + r)[0].mean())
            naive = Y[T == 1].mean() - Y[T == 0].mean()
            rows.append(dict(treatment=tname, outcome=out, n=len(Y), n_treated=int(T.sum()), naive_diff=naive,
                             ATE=ate, SE=se, CI_lo=ate - 1.96 * se, CI_hi=ate + 1.96 * se,
                             ATE_rep_sd=np.std(ates), placebo_mean=np.mean(plc), placebo_sd=np.std(plc),
                             random_common_cause=rcc, subset_mean=np.mean(sub), subset_sd=np.std(sub),
                             overlap_min=np.mean(es, 0).min(), overlap_max=np.mean(es, 0).max()))
            # group effects by water age and depth tercile
            groups = {"trit_cat": d.trit_cat.fillna("Unknown").values,
                      "depth_tercile": pd.qcut(d.depth_m, 3, labels=["shallow", "intermediate", "deep"])
                      .astype(str).values}
            for gname, g in groups.items():
                for lev in pd.unique(g):
                    m = g == lev
                    if m.sum() < 30 or gname == "trit_cat" and tname == "modern_water":
                        continue
                    a, s = summarize(phi[m])
                    gates.append(dict(treatment=tname, outcome=out, group=gname, level=lev, n=int(m.sum()),
                                      n_treated=int(T[m].sum()), GATE=a, SE=s))
            print(f"{tname:14s} {out:18s} naive={naive:+.3f} ATE={ate:+.3f} [{ate - 1.96 * se:+.3f},"
                  f"{ate + 1.96 * se:+.3f}] placebo={np.mean(plc):+.3f} subset={np.mean(sub):+.3f}", flush=True)
    pd.DataFrame(rows).to_csv(RES / "causal_ate.csv", index=False)
    g = pd.DataFrame(gates)
    g.to_csv(RES / "causal_gate.csv", index=False)
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
