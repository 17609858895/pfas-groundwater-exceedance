"""Checks added in the framework revision (2026-10-31).

1. Threshold-integrated Brier score of every method on the same outer folds (the super
   learner's own objective; Table 1 reported AUC only).
2. Contrast tests for the water-age heterogeneity of the urban effect (GATE differences).
3. AIPW potential-outcome means, risk ratios and E-values for each treatment/outcome.
4. Cross-fitted propensity scores (mean of 10 repeats) for the overlap panel.
Outputs: results/integrated_brier.csv, causal_gate_contrast.csv, causal_evalue.csv,
causal_propensity.csv.
"""
import importlib
import itertools

import numpy as np
import pandas as pd
from common import RES, load

dml = importlib.import_module("05_causal_dml")
TARGETS = ["Q_reg", "PFOA", "PFOS", "sum_det"]
SCHEMES = ["network", "random"]


def integrated_brier():
    rows = []
    for t, s in itertools.product(TARGETS, SCHEMES):
        frames = []
        for pre in ("cens", "cens2", "sl2"):
            f = RES / f"{pre}_{t}_{s}_folds.csv"
            if f.exists():
                d = pd.read_csv(f)
                d["source"] = pre
                frames.append(d[["threshold", "AUC", "Brier", "model", "fold", "source"]])
        d = pd.concat(frames)
        # keep one copy of each model (sl2 re-ran the censored library on identical folds)
        d = d.sort_values("source").drop_duplicates(["model", "fold", "threshold"], keep="last")
        g = d.groupby("model").agg(IBS=("Brier", "mean"), AUC=("AUC", "mean"), source=("source", "first"))
        g["target"], g["scheme"] = t, s
        g["IBS_rank"] = g.IBS.rank()
        rows.append(g.reset_index())
    out = pd.concat(rows)
    out.to_csv(RES / "integrated_brier.csv", index=False)
    piv = out.pivot_table(index="model", columns=["target", "scheme"], values="IBS")
    best = piv.min()
    regret = (piv - best) / best  # relative excess integrated Brier
    summ = pd.DataFrame({"worst_rel_excess_IBS": regret.max(1), "mean_rel_excess_IBS": regret.mean(1),
                         "n_settings": piv.notna().sum(1)}).sort_values("worst_rel_excess_IBS")
    summ.to_csv(RES / "integrated_brier_regret.csv")
    print(summ.head(12).round(4).to_string())


def gate_contrasts():
    g = pd.read_csv(RES / "causal_gate.csv")
    g = g[(g.group == "trit_cat") & (g.level != "Unknown")]
    rows = []
    for (tr, out), d in g.groupby(["treatment", "outcome"]):
        d = d.set_index("level")
        if "Modern" not in d.index:
            continue
        others = [lv for lv in ("Mixed", "PreModern") if lv in d.index]
        for lv in others:
            diff = d.loc["Modern", "GATE"] - d.loc[lv, "GATE"]
            se = np.hypot(d.loc["Modern", "SE"], d.loc[lv, "SE"])
            rows.append(dict(treatment=tr, outcome=out, contrast=f"Modern - {lv}", diff=diff, SE=se,
                             CI_lo=diff - 1.96 * se, CI_hi=diff + 1.96 * se, z=diff / se))
        # Modern vs pooled older water (precision-weighted)
        w = 1 / d.loc[others, "SE"] ** 2
        pooled = (d.loc[others, "GATE"] * w).sum() / w.sum()
        pse = np.sqrt(1 / w.sum())
        diff = d.loc["Modern", "GATE"] - pooled
        se = np.hypot(d.loc["Modern", "SE"], pse)
        rows.append(dict(treatment=tr, outcome=out, contrast="Modern - older (pooled)", diff=diff, SE=se,
                         CI_lo=diff - 1.96 * se, CI_hi=diff + 1.96 * se, z=diff / se))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "causal_gate_contrast.csv", index=False)
    print(out.round(3).to_string())


def aipw_means(Y, T, X, seed, clip=0.03):
    # same nuisances and folds as 05_causal_dml.aipw, keeping the two potential-outcome means
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold
    mu0, mu1, ee = np.zeros(len(Y)), np.zeros(len(Y)), np.zeros(len(Y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, T * 2 + Y):
        ee[te] = clone(dml.GB).set_params(random_state=seed).fit(X[tr], T[tr]).predict_proba(X[te])[:, 1]
        for t, mu in ((0, mu0), (1, mu1)):
            idx = tr[T[tr] == t]
            mu[te] = clone(dml.GB).set_params(random_state=seed).fit(X[idx], Y[idx]).predict_proba(X[te])[:, 1]
    ee = np.clip(ee, clip, 1 - clip)
    y1 = mu1 + T * (Y - mu1) / ee
    y0 = mu0 + (1 - T) * (Y - mu0) / (1 - ee)
    return y1, y0, ee


def evalue(rr):
    rr = np.where(rr < 1, 1 / rr, rr)
    return rr + np.sqrt(rr * (rr - 1))


def causal_extras(n_rep=10):
    df = load()
    rows, props = [], []
    for tname, (tdef, conf) in dml.TREATMENTS.items():
        d = df if tname != "modern_water" else df[df.trit_cat.notna()]
        T = tdef(d).values
        X = d[conf].values
        for out in dml.OUTCOMES:
            Y = d[out].values.astype(int)
            y1s, y0s, es = [], [], []
            for r in range(n_rep):
                y1, y0, e = aipw_means(Y, T, X, seed=r)
                y1s.append(y1)
                y0s.append(y0)
                es.append(e)
            y1, y0 = np.mean(y1s, 0), np.mean(y0s, 0)
            m1, m0 = y1.mean(), y0.mean()
            # delta-method CI for log RR from the influence functions
            if1, if0 = (y1 - m1) / m1, (y0 - m0) / m0
            se_log = np.std(if1 - if0, ddof=1) / np.sqrt(len(Y))
            rr = m1 / m0
            lo, hi = rr * np.exp(-1.96 * se_log), rr * np.exp(1.96 * se_log)
            ev_ci = 1.0 if lo <= 1 <= hi else evalue(lo if rr > 1 else hi)
            rows.append(dict(treatment=tname, outcome=out, EY1=m1, EY0=m0, RR=rr, RR_lo=lo, RR_hi=hi,
                             E_value=evalue(rr), E_value_CI=ev_ci))
            if out == "regulatory_exceed":
                props.append(pd.DataFrame(dict(treatment=tname, T=T, e=np.mean(es, 0))))
    ev = pd.DataFrame(rows)
    ev.to_csv(RES / "causal_evalue.csv", index=False)
    pd.concat(props).to_csv(RES / "causal_propensity.csv", index=False)
    print(ev.round(3).to_string())


if __name__ == "__main__":
    integrated_brier()
    gate_contrasts()
    causal_extras()
