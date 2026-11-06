"""Sensitivity of the AIPW effects to regional confounding and limited overlap.

(a) add principal-aquifer indicators (aquifers with >= 20 wells; others pooled) as confounders;
(b) trim units with cross-fitted propensity outside [0.05, 0.95];
(c) high-threshold outcome: regulated-PFAS quotient >= 2.5 (10 ng/L PFOA/PFOS equivalent).
"""
import numpy as np
import pandas as pd
from common import RES, load
from importlib import import_module

cm = import_module("05_causal_dml")
bench = import_module("03_censored_benchmark")


def main(n_rep=5):
    df = load()
    lo, _ = bench.bounds(df, "Q_reg")
    df["q_ge_2.5"] = (lo >= 2.5).astype(int)
    big = df.aquifer.value_counts()
    aq = df.aquifer.where(df.aquifer.map(big) >= 20, "Other")
    AQ = pd.get_dummies(aq, drop_first=True).astype(float)
    rows = []
    for tname, (tdef, conf) in cm.TREATMENTS.items():
        sub = df.trit_cat.notna() if tname == "modern_water" else np.ones(len(df), bool)
        d = df[sub]
        T = tdef(d).values
        for out in ["pfas_sum", "regulatory_exceed", "q_ge_2.5"]:
            Y = d[out].values.astype(int)
            for variant in ["base", "aquifer_FE", "trimmed", "aquifer_FE+trimmed"]:
                X = d[conf].values
                if "aquifer" in variant:
                    X = np.column_stack([X, AQ[sub].values])
                phis, es = zip(*[cm.aipw(Y, T, X, seed=r) for r in range(n_rep)])
                phi, e = np.mean(phis, 0), np.mean(es, 0)
                keep = (e > 0.05) & (e < 0.95) if "trimmed" in variant else np.ones(len(Y), bool)
                ate, se = cm.summarize(phi[keep])
                rows.append(dict(treatment=tname, outcome=out, variant=variant, n=int(keep.sum()),
                                 ATE=ate, CI_lo=ate - 1.96 * se, CI_hi=ate + 1.96 * se))
                print(f"{tname:14s} {out:18s} {variant:20s} n={keep.sum():4d} ATE={ate:+.3f} "
                      f"[{ate - 1.96 * se:+.3f},{ate + 1.96 * se:+.3f}]", flush=True)
    pd.DataFrame(rows).to_csv(RES / "causal_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
