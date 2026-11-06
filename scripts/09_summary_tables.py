"""Summary tables for the censored-exceedance benchmark (same folds for every learner).

Table 1: mean AUC / Brier per target x CV scheme for the super learner, the best single censored
         learner, the best per-threshold classifier and status-quo per-threshold XGB, plus
         high-threshold AUC (top two thresholds) and paired Wilcoxon tests over folds.
Table 2: worst-case regret across the eight target x scheme settings.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from common import RES, TAB

TARGETS = ["Q_reg", "PFOA", "PFOS", "sum_det"]
SCHEMES = ["network", "random"]
CLF = ["Clf-XGB", "Clf-RF", "Clf-LR-L1", "Clf-GAM-spline", "Clf-ExtraTrees", "Clf-CatBoost", "Clf-Stack4"]
OTHER = ["Subst-XGB", "Hurdle-XGB"]


def folds(t, s):
    a = pd.read_csv(RES / f"cens_{t}_{s}_folds.csv")
    a = a[a.model.isin(CLF + OTHER)]
    c = pd.read_csv(RES / f"cens2_{t}_{s}_folds.csv")
    b = pd.read_csv(RES / f"sl2_{t}_{s}_folds.csv")
    return pd.concat([a, c, b], ignore_index=True)


def main():
    TAB.mkdir(exist_ok=True)
    rows, regrets = [], []
    for t in TARGETS:
        for s in SCHEMES:
            d = folds(t, s)
            thr = sorted(d.threshold.unique())
            hi = thr[-2:]
            per_fold = d.groupby(["model", "fold"]).AUC.mean().unstack(0)
            hi_fold = d[d.threshold.isin(hi)].groupby(["model", "fold"]).AUC.mean().unstack(0)
            m_auc, m_hi = per_fold.mean(), hi_fold.mean()
            m_brier = d.groupby("model").Brier.mean()
            cens = [m for m in m_auc.index if m not in CLF + OTHER + ["SuperLearner"]]
            best_cens = m_auc[cens].idxmax()
            best_clf = m_auc[[m for m in CLF if m in m_auc]].idxmax()
            best_clf_hi = m_hi[[m for m in CLF if m in m_hi]].idxmax()
            sl = per_fold["SuperLearner"]
            r = dict(target=t, scheme=s, thresholds_high=str(hi),
                     SL_AUC=m_auc["SuperLearner"], SL_Brier=m_brier["SuperLearner"], SL_AUC_high=m_hi["SuperLearner"],
                     best_censored=best_cens, best_censored_AUC=m_auc[best_cens],
                     best_clf=best_clf, best_clf_AUC=m_auc[best_clf], best_clf_Brier=m_brier[best_clf],
                     best_clf_high=best_clf_hi, best_clf_AUC_high=m_hi[best_clf_hi],
                     clf_xgb_AUC=m_auc["Clf-XGB"], clf_xgb_AUC_high=m_hi["Clf-XGB"],
                     p_SL_vs_best_clf=wilcoxon(sl - per_fold[best_clf]).pvalue,
                     p_SL_vs_clf_xgb=wilcoxon(sl - per_fold["Clf-XGB"]).pvalue,
                     p_SL_vs_best_clf_high=wilcoxon(hi_fold["SuperLearner"] - hi_fold[best_clf_hi]).pvalue)
            rows.append(r)
            regrets.append((m_auc.max() - m_auc).rename(f"{t}|{s}"))
    T1 = pd.DataFrame(rows)
    T1.to_csv(TAB / "Table1_censored_vs_threshold.csv", index=False)
    R = pd.concat(regrets, axis=1)
    R["worst_case_regret"] = R.max(axis=1)
    R["mean_regret"] = R.drop(columns="worst_case_regret").mean(axis=1)
    R = R.sort_values("worst_case_regret")
    R.to_csv(TAB / "Table2_regret.csv")
    pd.set_option("display.width", 250)
    print(T1.round(3).to_string())
    print(R[["worst_case_regret", "mean_regret"]].round(3).to_string())


if __name__ == "__main__":
    main()
