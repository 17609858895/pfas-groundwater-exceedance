"""Fig. 2: classifier racing saturates; censored super learners trade ranking and calibration.

a  22 classifiers + 2 stacks: random-CV vs leave-network-out AUC, detection and Q ≥ 1
b, c  AUC of the regulated-PFAS quotient across thresholds, leave-network-out (b) and random (c)
d  relative excess threshold-integrated Brier score (IBS, % above the best method) by setting
e  worst-case AUC regret against worst-case relative IBS excess over the eight settings
f  mean stacking weights of the coherent (mixed) super learner by setting
All methods share the outer folds of 03/03b/12 (random 5x2, leave-network-out 10 grouped folds).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from fig_common import (BLUE, CM_SEQB, GREEN, INK, PAL, PBLUE, PPINK, RES, ROLE, ROSE, VPBLUE, edged, child_inset, export, legend_above, new_figure,
                        numeric_ticks, panel, style_axis)

TARGETS = ["Q_reg", "PFOA", "PFOS", "sum_det"]
SCHEMES = ["network", "random"]
SHORT = {"Q_reg": "Q", "PFOA": "PFOA", "PFOS": "PFOS", "sum_det": "Sum"}
NAME = {"SL-mixed-R": "Coherent SL", "SL-censored": "Censored SL", "PT-GAM-spline-R": "PT GAM + sort",
        "PT-ExtraTrees-R": "PT ExtraTrees + sort", "PT-LR-L1-R": "PT L1-logistic + sort", "PT-RF-R": "PT RF + sort",
        "Clf-XGB": "PT XGBoost", "Clf-CatBoost": "PT CatBoost", "Clf-Stack4": "PT stack", "RSF": "Random surv. forest",
        "GBSA-Cox": "Cox boosting", "ExtraSurvTrees": "Extra surv. trees", "Hybrid-Tobit+monoXGB": "Hybrid Tobit-AFT",
        "Cure-XGB+H3": "Cure AFT + tritium", "XGB-AFT-mono": "AFT (monotone)", "XGB-AFT-logistic": "AFT (logistic)",
        "XGB-AFT-s0.7": "AFT (σ 0.7)", "XGB-AFT-s1.2": "AFT (σ 1.2)", "CoxNet": "CoxNet", "Tobit-Lin": "Tobit",
        "Subst-XGB": "Substitution", "Hurdle-XGB": "Hurdle", "PT-GAM-spline": "PT GAM", "PT-ExtraTrees": "PT ExtraTrees",
        "PT-LR-L1": "PT L1-logistic", "PT-RF": "PT RF", "SL-mixed-raw": "Mixed SL (unsorted)"}
CURVES = {  # model -> (colour, marker, width)
    "SL-mixed-R": (ROLE["coherent_sl"], "*", 2.8), "SL-censored": (ROLE["censored_sl"], "o", 2.4),
    "PT-GAM-spline-R": (ROLE["pt_gam"], "s", 2.0), "Clf-XGB": (ROLE["pt_xgb"], "v", 2.0),
    "Tobit-Lin": (ROLE["tobit"], "^", 2.0)}
PALE = {PBLUE, PPINK, VPBLUE}


def folds(target, scheme):
    a = pd.read_csv(RES / f"cens_{target}_{scheme}_folds.csv")
    a = a[a.model.isin(["Clf-XGB", "Subst-XGB", "Hurdle-XGB"])]
    b = pd.read_csv(RES / f"cens2_{target}_{scheme}_folds.csv")
    b = b[b.model.isin(["Clf-CatBoost", "Clf-Stack4"])]
    c = pd.read_csv(RES / f"sl3_{target}_{scheme}_folds.csv")
    return pd.concat([a, b, c], ignore_index=True)


def summary():
    auc, ibs = {}, {}
    for t in TARGETS:
        for s in SCHEMES:
            d = folds(t, s)
            per = d.groupby(["model", "fold"]).agg(AUC=("AUC", "mean"), IBS=("Brier", "mean")).groupby("model").mean()
            auc[f"{t}|{s}"], ibs[f"{t}|{s}"] = per.AUC, per.IBS
    A, B = pd.DataFrame(auc), pd.DataFrame(ibs)
    regA = A.max() - A
    regB = (B - B.min()) / B.min() * 100
    out = pd.DataFrame({"worst_AUC_regret": regA.max(1), "mean_AUC_regret": regA.mean(1),
                        "worst_IBS_excess_pct": regB.max(1), "mean_IBS_excess_pct": regB.mean(1)})
    return A, B, regA, regB, out


A, B, REGA, REGB, SUM = summary()
SUM.sort_values("worst_AUC_regret").to_csv(RES / "regret_auc_ibs_v3.csv")


def saturation(fig, ss):
    ax = fig.add_subplot(ss)
    for tgt, mk, c, lab in [("pfas_sum", "o", ROLE["detect"], "Detection"), ("regulatory_exceed", "^", ROLE["exceed"], "2024 screening")]:
        r = pd.read_csv(RES / f"bench_{tgt}_random_summary.csv", index_col=0)["AUC"]
        n = pd.read_csv(RES / f"bench_{tgt}_network_summary.csv", index_col=0)["AUC"]
        d = pd.concat([r, n], axis=1, keys=["r", "n"]).dropna()
        ax.scatter(d.r, d.n, marker=mk, s=46, color=c, edgecolor=INK, lw=0.6, label=lab, zorder=3)
    ax.plot([0.6, 0.9], [0.6, 0.9], color=INK, lw=1, ls="--")
    ax.set_xlim(0.68, 0.86)
    ax.set_ylim(0.64, 0.82)
    style_axis(ax, xlabel="AUC, random CV", ylabel="AUC, leave-network-out", tick_size=11.5, label_size=13.5)
    numeric_ticks(ax, n=4)
    legend_above(ax, ncol=2, fontsize=10.5, handletextpad=0.3, columnspacing=0.8)


def curve(scheme, legend=False):
    def draw(fig, ss):
        ax = fig.add_subplot(ss)
        d = folds("Q_reg", scheme)
        for m, (c, mk, lw) in CURVES.items():
            s = d[d.model == m].groupby("threshold").AUC.agg(["mean", "sem"])
            sl = m == "SL-mixed-R"
            ax.errorbar(s.index, s["mean"], yerr=s["sem"] if sl else None, color=c, marker=mk, ms=11 if sl else 7,
                        lw=lw, capsize=3, mec=INK, mew=0.7, label=NAME[m], zorder=4 if sl else 3, ecolor=INK,
                        elinewidth=1.2,
                        path_effects=edged(lw, 1.0) if c in PALE else None)
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.5, 1, 2.5, 5])
        ax.set_xticklabels(["0.25", "0.5", "1", "2.5", "5"])
        ax.minorticks_off()
        style_axis(ax, xlabel="Threshold q", ylabel="AUC", tick_size=11.5, label_size=13.5)
        numeric_ticks(ax, x=False, n=4)
        ax.text(0.5, 0.98, "Leave-network-out" if scheme == "network" else "Random CV", transform=ax.transAxes,
                ha="center", va="top", fontsize=11.5, fontweight="normal")
        if legend:
            legend_above(ax, ncol=2, fontsize=10.5, handlelength=1.3, columnspacing=0.8)
    return draw


ROWS_D = ["SL-mixed-R", "SL-censored", "PT-GAM-spline-R", "PT-ExtraTrees-R", "PT-LR-L1-R", "Clf-CatBoost", "Clf-XGB",
          "RSF", "Hybrid-Tobit+monoXGB", "Tobit-Lin", "Subst-XGB", "Hurdle-XGB"]


def ibs_heat(fig, ss):
    ax = fig.add_subplot(ss)
    cols = [f"{t}|{s}" for s in SCHEMES for t in TARGETS]
    M = REGB.loc[ROWS_D, cols].values
    im = ax.imshow(M, cmap=CM_SEQB, vmin=0, vmax=12, aspect="auto")
    ax.set_yticks(range(len(ROWS_D)))
    ax.set_yticklabels([NAME[m] for m in ROWS_D])
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([SHORT[c.split("|")[0]] for c in cols], rotation=60, ha="right", rotation_mode="anchor")
    ax.axvline(3.5, color=INK, lw=1.4)
    ax.text(1.5, -0.9, "Network", ha="center", va="bottom", fontsize=10.5, fontweight="normal")
    ax.text(5.5, -0.9, "Random", ha="center", va="bottom", fontsize=10.5, fontweight="normal")
    style_axis(ax, tick_size=10.5, label_size=13)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_visible(False)
    cax = child_inset(ax, [1.03, 0.0, 0.05, 1.0])
    cb = fig.colorbar(im, cax=cax, extend="max")
    cb.ax.tick_params(labelsize=10, length=3, width=1)
    cb.set_label("Mean Brier excess (%)", fontsize=11, fontweight="normal")


def pareto(fig, ss):
    ax = fig.add_subplot(ss)
    s = SUM.copy()
    for m, r in s.iterrows():
        key = m if m in CURVES else None
        c = CURVES[key][0] if key else (ROLE["cens_learner"] if not m.startswith(("PT", "Clf")) else ROLE["pt_learner"])
        mk = CURVES[key][1] if key else ("o" if not m.startswith(("PT", "Clf")) else "s")
        ax.scatter(r.worst_AUC_regret, r.worst_IBS_excess_pct, s=150 if m == "SL-mixed-R" else 55, marker=mk,
                   color=c, edgecolor=INK, lw=0.6, zorder=4 if key else 2)
    a, b = s.loc["SL-censored"], s.loc["SL-mixed-R"]
    ax.plot([a.worst_AUC_regret, b.worst_AUC_regret], [a.worst_IBS_excess_pct, b.worst_IBS_excess_pct], color=INK,
            lw=1.4, ls="--", zorder=1)
    lab = {"SL-mixed-R": (0.045, 4.7), "SL-censored": (0.014, 7.6), "PT-RF-R": (0.065, 1.8),
           "Clf-XGB": (0.06, 9.5)}
    for m, off in lab.items():
        if m in s.index:
            ax.annotate(NAME[m], (s.loc[m, "worst_AUC_regret"], s.loc[m, "worst_IBS_excess_pct"]), xytext=off,
                        textcoords="data", fontsize=9.5, fontweight="normal", ha="left",
                        arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
    ax.set_xlim(0, 0.125)
    ax.set_ylim(0, s.worst_IBS_excess_pct.max() * 1.08)
    style_axis(ax, xlabel="Maximum AUC regret", ylabel="Maximum Brier excess (%)", tick_size=11.5,
               label_size=13.5)
    numeric_ticks(ax, n=4)
    h = [Line2D([], [], marker="o", ls="", color=ROLE["cens_learner"], mec=INK, ms=7, label="Censored learners"),
         Line2D([], [], marker="s", ls="", color=ROLE["pt_learner"], mec=INK, ms=7, label="Per-threshold")]
    ax.legend(handles=h, loc="upper right", fontsize=10)


def weights(fig, ss):
    ax = fig.add_subplot(ss)
    W = {}
    for t in TARGETS:
        for s in SCHEMES:
            w = pd.read_csv(RES / f"sl3_{t}_{s}_weights.csv")
            w = w[[c for c in w.columns if c.startswith("mixed|")]].mean()
            W[f"{SHORT[t]}|{s}"] = w.rename(lambda c: c.split("|", 1)[1])
    W = pd.DataFrame(W)[[f"{SHORT[t]}|{s}" for s in SCHEMES for t in TARGETS]]
    W = W.loc[W.mean(1).sort_values(ascending=False).index]
    W = W[W.max(1) >= 0.02]
    im = ax.imshow(W.values, cmap=CM_SEQB, vmin=0, vmax=0.5, aspect="auto")
    ax.set_yticks(range(W.shape[0]))
    ax.set_yticklabels([NAME.get(n, n) for n in W.index])
    ax.set_xticks(range(W.shape[1]))
    ax.set_xticklabels([c.split("|")[0] for c in W.columns], rotation=60, ha="right", rotation_mode="anchor")
    ax.axvline(3.5, color=INK, lw=1.4)
    ax.text(1.5, -0.9, "Network", ha="center", va="bottom", fontsize=10.5, fontweight="normal")
    ax.text(5.5, -0.9, "Random", ha="center", va="bottom", fontsize=10.5, fontweight="normal")
    style_axis(ax, tick_size=10.5)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_visible(False)
    cax = child_inset(ax, [1.03, 0.0, 0.05, 1.0])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=10, length=3, width=1)
    cb.set_label("Stacking weight", fontsize=11, fontweight="normal")


PANELS = [("a", saturation), ("b", pareto), ("c", curve("network")), ("d", curve("random", legend=True)),
          ("e", ibs_heat), ("f", weights)]
SUB = {"a": (6.4, 5.5), "b": (7.0, 5.5), "c": (6.8, 5.5), "d": (9.3, 5.5), "e": (9.0, 6.8), "f": (9.0, 6.8)}


def main():
    fig = new_figure(15.5, 17.5)
    gs = fig.add_gridspec(3, 2, height_ratios=[4.7, 4.7, 6.5], hspace=0.13, wspace=0.17,
                          left=0.02, right=0.99, top=0.99, bottom=0.02)
    cells = {k: cell for k, cell in zip("abcdef", gs)}
    for k, f in PANELS:
        panel(fig, cells[k], k, f)
    export(fig, "Fig03_method", "Fig03_method", PANELS, SUB)
    print(SUM.sort_values("worst_AUC_regret").round(4).head(15).to_string())


if __name__ == "__main__":
    main()
