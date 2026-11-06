"""Fig. 6: external validation against UCMR 5 (untreated groundwater-only public water systems).

a  system locations by observed MCL-level outcome over this study's exceedance map
b  reliability of predicted MCL-exceedance probability, single-facility systems (deciles, 95% CI),
   with the distribution of predictions below
c  ROC curves, all systems
d  expected versus observed number of exceeding systems
e  observed / expected by number of sampled facilities (per-well and all-facility bounds)
f  state-level calibration of single-facility systems (states with >= 20 such systems)
g  share of exceeding systems found when sampling systems in order of predicted probability
h  discrimination at the MCL: random CV, leave-network-out CV and external UCMR 5
Reads downloaded UCMR 5 / Census files through 10_ucmr5_validation.locate: run with python -I.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from fig_common import (BLUE, exc_norm, CM_EXC, TILES, HDR, INK, NROWS, PAL, RES, ROLE, ROSE, child_inset, export, legend_above,  # noqa: E402
                        load_map, new_figure, numeric_ticks, panel, raster, style_axis, valid_box)

val = import_module("10_ucmr5_validation")
S = pd.read_csv(RES / "ucmr5_system_predictions.csv", dtype={"PWSID": str, "state": str}).set_index("PWSID")
Y = S.y_mcl.astype(int).values
DET, EXC = "Detection (original)", "P(Q>=1) (this study)"
COL = {DET: ROLE["detect"], EXC: ROLE["exceed"]}
LAB = {DET: "Detection map (original)", EXC: "Exceedance map (this study)"}
MAP = load_map("p_Q_reg_ge1_public")
SL, SLNAME = "sl3_Q_reg_{}_folds.csv", "SL-mixed-R"  # the deployed coherent super learner (same model as the map)


def locations(fig, ss):
    ax = fig.add_subplot(ss)
    raster(ax, MAP, CM_EXC, exc_norm(), step=2, box=valid_box(MAP))
    z = val.locate(S[["y_mcl"]])
    xy = z.groupby("PWSID")[["x", "y"]].mean().join(S[["y_mcl"]])
    col = (xy.x - HDR["xllcorner"]) / HDR["cellsize"]
    row = NROWS - 1 - (xy.y - HDR["yllcorner"]) / HDR["cellsize"]
    no = ~xy.y_mcl.astype(bool)
    ax.scatter(col[no], row[no], s=5, color=BLUE, alpha=0.75, lw=0, rasterized=True)
    ax.scatter(col[~no], row[~no], s=13, color=ROSE, edgecolor=INK, lw=0.35, rasterized=True)
    h = [Line2D([], [], marker="o", ls="", color=BLUE, ms=5, label=f"Q < 1 ({no.sum():,})"),
         Line2D([], [], marker="o", ls="", color=ROSE, mec=INK, ms=6.5, label=f"Q ≥ 1 ({(~no).sum():,})")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 0.02), fontsize=11, handletextpad=0.3)


def reliability(fig, ss):
    ax = fig.add_subplot(ss)
    m = S.n_fac.values == 1
    y = Y[m]
    for k, mk in [(DET, "o"), (EXC, "s")]:
        p = S[k].values[m]
        q = pd.qcut(p, 10, duplicates="drop")
        g = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q", observed=True).agg(
            p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        se = np.sqrt(g.y * (1 - g.y) / g.n)
        ax.errorbar(g.p, g.y, yerr=1.96 * se, fmt=mk + "-", color=COL[k], mec=INK, mew=0.6, ms=6.5, lw=1.8,
                    capsize=2.5, label="Detection" if k==DET else "Exceedance")
    ax.plot([0, 1], [0, 1], color=INK, lw=1, ls="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.8)
    style_axis(ax, xlabel="Predicted probability", ylabel="Observed exceedance", tick_size=11.5, label_size=13.5)
    numeric_ticks(ax, n=5)
    ax.legend(loc="upper left", fontsize=10.5)
    h = child_inset(ax, [0.0, 1.03, 1.0, 0.17])
    bins = np.linspace(0, 1, 41)
    for k in (DET, EXC):
        h.hist(S[k].values[m], bins=bins, color=COL[k], alpha=0.6, edgecolor=INK, lw=0.3)
    h.set_xlim(0, 1)
    h.set_yticks([])
    h.set_xticks([])
    for s_ in ("top", "right", "left"):
        h.spines[s_].set_visible(False)
    h.text(0.99, 0.95, "Predictions", transform=h.transAxes, ha="right", va="top", fontsize=10, fontweight="normal")


def roc(fig, ss):
    ax = fig.add_subplot(ss)
    for k in [DET, EXC]:
        fpr, tpr, _ = roc_curve(Y, S[k].values)
        ax.plot(fpr, tpr, color=COL[k], lw=2.3,
                label=f"{LAB[k].split(' map')[0]} ({roc_auc_score(Y, S[k].values):.3f})")
    ax.plot([0, 1], [0, 1], color=INK, lw=1, ls=":")
    style_axis(ax, xlabel="False-positive rate", ylabel="True-positive rate", tick_size=11.5, label_size=13.5)
    numeric_ticks(ax, n=5)
    ax.legend(loc="lower right", fontsize=10.5, title="AUC", title_fontsize=10.5)


def counts(fig, ss):
    ax = fig.add_subplot(ss)
    obs = Y.sum()
    p, n = S[EXC].values, S.n_fac.values
    rows = [("Detection map", S[DET].sum(), COL[DET], None),
            ("This study,\nper well", p.sum(), COL[EXC], None),
            ("This study,\nall facilities", (1 - (1 - p) ** n).sum(), ROLE["all_facilities"], "//")]
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, c, ht) in zip(y, rows):
        ax.barh(yi, v, color=c, edgecolor=INK, lw=0.8, hatch=ht, height=0.6)
        clash = v < obs < v + 160
        ax.text(v - 25 if clash else v + 25, yi, f"{v:.0f}", va="center", ha="right" if clash else "left",
                fontsize=11.5, fontweight="normal")
    ax.axvline(obs, color=INK, lw=1.6, ls="--")
    ax.text(obs + 20, len(rows) - 0.45, f"Observed\n{obs}", fontsize=11, fontweight="normal", va="bottom", ha="left")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 1600)
    ax.set_ylim(-0.6, len(rows) + 0.25)
    style_axis(ax, xlabel="Exceeding systems", tick_size=11.5, label_size=13.5)
    ax.set_xticks([0,800,1600])


def oe(fig, ss):
    ax = fig.add_subplot(ss)
    grp = pd.cut(S.n_fac, [0, 1, 2, 4, 1000], labels=["1", "2", "3–4", "≥5"])
    rows = []
    for g in grp.cat.categories:
        k = (grp == g).values
        o = Y[k].sum()
        rows.append((g, o / S[DET].values[k].sum(), o / S[EXC].values[k].sum(),
                     o / (1 - (1 - S[EXC].values[k]) ** S.n_fac.values[k]).sum(), k.sum()))
    x = np.arange(len(rows))
    w = 0.27
    ax.bar(x - w, [r[1] for r in rows], w, color=COL[DET], edgecolor=INK, lw=0.8, label="Detection map")
    ax.bar(x, [r[2] for r in rows], w, color=COL[EXC], edgecolor=INK, lw=0.8, label="Per well")
    ax.bar(x + w, [r[3] for r in rows], w, color=ROLE["all_facilities"], edgecolor=INK, lw=0.8, hatch="//", label="All facilities")
    ax.axhline(1, color=INK, lw=1.2, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r[0]}\n{r[4]}" for r in rows])
    style_axis(ax, xlabel="Facilities per system", ylabel="Observed / expected", tick_size=11, label_size=13.5)
    numeric_ticks(ax, x=False, n=5)
    ax.legend(loc="upper left", fontsize=10, handlelength=1.2)


def states(fig, ss):
    ax = fig.add_subplot(ss)
    # PWSIDs of tribal systems carry an EPA region number instead of a state code; they are left out here
    st = S.assign(ab=S.state.where(S.state.isin(list(TILES))), y=Y).dropna(subset=["ab"])
    st = st[st.n_fac == 1]  # single-facility systems: closest to the per-well estimand (as in b)
    g = st.groupby("ab").agg(n=("y", "size"), obs=("y", "mean"), exc=(EXC, "mean"), det=(DET, "mean"))
    g = g[g.n >= 20]
    for k, c, mk in [("det", COL[DET], "o"), ("exc", COL[EXC], "s")]:
        ax.scatter(g[k], g.obs, s=np.sqrt(g.n) * 4.5, color=c, edgecolor=INK, lw=0.6, marker=mk, alpha=0.9,
                   label="Detection map" if k == "det" else "This study")
    off = {"FL": (6, 4), "NJ": (-28, 12)}
    for ab in [a for a in off if a in g.index]:
        ax.annotate(ab, (g.loc[ab, "exc"], g.loc[ab, "obs"]), xytext=off[ab], textcoords="offset points",
                    fontsize=9.5, fontweight="normal")
    ax.plot([0, 0.7], [0, 0.7], color=INK, lw=1, ls="--")
    ax.set_xlim(0, 0.7)
    ax.set_ylim(0, 0.7)
    style_axis(ax, xlabel="Mean predicted (state)", ylabel="Observed rate (state)", tick_size=11.5, label_size=13.5)
    numeric_ticks(ax, n=4)
    legend_above(ax,ncol=1,fontsize=10.5,markerscale=0.8,handlelength=1.0)
    print("states shown:", len(g))


def ladder(fig, ss):
    ax = fig.add_subplot(ss)
    vals = []
    for s in ("random", "network"):
        d = pd.read_csv(RES / SL.format(s))
        d = d[(d.model == SLNAME) & (d.threshold == 1.0)]
        vals.append((d.AUC.mean(), 1.96 * d.AUC.std() / np.sqrt(len(d))))
    rng = np.random.default_rng(0)
    p = S[EXC].values
    boot = [roc_auc_score(Y[i], p[i]) for i in (rng.integers(0, len(Y), len(Y)) for _ in range(300))]
    vals.append((roc_auc_score(Y, p), 1.96 * np.std(boot)))
    labs = ["Random\nCV", "Leave-\nnetwork-out", "UCMR 5\nexternal"]
    cols = [ROLE["random"], ROLE["network"], ROLE["external"]]
    for i, ((m, e), c) in enumerate(zip(vals, cols)):
        ax.errorbar(i, m, yerr=e, fmt="o", ms=11, color=c, mec=INK, mew=0.9, ecolor=INK, capsize=4, lw=1.4)
        ax.text(i + 0.16, m, f"{m:.2f}", va="center", ha="left", fontsize=11.5, fontweight="normal")
    ax.set_xticks(range(3))
    ax.set_xticklabels(labs)
    ax.set_xlim(-0.5, 2.7)
    ax.set_ylim(0.65, 0.88)
    style_axis(ax, ylabel="AUC at Q = 1", tick_size=11, label_size=13.5)
    numeric_ticks(ax, x=False, n=4)


def capture(fig, ss):
    ax = fig.add_subplot(ss)
    frac = np.arange(1, len(Y) + 1) / len(Y)
    for k in (DET, EXC):
        o = np.argsort(-S[k].values)
        cap = np.cumsum(Y[o]) / Y.sum()
        ax.plot(frac * 100, cap * 100, color=COL[k], lw=2.3, label=LAB[k].split(" map")[0])
        i = int(0.1 * len(Y)) - 1
        ax.plot(10, cap[i] * 100, "o", ms=7, color=COL[k], mec=INK, mew=0.8)
    ax.plot([0, 100], [0, 100], color=INK, lw=1, ls=":")
    i = int(0.1 * len(Y)) - 1
    o = np.argsort(-S[EXC].values)
    ax.annotate(f"{np.cumsum(Y[o])[i] / Y.sum() * 100:.0f}% found\nin top 10%", (10, np.cumsum(Y[o])[i] / Y.sum() * 100),
                xytext=(34, -34), textcoords="offset points", fontsize=10.5, fontweight="normal",
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    style_axis(ax, xlabel="Systems sampled (%)", ylabel="Exceeding systems found (%)", tick_size=11.5,
               label_size=13.5)
    numeric_ticks(ax, n=5)
    ax.legend(loc="lower right", fontsize=10.5)


PANELS = [("a", locations), ("b", reliability), ("c", counts), ("d", oe), ("e", states)]
SUB = {"a": (9.0, 5.6), "b": (5.0, 5.0), "c": (5.4, 4.0), "d": (5.0, 4.2), "e": (5.0, 4.2)}

def main():
    fig = new_figure(15, 10.4)
    gs = fig.add_gridspec(2, 1, height_ratios=[5.2, 4.2], hspace=0.13,
                          left=0.02, right=0.99, top=0.98, bottom=0.03)
    r1 = gs[0].subgridspec(1, 2, width_ratios=[1.7, 1.0], wspace=0.08)
    r2 = gs[1].subgridspec(1, 3, width_ratios=[1.05, 1.0, 1.0], wspace=0.13)
    cells = [r1[0], r1[1], r2[0], r2[1], r2[2]]
    for (k, draw), cell in zip(PANELS, cells):
        panel(fig, cell, k, draw)
    export(fig, "Fig08_external_calibration", "Fig08_external_calibration", PANELS, SUB)

if __name__ == "__main__":
    main()
