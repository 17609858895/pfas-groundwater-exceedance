"""Fig. 1: from detection to regulatory exceedance — study design and censoring structure.

a  workflow strip built from the study's own data: censored measurements -> flipped survival
   scale -> coherent super learner -> well-level exceedance curves -> national map/validation
b  state tile map: sampled wells per state and share exceeding any 2024 MCL
c  detected / detected >= MCL / left-censored share for the most frequently detected PFAS
d  method detection limits of PFOA and PFOS non-detects relative to the 4 ng/L MCL
e, f  Kaplan-Meier exceedance curves of the regulated-PFAS quotient by water age and urban land
"""
from importlib import import_module

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from matplotlib.colors import Normalize, PowerNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from fig_common import (BLUE, CM_EXC, GREEN, INK, NAME2AB, PAL, PBLUE, PGREEN, PPINK, RES, ROLE, ROSE, VPBLUE, edged, exc_norm, child_inset, export, legend_above, load_map,
                        new_figure, numeric_ticks, panel, raster, style_axis, tile_map)

bench = import_module("03_censored_benchmark")
df = pd.read_csv(RES / "analysis_table.csv", index_col="well_id")
TOP = ["PFBS", "PFOS", "PFOA", "PFHxS", "PFHxA", "PFPeA", "PFBA", "PFHpA", "PFNA"]
MCLV = {"PFOA": 4, "PFOS": 4, "PFHxS": 10, "PFNA": 10}
REF = np.log(1e5)
QLO, QHI = bench.bounds(df, "Q_reg")
SL_OOF = RES / "sl3_Q_reg_random_oof_SL-mixed-R.npy"  # deployed coherent super learner (out-of-fold)
QTHR = np.array(bench.THRESH["Q_reg"])
SHADE = "#F6F6F6"


# ------------------------------------------------------------------ a: workflow strip
def _stage_label(ax, x, title, sub):
    ax.text(x, 0.13, title, ha="center", va="center", fontsize=13, fontweight="normal", color=INK,
            transform=ax.transAxes)
    ax.text(x, 0.035, sub, ha="center", va="center", fontsize=11, color=INK, transform=ax.transAxes)


def _mini(a, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.tick_params(labelsize=9.5, length=3.5, width=1.0, pad=2)
    for t in a.get_xticklabels() + a.get_yticklabels():
        t.set_fontweight("normal")
    if xlabel:
        a.set_xlabel(xlabel, fontsize=10.5, fontweight="normal", labelpad=2)
    if ylabel:
        a.set_ylabel(ylabel, fontsize=10.5, fontweight="normal", labelpad=2)


def stage_censored(a):
    rng = np.random.default_rng(3)
    lo, hi = df.PFOS_lo.values, df.PFOS_hi.values
    det = np.where(lo > 0)[0]
    nd = np.where(lo <= 0)[0]
    pick = np.r_[rng.choice(det[lo[det] > 4], 2, replace=False), rng.choice(det[lo[det] <= 4], 3, replace=False),
                 rng.choice(nd, 4, replace=False)]
    pick = pick[np.argsort(np.where(lo[pick] > 0, lo[pick], hi[pick] / 3))]
    for i, k in enumerate(pick):
        if lo[k] > 0:
            a.plot(lo[k], i, "o", ms=6.5, color=ROSE, mec=INK, mew=0.7)
        else:
            a.annotate("", xy=(0.08, i), xytext=(hi[k], i),
                       arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.8, mutation_scale=9))
            a.plot(hi[k], i, "|", ms=8, mew=2.0, color=BLUE)
    a.axvline(4, color=INK, ls="--", lw=1)
    a.text(4.6, -0.6, "Q ≥ 1", fontsize=9.5, fontweight="normal", va="bottom")
    a.set_xscale("log")
    a.set_xlim(0.07, 60)
    a.set_xticks([0.1, 1, 10])
    a.set_xticklabels(["0.1", "1", "10"])
    a.minorticks_off()
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.set_ylim(-0.8, len(pick) - 0.2)
    _mini(a, xlabel="PFOS (ng/L)")


def stage_survival(a):
    event = QLO > 0
    val = np.where(event, np.sqrt(np.maximum(QLO, 1e-3) * QHI), QHI)
    km = KaplanMeierFitter().fit(REF - np.log(val), event)
    qs = np.geomspace(0.25, 20, 80)
    S = km.survival_function_at_times(REF - np.log(qs)).values
    a.plot(qs, (1 - S) * 100, color=BLUE, lw=2.4)
    a.fill_between(qs, 0, (1 - S) * 100, color=PBLUE, alpha=0.6, lw=0)
    a.axvline(1, color=INK, ls="--", lw=1)
    a.set_xscale("log")
    a.set_xticks([0.25, 1, 10])
    a.set_xticklabels(["0.25", "1", "10"])
    a.minorticks_off()
    a.set_ylim(0, 35)
    a.set_yticks([0, 15, 30])
    _mini(a, xlabel="Four-compound quotient Q", ylabel="Wells > c (%)")


def stage_learner(a):
    a.set_xlim(-0.8, 10.4)
    a.set_ylim(0, 10)
    a.set_axis_off()
    fams = [("Tobit · CoxNet", PBLUE), ("Boosted AFT", PGREEN), ("Survival forests", PPINK),
            ("Per-threshold", VPBLUE)]
    for i, (t, c) in enumerate(fams):
        y = 8.6 - i * 2.35
        a.add_patch(FancyBboxPatch((-0.6, y - 0.8), 5.6, 1.6, boxstyle="round,pad=0.05,rounding_size=0.3",
                                   fc=c, ec=INK, lw=0.9))
        a.text(2.2, y, t, ha="center", va="center", fontsize=8.8, fontweight="normal")
        a.add_patch(FancyArrowPatch((5.1, y), (6.1, 5.0), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=INK))
    a.add_patch(FancyBboxPatch((6.2, 2.4), 4.0, 5.2, boxstyle="round,pad=0.05,rounding_size=0.3",
                               fc=BLUE, ec=INK, lw=0.9))
    a.text(8.2, 5.0, "Convex\nweights\n+\nmonotone\nsorting", ha="center", va="center", fontsize=9.2,
           fontweight="normal", color=INK, linespacing=1.15)


def stage_curves(a):
    P = np.load(SL_OOF)
    p1 = P[:, list(QTHR).index(1.0)]
    for target, col in [(0.03, BLUE), (0.15, GREEN), (0.5, ROSE)]:
        k = int(np.argmin(np.abs(p1 - target)))
        a.plot(QTHR, P[k] * 100, "-o", color=col, lw=2, ms=4.5, mec=INK, mew=0.5)
    a.axvline(1, color=INK, ls="--", lw=1)
    a.set_xscale("log")
    a.set_xticks([0.25, 1, 5])
    a.set_xticklabels(["0.25", "1", "5"])
    a.minorticks_off()
    a.set_ylim(0, 100)
    a.set_yticks([0, 50, 100])
    _mini(a, xlabel="Threshold q", ylabel="P(Q > c) (%)")


def stage_map(a):
    arr = load_map("p_Q_reg_ge1_public")
    raster(a, arr, CM_EXC, exc_norm(), step=6, outline=True)


def workflow(fig, ss):
    """Portable vector substitute for the decorative workflow illustration."""
    a=fig.add_subplot(ss)
    a.set_axis_off()
    labels=["Groundwater samples", "Censored concentrations", "Coherent ensemble", "Exceedance curves", "Maps and system evaluation"]
    for i,(label,color) in enumerate(zip(labels,[PBLUE,PPINK,PGREEN,VPBLUE,PPINK])):
        x=0.02+i*0.196
        a.add_patch(FancyBboxPatch((x,.30),.17,.40,boxstyle="round,pad=.01",fc=color,ec=INK,lw=1,transform=a.transAxes))
        a.text(x+.085,.50,label.replace(" ","\n",1),ha="center",va="center",fontsize=13,transform=a.transAxes)
        if i<4:
            a.annotate("",xy=(x+.192,.50),xytext=(x+.174,.50),xycoords="axes fraction",arrowprops={"arrowstyle":"->","color":INK})


# ------------------------------------------------------------------ b: state tiles
def states(fig, ss):
    ax = fig.add_subplot(ss)
    g = df.groupby("state").agg(n=("regulatory_exceed", "size"), r=("regulatory_exceed", "mean"))
    vals = {NAME2AB[s]: 100 * r.r for s, r in g.iterrows()}
    labs = {NAME2AB[s]: f"{int(r.n)}" for s, r in g.iterrows()}
    norm = Normalize(0, 40)
    tile_map(ax, vals, CM_EXC, norm)
    cax = child_inset(ax, [0.04, 0.89, 0.34, 0.04])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CM_EXC), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 20, 40])
    cb.ax.tick_params(labelsize=10.5, length=3.5, width=1)
    for t in cb.ax.get_xticklabels():
        t.set_fontweight("normal")
    cb.set_label("Screen-positive wells (%)", fontsize=11.5, fontweight="normal", labelpad=3)
    cax.xaxis.set_label_position("top")


# ------------------------------------------------------------------ c: censoring
def censoring(fig, ss):
    ax = fig.add_subplot(ss)
    y = np.arange(len(TOP))[::-1]
    for yi, a in zip(y, TOP):
        det = df[a + "_det"] == 1
        over = det & (df[a + "_lo"] >= MCLV.get(a, np.inf))
        d, o = 100 * (det & ~over).mean(), 100 * over.mean()
        ax.barh(yi, o, color=ROLE["over"], edgecolor=INK, lw=0.8)
        ax.barh(yi, d, left=o, color=ROLE["detected"], edgecolor=INK, lw=0.8)
        ax.barh(yi, 100 - d - o, left=o + d, color=ROLE["censored"], edgecolor=INK, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a} ({MCLV[a]})" if a in MCLV else a for a in TOP])
    ax.set_xlim(0, 100)
    style_axis(ax, xlabel="Share of wells (%)", tick_size=11.5, label_size=14)
    numeric_ticks(ax, y=False, n=5)
    from matplotlib.patches import Patch
    h = [Patch(fc=ROLE["over"], ec=INK, label="≥ MCL"), Patch(fc=ROLE["detected"], ec=INK, label="Detected"),
         Patch(fc=ROLE["censored"], ec=INK, label="Left-censored")]
    legend_above(ax, handles=h, ncol=2, fontsize=11, handlelength=1.0, columnspacing=0.8)


# ------------------------------------------------------------------ d: MDL
def mdl(fig, ss):
    ax = fig.add_subplot(ss)
    bins = np.geomspace(0.5, 20, 30)
    for a, col in [("PFOA", ROLE["PFOA"]), ("PFOS", ROLE["PFOS"])]:
        v = df.loc[df[a + "_det"] == 0, a + "_hi"]
        ax.hist(v, bins=bins, histtype="stepfilled", lw=0, color=col, alpha=0.55)
        ax.hist(v, bins=bins, histtype="step", lw=2.0, color=col, label=a, path_effects=edged(2.0, 1.0))
    ax.axvline(4, color=INK, lw=1.4, ls="--")
    ax.text(4.4, 400, "MCL\n4 ng/L", fontsize=11, fontweight="normal", color=INK, va="top")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4, 10, 20])
    ax.set_xticklabels(["0.5", "1", "2", "4", "10", "20"])
    ax.minorticks_off()
    style_axis(ax, xlabel="MDL of non-detects (ng/L)", ylabel="Wells", tick_size=11.5, label_size=14)
    numeric_ticks(ax, x=False, n=5)
    legend_above(ax, ncol=2, fontsize=11)


# ------------------------------------------------------------------ e, f: KM
def km(ax, groups, order, colors, labels):
    event = QLO > 0
    val = np.where(event, np.sqrt(np.maximum(QLO, 1e-3) * QHI), QHI)
    T = REF - np.log(val)
    qs = np.geomspace(0.25, 20, 60)
    for g, col, lab in zip(order, colors, labels):
        m = groups == g
        k = KaplanMeierFitter().fit(T[m], event[m])
        S = k.survival_function_at_times(REF - np.log(qs)).values
        ci = k.confidence_interval_survival_function_
        lo = np.interp(REF - np.log(qs), ci.index.values, ci.iloc[:, 0].values)
        hi = np.interp(REF - np.log(qs), ci.index.values, ci.iloc[:, 1].values)
        ax.fill_between(qs, (1 - hi) * 100, (1 - lo) * 100, color=col, alpha=0.45, lw=0)
        ax.plot(qs, (1 - S) * 100, color=col, lw=2.4, label=f"{lab} ({m.sum()})", path_effects=edged(2.4))
    ax.axvline(1, color=INK, lw=1.2, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([0.25, 1, 5, 20])
    ax.set_xticklabels(["0.25", "1", "5", "20"])
    ax.minorticks_off()
    style_axis(ax, xlabel="Quotient Q", ylabel="Wells exceeding (%)", tick_size=11.5, label_size=14)
    numeric_ticks(ax, x=False, n=4)
    legend_above(ax, fontsize=10.5, handlelength=1.0, ncol=1)


def by_age(fig, ss):
    km(fig.add_subplot(ss), df.trit_cat.fillna("Unknown").values, ["Modern", "Mixed", "PreModern"],
       [ROLE["Modern"], ROLE["Mixed"], ROLE["PreModern"]], ["Modern", "Mixed", "Pre-modern"])


def by_urban(fig, ss):
    u = pd.cut(df.nwalt2002_pcturb, [-1, 10, 50, 101], labels=["≤10%", "10–50%", ">50%"]).astype(str).values
    km(fig.add_subplot(ss), u, [">50%", "10–50%", "≤10%"], [ROLE["urban_hi"], ROLE["urban_mid"], ROLE["urban_lo"]],
       ["Urban >50%", "Urban 10–50%", "Urban ≤10%"])


PANELS = [("a", workflow), ("b", states), ("c", censoring), ("d", mdl), ("e", by_age), ("f", by_urban)]
SUB = {"a": (15, 3.9), "b": (7.2, 5.4), "c": (6.2, 5.4), "d": (4.8, 4.2), "e": (4.8, 4.2), "f": (4.8, 4.2)}


def main():
    fig = new_figure(15, 12.0)
    gs = fig.add_gridspec(3, 1, height_ratios=[3.1, 4.5, 3.7], hspace=0.10, left=0.02, right=0.99, top=0.99,
                          bottom=0.02)
    r2 = gs[1].subgridspec(1, 2, width_ratios=[1.25, 1], wspace=0.10)
    r3 = gs[2].subgridspec(1, 3, wspace=0.13)
    cells = {"a": gs[0], "b": r2[0], "c": r2[1], "d": r3[0], "e": r3[1], "f": r3[2]}
    for k, f in PANELS:
        panel(fig, cells[k], k, f)
    export(fig, "Fig01_concept_data", "Fig01_concept_data", PANELS, SUB)


if __name__ == "__main__":
    main()
