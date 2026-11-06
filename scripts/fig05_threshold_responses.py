"""Fig. 3: what drives exceedance rather than detection — concentration-scale interpretation.

a  well-level additive contributions to ln Q from the hybrid Tobit-AFT model (linear backbone +
   TreeSHAP of the monotone boosted residual; exact decomposition), coloured by covariate
   percentile; right margin: P10->P90 multiplicative change in the median quotient
b  mean |contribution| split into linear backbone and boosted residual
c  ALE amplitude (max - min, percentage points) of the super-learner exceedance probability at
   0.25x, 1x and 5x MCL
d-g ALE curves of the four covariates with the largest amplitude at the MCL, with data rugs
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from fig_common import (BLUE, CM_DIV, CM_SEQB, GREEN, INK, PAL, RES, ROLE, ROSE, edged, child_inset, export, legend_above, new_figure,
                        numeric_ticks, panel, style_axis)

NICE = {"depth_m": "Well depth", "popdensity2000": "Population", "n_sep2010": "Septic N",
        "dist_pfas_sites": "Distance to sites", "nwalt2002_pcturb": "Urban land",
        "dtw_m": "Depth to water", "rech48_mmyr": "Recharge", "avg_clay": "Soil clay"}
UNIT = {"depth_m": "Well depth (m)", "nwalt2002_pcturb": "Urban land (%)", "avg_clay": "Soil clay (%)",
        "rech48_mmyr": "Recharge (mm/yr)", "n_sep2010": "Septic N loading", "dtw_m": "Depth to water (m)",
        "dist_pfas_sites": "Distance to sites (km)", "popdensity2000": "Population (km⁻²)"}
THR_COL = {0.25: ROLE["t0.25"], 1.0: ROLE["t1"], 5.0: ROLE["t5"]}
LOGX = {"depth_m", "dist_pfas_sites", "rech48_mmyr", "dtw_m"}
IMP = pd.read_csv(RES / "interp_hybrid_importance.csv").set_index("feature")
CON = pd.read_csv(RES / "interp_hybrid_contributions.csv")
ALE = pd.read_csv(RES / "interp_ale_superlearner.csv")
ORDER = list(IMP.mean_abs_total.sort_values().index)  # bottom -> top
AMP = ALE.groupby(["feature", "threshold"]).ale.agg(lambda v: v.max() - v.min()).unstack() * 100
TOP4 = list(AMP[1.0].sort_values(ascending=False).index[:4])
ANA = pd.read_csv(RES / "analysis_table.csv")


def beeswarm(fig, ss):
    ax = fig.add_subplot(ss)
    rng = np.random.default_rng(1)
    for i, f in enumerate(ORDER):
        x = CON[f].values
        v = CON["feature_value_" + f].values
        pct = pd.Series(v).rank(pct=True).values
        hist, edges = np.histogram(x, bins=40)
        dens = hist[np.clip(np.digitize(x, edges) - 1, 0, 39)] / hist.max()
        y = i + rng.uniform(-1, 1, len(x)) * 0.38 * np.sqrt(dens)
        ax.scatter(x, y, c=pct, cmap=CM_DIV, norm=Normalize(0, 1), s=6, lw=0, alpha=0.85, rasterized=True)
        fc = IMP.loc[f, "fold_change_p10_p90"]
        ax.text(1.02, (i + 0.5) / len(ORDER), f"×{fc:.2g}" if fc >= 1 else f"×{fc:.2f}", transform=ax.transAxes,
                ha="left", va="center", fontsize=11, fontweight="normal", color=INK)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([NICE[f] for f in ORDER])
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    style_axis(ax, xlabel="Contribution to ln Q", tick_size=11.5, label_size=14)
    numeric_ticks(ax, y=False, n=5)
    cax = child_inset(ax, [0.05, 0.08, 0.30, 0.035])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=CM_DIV), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["Low", "High"])
    cb.ax.tick_params(labelsize=10, length=3, width=1)
    cb.set_label("Covariate value", fontsize=10.5, fontweight="normal", labelpad=2)
    cax.xaxis.set_label_position("top")


def split_bars(fig, ss):
    ax = fig.add_subplot(ss)
    y = np.arange(len(ORDER))
    lin = IMP.loc[ORDER, "mean_abs_linear"].values
    tree = IMP.loc[ORDER, "mean_abs_tree"].values
    ax.barh(y, lin, color=ROLE["linear_part"], edgecolor=INK, lw=0.8, height=0.66, label="Linear backbone")
    ax.barh(y, tree, left=lin, color=ROLE["tree_part"], edgecolor=INK, lw=0.8, height=0.66, label="Boosted residual")
    ax.set_yticks(y)
    ax.set_yticklabels([NICE[f] for f in ORDER])
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    style_axis(ax, xlabel="Mean |contribution| (ln Q)", tick_size=11.5, label_size=14)
    numeric_ticks(ax, y=False, n=4)
    ax.legend(loc="lower right", fontsize=10.5, handlelength=1.2)


def amplitude(fig, ss):
    ax = fig.add_subplot(ss)
    M = AMP.loc[ORDER[::-1], [0.25, 1.0, 5.0]].values
    im = ax.imshow(M, cmap=CM_SEQB, vmin=0, vmax=40, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=10.5, fontweight="normal",
                    color=INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["0.25×", "1×", "5×"])
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([NICE[f] for f in ORDER[::-1]])
    style_axis(ax, xlabel="Threshold q", tick_size=11.5, label_size=14)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    cax = child_inset(ax, [1.05, 0.0, 0.06, 1.0])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 20, 40])
    cb.ax.tick_params(labelsize=10, length=3, width=1)
    cb.set_label("ALE range (pp)", fontsize=11, fontweight="normal")


def ale(feature, legend=False):
    def draw(fig, ss):
        ax = fig.add_subplot(ss)
        a = ALE[ALE.feature == feature]
        scale = 1e-3 if feature == "dist_pfas_sites" else 1
        for c, col in THR_COL.items():
            s = a[a.threshold == c].sort_values("x")
            ax.plot(s.x * scale, s.ale * 100, color=col, lw=2.4, label=f"q = {c:g}", path_effects=edged(2.4, 1.0))
        ax.axhline(0, color=INK, lw=0.8, ls=":")
        x = ANA[feature].dropna().values * scale
        lo, hi = ax.get_ylim()
        ax.plot(x, np.full(len(x), lo + 0.03 * (hi - lo)), "|", color=BLUE, ms=7, alpha=0.35, mew=0.9)
        if feature in LOGX:
            ax.set_xscale("log")
            v = x[x > 0]
            tk = [t for t in [1, 3, 10, 30, 100, 300, 1000] if v.min() <= t <= v.max() * 1.01]
            ax.set_xticks(tk)
            ax.set_xticklabels([f"{t:g}" for t in tk])
            ax.minorticks_off()
        if feature == "n_sep2010":  # skewed with zeros: symmetric log
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xticks([0, 1, 10, 100, 1000])
            ax.set_xticklabels(["0", "1", "10", "100", "1000"])
            ax.minorticks_off()
        style_axis(ax, xlabel=UNIT[feature], ylabel="ALE (pp)", tick_size=11.5, label_size=14)
        numeric_ticks(ax, x=feature not in LOGX and feature != "n_sep2010", n=4)
        if legend:
            ax.legend(loc="upper left", fontsize=10.5, handlelength=1.3)
    return draw


PANELS = [(k, ale(f, legend=(k == "a"))) for k, f in zip("abcd", TOP4)]
SUB = {k: (5.0, 4.0) for k in "abcd"}

def main():
    fig = new_figure(12.0, 8.3)
    gs = fig.add_gridspec(2, 2, wspace=0.13, hspace=0.13,
                          left=0.02, right=0.99, top=0.98, bottom=0.03)
    for (k, draw), cell in zip(PANELS, gs):
        panel(fig, cell, k, draw)
    export(fig, "Fig05_threshold_responses", "Fig05_threshold_responses", PANELS, SUB)

if __name__ == "__main__":
    main()
