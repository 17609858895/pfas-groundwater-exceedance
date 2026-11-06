"""Fig. 4: diffuse urban signal versus proximity to registered sources (cross-fitted AIPW).

a  assumed causal structure and treatment-specific adjustment sets
b  unadjusted differences and AIPW average effects (95% CI); right column: E-values
c  refutation checks for Q ≥ 1: estimate, placebo treatment, random common cause,
   80 % subsets (mean +- SD)
d  urban effect (GATE) by tritium water age, detection and Q ≥ 1
e  sensitivity of the effect on MCL and >= 2.5x Q ≥ 1 to aquifer fixed effects and
   propensity trimming
f  cross-fitted propensity-score overlap for the three treatments
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from fig_common import (BLUE, GREEN, INK, PAL, PBLUE, PGREEN, PPINK, RES, ROLE, ROSE, VPPINK, edged, child_inset, export, legend_above, new_figure, numeric_ticks,
                        panel, style_axis)

ATE = pd.read_csv(RES / "causal_ate.csv")
GATE = pd.read_csv(RES / "causal_gate.csv")
SEN = pd.read_csv(RES / "causal_sensitivity.csv")
EV = pd.read_csv(RES / "causal_evalue.csv")
CON = pd.read_csv(RES / "causal_gate_contrast.csv")
PS = pd.read_csv(RES / "causal_propensity.csv")
TR = ["source<=1.5km", "urban>=50%", "modern_water"]
TRN = {"source<=1.5km": "Source ≤1.5 km", "urban>=50%": "Urban ≥50%", "modern_water": "Modern water"}
OUTN = {"pfas_sum": "Detection", "regulatory_exceed": "Screening flag", "q_ge_2.5": "Q ≥ 2.5"}
TRCOL = {"source<=1.5km": ROLE["source"], "urban>=50%": ROLE["urban"], "modern_water": ROLE["modern"]}


def dag(fig, ss):
    ax = fig.add_subplot(ss)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.6)
    ax.set_axis_off()
    # (centre x, centre y, half-width, half-height, label, colour)
    N = {
        "hyd": (1.75, 6.25, 1.65, 0.95, "Hydrogeology\ndepth · DTW\nrecharge · clay", PGREEN),
        "urb": (1.75, 2.9, 1.25, 0.6, "Urban land", ROSE),
        "med": (5.0, 4.55, 1.3, 0.7, "Population\nseptic N", PPINK),
        "src": (5.0, 1.25, 1.3, 0.7, "Source\nproximity", GREEN),
        "age": (8.35, 6.25, 1.35, 0.75, "Water age\n(tritium)", BLUE),
        "y": (8.35, 2.9, 1.35, 0.75, "PFAS\nscreening", VPPINK),
    }
    for k, (x, y, hw, hh, t, c) in N.items():
        ax.add_patch(FancyBboxPatch((x - hw, y - hh), 2 * hw, 2 * hh, boxstyle="round,pad=0.03,rounding_size=0.25",
                                    fc=c, ec=INK, lw=1.0))
        ax.text(x, y, t, ha="center", va="center", fontsize=10.5, fontweight="normal",
                color=INK, linespacing=1.1)

    def edge(k, side):
        x, y, hw, hh = N[k][:4]
        return {"r": (x + hw, y), "l": (x - hw, y), "t": (x, y + hh), "b": (x, y - hh),
                "tr": (x + hw * 0.7, y + hh), "tl": (x - hw * 0.6, y + hh), "br": (x + hw * 0.7, y - hh), "rt": (x + hw, y + hh * 0.5),
                "rb": (x + hw, y - hh * 0.5), "lt": (x - hw, y + hh * 0.5), "lb": (x - hw, y - hh * 0.5)}[side]

    def arrow(a, sa, b, sb, rad=0.0):
        ax.add_patch(FancyArrowPatch(edge(a, sa), edge(b, sb), arrowstyle="-|>", mutation_scale=13, lw=1.4,
                                     color=INK, connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    arrow("hyd", "b", "urb", "t")
    arrow("hyd", "r", "age", "l")
    arrow("hyd", "rb", "y", "tl", rad=-0.45)
    arrow("urb", "rt", "med", "l")
    arrow("urb", "rb", "src", "l")
    arrow("urb", "r", "y", "l")
    arrow("med", "r", "y", "lt")
    arrow("src", "r", "y", "lb")
    arrow("age", "b", "y", "t")
    ax.text(8.5, 4.6, "urban\ncontrast", fontsize=9.5, ha="left", va="center", style="italic", color=INK)


def forest(fig, ss):
    ax = fig.add_subplot(ss)
    rows = [(t, o) for t in TR for o in ["pfas_sum", "regulatory_exceed"]]
    y = np.arange(len(rows))[::-1]
    for yi, (t, o) in zip(y, rows):
        r = ATE[(ATE.treatment == t) & (ATE.outcome == o)].iloc[0]
        ax.plot([r.CI_lo, r.CI_hi], [yi, yi], color=TRCOL[t], lw=2.4, solid_capstyle="round")
        ax.plot(r.ATE, yi, "o", ms=8.5, color=TRCOL[t], mec=INK, mew=0.8)
        ax.plot(r.naive_diff, yi, "D", ms=7, mfc="white", mec=INK, mew=1.1)
        e = EV[(EV.treatment == t) & (EV.outcome == o)].iloc[0]
        ax.text(1.03, (yi + 0.5) / len(rows), f"{e.E_value:.1f}", transform=ax.transAxes, ha="left", va="center",
                fontsize=11, fontweight="normal")
    ax.text(1.03, 1.0, "E", transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="normal",
            style="italic")
    ax.axvline(0, color=INK, lw=1, ls=":")
    ax.set_yticks(y)
    short={"source<=1.5km":"Source", "urban>=50%":"Urban", "modern_water":"Modern"}
    ax.set_yticklabels([f"{short[t]}: {'detection' if o=='pfas_sum' else 'screening'}" for t, o in rows])
    style_axis(ax, xlabel="Adjusted difference", tick_size=11, label_size=13.5)
    numeric_ticks(ax, y=False, n=4)
    h = [Line2D([], [], marker="D", ls="", mfc="white", mec=INK, ms=7, label="Unadjusted"),
         Line2D([], [], marker="o", ls="-", color=INK, mfc=PBLUE, mec=INK, ms=8, label="AIPW")]
    legend_above(ax, handles=h, ncol=2, fontsize=10.5, handlelength=1.4)


def refute(fig, ss):
    ax = fig.add_subplot(ss)
    d = ATE[ATE.outcome == "regulatory_exceed"].set_index("treatment")
    checks = [("Estimate", "ATE", "ATE_rep_sd", "o"), ("Placebo", "placebo_mean", "placebo_sd", "s"),
              ("Random covariate", "random_common_cause", None, "^"), ("80% subsets", "subset_mean", "subset_sd", "D")]
    for i, t in enumerate(TR):
        for j, (lab, m, s, mk) in enumerate(checks):
            x = i + (j - 1.5) * 0.19
            v = d.loc[t, m]
            if s:
                ax.errorbar(x, v, yerr=d.loc[t, s], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
            ax.plot(x, v, mk, ms=8, color=TRCOL[t], mec=INK, mew=0.8, mfc=TRCOL[t] if j == 0 else "white")
    ax.axhline(0, color=INK, lw=1, ls=":")
    ax.set_xticks(range(3))
    ax.set_xticklabels([TRN[t].replace(" ", "\n", 1) for t in TR])
    ax.set_xlim(-0.55, 2.55)
    style_axis(ax, ylabel="Adjusted screening difference", tick_size=11, label_size=13.5)
    numeric_ticks(ax, x=False, n=4)
    h = [Line2D([], [], marker=mk, ls="", mfc=PBLUE if j == 0 else "white", mec=INK, ms=7.5, label=lab)
         for j, (lab, _, _, mk) in enumerate(checks)]
    legend_above(ax,handles=h,fontsize=10,ncol=2,handletextpad=0.3,handlelength=1.0,columnspacing=0.8)


def gate(fig, ss):
    ax = fig.add_subplot(ss)
    g = GATE[(GATE.treatment == "urban>=50%") & (GATE.group == "trit_cat")].set_index(["outcome", "level"])
    lv = [("Modern", ROLE["Modern"]), ("Mixed", ROLE["Mixed"]), ("PreModern", ROLE["PreModern"])]
    w = 0.26
    for i, o in enumerate(["pfas_sum", "regulatory_exceed"]):
        for j, (l, c) in enumerate(lv):
            r = g.loc[(o, l)]
            ax.bar(i + (j - 1) * w, r.GATE, w, color=c, edgecolor=INK, lw=0.8,
                   label={"PreModern": "Pre-modern"}.get(l, l) if i == 0 else None)
            ax.errorbar(i + (j - 1) * w, r.GATE, yerr=1.96 * r.SE, fmt="none", ecolor=INK, capsize=3, lw=1.2)
        c = CON[(CON.treatment == "urban>=50%") & (CON.outcome == o) & (CON.contrast == "Modern - older (pooled)")].iloc[0]
        top = max(g.loc[(o, l)].GATE + 1.96 * g.loc[(o, l)].SE for l, _ in lv)
        ax.plot([i - w, i - w, i + w, i + w], [top + 0.03, top + 0.05, top + 0.05, top + 0.03], color=INK, lw=1)
        ax.text(i, top + 0.065, f"Δ {c['diff']:.2f} [{c.CI_lo:.2f}, {c.CI_hi:.2f}]", ha="center", va="bottom",
                fontsize=10, fontweight="normal")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Detection", "Screening flag"])
    ax.set_ylim(-0.05, 0.72)
    style_axis(ax, ylabel="Urban adjusted difference", tick_size=11, label_size=13.5)
    numeric_ticks(ax, x=False, n=4)
    legend_above(ax, ncol=3, fontsize=10.5, handlelength=1.1, columnspacing=0.8)


def sensitivity(fig, ss):
    ax = fig.add_subplot(ss)
    var = [("base", "o", "Base"), ("aquifer_FE", "s", "+Aquifer FE"), ("trimmed", "^", "Trimmed"),
           ("aquifer_FE+trimmed", "D", "FE + trimmed")]
    blocks = [(t, o) for t in TR for o in ["regulatory_exceed", "q_ge_2.5"]]
    y0 = np.arange(len(blocks))[::-1]
    for yb, (t, o) in zip(y0, blocks):
        for j, (v, mk, _) in enumerate(var):
            r = SEN[(SEN.treatment == t) & (SEN.outcome == o) & (SEN.variant == v)].iloc[0]
            yy = yb + (1.5 - j) * 0.17
            ax.plot([r.CI_lo, r.CI_hi], [yy, yy], color=TRCOL[t], lw=1.6)
            ax.plot(r.ATE, yy, mk, ms=6.5, color=TRCOL[t], mec=INK, mew=0.6)
    ax.axvline(0, color=INK, lw=1, ls=":")
    ax.set_yticks(y0)
    short={"source<=1.5km":"Source", "urban>=50%":"Urban", "modern_water":"Modern"}
    ax.set_yticklabels([f"{short[t]} · {'Screen' if o=='regulatory_exceed' else 'Q ≥ 2.5'}" for t, o in blocks])
    style_axis(ax, xlabel="Adjusted difference", tick_size=11, label_size=13.5)
    numeric_ticks(ax, y=False, n=4)
    h = [Line2D([], [], marker=mk, ls="", mfc=PBLUE, mec=INK, ms=7, label=lab) for _, mk, lab in var]
    legend_above(ax,handles=h,fontsize=10,ncol=2,handletextpad=0.3,handlelength=1.0,columnspacing=0.8)


def overlap(fig, ss):
    sub = ss.subgridspec(3, 1, hspace=0.12)
    bins = np.linspace(0, 1, 26)
    for i, t in enumerate(TR):
        ax = fig.add_subplot(sub[i])
        d = PS[PS.treatment == t]
        h1, _ = np.histogram(d.e[d["T"] == 1], bins=bins, density=True)
        h0, _ = np.histogram(d.e[d["T"] == 0], bins=bins, density=True)
        c = (bins[:-1] + bins[1:]) / 2
        ax.bar(c, h1, width=0.04, color=TRCOL[t], edgecolor=INK, lw=0.5)
        ax.bar(c, -h0, width=0.04, color="white", edgecolor=INK, lw=0.6)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xlim(0, 1)
        m = max(h1.max(), h0.max()) * 1.1
        ax.set_ylim(-m, m)
        ax.set_yticks([])
        style_axis(ax, xlabel="Propensity score" if i == 2 else None, tick_size=10.5, label_size=13.5)
        ax.set_ylabel(TRN[t].replace(" ", "\n", 1), fontsize=10.5, fontweight="normal", labelpad=4)
        ax.spines["left"].set_visible(False)
        ax.set_xticks([0, 0.5, 1] if i == 2 else [])
        if i == 2:
            ax.set_xticklabels(["0", "0.5", "1"])


PANELS = [("a", dag), ("b", forest), ("c", refute), ("d", gate), ("e", sensitivity), ("f", overlap)]
SUB = {"a": (6.0, 4.6), "b": (5.4, 4.6), "c": (4.8, 4.4), "d": (4.8, 4.4), "e": (5.4, 4.8), "f": (3.8, 4.8)}


def main():
    fig = new_figure(15, 16.2)
    gs = fig.add_gridspec(3, 2, height_ratios=[4.6, 4.6, 5.0], hspace=0.14, wspace=0.16,
                          left=0.02, right=0.99, top=0.98, bottom=0.03)
    cells = {k: cell for k, cell in zip("abcdef", gs)}
    for k, f in PANELS:
        panel(fig, cells[k], k, f)
    export(fig, "Fig06_adjusted_associations", "Fig06_adjusted_associations", PANELS, SUB)


if __name__ == "__main__":
    main()
