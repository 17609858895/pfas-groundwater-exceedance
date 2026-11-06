"""Fig. S2: sensitivity of the national results to the deployed super learner.

a  cell-level P(Q >= 1) at public-supply depth: coherent (deployed) vs censored super learner
b  UCMR 5 reliability of single-facility systems for both models (deciles, 95% CI)
c  expected number of exceeding UCMR 5 systems (per-well to all-facility range) vs observed
d  area-mean probability under the regulatory scenarios, public-supply depth
e  people relying on groundwater above any 2024 MCL (provisional), by supply type
Reads only this study's outputs (no downloaded files).
"""
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from fig_common import (CM_SEQB, INK, MAPS, RES, ROLE, child_inset, export, load_map, new_figure, numeric_ticks, legend_above,
                        panel, style_axis)

MODELS = {"Coherent SL": ("", ROLE["coherent_sl"], "s"), "Censored SL": ("_sl2", ROLE["censored_sl"], "o")}
EXC = "P(Q>=1) (this study)"
USERS = {"public": 107.0, "domestic": 37.3}
TOK = {"public": (58, 77), "domestic": (11, 18)}


def ucmr(suffix):
    s = pd.read_csv(RES / f"ucmr5_system_predictions{suffix}.csv", dtype={"PWSID": str})
    return s.y_mcl.astype(int).values, s[EXC].values, s.n_fac.values


def summary(suffix):
    s = pd.read_csv(RES / f"national_map_summary{suffix}.csv")
    return s


def maps_scatter(fig, ss):
    ax = fig.add_subplot(ss)
    new = load_map("p_Q_reg_ge1_public")[::4, ::4].ravel()
    old = np.load(RES / "maps_sl2" / "p_Q_reg_ge1_public.npz")["p"][::4, ::4].ravel()
    ok = np.isfinite(new) & np.isfinite(old)
    a, b = old[ok], new[ok]
    hb = ax.hexbin(a, b, gridsize=45, extent=(0, 0.85, 0, 0.85), cmap=CM_SEQB, norm=LogNorm(1, 3e4), mincnt=1,
                   lw=0.1, edgecolors="white")
    ax.plot([0, 0.85], [0, 0.85], color=INK, lw=1.1, ls="--")
    ax.text(0.03, 0.67, f"r = {np.corrcoef(a, b)[0, 1]:.2f}\nMAD = {np.mean(np.abs(a - b)):.3f}", fontsize=11.5,
            fontweight="normal", va="top")
    ax.set_xlim(0, 0.85)
    ax.set_ylim(0, 0.85)
    style_axis(ax, xlabel="P(Q ≥ 1), censored SL", ylabel="P(Q ≥ 1), coherent SL", tick_size=11.5, label_size=13.5)
    numeric_ticks(ax, n=4)
    cax = child_inset(ax, [1.04, 0.0, 0.05, 1.0])
    cb = fig.colorbar(hb, cax=cax)
    cb.ax.tick_params(labelsize=10, length=3, width=1)
    cb.set_label("Cells (1/16 sample)", fontsize=11, fontweight="normal")


def reliability(fig, ss):
    ax = fig.add_subplot(ss)
    for name, (suf, col, mk) in MODELS.items():
        y, p, n = ucmr(suf)
        m = n == 1
        q = pd.qcut(p[m], 10, duplicates="drop")
        g = pd.DataFrame({"p": p[m], "y": y[m], "q": q}).groupby("q", observed=True).agg(
            p=("p", "mean"), y=("y", "mean"), k=("y", "size"))
        se = np.sqrt(g.y * (1 - g.y) / g.k)
        oe = y[m].sum() / p[m].sum()
        ax.errorbar(g.p, g.y, yerr=1.96 * se, fmt=mk + "-", color=col, mec=INK, mew=0.6, ms=6.5, lw=1.8,
                    capsize=2.5, ecolor=col, label=f"{name} (O/E {oe:.2f})")
    ax.plot([0, 0.5], [0, 0.5], color=INK, lw=1, ls="--")
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 0.5)
    style_axis(ax, xlabel="Predicted probability", ylabel="Observed exceedance", tick_size=11.5, label_size=13.5)
    numeric_ticks(ax, n=4)
    ax.legend(loc="upper left", fontsize=10.5)


def counts(fig, ss):
    ax = fig.add_subplot(ss)
    obs = None
    for i, (name, (suf, col, mk)) in enumerate(MODELS.items()):
        y, p, n = ucmr(suf)
        obs = y.sum()
        lo, hi = p.sum(), (1 - (1 - p) ** n).sum()
        yy = 1 - i
        ax.plot([lo, hi], [yy, yy], color=col, lw=7, solid_capstyle="butt", zorder=2)
        ax.plot([lo, hi], [yy, yy], "|", color=INK, ms=16, mew=1.6, zorder=3)
        ax.text(lo, yy + 0.2, f"{lo:.0f}", ha="center", va="bottom", fontsize=11, fontweight="normal")
        ax.text(hi, yy + 0.2, f"{hi:.0f}", ha="center", va="bottom", fontsize=11, fontweight="normal")
    ax.axvline(obs, color=INK, lw=1.6, ls="--")
    ax.text(obs + 15, -0.62, f"Observed {obs}", fontsize=11, fontweight="normal", va="bottom")
    ax.set_yticks([1, 0])
    ax.set_yticklabels(list(MODELS))
    ax.set_ylim(-0.7, 1.6)
    ax.set_xlim(300, 1300)
    style_axis(ax, xlabel="Expected exceeding systems", tick_size=11.5, label_size=13.5)
    numeric_ticks(ax, y=False, n=5)


ITEMS = [("sum_det", 1.0, "Detected sum ≥ 1 ng/L"), ("Q_reg", 0.25, "Q ≥ 0.25"), ("Q_reg", 1.0, "Four-compound Q ≥ 1"),
         ("PFOS", 4.0, "PFOS ≥ 4"), ("PFOA", 4.0, "PFOA ≥ 4"), ("sum_det", 30.0, "Detected sum ≥ 30"),
         ("Q_reg", 2.5, "Q ≥ 2.5"), ("PFOS", 13.0, "PFOS ≥ 13"), ("PFOA", 14.0, "PFOA ≥ 14"),
         ("sum_det", 100.0, "Detected sum ≥ 100")]


def scenarios(fig, ss):
    ax = fig.add_subplot(ss)
    y = np.arange(len(ITEMS))[::-1]
    vals = {}
    for name, (suf, col, mk) in MODELS.items():
        s = summary(suf)
        s = s[(s.metric == "mean_p_area") & (s.supply == "public")]
        vals[name] = [s[(s.target == t) & np.isclose(s.threshold, c)].value.iloc[0] * 100 for t, c, _ in ITEMS]
    for yi, a, b in zip(y, vals["Coherent SL"], vals["Censored SL"]):
        ax.plot([a, b], [yi, yi], color=INK, lw=1)
    for name, (suf, col, mk) in MODELS.items():
        ax.plot(vals[name], y, mk, ms=8.5, color=col, mec=INK, mew=0.8, ls="", label=name)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_yticks(y)
    ax.set_yticklabels([i[2] for i in ITEMS])
    style_axis(ax, xlabel="Area-mean probability (%)", tick_size=11.5, label_size=13.5)
    ax.legend(loc="lower right", fontsize=10.5)


def people(fig, ss):
    ax = fig.add_subplot(ss)
    for i, (name, (suf, col, mk)) in enumerate(MODELS.items()):
        s = summary(suf)
        pw = lambda t, sup, c=None: s[(s.metric == "pop_weighted_mean_p") & (s.target == t) & (s.supply == sup) &
                                      (np.isclose(s.threshold, c) if c is not None else s.threshold.isna())].value.iloc[0]
        v = {k: USERS[k] * pw("Q_reg", k, 1.0) for k in USERS}
        ratio = {k: pw("Q_reg", k, 1.0) / pw("Tokranov_detect", k) for k in USERS}
        rng = (sum(TOK[k][0] * ratio[k] for k in TOK), sum(TOK[k][1] * ratio[k] for k in TOK))
        yy = 1 - i
        ax.barh(yy, v["public"], color=ROLE["public"], edgecolor=INK, lw=0.8, height=0.5,
                label="Public" if i == 0 else None)
        ax.barh(yy, v["domestic"], left=v["public"], color=ROLE["domestic"], edgecolor=INK, lw=0.8, height=0.5,
                label="Domestic" if i == 0 else None)
        ax.plot(rng, [yy + 0.36] * 2, color=INK, lw=1.6)
        for x in rng:
            ax.plot([x, x], [yy + 0.3, yy + 0.42], color=INK, lw=1.6)
        tot = v["public"] + v["domestic"]
        ax.text(tot + 1.2, yy, f"{tot:.1f} M", va="center", fontsize=12, fontweight="normal")
    ax.set_yticks([1, 0])
    ax.set_yticklabels(list(MODELS))
    ax.set_ylim(-0.5, 1.75)
    ax.set_xlim(0, 55)
    style_axis(ax, xlabel="Scenario-weighted users (millions)", tick_size=11.5, label_size=13.5)
    numeric_ticks(ax, y=False, n=5)
    legend_above(ax,ncol=2,fontsize=10.5,handlelength=1.1,columnspacing=0.8)


PANELS = [("a", maps_scatter), ("b", reliability), ("c", counts), ("d", scenarios), ("e", people)]
SUB = {"a": (5.4, 4.8), "b": (5.0, 4.8), "c": (5.2, 3.8), "d": (6.6, 5.0), "e": (6.0, 3.8)}


def main():
    fig = new_figure(15, 15.2)
    gs = fig.add_gridspec(3, 2, height_ratios=[4.8, 4.8, 3.0], hspace=0.14, wspace=0.16,
                          left=0.02, right=0.99, top=0.98, bottom=0.03)
    cells = {"a": gs[0,0], "b": gs[0,1], "c": gs[1,0], "d": gs[1,1], "e": gs[2,:]}
    for k, f in PANELS:
        panel(fig, cells[k], k, f)
    export(fig, "Fig10_model_sensitivity", "Fig10_model_sensitivity", PANELS, SUB)


if __name__ == "__main__":
    main()
