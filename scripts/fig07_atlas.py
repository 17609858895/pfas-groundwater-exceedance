"""Fig. 5: national atlas — detection is not exceedance.

a  P(regulated-PFAS quotient >= 1) at public-supply depth (1-km), with four urban-corridor insets
b  bivariate map: original detection probability (Tokranov et al., 2024) x this study's
   exceedance probability, continuous blend of four palette corners
c  cell-level joint density of the two probabilities (1/16 systematic cell sample)
d  area-mean probability under alternative regulatory thresholds, public and domestic depths
e  people relying on groundwater (provisional): published USGS user totals x census-weighted
   mean probability (stacked public/domestic); whiskers: range implied by the original
   paper's published counts (detection) or those counts x this study's MCL/detection ratio
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, PowerNorm
from matplotlib.patches import Patch, Rectangle
from fig_common import (BLUE, exc_norm, CM_EXC, CM_SEQB, GREEN, INK, PAL, RES, ROLE, ROSE, bivariate_rgb, child_inset, export, latlon_to_rc,
                        legend_above, load_map, new_figure, numeric_ticks, panel, raster, style_axis, valid_box)

EXC = load_map("p_Q_reg_ge1_public")
DET = load_map("tokranov_prob_public")
BOX = valid_box(EXC)
NORM_E = exc_norm()
S = pd.read_csv(RES / "national_map_summary.csv")
INSETS = [("Northeast", (39.4, 42.9, -75.9, -70.4)), ("S. Lake Michigan", (41.2, 43.4, -88.7, -86.6)),
          ("South Florida", (25.3, 27.9, -82.3, -79.8)), ("S. California", (33.3, 34.6, -119.2, -116.6))]
CORNERS = ["#FFFFFF", BLUE, GREEN, ROSE]  # (det lo, exc lo), (det hi, exc lo), (det lo, exc hi), (both hi)
USERS = {"public": 107.0, "domestic": 37.3}  # millions, USGS 2010 totals (Johnson et al. 2022; 2019)
TOK = {"public": (58, 77), "domestic": (11, 18)}  # millions, original paper's detection-level counts


def _hotspots(k=3):
    """3-km block means of the exceedance map, for the P = 0.25 hotspot outline."""
    r0, r1, c0, c1 = BOX
    b = EXC[r0:r1 - (r1 - r0) % k, c0:c1 - (c1 - c0) % k]
    b = np.nanmean(b.reshape(b.shape[0] // k, k, b.shape[1] // k, k), axis=(1, 3))
    yy, xx = np.mgrid[r0 + 1:r0 + 1 + k * b.shape[0]:k, c0 + 1:c0 + 1 + k * b.shape[1]:k]
    return xx, yy, np.nan_to_num(b)


HOT = _hotspots()


def _rc_box(lat0, lat1, lon0, lon1):
    r, c = latlon_to_rc(np.array([lat0, lat0, lat1, lat1]), np.array([lon0, lon1, lon0, lon1]))
    return int(r.min()), int(r.max()), int(c.min()), int(c.max())


def hero(fig, ss):
    sub = ss.subgridspec(4, 2, width_ratios=[3.3, 1.0], wspace=0.04, hspace=0.36)
    ax = fig.add_subplot(sub[:, 0])
    im = raster(ax, EXC, CM_EXC, NORM_E, step=1, box=BOX)
    ax.contour(*HOT, levels=[0.25], colors=INK, linewidths=0.35)
    cax = child_inset(ax, [0.05, 0.07, 0.28, 0.035])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.25, 0.5])
    cb.set_ticklabels(["0", "0.25", "≥0.5"])
    cb.ax.tick_params(labelsize=11, length=3.5, width=1)
    for t in cb.ax.get_xticklabels():
        t.set_fontweight("normal")
    cb.set_label("P(Q ≥ 1), public-supply depth", fontsize=12, fontweight="normal", labelpad=3)
    cax.xaxis.set_label_position("top")
    for i, (name, (la0, la1, lo0, lo1)) in enumerate(INSETS):
        r0, r1, c0, c1 = _rc_box(la0, la1, lo0, lo1)
        ax.add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec=INK, lw=1.2))
        ax.text(c1 + 12, r0 - 8, str(i + 1), fontsize=12, fontweight="normal", ha="left", va="bottom")
        a = fig.add_subplot(sub[i, 1])
        h, w = r1 - r0, c1 - c0
        raster(a, EXC, CM_EXC, NORM_E, step=1, outline=False,
               box=(max(r0 - h, 0), r1 + h, max(c0 - 2 * w, 0), c1 + 2 * w))
        a.set_xlim(c0, c1)
        a.set_ylim(r1, r0)
        a.contour(*HOT, levels=[0.25], colors=INK, linewidths=0.45)
        a.set_axis_on()
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True)
            sp.set_color(INK)
            sp.set_linewidth(1.0)
        a.set_title(f"{i + 1}  {name}", fontsize=11.5, fontweight="normal", loc="left", pad=3)


def bivariate(fig, ss):
    ax = fig.add_subplot(ss)
    r0, r1, c0, c1 = BOX
    step = 2
    d = DET[r0:r1:step, c0:c1:step]
    e = EXC[r0:r1:step, c0:c1:step]
    ok = np.isfinite(d) & np.isfinite(e)
    u = np.clip(d / 0.8, 0, 1)
    v = np.clip(np.clip(e, 0, None) / 0.5, 0, 1)
    rgb = np.ones(d.shape + (4,), dtype=np.float32)
    rgb[..., :3] = bivariate_rgb(np.nan_to_num(u), np.nan_to_num(v), CORNERS).astype(np.float32)
    rgb[~ok, 3] = 0
    ax.imshow(rgb, interpolation="nearest",
              extent=(c0 - 0.5, c0 + d.shape[1] * step - 0.5, r0 + d.shape[0] * step - 0.5, r0 - 0.5))
    m = np.isfinite(EXC[r0:r1:4, c0:c1:4]).astype(float)
    yy, xx = np.mgrid[r0:r1:4, c0:c1:4]
    ax.contour(xx, yy, m, levels=[0.5], colors=INK, linewidths=0.45)
    ax.set_xlim(c0, c1)
    ax.set_ylim(r1, r0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    k = child_inset(ax, [0.04, 0.07, 0.15, 0.27])
    uu, vv = np.meshgrid(np.linspace(0, 1, 50), np.linspace(0, 1, 50))
    k.imshow(bivariate_rgb(uu, vv, CORNERS), origin="lower", extent=(0, 0.8, 0, 1))
    k.set_aspect("auto")
    k.set_xticks([0, 0.8])
    k.set_xticklabels(["0", "0.8"])
    k.set_yticks([0, 1])
    k.set_yticklabels(["0", "0.5"])
    k.tick_params(labelsize=10, length=3, width=1, pad=2)
    k.set_xlabel("P(detect)", fontsize=11, fontweight="normal", labelpad=1)
    k.set_ylabel("P(Q ≥ 1)", fontsize=11, fontweight="normal", labelpad=1)
    for sp in k.spines.values():
        sp.set_linewidth(1.0)


def joint(fig, ss):
    ax = fig.add_subplot(ss)
    d = DET[::4, ::4].ravel()
    e = EXC[::4, ::4].ravel()
    ok = np.isfinite(d) & np.isfinite(e)
    d, e = d[ok], e[ok]
    hb = ax.hexbin(d, e, gridsize=45, extent=(0, 1, 0, 0.85), cmap=CM_SEQB, norm=LogNorm(1, 3e4), mincnt=1, lw=0.1,
                   edgecolors="white")
    ax.axvline(0.5, color=INK, lw=1.1, ls="--")
    ax.axhline(0.25, color=INK, lw=1.1, ls="--")
    r = np.corrcoef(d, e)[0, 1]
    hi = d >= 0.5
    share = (e[hi] >= 0.25).mean() * 100
    ax.text(0.03, 0.66, f"r = {r:.2f}", fontsize=12, fontweight="normal", va="top", ha="left")
    ax.text(0.98, 0.27, f"{share:.0f}%", fontsize=12.5, fontweight="normal", va="bottom", ha="right", color=ROSE)
    ax.text(0.98, 0.23, f"{100 - share:.0f}%", fontsize=12.5, fontweight="normal", va="top", ha="right", color=BLUE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.85)
    style_axis(ax, xlabel="P(detection), original map", ylabel="P(Q ≥ 1), this study", tick_size=11.5,
               label_size=13.5)
    numeric_ticks(ax, n=5)
    cax = child_inset(ax, [1.04, 0.0, 0.05, 1.0])
    cb = fig.colorbar(hb, cax=cax)
    cb.ax.tick_params(labelsize=10, length=3, width=1)
    cb.set_label("Cells (1/16 sample)", fontsize=11, fontweight="normal")


def scenarios(fig, ss):
    ax = fig.add_subplot(ss)
    s = S[S.metric == "mean_p_area"]
    items = [("Tokranov_detect", np.nan, "Detection (orig.)"), ("sum_det", 1.0, "Detected sum ≥ 1 ng/L"),
             ("Q_reg", 1.0, "Four-compound Q ≥ 1"), ("PFOS", 4.0, "PFOS ≥ 4"), ("PFOA", 4.0, "PFOA ≥ 4"),
             ("sum_det", 30.0, "Detected sum ≥ 30"), ("PFOS", 13.0, "PFOS ≥ 13"), ("PFOA", 14.0, "PFOA ≥ 14"),
             ("sum_det", 100.0, "Detected sum ≥ 100")]
    vals = {}
    for sup in ("public", "domestic"):
        for t, c, lab in items:
            r = s[(s.target == t) & (s.supply == sup)]
            r = r if np.isnan(c) else r[np.isclose(r.threshold, c)]
            vals[(lab, sup)] = r.value.iloc[0] * 100 if len(r) else np.nan
    y = np.arange(len(items))[::-1]
    for yi, (_, _, lab) in zip(y, items):
        p, d = vals[(lab, "public")], vals[(lab, "domestic")]
        ax.plot([p, d], [yi, yi], color=INK, lw=1)
        ax.plot(p, yi, "o", ms=9, color=ROLE["public"], mec=INK, mew=0.8)
        if np.isfinite(d):
            ax.plot(d, yi, "s", ms=8, color=ROLE["domestic"], mec=INK, mew=0.8)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_yticks(y)
    ax.set_yticklabels([i[2] for i in items])
    style_axis(ax, xlabel="Area-mean probability (%)", tick_size=11.5, label_size=13.5)
    for t in ax.get_yticklabels():
        if t.get_text().startswith("EPA"):
            t.set_color(ROSE)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=ROLE["public"], mec=INK, ms=8, label="Public-supply depth"),
         Line2D([], [], marker="s", ls="", color=ROLE["domestic"], mec=INK, ms=7.5, label="Domestic depth")]
    legend_above(ax,handles=h,ncol=1,fontsize=10.5,handlelength=1.0)


def people(fig, ss):
    ax = fig.add_subplot(ss)
    pw = S[S.metric == "pop_weighted_mean_p"].set_index(["target", "supply", "threshold"]).value
    det = {k: USERS[k] * S[(S.metric == "pop_weighted_mean_p") & (S.target == "Tokranov_detect") &
                           (S.supply == k)].value.iloc[0] for k in USERS}
    mcl = {k: USERS[k] * pw[("Q_reg", k, 1.0)] for k in USERS}
    ratio = {k: mcl[k] / det[k] for k in USERS}
    rng_det = (sum(v[0] for v in TOK.values()), sum(v[1] for v in TOK.values()))
    rng_mcl = (sum(TOK[k][0] * ratio[k] for k in TOK), sum(TOK[k][1] * ratio[k] for k in TOK))
    rows = [("Detection\n(original map)", det, rng_det), ("Q ≥ 1\n(this study)", mcl, rng_mcl)]
    for yi, (lab, v, r) in zip([1, 0], rows):
        ax.barh(yi, v["public"], color=ROLE["public"], edgecolor=INK, lw=0.8, height=0.55,
                label="Public" if yi == 1 else None)
        ax.barh(yi, v["domestic"], left=v["public"], color=ROLE["domestic"], edgecolor=INK, lw=0.8, height=0.55,
                label="Domestic" if yi == 1 else None)
        ax.plot(r, [yi + 0.38] * 2, color=INK, lw=1.6)
        for x in r:
            ax.plot([x, x], [yi + 0.32, yi + 0.44], color=INK, lw=1.6)
        tot = v["public"] + v["domestic"]
        ax.text(tot + 2, yi, f"{tot:.0f} M", va="center", ha="left", fontsize=12, fontweight="normal")
    ax.set_yticks([1, 0])
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.5, 1.75)
    ax.set_xlim(0, 112)
    style_axis(ax, xlabel="Scenario-weighted users (millions)", tick_size=11.5, label_size=13.5)
    numeric_ticks(ax, y=False, n=5)
    legend_above(ax,ncol=2,fontsize=10.5,handlelength=1.1,columnspacing=0.8)
    print({k: round(v, 1) for k, v in det.items()}, {k: round(v, 1) for k, v in mcl.items()},
          [round(x, 1) for x in rng_mcl], {k: round(v, 3) for k, v in ratio.items()})


PANELS = [("a", hero), ("b", bivariate), ("c", joint), ("d", scenarios), ("e", people)]
SUB = {"a": (14, 6.6), "b": (8.6, 5.4), "c": (5.6, 5.0), "d": (6.6, 4.6), "e": (6.6, 4.0)}


def main():
    fig = new_figure(15, 15.5)
    gs = fig.add_gridspec(3, 1, height_ratios=[5.9, 4.7, 4.0], hspace=0.08, left=0.02, right=0.99, top=0.99,
                          bottom=0.02)
    r2 = gs[1].subgridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.08)
    r3 = gs[2].subgridspec(1, 2, width_ratios=[1.1, 1.0], wspace=0.14)
    cells = {"a": gs[0], "b": r2[0], "c": r2[1], "d": r3[0], "e": r3[1]}
    for k, f in PANELS:
        panel(fig, cells[k], k, f)
    export(fig, "Fig07_atlas", "Fig07_atlas", PANELS, SUB)


if __name__ == "__main__":
    main()
