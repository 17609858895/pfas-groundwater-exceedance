"""Figure helpers: publication style, one project palette, composite layout and panel export.

Composite figures follow the panel-registration approach of the project figure system:
each panel is drawn by a function draw(fig, subplotspec) that may create several axes
(map + insets, small multiples, colourbars); refine_layout() then fits the *outer visual
bounds* of every panel (ticks, labels, legends, colourbars included) to its grid cell, so
rows and columns align on what the reader sees. Panel letters sit in the left gutter.
Every panel is also re-rendered on its own canvas by the same draw function.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.transforms import Bbox

from plot_style import configure_publication_style, numeric_ticks, style_axis as _style_axis, get_palette

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"
RAS = ROOT / "data_extracted" / "rasters"
MAPS = RES / "maps"
PALETTE = "au_nimno_soft_8"  # the project palette ("soft_8")
PAL = get_palette(PALETTE)
BLUE, ROSE, GREEN, PBLUE, VPBLUE, PPINK, VPPINK, PGREEN = PAL
# One semantic series-to-colour map shared by every figure (exact palette entries only).
# Blue family: water age (young -> old), original detection map, random CV.
# Rose family: urban land (high -> low), this study's exceedance, external validation.
# Green: source proximity, leave-network-out CV, domestic depth.
ROLE = {
    "exceed": ROSE, "detect": BLUE,
    "random": BLUE, "network": GREEN, "external": ROSE,
    "Modern": BLUE, "Mixed": PBLUE, "PreModern": VPBLUE,
    "urban_hi": ROSE, "urban_mid": PPINK, "urban_lo": VPPINK,
    "source": GREEN, "urban": ROSE, "modern": BLUE,
    "over": ROSE, "detected": PPINK, "censored": VPBLUE, "PFOA": GREEN, "PFOS": BLUE,
    "public": BLUE, "domestic": GREEN,
    "t0.25": BLUE, "t1": ROSE, "t5": GREEN,
    "coherent_sl": ROSE, "censored_sl": BLUE, "pt_gam": GREEN, "pt_xgb": PPINK, "tobit": PBLUE,
    "cens_learner": PBLUE, "pt_learner": PPINK, "all_facilities": PPINK,
    "linear_part": PBLUE, "tree_part": GREEN,
}
INK = "#222222"
LAND = "#F2F2F2"
# continuous scales interpolate from white through palette entries only
CM_EXC = LinearSegmentedColormap.from_list("exc", ["#FFFFFF", VPPINK, PPINK, ROSE])
CM_DET = LinearSegmentedColormap.from_list("det", ["#FFFFFF", VPBLUE, PBLUE, BLUE])
CM_DIV = LinearSegmentedColormap.from_list("div", [BLUE, "#FFFFFF", ROSE])
CM_SEQB = LinearSegmentedColormap.from_list("seqb", ["#FFFFFF", VPBLUE, PBLUE, BLUE])


def exc_norm():
    """Shared colour scaling of exceedance-probability maps (near-linear, saturating at 0.5)."""
    from matplotlib.colors import PowerNorm
    return PowerNorm(0.8, vmin=0, vmax=0.5)
LETTER_PT = 20


def edged(lw=2.2, width=1.3):
    """Dark outline for pale line series (readability without changing the palette hue)."""
    from matplotlib import patheffects as pe
    return [pe.Stroke(linewidth=lw + width, foreground=INK), pe.Normal()]


def setup():
    configure_publication_style()
    plt.rcParams.update({"font.family": "Arial", "legend.frameon": False, "axes.labelpad": 5, "font.weight": "normal", "axes.labelweight": "normal",
                         "pdf.fonttype": 42, "svg.fonttype": "none"})


def style_axis(ax, xlabel=None, ylabel=None, tick_size=12.0, label_size=14.0):
    _style_axis(ax, xlabel=xlabel, ylabel=ylabel, tick_size=max(tick_size, 11.5), label_size=label_size)
    for txt in ax.get_xticklabels()+ax.get_yticklabels()+[ax.xaxis.label, ax.yaxis.label]:
        txt.set_fontweight("normal")

def regular_type(fig):
    from matplotlib.text import Text
    fig.canvas.draw()
    for txt in fig.findobj(Text):
        if txt.get_text():
            txt.set_fontweight("normal")
            txt.set_fontsize(max(14.0, txt.get_fontsize()))


setup()


# ---------------------------------------------------------------- composite layout
def new_figure(w, h):
    fig = plt.figure(figsize=(w * 0.67, h * 0.67))
    fig._panels = []
    return fig


def panel(fig, ss, letter, draw):
    """Draw one complete panel inside SubplotSpec ss and register its axes."""
    before = set(fig.axes)
    draw(fig, ss)
    axes = [a for a in fig.axes if a not in before]
    fig._panels.append(dict(letter=letter, axes=axes, target=ss.get_position(fig).frozen()))


def _outer(fig, axes, renderer):
    boxes = [a.get_tightbbox(renderer) for a in axes if a.get_visible()]
    return Bbox.union([b for b in boxes if b is not None]).transformed(fig.transFigure.inverted())


def refine_layout(fig, tol_pt=0.4):
    """Fit each panel's outer visual bounds to its allocated cell (fonts stay in points)."""
    report = []
    W, H = fig.get_size_inches() * 72
    for rec in fig._panels:
        target, axes = rec["target"], [a for a in rec["axes"] if a.get_gid() != "child"]
        for _ in range(20):
            fig.canvas.draw()
            outer = _outer(fig, rec["axes"], fig.canvas.get_renderer())
            err = (np.array(outer.extents) - np.array(target.extents)) * np.array([W, H, W, H])
            if np.max(np.abs(err)) < tol_pt:
                break
            sx, sy = target.width / outer.width, target.height / outer.height
            for a in axes:
                p = a.get_position(original=True)
                a.set_position([target.x0 + (p.x0 - outer.x0) * sx, target.y0 + (p.y0 - outer.y0) * sy,
                                p.width * sx, p.height * sy], which="both")
        fig.canvas.draw()
        outer = _outer(fig, rec["axes"], fig.canvas.get_renderer())
        res = (np.array(outer.extents) - np.array(target.extents)) * np.array([W, H, W, H])
        rec["outer"] = outer
        report.append(dict(panel=rec["letter"], max_residual_pt=float(np.max(np.abs(res)))))
    return report


def add_letters(fig):
    W = fig.get_size_inches()[0] * 72
    for rec in fig._panels:
        o = rec["outer"]
        fig.text(o.x0 - 4 / W, o.y1, rec["letter"], ha="right", va="top", fontsize=17,
                 fontweight="normal", color=INK)


STRUCTURAL = {"#222222", "#30343b", "#ffffff", "#000000", "#f6f6f6"}  # inks (project, skill style), white, black, panel tint


def audit_artists(fig, stem):
    """Check every drawn line, marker, patch, collection and text against the palette.

    Continuous mappables (images, hexbin, colourbar fills) are skipped: they are white-to-palette
    interpolations. Alpha is ignored. Returns the list of off-palette colours with their artists.
    """
    from matplotlib.collections import Collection
    from matplotlib.colors import to_hex
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text
    allowed = {c.lower() for c in PAL} | STRUCTURAL
    bad = {}

    def check(c, what):
        if c is None or (isinstance(c, str) and c.lower() in ("none", "face", "auto")):
            return
        arr = np.atleast_2d(matplotlib.colors.to_rgba_array(c))
        for row in arr:
            if row[3] == 0:
                continue
            h = to_hex(row[:3])
            if h not in allowed:
                bad.setdefault(h, set()).add(what)

    for a in fig.findobj():
        if isinstance(a, AxesImage) or a.get_gid() == "continuous":
            if isinstance(a, Patch):
                check(a.get_edgecolor(), "Patch edge")
            continue
        if isinstance(a, Collection):
            if a.get_array() is not None:
                continue
            check(a.get_facecolor(), type(a).__name__)
            check(a.get_edgecolor(), type(a).__name__)
        elif isinstance(a, Line2D) and a.get_visible():
            if a.get_linestyle() not in ("None", "", " ") and a.get_linewidth() > 0 and len(a.get_xdata()):
                check(a.get_color(), "Line2D")
            if a.get_marker() not in (None, "None", "", " ") and (len(a.get_xdata()) or a.get_label()):
                check(a.get_markerfacecolor(), "marker")
                check(a.get_markeredgecolor(), "marker")
        elif isinstance(a, Patch) and a.get_visible():
            if a.axes is not None and a is a.axes.patch:
                continue
            if a is fig.patch:
                continue
            check(a.get_facecolor(), "Patch")
            check(a.get_edgecolor(), "Patch")
        elif isinstance(a, Text) and a.get_text():
            check(a.get_color(), "Text")
    out = {h: sorted(w) for h, w in bad.items()}
    qa = ROOT / "results" / "figure_qa"
    qa.mkdir(exist_ok=True)
    (qa / f"{stem}_palette_audit.json").write_text(json.dumps({"palette": PALETTE, "off_palette": out}, indent=1),
                                                   encoding="utf-8")
    print(stem, "off-palette colours:", out if out else "none")
    return out


def export(fig, folder, stem, panels, sub_sizes, letters=True):
    """Combined figure (aligned, lettered) + independently rendered subfigures.

    panels: list of (letter, draw) in the order used for the combined figure.
    sub_sizes: dict letter -> (w, h) inches for the standalone canvases.
    """
    folder = FIG / folder
    sub = folder / "subfigures"
    sub.mkdir(parents=True, exist_ok=True)
    meta = {"Title": stem, "Author": None, "Creator": None, "Producer": None}
    report=None
    if os.environ.get('FIGURE_SUBFIGURES_ONLY')!='1':
        regular_type(fig)
        report = refine_layout(fig)
        if letters:
            add_letters(fig)
        audit_artists(fig, stem)
        fig.savefig(folder / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.06, facecolor="white",
                    metadata={"Software": None})
        fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06, facecolor="white", metadata=meta)
    plt.close(fig)
    lines = ["# Subfigures", "", "Each panel is re-rendered independently on its own canvas by the same "
             "draw function as the combined figure (not cropped). Standalone canvases retain their own physical size; "
             "the composite-canvas scaling is not applied to these panels.", ""]
    sub_reports={}
    for letter, draw in panels:
        w,h=sub_sizes[letter]
        if not (stem=='Fig01_concept_data' and letter=='a'):
            w,h=max(w,6.0),max(h,5.0)
        f=plt.figure(figsize=(w,h))
        f._panels=[]
        gs = f.add_gridspec(1, 1, left=0.04, right=0.96, bottom=0.05, top=0.95)
        panel(f, gs[0], letter, draw)
        regular_type(f)
        sub_reports[letter]=refine_layout(f)
        audit_artists(f,f'{stem}_{letter}')
        f.savefig(sub / f"{stem}_{letter}.png", dpi=600, bbox_inches="tight", pad_inches=0.06,
                  facecolor="white", metadata={"Software": None})
        f.savefig(sub / f"{stem}_{letter}.pdf", bbox_inches="tight", pad_inches=0.06, facecolor="white",
                  metadata={**meta, "Title": f"{stem}_{letter}"})
        plt.close(f)
        lines.append(f"- {letter}: `{stem}_{letter}.png`, `{stem}_{letter}.pdf`")
    (sub / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    qa = ROOT / "results" / "figure_qa"
    qa.mkdir(exist_ok=True)
    if report is not None:
        (qa / f"{stem}_alignment.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(stem, "max alignment residual (pt):", max(r["max_residual_pt"] for r in report))
    (qa / f'{stem}_subfigure_alignment.json').write_text(json.dumps(sub_reports,indent=1),encoding='utf-8')


def child_inset(ax, rect, **kw):
    """Inset that moves with its parent during refine_layout (not repositioned itself)."""
    c = ax.inset_axes(rect, **kw)
    c.set_gid("child")
    return c


def legend_below(ax, pad_pt=34, **kw):
    from matplotlib.transforms import ScaledTranslation
    tr = ax.transAxes + ScaledTranslation(0, -pad_pt / 72, ax.figure.dpi_scale_trans)
    return ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), bbox_transform=tr, borderaxespad=0, **kw)


def legend_above(ax, pad_pt=6, **kw):
    from matplotlib.transforms import ScaledTranslation
    tr = ax.transAxes + ScaledTranslation(0, pad_pt / 72, ax.figure.dpi_scale_trans)
    return ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), bbox_transform=tr, borderaxespad=0, **kw)


def bold_ticks(ax, size=None):
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")
        if size:
            t.set_fontsize(size)


# ---------------------------------------------------------------- national rasters
HDR = json.loads((RAS / "grid_header.json").read_text())
NROWS, NCOLS = int(HDR["nrows"]), int(HDR["ncols"])


def load_map(name):
    if name.startswith("tokranov"):
        return np.load(RAS / f"{name}.npz")["prob"]
    return np.load(MAPS / f"{name}.npz")["p"]


def valid_box(arr, pad=15):
    r = np.where(np.isfinite(arr).any(1))[0]
    c = np.where(np.isfinite(arr).any(0))[0]
    return max(r[0] - pad, 0), min(r[-1] + pad, arr.shape[0]), max(c[0] - pad, 0), min(c[-1] + pad, arr.shape[1])


def albers(lat, lon):
    """USA Contiguous Albers Equal Area (USGS), GRS80; same as 10_ucmr5_validation.albers."""
    a, f = 6378137.0, 1 / 298.257222101
    e2 = 2 * f - f * f
    e = np.sqrt(e2)
    lat0, lon0, p1, p2 = np.radians([23.0, -96.0, 29.5, 45.5])
    m = lambda p: np.cos(p) / np.sqrt(1 - e2 * np.sin(p) ** 2)
    q = lambda p: (1 - e2) * (np.sin(p) / (1 - e2 * np.sin(p) ** 2)
                              - np.log((1 - e * np.sin(p)) / (1 + e * np.sin(p))) / (2 * e))
    n = (m(p1) ** 2 - m(p2) ** 2) / (q(p2) - q(p1))
    C = m(p1) ** 2 + n * q(p1)
    rho0 = a * np.sqrt(C - n * q(lat0)) / n
    phi, lam = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    rho = a * np.sqrt(C - n * q(phi)) / n
    th = n * (lam - lon0)
    return rho * np.sin(th), rho0 - rho * np.cos(th)


def latlon_to_rc(lat, lon):
    x, y = albers(lat, lon)
    col = (x - HDR["xllcorner"]) / HDR["cellsize"]
    row = NROWS - 1 - (y - HDR["yllcorner"]) / HDR["cellsize"]
    return row, col


def raster(ax, arr, cmap, norm, step=1, outline=True, box=None):
    """Draw a national 1-km raster in grid coordinates (row down), optional subsampling."""
    r0, r1, c0, c1 = box or valid_box(arr)
    sub = arr[r0:r1:step, c0:c1:step]
    im = ax.imshow(sub, cmap=cmap, norm=norm, interpolation="nearest",
                   extent=(c0 - 0.5, c0 + sub.shape[1] * step - 0.5, r0 + sub.shape[0] * step - 0.5, r0 - 0.5))
    if outline:
        m = np.isfinite(arr[r0:r1:4, c0:c1:4]).astype(float)
        yy, xx = np.mgrid[r0:r1:4, c0:c1:4]
        ax.contour(xx, yy, m, levels=[0.5], colors=INK, linewidths=0.45)
    ax.set_xlim(c0, c1)
    ax.set_ylim(r1, r0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    return im


def bivariate_rgb(u, v, corners):
    """Bilinear blend of four palette corners: (u low, v low), (u hi, v low), (u low, v hi), (u hi, v hi)."""
    c = [np.array(to_rgb(x)) for x in corners]
    u = np.clip(u, 0, 1)[..., None]
    v = np.clip(v, 0, 1)[..., None]
    return (1 - u) * (1 - v) * c[0] + u * (1 - v) * c[1] + (1 - u) * v * c[2] + u * v * c[3]


# ---------------------------------------------------------------- state tile grid
# (row, col) tile positions for the 48 conterminous states + DC
TILES = {
    "ME": (0, 10), "VT": (1, 9), "NH": (1, 10), "WI": (1, 5),
    "WA": (2, 0), "ID": (2, 1), "MT": (2, 2), "ND": (2, 3), "MN": (2, 4), "IL": (2, 5), "MI": (2, 6),
    "NY": (2, 8), "MA": (2, 9),
    "OR": (3, 0), "NV": (3, 1), "WY": (3, 2), "SD": (3, 3), "IA": (3, 4), "IN": (3, 5), "OH": (3, 6),
    "PA": (3, 7), "NJ": (3, 8), "CT": (3, 9), "RI": (3, 10),
    "CA": (4, 0), "UT": (4, 1), "CO": (4, 2), "NE": (4, 3), "MO": (4, 4), "KY": (4, 5), "WV": (4, 6),
    "VA": (4, 7), "MD": (4, 8), "DE": (4, 9),
    "AZ": (5, 1), "NM": (5, 2), "KS": (5, 3), "AR": (5, 4), "TN": (5, 5), "NC": (5, 6), "SC": (5, 7),
    "DC": (5, 8),
    "OK": (6, 3), "LA": (6, 4), "MS": (6, 5), "AL": (6, 6), "GA": (6, 7),
    "TX": (7, 3), "FL": (7, 8),
}
NAME2AB = {
    "Alabama": "AL", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
    "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA",
    "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY",
    "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI",
    "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE",
    "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR",
    "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
    "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}
FIPS2AB = {
    "01": "AL", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT", "10": "DE", "11": "DC",
    "12": "FL", "13": "GA", "16": "ID", "17": "IL", "18": "IN", "19": "IA", "20": "KS", "21": "KY",
    "22": "LA", "23": "ME", "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO",
    "30": "MT", "31": "NE", "32": "NV", "33": "NH", "34": "NJ", "35": "NM", "36": "NY", "37": "NC",
    "38": "ND", "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI", "45": "SC", "46": "SD",
    "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI",
    "56": "WY",
}


def tile_map(ax, values, cmap, norm, labels=None, empty="#FFFFFF", text_dark=0.55):
    """Square tile cartogram of the conterminous states; values: dict abbrev -> number or None."""
    from matplotlib.patches import FancyBboxPatch
    for ab, (r, c) in TILES.items():
        v = values.get(ab)
        fc = empty if v is None or not np.isfinite(v) else cmap(norm(v))
        tile = ax.add_patch(FancyBboxPatch((c + 0.06, -r - 0.94), 0.88, 0.88,
                                           boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=INK,
                                           lw=0.7 if v is not None else 0.5, ls="-" if v is not None else (0, (2, 2))))
        tile.set_gid("continuous")  # fill comes from a white-to-palette continuous scale
        lum = np.dot(to_rgb(fc), [0.299, 0.587, 0.114])
        tc = "white" if lum < text_dark else INK
        ax.text(c + 0.5, -r - 0.42 + (0.1 if labels else 0), ab, ha="center", va="center", fontsize=10.5,
                fontweight="normal", color=tc)
        if labels and labels.get(ab) is not None:
            ax.text(c + 0.5, -r - 0.74, labels[ab], ha="center", va="center", fontsize=8.5, color=tc)
    ax.set_xlim(-0.1, 11.1)
    ax.set_ylim(-8.1, 0.1)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
