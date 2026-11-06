"""Self-contained project plotting style; no user-specific installation paths."""
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
STYLE_COLORS={"ink":"#30343B"}
PALETTE=("#79C1E4","#E68282","#B2D362","#BAE1F3","#D4EAF8","#EECDD5","#F8E6E4","#D1E4A6")
def get_palette(name="au_nimno_soft_8",n=None):
    if name != "au_nimno_soft_8": raise ValueError("Only the project palette is included")
    return list(PALETTE if n is None else PALETTE[:n])

def configure_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 160,
            "savefig.dpi": 600,
            "axes.labelsize": 15.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 12.5,
            "ytick.labelsize": 12.5,
            "legend.fontsize": 11.5,
            "axes.linewidth": 1.7,
            "xtick.major.size": 7.2,
            "ytick.major.size": 7.2,
            "xtick.major.width": 1.55,
            "ytick.major.width": 1.55,
            "xtick.minor.size": 4.2,
            "ytick.minor.size": 4.2,
            "xtick.minor.width": 1.15,
            "ytick.minor.width": 1.15,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

def style_axis(ax, xlabel: str | None = None, ylabel: str | None = None,
               tick_size: float = 12.5, label_size: float = 15.5) -> None:
    ax.grid(False)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color(STYLE_COLORS["ink"])
        ax.spines[spine].set_linewidth(1.7)
    ax.xaxis.set_ticks_position("bottom")
    ax.yaxis.set_ticks_position("left")
    ax.tick_params(axis="x", which="major", bottom=True, top=False, colors=STYLE_COLORS["ink"],
                   width=1.55, length=7.2, direction="out", labelsize=tick_size)
    ax.tick_params(axis="y", which="major", left=True, right=False, colors=STYLE_COLORS["ink"],
                   width=1.55, length=7.2, direction="out", labelsize=tick_size)
    ax.tick_params(axis="both", which="minor", colors=STYLE_COLORS["ink"], width=1.15,
                   length=4.2, direction="out")
    for tick in ax.xaxis.get_major_ticks():
        tick.tick1line.set_visible(True)
        tick.tick1line.set_markersize(7.2)
        tick.tick1line.set_markeredgewidth(1.55)
    for tick in ax.yaxis.get_major_ticks():
        tick.tick1line.set_visible(True)
        tick.tick1line.set_markersize(7.2)
        tick.tick1line.set_markeredgewidth(1.55)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
        label.set_fontsize(tick_size)
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    ax.xaxis.label.set_size(label_size)
    ax.yaxis.label.set_size(label_size)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontweight="bold", fontsize=label_size, labelpad=7)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontweight="bold", fontsize=label_size, labelpad=7)

def numeric_ticks(ax, x: bool = True, y: bool = True, n: int = 5) -> None:
    """Keep numeric axes readable; use 3-6 major ticks unless the domain differs."""
    if x:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=n, prune=None))
    if y:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=n, prune=None))
