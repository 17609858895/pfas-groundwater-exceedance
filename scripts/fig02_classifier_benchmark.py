"""Fig. S1: twenty-two classifiers and two stacks for PFAS detection and Q ≥ 1:
random repeated CV vs leave-network-out CV, and in-sample fit vs transfer gap."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fig_common import INK, RES, ROLE, export, new_figure, numeric_ticks, panel, style_axis, legend_above

TARGETS = {"pfas_sum": "Detection", "regulatory_exceed": "2024 screening"}


def load(target):
    r = pd.read_csv(RES / f"bench_{target}_random_summary.csv", index_col=0)
    n = pd.read_csv(RES / f"bench_{target}_network_summary.csv", index_col=0)
    d = pd.DataFrame({"random": r["AUC"], "network": n["AUC"], "train": r["train_AUC"]}).dropna()
    return d.sort_values("network")


def dumbbell(ax, d, xlabel):
    y = np.arange(len(d))
    ax.hlines(y, d["network"], d["random"], color=INK, lw=1.0, zorder=1)
    ax.scatter(d["random"], y, s=46, color=ROLE["random"], edgecolor=INK, lw=0.7, zorder=3, label="Random CV")
    ax.scatter(d["network"], y, s=46, color=ROLE["network"], edgecolor=INK, lw=0.7, zorder=3,
               label="Leave-network-out CV")
    ax.set_yticks(y)
    ax.set_yticklabels(d.index)
    ax.set_xlim(0.64, 0.86)
    style_axis(ax, xlabel=xlabel, tick_size=10.5)
    ax.set_xticks([0.65,0.75,0.85])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=10, handletextpad=0.2, columnspacing=0.8)


def gap_scatter(ax, data):
    for (t, lab), mk in zip(TARGETS.items(), ["o", "^"]):
        d = data[t]
        ax.scatter(d["train"], d["random"] - d["network"], s=48, marker=mk, facecolor="none",
                   edgecolor=ROLE["detect"] if t == "pfas_sum" else ROLE["exceed"], lw=1.4, label=lab)
    ax.axhline(0, color=INK, lw=0.8, ls=":")
    style_axis(ax, xlabel="Training AUC", ylabel="Transfer gap (ΔAUC)")
    numeric_ticks(ax, n=5)
    legend_above(ax,ncol=1,fontsize=11,handlelength=1.0)


def main():
    data = {t: load(t) for t in TARGETS}
    builders = [lambda ax: dumbbell(ax, data["pfas_sum"], "AUC (detection)"),
                lambda ax: dumbbell(ax, data["regulatory_exceed"], "AUC (2024 screening)"),
                lambda ax: gap_scatter(ax, data)]
    panels = [(k, (lambda f: lambda fig, ss: f(fig.add_subplot(ss)))(f)) for k, f in zip("abc", builders)]
    fig = new_figure(15.5, 9.0)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.10, left=0.02, right=0.99, top=0.98, bottom=0.03)
    for (k, f), cell in zip(panels, gs):
        panel(fig, cell, k, f)
    export(fig, "Fig02_classifier_benchmark", "Fig02_classifier_benchmark", panels,
           {"a": (5.4, 7.2), "b": (5.4, 7.2), "c": (5.6, 4.6)})
    for t, d in data.items():
        print(t, "random range", round(d.random.min(), 3), round(d.random.max(), 3),
              "network range", round(d.network.min(), 3), round(d.network.max(), 3),
              "corr(train, gap)", round(np.corrcoef(d.train, d.random - d.network)[0, 1], 2))


if __name__ == "__main__":
    main()
