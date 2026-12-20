"""Figure 9. Measured cylinder travel with and without restoring acceleration and a travel limit."""
from pathlib import Path
import csv
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figure_style import configure_publication_style
from figure_panels import BLUE, RED, box_axes, caption_row, panel_bounds

LAWS = ("B34", "B33", "B12")
SETTINGS = (
    ("", "Polynomial alone", "#2B2B2B", "-", .69),
    ("_centred", "Weak restoring", BLUE, "-", .95),
    ("_stroke", "Restoring + travel limit", RED, "-", 1.04),
)


def motion_panel(ax, case, nominal, paired):
    ax.axhspan(-1, 1, facecolor="#F2F4F4", zorder=0)
    for bound in (-1, 1):
        ax.axhline(bound, color="#818789", ls=(0, (1.6, 2.6)), lw=.54, zorder=1)
    for index, (suffix, _, colour, dash, weight) in enumerate(SETTINGS):
        if not suffix:
            t, y = nominal[case + "_Y_tau"], nominal[case + "_Y"]
        else:
            t, y = paired[case, suffix].T
        ax.plot(t, y, color=colour, ls=dash, lw=weight, dash_capstyle="butt", zorder=2+index)
        if suffix == "_stroke":
            ax.plot(t[0], y[0], marker="D", ms=3.1, mfc="white", mec=colour, mew=.76,
                    linestyle="none", zorder=5, clip_on=False)
    box_axes(ax)
    ax.set(xlim=(0, 600), xticks=(0, 200, 400, 600), xlabel=r"Time $\tau$",
           ylim=(-1.30, 5), yticks=(-1, 0, 1, 2, 3, 4, 5))


def main():
    configure_publication_style()
    with (HERE/"finite_travel_motion.csv").open() as stream:
        histories = {(law, suffix): [] for law in LAWS for suffix in ("_centred", "_stroke")}
        for row in csv.DictReader(stream):
            suffix = "_stroke" if row["stroke_limit"] == "True" else "_centred"
            histories[row["law"], suffix].append((float(row["tau"]), float(row["Y_over_D"])))
    paired = {key: np.asarray(points) for key, points in histories.items()}
    fig = plt.figure(figsize=(5.4, 1.84))
    grid = fig.add_gridspec(1, 3, left=.088, right=.976, bottom=.25, top=.80, wspace=.18)
    axes = [fig.add_subplot(grid[0, i]) for i in range(len(LAWS))]
    with (np.load(HERE/"motion.npz", allow_pickle=False) as design_motion,
          np.load(HERE/"ablation_motion.npz", allow_pickle=False) as ablation_motion):
        for ax, case in zip(axes, LAWS):
            nominal = ablation_motion if case == "B33" else design_motion
            motion_panel(ax, case, nominal, paired)
            ax.tick_params(axis="y", labelleft=ax is axes[0])
    axes[0].set_ylabel(r"$Y/D$")
    handles = [Line2D([], [], color=c, ls=ls, lw=w, label=label) for _, label, c, ls, w in SETTINGS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, 1), ncol=3,
               frameon=False, handlelength=2.25, columnspacing=1.4, fontsize=8.5)
    caption_row(axes, "a", tuple(f"{law[1:]} terms" for law in LAWS), gap=3)
    out = HERE/"output"
    out.mkdir(exist_ok=True)
    bounds = panel_bounds(fig)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out/f"Fig-9-nominal_motion.{ext}", bbox_inches=bounds, dpi=350)
    plt.close(fig)


if __name__ == "__main__":
    main()
