"""Control onset and the matched continuation of the fixed-cylinder wake."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from figure_style import configure_publication_style
from figure_panels import BLUE, RED, BLACK, box_axes, caption_row, panel_bounds

configure_publication_style()
data = np.load(HERE / "ACTIVATION_PLOT_DATA.npz")
fig, axes = plt.subplots(2, 2, figsize=(5.3, 3.68))
fig.subplots_adjust(left=.135, right=.97, bottom=.164, top=.91, hspace=.67, wspace=.40)
colours = {"fixed": BLACK, "B34": BLUE, "B12": RED}
labels = {"fixed": "Fixed cylinder", "B34": "34 terms", "B12": "12 terms"}
observables = (("Cd", r"$C_D$", (1.15, 1.40)), ("Cl", r"$C_L$", (-3, 15)),
               ("Omega", r"$\Omega/U_\infty^2$", (48, 60)), ("phi", r"$\phi$", (-50, 540)))
weight = {"fixed": .51, "B34": .65, "B12": .60}
lift_weight = {"fixed": .46, "B34": .56, "B12": .49}

for axis, (key, ylabel, limits) in zip(axes.flat, observables):
    # At lift onset the blue peak is nested inside the taller red peak.
    order = ("B12", "fixed", "B34") if key == "Cl" else ("fixed", "B34", "B12")
    for case in order:
        t = data[f"{case}_{key}_tau"]
        y = data[f"{case}_{key}"]
        lift = key == "Cl"
        axis.plot(t, y, color=colours[case], lw=(lift_weight if lift else weight)[case], ls="-",
                  alpha=.94 if case == "B12" and lift else 1, zorder=3)
    axis.set(xlim=(0, 150), ylim=limits, xticks=(0, 50, 100, 150),
             xlabel=r"Time since control onset $\tau$", ylabel=ylabel)
    box_axes(axis)
axes[0, 0].set_yticks((1.15, 1.20, 1.25, 1.30, 1.35, 1.40))
axes[0, 1].set_yticks((-3, 0, 3, 6, 9, 12, 15))
axes[1, 0].set_yticks((48, 52, 56, 60))
axes[1, 1].set_yticks((0, 100, 200, 300, 400, 500))

lift_axis = axes[0, 1]
# A narrow margin separates the two impulsive peaks at the first time step
# from the vertical axis. All records still begin at zero.
lift_axis.set_xlim(-2.5, 150)

zoom_start, zoom_stop = 120, 150
inset_weight = {"B12": .64, "fixed": .43, "B34": .62}
for parent, key, position, yrange, yticks, cases in (
    (lift_axis, "Cl", (.285, .53, .59, .38), (-.8, .8), (-.8, 0, .8), ("B34", "fixed", "B12")),
    (axes[1, 1], "phi", (.275, .335, .60, .37), (0, 25), (0, 10, 20), ("B34", "B12")),
):
    detail = parent.inset_axes(position)
    for case in cases:
        t, y = data[f"{case}_{key}_tau"], data[f"{case}_{key}"]
        mask = (zoom_start <= t) & (t <= zoom_stop)
        detail.plot(t[mask], y[mask], color=colours[case], lw=inset_weight[case], ls="-")
    detail.set(xlim=(zoom_start, zoom_stop), xticks=(120, 130, 140, 150),
               ylim=yrange, yticks=yticks)
    box_axes(detail)
    detail.tick_params(labelsize=6.55, pad=1.0, length=1.9, width=.45)
    detail.tick_params(axis="x", pad=4)
    for spine in detail.spines.values():
        spine.set_linewidth(.52)
    parent.add_patch(Rectangle((zoom_start, yrange[0]), zoom_stop-zoom_start, yrange[1]-yrange[0],
                               fill=False, edgecolor="#55595b", linewidth=.58, zorder=4))
    parent.add_artist(ConnectionPatch(
        xyA=(zoom_stop, yrange[1]), coordsA=parent.transData,
        xyB=(1, .55), coordsB=detail.transAxes, color="#717477", linewidth=.48, zorder=2.5,
    ))

handles = [Line2D([], [], color=colour, lw=weight[case], label=labels[case])
           for case, colour in colours.items()]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.50, 1), ncol=3,
           frameon=False, handlelength=2.3, columnspacing=1.45)
caption_row(axes[0], "a", ("Drag", "Lift"))
caption_row(axes[1], "c", ("Vorticity-square integral", "Modal cost"))
out = HERE.parents[1] / "figures"
out.mkdir(exist_ok=True)
bounds = panel_bounds(fig)
for ext in ("pdf", "svg", "png"):
    fig.savefig(out / f"Fig-3-activation_response.{ext}", dpi=350, bbox_inches=bounds)
plt.close(fig)
