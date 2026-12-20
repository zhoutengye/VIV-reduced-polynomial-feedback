#!/usr/bin/env python
"""Mean wake fields and instantaneous vorticity at the same control age."""
from __future__ import annotations

import json
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[3]))
from field_display import field_image
from figure_panels import box_axes, caption_row, panel_bounds

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import Circle
import numpy as np


HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "normalised_wake"
OUT = HERE.parent / "output"
CASES = ("U", "B34", "B12")


def configure_style() -> str:
    import sys
    sys.path.insert(0,str(HERE.parents[1]))
    from figure_style import configure_publication_style
    return configure_publication_style()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()

    record = json.loads((SRC/"mean_fields.json").read_text())
    dense = []
    for case in CASES:
        item = record["archives"][case]
        path = SRC/item["file"]
        with np.load(path, allow_pickle=False) as z:
            dense.append({key:z[key] for key in z.files})
    item = record["archives"]["vorticity"]
    path = SRC/item["file"]
    with np.load(path, allow_pickle=False) as z:
        snapshot = {key:z[key] for key in z.files}
    age = record["snapshot_age"]

    u_norm = TwoSlopeNorm(vmin=-0.2, vcenter=0.0, vmax=1.3)
    k_norm = Normalize(0.0, 0.12)
    omega_norm = TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=3.0)
    u_cmap = plt.get_cmap("RdBu_r").copy()
    k_cmap = plt.get_cmap("viridis").copy()
    u_cmap.set_bad("#e4e4e4")
    k_cmap.set_bad("#e4e4e4")
    omega_cmap = LinearSegmentedColormap.from_list(
        "principal_omega", ["#2455A4", "#FFFFFF", "#C7302B"], N=257
    )
    omega_cmap.set_bad("white")
    omega_cmap.set_under("#142c62")
    omega_cmap.set_over("#7b1313")

    fig = plt.figure(figsize=(5.3, 3.85))
    lefts = (.145, .402, .660)
    widths = (.210, .210, .3033)
    bottoms = (.662, .412, .160)
    height = widths[0] * 5.3 / 1.5 / 3.85
    bottom_axes = []
    zero_components = []
    for row, (case, field) in enumerate(zip(CASES, dense)):
        for col in range(3):
            ax = fig.add_axes([lefts[col], bottoms[row], widths[col], height])
            if col < 2:
                key = "mean_u_lab" if col == 0 else "k_physical"
                values = np.ma.masked_where(
                    field["solid_mask"].astype(bool) | ~np.isfinite(field[key]), field[key]
                )
                field_image(
                    ax, field["x"], field["yrel"], values,
                    cmap=u_cmap if col == 0 else k_cmap,
                    norm=u_norm if col == 0 else k_norm,
                )
                if col == 0:
                    contour = ax.contour(
                        field["x"], field["yrel"], values, levels=[0],
                        colors="black", linewidths=0.6, zorder=4,
                    )
                    zero_components.append(len(contour.allsegs[0]))
                ax.set(xlim=(-1, 8), ylim=(-3, 3), xticks=(0, 4, 8), yticks=(-2, 0, 2))
            else:
                values = np.ma.masked_invalid(snapshot[f"omega_{case}"])
                field_image(
                    ax, snapshot["x"], snapshot["yrel"], values,
                    cmap=omega_cmap, norm=omega_norm,
                )
                ax.set(xlim=(-1, 12), ylim=(-3, 3), xticks=(0, 4, 8, 12), yticks=(-2, 0, 2))
            ax.add_patch(Circle(
                (0, 0), 0.5,
                facecolor="#e4e4e4" if col < 2 else "white",
                edgecolor="black", linewidth=0.55, zorder=5,
            ))
            ax.set_aspect("equal", adjustable="box")
            box_axes(ax)
            ax.tick_params(labelsize=8.0, length=2.2, pad=1.6,
                           labelleft=col == 0, labelbottom=row == 2)
            if row == 2:
                ax.set_xlabel(r"$x/D$", labelpad=1)
                bottom_axes.append(ax)
            code = f"{chr(ord('a') + col)}-{row + 1}"
            tag = ax.annotate(f"({code})", xy=(0, 1), xycoords="axes fraction",
                              xytext=(2.5, -2.4), textcoords="offset points",
                              ha="left", va="top", fontsize=7.7, zorder=8,
                              color="white" if col < 2 else "black")
            tag.set_gid(f"cell-{code}")
        case_label = ("Fixed cylinder", "34 terms", "12 terms")[row]
        fig.text(.029, bottoms[row] + height / 2, f"({row+1}) {case_label}",
                 ha="center", va="center", rotation=90, fontsize=8.5)

    fig.text(.080, bottoms[1] + height/2, r"$y_r/D$", ha="center",
             va="center", rotation=90, fontsize=9)
    caption_row(bottom_axes, "a", ("Mean velocity", "Fluctuation kinetic energy", "Instantaneous vorticity"))

    scales = (
        (u_cmap, u_norm, (-0.2, 0, 1.3), r"$\overline{u}_{\rm lab}/U_\infty$", False),
        (k_cmap, k_norm, (0, 0.06, 0.12), r"$k_b/U_\infty^2$", False),
        (omega_cmap, omega_norm, (-3, 0, 3), r"$\omega_zD/U_\infty$", True),
    )
    for col, (cmap, norm, ticks, label, extend) in enumerate(scales):
        bar_width = .166
        centre = lefts[col] + widths[col] / 2
        cax = fig.add_axes([centre - bar_width / 2, .913, bar_width, .018])
        colourbar = fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
            orientation="horizontal", ticks=ticks, extend="both" if extend else "neither",
        )
        colourbar.solids.set_rasterized(False)
        colourbar.solids.set_edgecolor("face")
        colourbar.solids.set_linewidth(0.5)
        colourbar.ax.tick_params(labelsize=7.5, length=2, pad=1.5)
        colourbar.ax.annotate(label, xy=(.5, 1), xycoords="axes fraction",
                              xytext=(0, 2.6), textcoords="offset points",
                              ha="center", va="bottom", fontsize=9)

    outputs = {}
    stem = "Fig-6-wake_comparison"
    bounds = panel_bounds(fig)
    for suffix, kwargs in (("pdf", {"dpi": 600}), ("svg", {"dpi": 600}), ("png", {"dpi": 450})):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, facecolor="white", **kwargs, bbox_inches=bounds)
        outputs[suffix] = {"bytes": path.stat().st_size}
    plt.close(fig)

if __name__ == "__main__":
    main()
