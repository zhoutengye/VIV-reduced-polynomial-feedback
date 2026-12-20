#!/usr/bin/env python
"""Phase-averaged pressure and vorticity."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from field_display import field_image
from figure_panels import BLUE, RED, box_axes, caption_row, bar_label_right, panel_bounds

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE / "normalised_fields"
OUT = HERE / "output"
CASES = ("B34", "B12")
LABELS = {"B34": "34 terms", "B12": "12 terms"}
FILES = {"B34": "vorticity_34_terms.npz", "B12": "vorticity_12_terms.npz"}
COLOURS = {"B34": BLUE, "B12": RED}
LINESTYLES = {"B34": "-", "B12": (0, (3.6, 4))}
MARKERS = {"B34": "o", "B12": "s"}
DISPLAY_BINS = (0, 8)
DISPLAY_LIMIT = 2.2


def configure_style() -> str:
    import sys
    sys.path.insert(0,str(HERE.parent))
    from figure_style import configure_publication_style
    return configure_publication_style()


def load_pressure() -> dict[tuple[str, str], dict[str, np.ndarray]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    with (DATA / "pressure_cycle.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            grouped.setdefault((row["case"], row["signal"]), []).append(row)
    result = {}
    for key, rows in grouped.items():
        rows.sort(key=lambda item: float(item["phase_rad"]))
        phase = np.array([float(item["phase_rad"]) for item in rows]) / (2 * np.pi)
        mean = np.array([float(item["mean_deviation"]) for item in rows])
        sem = np.array([float(item["sem_cycles"]) for item in rows])
        result[key] = {"phase": phase, "mean": mean, "sem": sem}
    return result


def load_vorticity() -> dict[str, dict[str, np.ndarray]]:
    result = {}
    reference = None
    for case in CASES:
        with np.load(DATA / FILES[case], allow_pickle=False) as archive:
            current = {key: np.asarray(archive[key]) for key in archive.files}
        if current["mean_omega"].shape != (16, 61, 91):
            raise ValueError(f"{case}: unexpected vorticity array shape")
        if reference is None:
            reference = current
        else:
            for key in ("x", "yrel", "solid_mask", "phase_centres_rad"):
                if not np.array_equal(reference[key], current[key], equal_nan=True):
                    raise ValueError(f"{case}: grid or phase definition differs for {key}")
        result[case] = current
    return result


def render(pressure, vorticity) -> list[Path]:
    fig = plt.figure(figsize=(5.3, 5.85))
    axes_top = [fig.add_axes([left, .773, .345, .138]) for left in (.145, .623)]
    signal_specs = (
        ("Cdp", r"$\delta C_{D,p}$"),
        ("rear_Cp", r"$\delta C_{p,\mathrm{rear}}$"),
    )
    for ax, (signal, ylabel) in zip(axes_top, signal_specs):
        for case in CASES:
            row = pressure[(case, signal)]
            x = np.r_[row["phase"][-1]-1.0,row["phase"], row["phase"][0] + 1.0]
            y = np.r_[row["mean"][-1],row["mean"], row["mean"][0]]
            sem = np.r_[row["sem"][-1],row["sem"], row["sem"][0]]
            ax.fill_between(x, y - sem, y + sem, color=COLOURS[case], alpha=0.28, linewidth=0, zorder=1)
            ax.plot(
                x,
                y,
                color=COLOURS[case],
                linestyle=LINESTYLES[case],
                marker=MARKERS[case],
                markevery=list(range(1 if case == "B34" else 2,17,2)),
                markersize=3.2,
                markerfacecolor="white" if case != "B34" else COLOURS[case],
                markeredgewidth=0.55,
                linewidth=.71 if case == "B34" else 1.03, zorder=3 if case == "B34" else 4,
                label=LABELS[case],
            )
        ax.axhline(0, color="0.55", linewidth=0.45, zorder=0)
        ax.set(xlim=(0, 1), xticks=(0, 0.25, 0.5, 0.75, 1.0), xlabel=r"Motion phase $\varphi/(2\pi)$", ylabel=ylabel)
        box_axes(ax)
        ax.set(ylim=(-.010,.010), yticks=(-.010,-.005,0,.005,.010))
    handles, labels = axes_top[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc="upper center",
               bbox_to_anchor=(.53,.989), handlelength=2.8, columnspacing=1.8)
    caption_row(axes_top, "a", ("Pressure drag", "Rear pressure"))

    image = None
    field_axes = []
    for row_index, phase_bin in enumerate(DISPLAY_BINS):
        for column_index, case in enumerate(CASES):
            ax = fig.add_axes([.115 + .47 * column_index, (.403, .120)[row_index], .38, .216])
            field_axes.append(ax)
            data = vorticity[case]
            coherent = data["mean_omega"] - data["phase_mean_omega"][None, :, :]
            image = field_image(
                ax,
                data["x"],
                data["yrel"],
                coherent[phase_bin],
                cmap="RdBu_r",
                vmin=-DISPLAY_LIMIT,
                vmax=DISPLAY_LIMIT,
            )
            ax.add_patch(Circle((0, 0), 0.5, facecolor="white", edgecolor="black", linewidth=0.55))
            ax.set(xlim=(-0.5, 8), ylim=(-3, 3), aspect="equal", xticks=(0, 2, 4, 6, 8), yticks=(-3, 0, 3))
            ax.set_yticks((-2,-1,1,2), minor=True)
            if row_index == 0:
                ax.tick_params(labelbottom=False)
            else:
                ax.tick_params(labelbottom=True)
                if column_index in (0,1):
                    ax.set_xlabel(r"$x/D$", labelpad=2.0)
            if column_index == 0:
                phase_value = data["phase_centres_rad"][phase_bin] / (2 * np.pi)
                ax.set_ylabel(rf"$\varphi/(2\pi)={phase_value:.3f}$" + "\n" + r"$y_r/D$")
            else:
                ax.tick_params(labelleft=False)
            box_axes(ax)
    caption_row(field_axes[:2], "c", ("34 terms", "12 terms"))
    caption_row(field_axes[2:], "e", ("34 terms", "12 terms"))
    assert image is not None
    colourbar_axis = fig.add_axes((.285, .655, .43, .011))
    colourbar = fig.colorbar(image, cax=colourbar_axis, orientation="horizontal",
                             ticks=(-2, 0, 2), extend="neither")
    bar_label_right(colourbar, r"$\omega'_\varphi D/U_\infty$")
    colourbar.solids.set_rasterized(False)
    colourbar.solids.set_edgecolor('face')
    colourbar.outline.set_linewidth(.55)
    colourbar.ax.tick_params(labelsize=8, length=2, pad=1)

    outputs = []
    bounds = panel_bounds(fig)
    for suffix, dpi in (("pdf", 360), ("svg", 360), ("png", 450)):
        target = OUT / f"Fig-8-pressure_vorticity.{suffix}"
        fig.savefig(target, dpi=dpi, bbox_inches=bounds)
        outputs.append(target)
    plt.close(fig)
    return outputs


def main() -> None:
    OUT.mkdir(exist_ok=True)
    configure_style()
    render(load_pressure(), load_vorticity())


if __name__ == "__main__":
    main()
