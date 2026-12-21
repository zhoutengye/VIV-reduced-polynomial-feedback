"""Overlay the instantaneous wakes of the fixed and feedback-controlled cylinders."""
from pathlib import Path
import shutil
import subprocess

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm, patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Circle
from matplotlib.transforms import Affine2D
import numpy as np
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "figures"
INK = "#101e31"
COLOURS = LinearSegmentedColormap.from_list("wake", [
    "#08163c", "#0b4089", "#057abb", "#67c7e6", "#caeaf2", "white",
    "#ffe2c2", "#ff9956", "#e73e27", "#a10e32", "#590e31"
], 4096)


def snapshot(case):
    with np.load(HERE / (case + ".npz")) as data:
        w = data["w"]
        # Extend the field under the opaque cylinder for interpolation at the wall.
        nearest = distance_transform_edt(np.isnan(w), return_distances=False, return_indices=True)
        return data["x"], data["y"], w[tuple(nearest)]


def draw():
    if shutil.which("fc-match"):
        font = subprocess.check_output(["fc-match", "-f", "%{file}", "Times New Roman"], text=True)
        if font and Path(font).is_file():
            fm.fontManager.addfont(font)
    family = "Times New Roman" if "Times New Roman" in fm.get_font_names() else "STIXGeneral"
    mpl.rcParams.update({"pdf.fonttype": 42, "font.family": family, "path.simplify": False})
    span = 10.5
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, span), ylim=(0, span*5/6), aspect="equal")
    ax.axis("off")
    pose = Affine2D().translate(.125*span, .465*span*5/6) + ax.transData

    x, y, w = snapshot("feedback")
    colours = COLOURS(np.linspace(0, 1, 4096))
    colours[2047:2049, 3] = 0
    ax.imshow(np.sign(w)*np.maximum(abs(w)-.055, 0),
              extent=(x[0]-.005, x[-1]+.005, y[0]-.005, y[-1]+.005),
              origin="lower", transform=pose, cmap=ListedColormap(colours),
              vmin=-2.45, vmax=2.45, interpolation="bicubic",
              interpolation_stage="data", rasterized=True)
    ax.add_patch(Circle((0, 0), .5, transform=pose, fc="white", ec=INK, lw=3.4, zorder=6))

    x, y, w = snapshot("fixed")
    for sign in (-1, 1):
        style = (0, (4, 2.3)) if sign < 0 else "solid"
        widths = [2.85, 2.05, 1.55] if sign < 0 else [2.65, 1.85, 1.35]
        lines = ax.contour(x, y, w*sign, levels=[.6, 1.3, 2.1], colors=[INK],
                           linewidths=widths, linestyles=[style], transform=pose)
        lines.set_path_effects([pe.Stroke(linewidth=4.25, foreground="white", alpha=.84), pe.Normal()])
        height = .85-.009*sign
        ax.plot([.092, .168], [height, height], color=INK, lw=3.2, ls=style,
                solid_capstyle="butt", transform=ax.transAxes)
    for j, colour in enumerate([COLOURS(.17), COLOURS(.83)]):
        ax.plot([.545+.038*j, .583+.038*j], [.85, .85], color=colour,
                lw=11, solid_capstyle="butt", transform=ax.transAxes)
    for left, label in [(.19, "Uncontrolled wake"), (.645, "Controlled wake")]:
        ax.text(left, .85, label, fontsize=32, va="center", transform=ax.transAxes, color=INK)

    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "graphical-abstract.jpg", dpi=300, pil_kwargs={"quality": 97, "subsampling": 0})
    fig.savefig(OUT / "graphical-abstract.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    draw()
