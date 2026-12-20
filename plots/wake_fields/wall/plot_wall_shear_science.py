#!/usr/bin/env python
"""Mean wall shear and the separation angle."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[2]))
from figure_panels import BLUE, RED, BLACK, box_axes, caption_row, panel_bounds

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "normalised_wake"
REFERENCE = DATA / "mean_fields.json"

FIGURE_DIR = HERE / "output"


def load_profiles() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    result = {}
    for case in ("U", "B34", "B12"):
        with np.load(DATA/(case+"_mean.npz"), allow_pickle=False) as z:
            result[case] = (z["theta_rad"], z["Cf_t_mean"])
    return result


def main() -> None:
    import sys
    sys.path.insert(0,str(HERE.parent))
    from figure_style import configure_publication_style
    configure_publication_style()


    profiles = load_profiles()
    reference = json.loads(REFERENCE.read_text())
    separation = reference["records"]
    styles = {
        "U": {"color": BLACK, "linestyle": "-", "linewidth": .90, "zorder": 2, "label": "Fixed cylinder"},
        "B34": {"color": BLUE, "linestyle": "-", "linewidth": .93, "zorder": 3, "label": "34 terms"},
        "B12": {"color": RED, "linestyle": (0, (3.2, 3.7)), "linewidth": 1.67, "dash_capstyle": "butt", "zorder": 4, "label": "12 terms"},
    }
    fig, axes = plt.subplots(1, 2, figsize=(5.3, 2.85), constrained_layout=False)
    fig.subplots_adjust(left=.115,right=.969,top=.83,bottom=.275,wspace=.45)
    for case in ("U", "B34", "B12"):
        theta, cf = profiles[case]
        axes[0].plot(np.degrees(theta), cf, **styles[case])

        upper = theta <= math.pi + 1e-8
        alpha = theta[upper]
        cf_upper = cf[upper]
        lower_theta = 2 * math.pi - alpha
        cf_lower = np.interp(lower_theta, theta, cf)
        cf_aligned = 0.5 * (cf_upper - cf_lower)
        axes[1].plot(np.degrees(alpha), cf_aligned, **styles[case])

    axes[0].axhline(0.0, color="#777777", linewidth=0.55, zorder=0)
    axes[0].set(xlim=(0, 360), ylim=(-.53, .53), yticks=(-.4, -.2, 0, .2, .4), xticks=np.arange(0, 361, 60), xlabel=r"Surface angle $\theta$ (deg)",
                ylabel=r"$\overline{C}_{f,t}$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.53,.995),handlelength=2.5)

    axes[1].axhline(0.0, color="#777777", linewidth=0.55, zorder=0)
    axes[1].set(xlim=(112, 120), xticks=(112, 114, 116, 118, 120),
                ylim=(-.015, .023), yticks=(-.01, 0, .01, .02),
                xlabel=r"From upstream, $\alpha$ (deg)",
                ylabel=r"$\overline{C}_{f,t}^{\,a}$")
    control_angle = separation["B34"]["separation_deg"]
    fixed_angle = separation["U"]["separation_deg"]
    bracket = .013
    axes[1].vlines([control_angle, fixed_angle], 0, bracket, color=".55",
                   linestyles=(0, (2.0, 2.4)), linewidth=.48, zorder=1)
    axes[1].annotate("", xy=(fixed_angle, bracket), xytext=(control_angle, bracket),
                     arrowprops=dict(arrowstyle="|-|", lw=.69, color=".2",
                                     shrinkA=0, shrinkB=0, mutation_scale=3))
    axes[1].text((control_angle+fixed_angle)/2, bracket+.0012,
                 rf"${abs(fixed_angle-control_angle):.1f}^\circ$",
                 ha="center", va="bottom", fontsize=8.6)

    for axis in axes:
        box_axes(axis)
    caption_row(axes, 'a', ('Full circumference', 'Near mean separation'))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    bounds = panel_bounds(fig)
    for extension, options in (("pdf", {}), ("svg", {}), ("png", {"dpi": 450})):
        fig.savefig(FIGURE_DIR / f"Fig-5-wall_shear_separation.{extension}", **options, bbox_inches=bounds)
    plt.close(fig)

if __name__ == "__main__":
    main()
