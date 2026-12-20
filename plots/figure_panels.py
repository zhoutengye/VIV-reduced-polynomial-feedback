"""Panel lettering, ticks and curve colours at the manuscript's printed width."""

from matplotlib.transforms import Bbox
import numpy as np

# Curve identity is shared. Weights, dashes and draw order depend on the observable.
BLUE = "#003587"
RED = "#CC4C49"
BLACK = "#000000"

# Use the same limits and tick values when comparing the same physical quantity.
SURFACE_PRESSURE_LIMITS = (-1.5, 1.3)
SURFACE_PRESSURE_TICKS = (-1.5, -1, -.5, 0, .5, 1)
CENTRELINE_VELOCITY_LIMITS = (-.3, .9)
CENTRELINE_VELOCITY_TICKS = (-.2, 0, .2, .4, .6, .8)


def box_axes(ax):
    """Mirror tick marks while keeping the original labelled sides."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True,
                   labeltop=False, labelright=False)


def caption_row(axes, first, titles, gap=3.5):
    """Align a row of centred captions just below its lowest axis decoration."""
    fig = axes[0].figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bottom = min(ax.get_tightbbox(renderer, bbox_extra_artists=[]).y0 for ax in axes)
    y = (bottom - gap * fig.dpi / 72) / fig.bbox.height
    for i, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        letter = chr(ord(first) + i)
        bounds = ax.get_position()
        text = fig.text((bounds.x0 + bounds.x1) / 2, y,
                        f"({letter}) {title}".rstrip(), ha="center", va="top", fontsize=8.5)
        text.set_gid(f"panel-caption-{letter}")


def bar_label_right(bar, label, gap=7):
    bar.ax.annotate(label, xy=(1, 0.5), xycoords="axes fraction",
                    xytext=(gap, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=8.5)


def panel_bounds(fig):
    """Keep the printed width and leave two points below the lowest artwork."""
    fig.canvas.draw()
    artwork = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    # A subcaption can extend below the nominal canvas. The export box
    # must include that part of the artwork, even for a negative y0.
    return Bbox.from_extents(0, artwork.y0 - 2 / 72, width, height)
