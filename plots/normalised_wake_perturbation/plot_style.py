"""Styles for the wake disturbance plots."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from figure_style import FONT
import matplotlib.pyplot as plt
from matplotlib import font_manager

ORDER = ("donor", "feedback", "replay")
LABEL = {"donor": "Undisturbed reference", "feedback": "Feedback retained",
         "replay": "Prescribed undisturbed motion"}
KICK_AGE = 300.2


def check(passed, message):
    if not passed:
        raise ValueError(message)


def type_style():
    plt.rcParams.update({
        "font.family": FONT, "font.size": 10.0,
        "axes.labelsize": 10.0, "axes.linewidth": .6,
        "xtick.labelsize": 9.0, "ytick.labelsize": 9.0,
        "mathtext.fontset": "custom", "mathtext.rm": FONT,
        "mathtext.it": FONT+":italic", "mathtext.bf": FONT+":bold",
        "mathtext.fallback": "stix",
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white", "axes.spines.right": True, "axes.spines.top": True,
    })



def ticks(ax):
    ax.tick_params(axis="both", which="major", width=.6, length=3, direction="in", top=True, right=True, pad=4)
    ax.tick_params(axis="both", which="minor", width=.45, length=1.7, direction="in", top=True, right=True)
    ax.set_axisbelow(True)


def write_vector(fig, directory, stem):
    fig.savefig(directory / (stem + ".pdf"), metadata={"Creator": "Matplotlib", "CreationDate": None})
    fig.savefig(directory / (stem + ".svg"), metadata={"Date": None})
    plt.close(fig)


