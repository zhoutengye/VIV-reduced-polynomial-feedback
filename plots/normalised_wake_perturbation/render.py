"""Render the full-window force, wake and pressure-source comparison."""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np

from plot_style import KICK_AGE, LABEL, ORDER, check, ticks, type_style, write_vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_panels import BLUE, RED

COLOR = {"donor": "#303030", "feedback": BLUE, "replay": RED}

DRAW_ORDER = ("feedback", "replay", "donor")
MAIN_GROWTH_WINDOW = (10, 110)
SECONDARY_WINDOW = (25, 100)


def sampled_rows(path, case):
    with path.open() as stream:
        return [r for r in csv.DictReader(stream) if r["case"] == case]


def series(rows, key):
    return np.asarray([float(row[key]) for row in rows])


def one_unit_departure(folder, case):
    rows = sampled_rows(folder / "one_unit_force.csv", case)
    ages = .5*(series(rows,"start_age")+series(rows,"end_age"))-KICK_AGE
    np.testing.assert_allclose(ages, np.arange(len(rows))+.5, atol=1e-10, rtol=0)
    return ages, series(rows, "Cd_deviation_RMS")


def fit_growth(ages, values, limits):
    a, b = limits
    selected = (ages>=a) & (ages<b)
    x, y = ages[selected], values[selected]
    check(len(y)==b-a and np.all(y>0), "Incomplete data for the drag growth fit")
    log_rms = np.log(y)
    rate, intercept = np.polyfit(x, log_rms, 1)
    r2 = 1-np.sum((log_rms-rate*x-intercept)**2)/np.sum((log_rms-log_rms.mean())**2)
    return dict(window=list(limits), bins=len(y), rate=float(rate), intercept=float(intercept),
                r_squared=float(r2), first_RMS=float(y[0]), last_RMS=float(y[-1]),
                endpoint_log10_ratio=float(np.log10(y[-1]/y[0])))


def plot_curves(a, b, data):
    handles, bounds = {}, []
    for case in DRAW_ORDER:
        rows = sampled_rows(data/"drag_time_trace.csv", case)
        t = series(rows, "elapsed_tau")
        cd = series(rows, "Cd")
        check(abs(t[-1]-(600.-KICK_AGE))<1e-9 and np.all(np.diff(t)>0) and t[0]==0,
              f"{case}: expected full native history")
        bounds.extend([min(cd), max(cd)])
        line, = a.plot(t, cd, lw=.9 if case=="donor" else 1.25, color=COLOR[case], label=LABEL[case])
        if case=="donor":
            line.set_dashes((4.1,5.0))
        handles[case] = line
    a.set_ylim(min(bounds)-.011, max(bounds)+.011)
    a.yaxis.set_major_locator(ticker.MultipleLocator(.06))
    a.set(ylabel=r"$C_D$", xlabel=r"Time after perturbation, $\tau-\tau_k$")
    a.axvline(450.-KICK_AGE, color=".70", lw=.65, zorder=0)
    departures = {case: one_unit_departure(data,case) for case in ("feedback","replay")}
    for case,(age,rms) in departures.items():
        b.plot(age, rms, lw=1.10, color=COLOR[case])
    age,rms=departures["replay"]
    fit = fit_growth(age, rms, MAIN_GROWTH_WINDOW)
    a0,a1 = fit["window"]
    t = np.asarray([a0,a1])
    b.plot(t, np.exp(fit["intercept"]+fit["rate"]*t), color=".23", lw=.95, ls=(0,(5,2,1,2)), zorder=4, label="Exponential fit")
    b.legend(loc="center right", frameon=False, handlelength=2.6, fontsize=10, borderaxespad=1.2)
    b.set(yscale="log", ylabel=r"$\mathrm{RMS}\,(C_D-C_{D,0})$",
          xlabel=r"Time after perturbation, $\tau-\tau_k$")
    b.yaxis.set_major_locator(ticker.LogLocator(base=10, numticks=7))
    b.yaxis.set_minor_locator(ticker.LogLocator(base=10, subs=(2,4,6,8), numticks=30))
    a.set_xlim(0,300.)
    b.set_xticks(np.arange(0,301,50))
    return handles, {"specified":fit, "secondary_interval":fit_growth(age,rms,SECONDARY_WINDOW)}


def plot_wake(c, data):
    for case in DRAW_ORDER:
        with np.load(data/f"{case}_mean_profiles.npz", allow_pickle=False) as z:
            line, = c.plot(z["x"], z["u_mean_450_600_stride1"], color=COLOR[case],
                           lw=.85 if case=="donor" else 1.20)
        if case=="donor":
            line.set_dashes((3.7,4.2))
    c.axhline(0., color=".56", lw=.65, zorder=0)
    c.set(xlim=(.5,8.), xlabel=r"$x/D$", ylabel=r"$\overline{u}_{\rm lab}/U_\infty$",
          xticks=[1,2,4,6,8])
    c.yaxis.set_major_locator(ticker.MaxNLocator(5))


def plot_source(d, data):
    stats=json.loads((data/"paired_pressure_source.json").read_text())
    check(stats["window"]==[450.,600.] and stats["frames_per_case"]==751,
          "Expected 751 fields over the interval [450, 600]")
    change=stats["changes_vs_donor"]["replay"]["450_600_stride1"]
    cumulative = np.genfromtxt(data/"cumulative_pressure_source.csv", delimiter=",", names=True)
    x = cumulative["x_over_D"]
    boundaries = (.5, 2., 4., 8.)
    d.axvspan(-1., .5, color="#f2f2f2", zorder=0)
    d.axhline(0., color=".35", lw=.6, zorder=1)
    for x_boundary in boundaries[:-1]:
        d.axvline(x_boundary, ymax=.61 if x_boundary == 4. else 1., color=".25", lw=.55, ls=":", zorder=1)
    wake = x >= .5
    for key, colour, label, width, z in (
        ("mean_gradient", "#315c81", "Mean gradient", 1.15, 3),
        ("gradient_fluctuation", "#bc5c37", "Gradient fluctuations", 1.15, 3),
        ("total", "#222222", "Total volume source", 1.25, 4),
    ):
        expected = np.cumsum(change["common_support"][key])[:4]
        np.testing.assert_allclose(cumulative[key][np.searchsorted(x, boundaries)],
                                   expected, atol=1e-11, rtol=0)
        val0 = float(expected[0])
        d.plot([-1., .5], [val0, val0], color=colour, lw=width * .85, alpha=.8, zorder=z)
        d.plot(.5, val0, marker="o", ms=2.6, mfc=colour, mec=colour, mew=.65, zorder=z + 2)
        d.plot(x[wake], cumulative[key][wake], color=colour, label=label, lw=width, zorder=z)
    d.set(xlim=(-1., 8.), xticks=(-1, 0, .5, 2, 4, 6, 8),
          xticklabels=(r"$-1$", "", "0.5", "2", "4", "6", "8"),
          xlabel=r"$x/D$", ylabel=r"Cumulative $\Delta\overline{C}_{D,p}$")
    d.set(ylim=(-0.05, 0.20), yticks=(-.05, 0, .05, .10, .15, .20))
    d.text(-.25, .170, "$x/D$\n$<0.5$", ha="center", va="top", fontsize=9, linespacing=1.05, color="0.3")
    d.legend(loc="upper right", frameon=False, fontsize=9, borderaxespad=.45, borderpad=.1,
             handlelength=1.27, handletextpad=.4, labelspacing=.15)


def draw(data, output):
    type_style()
    # At text width the original 6.6-inch canvas is reduced by a factor of 0.805.
    plt.rcParams.update({"font.size":10.5, "axes.labelsize":11,
                         "xtick.labelsize":10, "ytick.labelsize":10,
                         "axes.labelpad":2.8})
    fig=plt.figure(figsize=(6.6,6.07))
    gs=fig.add_gridspec(3,2,left=.12,right=.976,bottom=.112,top=.940,
                        height_ratios=(1.,1.22,1.20),hspace=.56,wspace=.40)
    a=fig.add_subplot(gs[0,:])
    b=fig.add_subplot(gs[1,:],sharex=a)
    c=fig.add_subplot(gs[2,0])
    d=fig.add_subplot(gs[2,1])
    handles,growth=plot_curves(a,b,data)
    plot_wake(c,data)
    plot_source(d,data)
    for ax,txt in (
        (a,"(a) Drag"),(b,"(b) Drag departure"),
        (c,"(c) Mean centreline velocity"),(d,"(d) Cumulative volume source (replay)"),
    ):
        ticks(ax)
        ax.annotate(txt, xy=(.5, 0), xycoords="axes fraction",
                    xytext=(0, -32.5), textcoords="offset points", ha="center", va="top")
    fig.legend([handles[c] for c in ORDER],[LABEL[c] for c in ORDER],
               loc="upper center",bbox_to_anchor=(.514,1.0),frameon=False,ncol=3,
               fontsize=10.5,columnspacing=1.42,handletextpad=.55,handlelength=2.42)
    output.mkdir(parents=True,exist_ok=True)

    fig.savefig(output/"Fig-10-perturbed_motion.png",dpi=300)
    write_vector(fig,output,"Fig-10-perturbed_motion")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=Path(__file__).parent)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    draw(args.dataset,args.output)
