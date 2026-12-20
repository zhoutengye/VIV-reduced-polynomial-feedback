"""Plot the changes in the pressure-drag source relative to the fixed cylinder."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figure_style import configure_publication_style
from field_display import field_image
from figure_panels import box_axes


def draw():
    configure_publication_style()
    data = np.load(HERE / "wake_source_density.npz")
    near = np.load(HERE / "wake_source_map_near_cylinder.npz")
    wall = np.load(HERE / "wall_fitted_source_density.npz")
    stats = json.loads((HERE / "wake_source_split.json").read_text())
    budget = json.loads((HERE / "full_width_budget.json").read_text())

    # Typeset at 68 % of the 32-pica line. Work in physical points so
    # reducing the maps does not also shrink the labels or tick marks.
    fig_w = 0.68 * 32 * 12 / 72.27
    width_pt = fig_w * 72
    left = 40
    width = width_pt - left - 6
    map_h = width / 3
    graph_h = 94
    lower = 22
    y_b = lower + graph_h + 8
    y_a = y_b + map_h + 7
    height_pt = y_a + map_h + 35
    fig = plt.figure(figsize=(fig_w, height_pt / 72))

    def rectangle(x, y, w, h):
        return [x / width_pt, y / height_pt, w / width_pt, h / height_pt]

    ax_c = fig.add_axes(rectangle(left, lower, width, graph_h))
    ax_b = fig.add_axes(rectangle(left, y_b, width, map_h), sharex=ax_c)
    ax_a = fig.add_axes(rectangle(left, y_a, width, map_h), sharex=ax_c)

    dx = stats['DX']
    y_rows = abs(data['y']) < 2.0
    np.testing.assert_array_equal(near['y'], data['y'][y_rows])
    x_centres = np.r_[near['x'], data['x']]
    np.testing.assert_allclose(np.diff(x_centres), dx, rtol=0, atol=2e-15)

    cases = ('B34', 'B12')
    core = [data[f"{case}_total"] - data['U_total'] for case in cases]
    delta = []
    for case, wake in zip(cases, core):
        foreground = near[f"{case}_total"] - near['U_total']
        np.testing.assert_array_equal(np.isfinite(foreground), near['fluid'])
        delta.append(np.ma.masked_invalid(np.c_[foreground, wake[y_rows]]))

    lim = float(np.ceil(np.quantile(abs(np.stack(core)), 0.99) * 10) / 10)
    assert lim > 0

    for row, (ax, case, tag) in enumerate(zip((ax_a, ax_b), cases, ('(a) 34 terms', '(b) 12 terms'))):
        wall_density = wall[f"{case}_total"] - wall['U_total']
        field = field_image(ax, x_centres, near['y'], delta[row], cmap='RdBu_r',
                            vmin=-lim, vmax=lim,
                            annulus=(wall['angle_edges'], wall['radius_edges'], wall_density))
        ax.add_patch(Circle((0, 0), 0.5, fc='#d6d6d6', ec='#303030', lw=0.65, zorder=5))
        for boundary in (0.5, 2.0, 4.0):
            ax.axvline(boundary, ymax=0.835 if boundary == 0.5 else 1, color='0.25', lw=0.55, ls=':', zorder=4)
        ax.set(xlim=(-1, 8), ylim=(-1.5, 1.5), xticks=(-1, 0, 2, 4, 6, 8),
               yticks=(-1.5, -1, 0, 1, 1.5), yticklabels=('', r'$-1$', '0', '1', ''),
               ylabel=r'$y_r/D$', aspect='equal')
        box_axes(ax)
        ax.tick_params(labelbottom=False, length=2.6, pad=2.5)
        ax.text(0.020, 0.935, tag, va='top', ha='left', transform=ax.transAxes,
                fontsize=8.5, zorder=6)

    cax = fig.add_axes(rectangle(left + width * 0.17, y_a + map_h + 15, width * 0.66, 6))
    cbar = fig.colorbar(field, cax=cax, orientation='horizontal', extend='both',
                        ticks=[-lim, 0, lim])
    cbar.ax.set_title(r'$-2\Phi(\overline{s}_{\rm ctrl}-\overline{s}_{\rm fixed})$', pad=3.0)
    cbar.ax.tick_params(labelsize=8.5, length=2, pad=1.5)
    cbar.outline.set_linewidth(0.55)

    # Panel (c): exact streamwise cumulative integral I(x) anchored at exact x/D < 0.5 strip budget
    colours = {'mean': '#315c81', 'fluc': '#bc5c37', 'tot': '#222222'}
    linestyles = {'B34': '-', 'B12': (0, (3.6, 2.6))}
    linewidths = {'B34': 0.88, 'B12': 1.06}

    ax_c.axvspan(-1.0, 0.5, color='#f2f2f2', zorder=0)
    ax_c.axhline(0.0, color='0.35', lw=0.6, zorder=1)
    for boundary in (0.5, 2.0, 4.0):
        ax_c.axvline(boundary, ymax=0.84, color='0.25', lw=0.55, ls=':', zorder=1)

    x_wake = np.r_[0.5, data['x'] + dx / 2]
    for case in cases:
        s = budget['windows'][case]['300_600_stride1']
        m0 = s['common_support']['mean_gradient'][0]
        f0 = s['common_support']['gradient_fluctuation'][0]
        t0 = s['native_by_strip'][0]

        dm = (data[f"{case}_mean_gradient"] - data['U_mean_gradient']).sum(axis=0) * dx * dx
        df = (data[f"{case}_fluctuating_gradient"] - data['U_fluctuating_gradient']).sum(axis=0) * dx * dx
        cm = np.r_[m0, m0 + np.cumsum(dm)]
        cf = np.r_[f0, f0 + np.cumsum(df)]
        ct = np.r_[t0, t0 + np.cumsum(dm + df)]

        ls = linestyles[case]
        lw = linewidths[case]
        z = 3 if case == 'B34' else 4
        # Horizontal reference segments in the x/D < 0.5 cylinder strip showing exact <0.5 strip totals
        for val, col in ((m0, colours['mean']), (f0, colours['fluc']), (t0, colours['tot'])):
            ax_c.plot([-1.0, 0.5], [val, val], color=col, ls=ls, lw=lw * 0.85, alpha=0.8, zorder=z)
            ax_c.plot(0.5, val, marker='o', ms=2.6, mfc='white' if case == 'B12' else col,
                      mec=col, mew=0.65, zorder=z + 2)

        ax_c.plot(x_wake, cm, color=colours['mean'], ls=ls, lw=lw, zorder=z)
        ax_c.plot(x_wake, cf, color=colours['fluc'], ls=ls, lw=lw, zorder=z)
        ax_c.plot(x_wake, ct, color=colours['tot'], ls=ls, lw=lw + 0.1, zorder=z + 1)

    ax_c.set(xlim=(-1, 8), ylim=(-0.21, 0.095),
             xticks=(-1, 0, 0.5, 2, 4, 6, 8),
             xticklabels=(r'$-1$', '0', '0.5', '2', '4', '6', '8'),
             yticks=(-0.18, -0.12, -0.06, 0.0, 0.06),
             xlabel=r'$x/D$',
             ylabel=r'Cumulative $\Delta\overline{C}_{D,p}$')
    box_axes(ax_c)
    ax_c.tick_params(length=2.6, pad=2.5)
    ax_c.xaxis.labelpad = 1.5
    ax_c.yaxis.labelpad = 3.0
    ax_c.text(0.020, 0.955, r'(c) Volume source', va='top', ha='left',
              transform=ax_c.transAxes, fontsize=8.5, zorder=6)

    ax_c.text(-0.25, -0.158, r'$x/D<0.5$', ha='center', va='bottom',
              fontsize=7.7, color='0.3')

    legend_handles = [
        Line2D([0], [0], color=colours['mean'], lw=1.2, label='Mean gradient'),
        Line2D([0], [0], color=colours['fluc'], lw=1.2, label='Gradient fluctuations'),
        Line2D([0], [0], color=colours['tot'], lw=1.3, label='Total volume source'),
        Line2D([0], [0], color='0.25', lw=linewidths['B34'], ls=linestyles['B34'], label='34 terms'),
        Line2D([0], [0], color='0.25', lw=linewidths['B12'], ls=linestyles['B12'], label='12 terms'),
    ]
    # Separate the line keys from the colour keys to keep both clear of
    # the extrema and the downstream tails of the cumulative profiles.
    line_key = ax_c.legend(handles=legend_handles[3:], loc='upper right', ncol=2,
                           borderaxespad=0.49, frameon=False, borderpad=0,
                           fontsize=8.3, handlelength=1.95, columnspacing=1.1,
                           handletextpad=0.4)
    ax_c.add_artist(line_key)
    ax_c.legend(handles=legend_handles[:3], loc='lower right', ncol=1, frameon=False,
                fontsize=8.1, handlelength=1.62, handletextpad=0.45, labelspacing=0.15,
                borderaxespad=0.55, borderpad=0)

    output = HERE / 'output'
    output.mkdir(exist_ok=True)
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(output / f'Fig-7-wake_source_split.{ext}', dpi=530)
    plt.close(fig)


if __name__ == '__main__':
    draw()
