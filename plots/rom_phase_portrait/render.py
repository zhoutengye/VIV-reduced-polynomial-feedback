from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from figure_panels import BLACK, box_axes, caption_row, panel_bounds
import numpy as np
import matplotlib;matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,ConnectionPatch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.ticker import StrMethodFormatter
from itertools import product
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H));from figure_style import configure_publication_style
OUTPUT=H.parents[1]/'figures';OUTPUT.mkdir(exist_ok=True)
configure_publication_style();d=np.load(H/'ROM_PHASE_DATA.npz');x0=d['x0']
styles = [('Uncontrolled', 'uncontrolled', '#888888', '-'),
          ('34 terms', 'full34', BLACK, '-'),
          ('12 terms', 'sparse12', '#bc3032', (0, (5.4, 3.8)))]
sample_times = np.array([2, 6, 10, 14])
sample_index = np.searchsorted(d['t'], sample_times)
assert np.allclose(d['t'][sample_index], sample_times, rtol=0, atol=1e-12)

SHEDDING_OVERVIEW = (-4, 4)
SECOND_OVERVIEW = (-4.4, 4)
SHIFT_OVERVIEW = (-.35, 3)
SHEDDING_DETAIL = (-.16, .16)
SECOND_DETAIL = (-.18, .16)
SHIFT_DETAIL = (-.07, .6)
DETAIL_TICKS = (-.16, -.08, 0, .08, .16)

def setup3(ax,detail=False,small=False):
 lim=SHEDDING_DETAIL if detail else SHEDDING_OVERVIEW
 yl=SECOND_DETAIL if detail else SECOND_OVERVIEW
 zl=SHIFT_DETAIL if detail else SHIFT_OVERVIEW
 ticks=(-.1,0,.1) if detail else (-2,0,2)
 ax.set(xlim=lim,ylim=yl,zlim=zl);ax.set_xticks(ticks);ax.set_yticks(ticks);ax.set_zticks((0,.2,.4,.6) if detail else (0,1,2));ax.view_init(elev=24,azim=-55);ax.set_box_aspect((1,1,.95));ax.grid(False)
 for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:axis.pane.fill=False;axis.pane.set_edgecolor('none');axis.line.set_linewidth(.55)
 ax.computed_zorder=False
 draw_box(ax, (lim, yl, zl), color="#a7a9ab", width=.40,
          gid="detail-frame" if detail else "overview-frame", zorder=.5)
 ax.tick_params(labelsize=7.5 if small else 8,pad=-2 if small else -1,length=2)
 for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
  axis.set_major_formatter(StrMethodFormatter("{x:g}"))
 if not small:
  # The three axes share a tight row with the two planar projections.
  for x,y,angle,label in ((.21,-.044,-17,'$a_1$'),(.87,-.024,25,'$a_2$'),(1.09,.59,90,'$a_3$')):
   ax.text2D(x,y,label,transform=ax.transAxes,ha='center',va='center',rotation=angle,fontsize=8.8)

def setup2(ax,j,detail=False,small=False):
 box_axes(ax);ax.spines[['left','bottom']].set_linewidth(.55 if small else .7);ax.tick_params(labelsize=7.5 if small else 8.5,pad=1.5,length=2.5)
 ax.set_xlim(SHEDDING_DETAIL if detail else SHEDDING_OVERVIEW)
 if j==1:ax.set_ylim(SECOND_DETAIL if detail else SECOND_OVERVIEW)
 else:ax.set_ylim(SHIFT_DETAIL if detail else SHIFT_OVERVIEW)
 shedding_ticks = DETAIL_TICKS if detail else (-4, -2, 0, 2, 4)
 ax.set_xticks(shedding_ticks)
 ax.set_yticks(shedding_ticks if j==1 else ((0, .2, .4, .6) if detail else (0, 1, 2, 3)))
 ax.minorticks_off()
 for axis in (ax.xaxis, ax.yaxis):
  axis.set_major_formatter(StrMethodFormatter("{x:g}"))
 if not small:ax.set_xlabel('$a_1$',labelpad=2);ax.set_ylabel('$a_2$' if j==1 else '$a_3$',labelpad=2)
 if j==1:ax.set_aspect('equal',adjustable='box')

def draw_box(ax, bounds, *, color, width, gid, zorder):
 """Draw a cuboid in the same coordinates as the phase trajectories."""
 edges = []
 for i in range(3):
  for sides in product((0, 1), repeat=2):
   fixed = iter(sides)
   start = [lim[0] if j == i else lim[next(fixed)] for j, lim in enumerate(bounds)]
   end = start.copy()
   end[i] = bounds[i][1]
   edges.append((start, end))
 wire = Line3DCollection(edges, colors=color, linewidths=width, zorder=zorder)
 wire.set_gid(gid)
 ax.add_collection3d(wire, autolim=False)

def plot(ax, j=None, detail=False):
    columns = [0, 1, 2] if j is None else [0, j]
    for _, key, colour, linestyle in (styles[1:] if detail else styles):
        points = d[key][:, columns]
        width = .65 if key == 'uncontrolled' else (1.12 if key == 'full34' else .99)
        ax.plot(*points.T, color=colour, ls=linestyle, lw=width)
        if detail and key == 'sparse12':
            ax.plot(*points[sample_index].T, ls='none', marker='o', ms=3.4,
                    mfc='white', mec=colour, mew=.83, zorder=5)
    if detail:
        ax.plot(*x0[columns, None], ls='none', marker='s', ms=3.3, mfc='white',
                mec='black', mew=.74, zorder=6)
        ax.plot(*np.zeros((len(columns), 1)), ls='none', marker='+', ms=5.0,
                color='black', mew=.82, zorder=6)

handles = [Line2D([], [], color=c, ls=ls, lw=.65 if key=='uncontrolled' else 1.05,
                  marker='o' if key=='sparse12' else None, ms=3.4, mfc='white',
                  mew=.83, label=lab) for lab,key,c,ls in styles]
f=plt.figure(figsize=(5.3,3.88));overview=[];zooms=[]
overview_rects = ((.011,.129,.322,.372), (.393,.16,.252,.33), (.736,.16,.243,.33))
detail_rects = ((.012,.553,.320,.379), (.393,.585,.252,.329), (.736,.585,.243,.329))
for k,(overview_rect,detail_rect) in enumerate(zip(overview_rects, detail_rects)):
 ax=f.add_axes(overview_rect,projection='3d' if k==0 else None);setup3(ax) if k==0 else setup2(ax,k);plot(ax,None if k==0 else k);overview.append(ax)
 z=f.add_axes(detail_rect,projection='3d' if k==0 else None);setup3(z,True,True) if k==0 else setup2(z,k,True,True);plot(z,None if k==0 else k,True);zooms.append(z)
 if k!=0:
  yl=SECOND_DETAIL if k==1 else SHIFT_DETAIL;ax.add_patch(Rectangle((SHEDDING_DETAIL[0],yl[0]),SHEDDING_DETAIL[1]-SHEDDING_DETAIL[0],yl[1]-yl[0],fill=False,ec='#5b6063',lw=.57,zorder=8));con=ConnectionPatch(xyA=(0,yl[1]),coordsA=ax.transData,xyB=(.885,0),coordsB=z.transAxes,color='#b0b0b0',lw=.55,clip_on=False);f.add_artist(con)
 else:
  draw_box(ax, (SHEDDING_DETAIL, SECOND_DETAIL, SHIFT_DETAIL),
           color="#44484c", width=.58, gid="enlarged-volume", zorder=7)
f.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.0),ncol=3,frameon=False,columnspacing=2,handlelength=2.7)
# End the leader at the front lower corner of the projected detail box.
f.canvas.draw()
xx,yy,_ = proj3d.proj_transform(SHEDDING_DETAIL[1],SECOND_DETAIL[1],
                                SHIFT_DETAIL[1],overview[0].get_proj())
corners = [proj3d.proj_transform(x,y,SHIFT_DETAIL[0],zooms[0].get_proj())[:2]
           for x,y in product(SHEDDING_DETAIL, SECOND_DETAIL)]
f.add_artist(ConnectionPatch(xyA=(xx,yy),coordsA=overview[0].transData,
                             xyB=min(corners,key=lambda xy: xy[1]),coordsB=zooms[0].transData,
                             color='#b0b0b0',lw=.40,clip_on=False))
caption_row(overview, 'a', ('Three-mode trajectory', 'Shedding plane', 'Shift-mode projection'))
bounds = panel_bounds(f)
for ext in ['png','pdf','svg']:f.savefig(OUTPUT/f'Fig-1-rom_phase_portraits.{ext}',dpi=250, bbox_inches=bounds)
plt.close(f)
