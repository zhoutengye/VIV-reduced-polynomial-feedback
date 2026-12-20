#!/usr/bin/env python
"""Mean surface pressure and centreline velocity profiles."""
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from figure_panels import (
    BLUE, RED, BLACK, box_axes, caption_row, panel_bounds,
    SURFACE_PRESSURE_LIMITS, SURFACE_PRESSURE_TICKS,
    CENTRELINE_VELOCITY_LIMITS, CENTRELINE_VELOCITY_TICKS,
)
from figure_style import FONT
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE=Path(__file__).resolve().parent
OUT=HERE/'output'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':FONT,'font.size':9,'mathtext.fontset':'stix',
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','path.simplify':False,
 'axes.linewidth':.7,'xtick.direction':'in','ytick.direction':'in','xtick.major.width':.7,'ytick.major.width':.7})
WIDTH=384/72.27
STYLES={'U':(BLACK,'-','o','Fixed cylinder'),'B34':(BLUE,'-','s','34 terms'),'B12':(RED,(0,(3.8,4.1)),'^','12 terms')}
def style_axis(ax):
 ax.tick_params(labelsize=9,length=3,width=.7)
 box_axes(ax)

def profiles():
 fig,axs=plt.subplots(2,2,figsize=(WIDTH,4.08),sharex=False)
 fig.subplots_adjust(left=.13,right=.985,bottom=.165,top=.90,wspace=.36,hspace=.76)
 for key in ('U','B34','B12'):
  col,ls,marker,label=STYLES[key]
  weight={'U':.62,'B34':.71,'B12':1.04}[key]
  # Stagger symbols on the original abscissae of nearly coincident profiles.
  def symbol_positions(count):
   stride=max(1,count//9)
   return (('U','B34','B12').index(key)*stride//3, stride)
  w_path=HERE.parent/'normalised_wake'/(key+'_mean.npz')
  with np.load(w_path,allow_pickle=False) as z:
   th=z['theta_rad'];cpv=z['mean_Cp'];order=np.argsort(th,kind='stable')
  axs[0,0].plot(np.degrees(th[order]),cpv[order],color=col,ls=ls,lw=weight,marker=marker,markevery=symbol_positions(len(order)),ms=2.85,mfc='white',mec=col,mew=.62,label=label,zorder=3)
  with np.load(w_path,allow_pickle=False) as z:
   mid=np.argmin(abs(z['yrel'][:,0]))
   x=z['x'][mid];mean=z['mean_u_lab'][mid];use=(x>.5)&~z['solid_mask'][mid]
  assert np.isfinite(mean[use]).all()
  axs[0,1].plot(x[use],mean[use],color=col,ls=ls,lw=weight,marker=marker,markevery=symbol_positions(int(use.sum())),ms=2.85,mfc='white',mec=col,mew=.62,label=label,zorder=3)
  with np.load(w_path) as z:
   rr=np.flatnonzero(np.max(abs(z['yrel']),axis=1)<1e-12);assert len(rr)==1;j=int(rr[0]);xx=z['x'][j]
   fluid=(xx>.5)&~z['solid_mask'][j]
   for ax,component in ((axs[1,0],'u'),(axs[1,1],'v')):
    v=z[f'variance_{component}_lab'][j];assert np.isfinite(v[fluid]).all() and np.all(v[fluid]>=0)
    rms=np.where(fluid,np.sqrt(v),np.nan)
    ax.plot(xx,rms,color=col,ls=ls,lw=weight,marker=marker,markevery=symbol_positions(int(fluid.sum())),ms=2.85,mfc='white',mec=col,mew=.62,label=label,zorder=3)
 flat=axs.ravel();labels=[r'$\overline{C_p}$',r'$\overline{u}_{\rm lab}/U_\infty$',r'$u_{\rm rms}^{\prime}/U_\infty$',r'$v_{\rm rms}^{\prime}/U_\infty$'];xlabels=[r'Surface angle $\theta$ (deg)',r'$x/D$',r'$x/D$',r'$x/D$']
 for ax,ylabel,xlabel,xlim in zip(flat,labels,xlabels,[(0,360),(.5,8),(.5,8),(.5,8)]):
  ax.set_ylabel(ylabel,labelpad=5);ax.set_xlabel(xlabel,labelpad=3);ax.set_xlim(xlim);style_axis(ax)
 axs[0,0].set_xticks(np.arange(0,361,60))
 axs[0,1].axhline(0,color='.55',lw=.7,zorder=1)
 axs[0,0].set(ylim=SURFACE_PRESSURE_LIMITS, yticks=SURFACE_PRESSURE_TICKS)
 axs[0,1].set(ylim=CENTRELINE_VELOCITY_LIMITS, yticks=CENTRELINE_VELOCITY_TICKS)
 for axis in (axs[0,1], axs[1,0], axs[1,1]):
  axis.set_xticks((1,3,5,7), minor=True)
 # Use the physical zero as the first labelled tick for the non-negative RMS.
 axs[1,0].set(ylim=(-.022,.20), yticks=(0,.05,.10,.15,.20))
 axs[1,0].axhline(0, color='.75', lw=.5, zorder=0)
 axs[1,1].set(ylim=(0,.53), yticks=(0,.1,.2,.3,.4,.5))
 fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.56,.995),ncol=3,frameon=False,handlelength=2.6,columnspacing=1.4,fontsize=9)
 caption_row(axs[0], 'a', ('Surface pressure', 'Mean wake velocity'))
 caption_row(axs[1], 'c', ('Streamwise RMS', 'Transverse RMS'))
 base=OUT/'Fig-4-dense_profiles_300_600'
 bounds = panel_bounds(fig)
 for ext in ('pdf','svg','png'):fig.savefig(base.with_suffix('.'+ext),dpi=350, bbox_inches=bounds)
 plt.close(fig)

if __name__=='__main__':
 profiles()
