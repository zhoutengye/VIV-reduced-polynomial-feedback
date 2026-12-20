from pathlib import Path
import argparse, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Ellipse,Rectangle,FancyArrowPatch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_style import FONT
from PIL import Image
P=Path(__file__).resolve().parents[2];F=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':FONT,'font.size':9,'mathtext.fontset':'stix','pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
# The drawing is set at the JFM text width; the diagram grid scales uniformly.
fig=plt.figure(figsize=(5.3,5.3*211/510));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,510);ax.set_ylim(15,226);ax.set_aspect('equal');ax.axis('off')
parser = argparse.ArgumentParser(description="Draw figure 2 with an optional background.")
parser.add_argument("--background", type=Path, help="Wake image on a 1920 by 819 canvas")
parser.add_argument("--output", type=Path, default=P/"figures")
args = parser.parse_args()
bg = args.background or F/"wake_background.png"
x0, y0, w = 28, 75, 270
h = w * 819 / 1920
if args.background or bg.exists():
    with Image.open(bg) as im:
        if abs(im.height / im.width - 819 / 1920) > 0.001:
            parser.error("Use the 1920:819 aspect ratio to align the cylinder.")
        ax.imshow(im, extent=(x0,x0+w,y0,y0+h), zorder=0)
else:
    print("Figure 2: rendering the annotation layer only.")
# The image origin is at the top left. The cylinder centre and radius are in reference pixels.
cx=x0+w*(300/1920);cy=y0+h*(1-411/819);rad=w*(94/1920)
ax.add_patch(Circle((cx,cy),rad,facecolor='white',edgecolor='#282828',lw=.75,zorder=3))
ax.add_patch(Ellipse((cx,cy),68,78,fill=False,edgecolor='#929292',lw=.65,ls=(0,(3,3)),zorder=1))
ax.add_patch(Rectangle((21,57),284,141,fill=False,edgecolor='#202020',lw=.8,zorder=4))
def text(x,y,s,size=9,ha='center',weight='normal',color='#222'):
 ax.text(x,y,s,fontsize=size,ha=ha,va='center',fontweight=weight,color=color)
def arrow(a,b,rad=0,color='#333',lw=.8,style='-|>'):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=8,connectionstyle=f'arc3,rad={rad}',color=color,lw=lw,zorder=5))
text(156,211,'Moving cylinder and wake',10,weight='bold')
text(405,211,'Feedback',10,weight='bold')
arrow((5,cy),(cx-rad-7,cy),color='#35638a');text(1,cy+13,r'$U_\infty$',9,ha='left')
arrow((cx-22,cy-18),(cx-22,cy+20),color='#282828',style='<->');text(cx-30,cy+26,r'$Y$',9,color='#282828')
text(cx,cy+rad+12,r'$a_c=\dot Y$',9,color='#282828')
text(63,76,'Local ALE\ndeformation',7.8)
# Three stages connect the velocity field to acceleration and cumulative motion.
text(367,176,'Project the wake',9,weight='bold');text(367,158,r'$\boldsymbol{q}=G_{\rm p}^{-1}\boldsymbol{b}$',10)
text(437,122,'Polynomial feedback',9,weight='bold');text(437,104,r'$\epsilon=f(\boldsymbol{q},a_c)$',10)
text(365,65,'Integrate motion',9,weight='bold');text(365,47,r'$\dot a_c=\epsilon,\quad\dot Y=a_c$',10)
arrow((269,153),(321,170),rad=-.08)
arrow((395,155),(433,137),rad=-.2)
arrow((432,90),(401,75),rad=-.2)
arrow((317,47),(cx+12,cy-rad-3),rad=-.23)
text(206,26,'Update wall velocity and cumulative position',8)
args.output.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "svg", "png"):
    fig.savefig(args.output/("Fig-2-flow_feedback_hybrid."+ext), dpi=450, transparent=not bg.is_file())
plt.close(fig)
