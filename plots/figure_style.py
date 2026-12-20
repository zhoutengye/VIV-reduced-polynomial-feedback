import matplotlib as mpl
from matplotlib import font_manager as fm

FONT = "Times New Roman" if "Times New Roman" in fm.get_font_names() else "STIXGeneral"


def configure_publication_style():
    mpl.rcParams.update({'font.family':'serif','font.serif':[FONT],'mathtext.fontset':'stix','font.size':9.,'axes.labelsize':9.,'axes.titlesize':9.,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':8.5,'axes.linewidth':.7,'xtick.major.width':.65,'ytick.major.width':.65,'xtick.direction':'out','ytick.direction':'out','lines.linewidth':1.15,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','savefig.bbox':None,'savefig.pad_inches':.02})

