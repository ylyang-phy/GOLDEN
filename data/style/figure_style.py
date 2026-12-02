"""Render figure text with the manuscript's pdfLaTeX Computer Modern fonts."""
from pathlib import Path
import subprocess

import matplotlib

# PGF uses the same TeX engine as main.tex, including for axis/legend text.
# Disable Matplotlib's font substitution so serif text remains Computer Modern.
matplotlib.use('pgf')
matplotlib.rcParams.update({
    'pgf.texsystem': 'pdflatex',
    'pgf.rcfonts': False,
    'pgf.preamble': r'\usepackage{amsmath,amssymb,bm}',
    'font.family': 'serif',
    'text.usetex': True,
})

# Shared meaning across numerical figures. Shades distinguish parameters when
# every curve in a panel has the same h. Open markers leave crossings visible.
THIS_WORK_COLORS = {1: '#D77A00', 2: '#C73535'}
INIT_LINESTYLES = {'simple': '--', 'local_disentangler': '-'}
BOND_MARKERS = {16: 'o', 32: '^', 50: 's', 100: 'x', 200: 'D'}
COOLING_COLORS = {50: '#DB6967', 100: '#A8202B'}
GIBBS_COLORS = {0.25: '#4C72B0', 0.5: '#3B8D5A', 1.0: '#C44E52'}
REFERENCE_BLUES = ('#66A9D1', '#2D80B5', '#105487')
DENSITY_MPO_COLORS = {50: REFERENCE_BLUES[0], 100: REFERENCE_BLUES[2]}


def this_work_style(h, initialization, *, D=None, color=None, marker=None):
    return dict(color=color or THIS_WORK_COLORS[h],
                linestyle=INIT_LINESTYLES[initialization],
                marker=marker or BOND_MARKERS[D])


def save_figure(figure, destination, *, dpi=220, **kwargs):
    """Save a vector PDF and render its identical PNG preview with MuPDF."""
    destination = Path(destination)
    pdf = destination.with_suffix('.pdf')
    png = destination.with_suffix('.png')
    figure.savefig(pdf, dpi=dpi, **kwargs)
    import shutil
    if shutil.which('mutool'):
        subprocess.run(['mutool', 'draw', '-q', '-r', str(dpi), '-o', str(png),
                        str(pdf)], check=True)
    else:  # PNG preview only; the PDF is unaffected
        import pymupdf
        pymupdf.open(pdf)[0].get_pixmap(dpi=dpi).save(png)


# Manuscript geometry (revtex4-2, aps/prx/reprint): body text is Computer Modern 10 pt.
# Figures are built at their printed width so that their text is printed at TEXT_SIZE.
TEXT_SIZE = 10
COLUMN_WIDTH = 246 / 72.27     # \columnwidth = 246 pt, in inches
TEXT_WIDTH = 510 / 72.27       # \textwidth = 510 pt, in inches


def unify_text(fig, size=TEXT_SIZE):
    """Set every text element of the figure (labels, ticks, legends, insets) to `size`."""
    from matplotlib.text import Text
    for ax in fig.axes:
        ax.tick_params(which='both', labelsize=size)
        ax.xaxis.get_offset_text().set_fontsize(size)
        ax.yaxis.get_offset_text().set_fontsize(size)
    for text in fig.findobj(Text):
        if text.get_gid() != 'keep-size':      # legends that set their own size (e.g. Fig. 3)
            text.set_fontsize(size)


def legend_text(s, bold=False, size=None):
    from matplotlib.offsetbox import TextArea
    area = TextArea(s, textprops=dict(fontsize=size or TEXT_SIZE, fontweight='bold' if bold else 'normal'))
    if size:
        area._text.set_gid('keep-size')        # exempt from unify_text
    return area


def legend_key(label, color, marker=None, linestyle='-', filled=False, width=16, ms=4.5, mew=.9, size=None):
    """Line (and marker) sample as drawn in the panels, followed by its label."""
    from matplotlib.lines import Line2D
    from matplotlib.offsetbox import DrawingArea, HPacker
    h = .8*(size or TEXT_SIZE)
    sample = DrawingArea(width, h, 0, 0)
    if linestyle not in (None, 'none'):
        sample.add_artist(Line2D([0, width], [h/2, h/2], color=color, lw=1.1, linestyle=linestyle))
    if marker:
        sample.add_artist(Line2D([width/2], [h/2], color=color, marker=marker, ms=ms, linestyle='none',
                                 mfc=color if filled else 'none', mew=mew))
    items = [sample] + ([legend_text(label, size=size)] if label else [])
    return HPacker(children=items, align='center', pad=0, sep=3*(size or TEXT_SIZE)/TEXT_SIZE)


def legend_group(name, rows, symbol=None, sep=6, size=None):
    """Method name on its own line (regular weight); each row of keys below, indented by two spaces."""
    from matplotlib.offsetbox import DrawingArea, HPacker, VPacker
    size_ = size or TEXT_SIZE
    indent = 2 * size_ / 3                         # two interword spaces (1/3 em each)
    lines = [legend_text(name, size=size)]
    for k, row in enumerate(rows):
        items = ([legend_text(symbol, size=size)] if symbol and k == 0 else []) + row
        lines.append(HPacker(children=[DrawingArea(indent, .8*size_, 0, 0),
                                       HPacker(children=items, align='center', pad=0, sep=sep)],
                             align='center', pad=0, sep=0))
    return VPacker(children=lines, align='left', pad=0, sep=3*size_/TEXT_SIZE)


PANEL_LABEL_DX = .55   # inches from the axes' left edge to the panel label (over the y labels)


def panel_label(ax, text, dx=PANEL_LABEL_DX, dy=.02):
    """Panel label in the subplot's upper-left corner: left of the axes, over the y-axis
    labels, resting just above the top tick label (not above the plot's top border)."""
    from matplotlib.transforms import ScaledTranslation
    return ax.text(0, 1, text, transform=ax.transAxes + ScaledTranslation(-dx, dy, ax.figure.dpi_scale_trans),
                   ha='left', va='bottom', fontsize=TEXT_SIZE)
