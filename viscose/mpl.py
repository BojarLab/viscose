"""matplotlib and seaborn figures in viscose: from_matplotlib reads what a finished figure shows from its artists and
draws it with viscose's own methods. The module, and matplotlib with it, loads when first used."""
import colorsys
import math
import warnings
from dataclasses import dataclass, field
import numpy as np
import matplotlib as mpl
from matplotlib import collections as mcoll, colors as mcolors, dates as mdates, image as mimage, lines as mlines
from matplotlib import patches as mpatches, text as mtext, ticker
from matplotlib.container import BarContainer, ErrorbarContainer, StemContainer
from matplotlib.contour import ContourSet
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path
from .axes import _unit
from .figure import Figure
from .palettes import _oklch, get_palette

# matplotlib's markers as those of viscose that come closest
MARKERS = {'.': 'o', ',': 'o', '8': 'o', 'd': 'D', 'H': 'h', '+': 'P', 'x': 'X', '1': 'v', '2': '^', '3': '<',
           '4': '>'}
# Color maps that run from a dark page's color to a bright one, where the bright end is what stands out, as a dark
# shade does on a white page
GLOWING = ('viridis', 'plasma', 'inferno', 'magma', 'cividis', 'mako', 'rocket', 'hot', 'turbo', 'jet', 'rainbow',
           'nipy_spectral', 'gnuplot', 'gnuplot2', 'CMRmap', 'hsv', 'twilight')
# Shades in the order in which categories take them, which stand apart as Palette.contrast's do, and what follows
# where a figure has more colors than that
ORDER = [f'{hue}{v}' for v in ('1', '0', '2', '3', '0.5', '1.5', '2.5', '0.25', '0.75', '1.25', '1.75', '2.25')
         for hue in 'ab']
# matplotlib's own sizes, which stand for the palette's: a marker's diameter and a scatter's area
MARKER, AREA = 6.0, 36.0


@dataclass
class Mark:
    """One call to make on a panel. `rgb` is matplotlib's color for what it draws, or a list of them, which `key` takes
    once the whole figure's colors are known, `label` what a legend calls it, and `ground` the color of the point that a
    text stands on."""
    method: str
    args: tuple
    given: dict = field(default_factory = dict)
    rgb: object = None
    label: str = None
    z: float = 1.0
    key: str = 'color'
    ground: object = None


def _rgb(c):
    """A color of matplotlib's as red, green, and blue, or None for none."""
    if c is None or isinstance(c, str) and c.lower() == 'none':
        return None
    rgba = mcolors.to_rgba(c)
    return None if rgba[3] == 0 else tuple(round(v, 3) for v in rgba[:3])


def _gray(rgb):
    return _oklch(rgb)[1] < 0.035


def _tone(rgb, dark = False):
    """The palette's text color, or its page's, that a gray stands for, on a `dark` page or a white one."""
    light = 1.0 - _oklch(rgb)[0] if dark else _oklch(rgb)[0]
    return 'ink' if light < 0.5 else 'muted' if light < 0.97 else 'paper'


def _pale(rgb, dark = False):
    """Whether a gray is close to its page's color, which is `dark` or white."""
    return abs(_oklch(rgb)[0] - dark) > 0.7


def _same(a, b, tol = 0.012):
    return a is not None and b is not None and max(abs(u - v) for u, v in zip(a, b)) <= tol


def _said(s):
    """A text of matplotlib's without the commands that only set its type."""
    for name in ('\\mathdefault', '\\mathregular'):
        while name + '{' in s:
            start = s.index(name + '{')
            depth, end = 0, start + len(name)
            for end in range(start + len(name), len(s)):
                depth += {'{': 1, '}': -1}.get(s[end], 0)
                if not depth:
                    break
            s = s[:start] + s[start + len(name) + 1:end] + s[end + 1:]
    # A number set as math, as matplotlib writes those of a legend
    return s[1:-1] if s.startswith('$') and s.endswith('$') and s[1:-1].replace('.', '').isdigit() else s


def _dash(line):
    """A line's dash by matplotlib's name, also of one given in points."""
    _, seq = getattr(line, '_unscaled_dash_pattern', (0, None))
    if not seq:
        return None
    return '-.' if len(seq) > 2 else ':' if seq[0] < 1.5 * seq[1] else '--'


def _clean(v):
    """Lengths worked out from ends, without the noise of their last digits."""
    return [float(f'{u:.12g}') for u in v]


def _runs(x, y):
    """The stretches between missing points, as pairs of arrays."""
    ok = np.isfinite(x) & np.isfinite(y)
    cuts = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    return [(x[i:j], y[i:j]) for i, j in zip(cuts[::2], cuts[1::2])]


def _xy(line):
    """A line's points as numbers, which its dates and categories have become."""
    return [np.ma.filled(np.ma.asarray(v, dtype = float), np.nan) for v in (line.get_xdata(orig = False),
                                                                            line.get_ydata(orig = False))]


def _marker_of(mark):
    """The name of a marker in viscose, given by matplotlib's or as its path, or None for none."""
    if mark is None or isinstance(mark, str) and mark in ('None', 'none', '', ' '):
        return None
    if isinstance(mark, str):
        return 'o' if mark[0] == '$' else MARKERS.get(mark, mark)
    v = (mark if hasattr(mark, 'vertices') else MarkerStyle(mark).get_path()).vertices
    for name in (*'o.sDd^v<>p*hHPX+x8|_1234', ','):
        style = MarkerStyle(name)
        known = style.get_path().transformed(style.get_transform()).vertices
        if known.shape == v.shape and np.allclose(known, v, atol = 1e-3):
            return MARKERS.get(name, name)
    return 'o'


def _scaled(mappable):
    """What a mappable's colors say, for the scale of a heatmap or a scatter: its values, the arguments that draw them,
    and what its color bar's name starts with."""
    norm, cmap = mappable.norm, mappable.get_cmap()
    norm.autoscale_None(mappable.get_array())
    log = isinstance(norm, mcolors.LogNorm)
    say = (lambda v: np.log10(np.where(np.asarray(v, dtype = float) > 0, v, np.nan))) if log else (
        lambda v: np.ma.filled(np.ma.asarray(v, dtype = float), np.nan))
    lo, hi = (float(say(v)) for v in (norm.vmin, norm.vmax))
    light = np.array([_oklch(cmap(float(t))[:3])[0] for t in np.linspace(0, 1, 129)])
    # A scale with two poles has its lightest or its darkest shade between them, which seaborn's `center` moves
    # off the middle of a shorter one
    turn = light if light.max() - max(light[0], light[-1]) > 0.04 else -light
    flat = np.flatnonzero(turn > turn.max() - 0.004).mean() / 128
    if cmap.name.removesuffix('_r') in GLOWING:
        given = dict(cmap = 'sequential_r' if cmap.name.endswith('_r') else 'sequential')
    elif turn.max() - max(turn[0], turn[-1]) > 0.04:
        center = getattr(norm, 'vcenter', None)
        center = float(center) if center is not None else (lo + hi) / 2 if abs(flat - 0.5) < 0.03 else lo + flat * (
            hi - lo)
        given = dict(cmap = 'diverging', center = 0.0 if abs(center) < 0.02 * (hi - lo) else center)
    else:
        given = dict(cmap = 'sequential' if light[-1] < light[0] else 'sequential_r')
    return say, {**given, 'vmin': lo, 'vmax': hi}, 'log_{10} ' if log else ''


def _evenly(scale):
    """A scale's arguments for points, whose diverging colors reach as far on both sides of their middle."""
    if 'center' not in scale:
        return scale
    middle = scale['center']
    reach = max(scale['vmax'] - middle, middle - scale['vmin'])
    return dict(cmap = scale['cmap'], vmin = middle - reach, vmax = middle + reach)


def _along(scale, v, line = False):
    """A value's color by its place on the palette's scale, as the color bar shows it, so that it follows the palette,
    or None for a missing one. A `line` keeps off the middle of a diverging scale, which is the page's color."""
    given = _evenly(scale)
    if not math.isfinite(v):
        return None
    t = min(max((v - given['vmin']) / ((given['vmax'] - given['vmin']) or 1.0), 0.0), 1.0)
    if line and given['cmap'] == 'diverging' and abs(t - 0.5) < 1 / 6:
        t = 1 / 3 if t < 0.5 else 2 / 3
    # A line changes its color in steps too small to see, each of which is a call
    return f"{given['cmap']}:{round(round(48 * t) / 48 if line else t, 4):g}"


def _heads(patch):
    """Where an arrow's style puts heads, as whether it points back and the arguments that ask for them."""
    how = getattr(patch.get_arrowstyle(), 'arrow', None) or '->'
    back, on = how.startswith('<'), how.endswith('>')
    bend = getattr(patch.get_connectionstyle(), 'rad', 0.0)
    return back and not on, {**({'both': True} if back and on else {} if back or on else {'head': 0.0}),
                             **({'bend': round(float(bend if back and not on else -bend), 3)} if bend else {})}


def _entry(handle, label):
    """A legend's entry, or None for a heading among them."""
    if isinstance(handle, (tuple, list)):
        handle = handle[0]
    out = dict(label = _said(label), rgb = None, kind = 'patch', marker = None, dash = None, size = None)
    if isinstance(handle, mlines.Line2D):
        marker = _marker_of(handle.get_marker())
        drawn = handle.get_linestyle() not in ('None', 'none', '', ' ') and handle.get_linewidth() > 0
        if marker is None and not drawn:
            return None
        out.update(rgb = _rgb(handle.get_color() if drawn else handle.get_markerfacecolor()) or _rgb(
            handle.get_color()), kind = 'line' if drawn else 'point', marker = marker, dash = _dash(handle),
            size = handle.get_markersize() ** 2)
    elif isinstance(handle, mcoll.PathCollection):
        face = handle.get_facecolor()
        out.update(rgb = _rgb(face[0] if len(face) else handle.get_edgecolor()[0]), kind = 'point',
                   marker = _marker_of(handle.get_paths()[0]), size = float(handle.get_sizes()[0]))
    elif isinstance(handle, mcoll.LineCollection):
        out.update(rgb = _rgb(handle.get_color()[0]), kind = 'line')
    elif hasattr(handle, 'get_facecolor'):
        face = np.reshape(handle.get_facecolor(), (-1, 4))
        edge = np.reshape(handle.get_edgecolor(), (-1, 4))
        if handle.get_alpha() == 0:
            return None
        out['rgb'] = next((c for c in map(_rgb, [*face[:1], *edge[:1]]) if c), None)
    return out


def _sections(legend):
    """A legend's entries under its headings, as [(heading, entries)]."""
    if legend is None:
        return []
    out = [(_said(legend.get_title().get_text()), [])]
    for handle, s in zip(legend.legend_handles, legend.get_texts()):
        entry = _entry(handle, s.get_text())
        if entry is None:
            out.append((_said(s.get_text()), []))
        else:
            out[-1][1].append(entry)
    return [(head, entries) for head, entries in out if entries]


class Panel:
    """What one matplotlib axes shows, as the calls that draw it in viscose. Each reader takes the artists it knows
    from `left`, and whatever no reader takes is named in `lost`."""
    def __init__(self, ax, k, given = None, dark = False):
        self.ax, self.k, self.dark, self.marks, self.lost, self.entries = ax, k, dark, [], [], []
        self.left = [a for a in ax.get_children() if a.get_visible() and a is not ax.patch and not isinstance(
            a, (mpl.axis.Axis, mpl.spines.Spine)) and a not in (ax.title, ax._left_title, ax._right_title)]
        self.sections, self.own = _sections(ax.get_legend()) or given or [], ax.get_legend() is not None
        self.entries = [e for _, entries in self.sections for e in entries]
        self.cells = self.scale = self.bar = self.letter = self.picture = self.base = self.sized = None
        self.hued = self.blank = self.held = False
        self.kinds = {axis: self._kind(getattr(ax, axis + 'axis')) for axis in 'xy'}
        self.names = {axis: _said(own.label.get_text()) if own.get_visible() and own.label.get_visible() and (
            ax.axison) else '' for axis, own in (('x', ax.xaxis), ('y', ax.yaxis))}
        # Colors of filled markers, beside which an open one of the same is a second group
        self.solid = {_rgb(a.get_markerfacecolor()) for a in ax.lines if _marker_of(a.get_marker()) not in (
            None, '|', '_')} | {
            _rgb(c) for a in ax.collections if isinstance(a, mcoll.PathCollection) for c in a.get_facecolor()[:50]}
        # Texts that take the color of what they stand on, such as a contour's height, and dark areas on the page, over
        # which a guide is light
        self.quiet, self.filled = set(), []
        for read in (self.images, self.bars, self.errors, self.boxes, self.violins, self.brackets, self.stems,
                     self.contours, self.areas, self.patches, self.sticks, self.points, self.lines, self.texts):
            read()
        for a in self.left:
            if isinstance(a, mpl.axes._base._AxesBase) or a is ax.get_legend() or type(a).__name__ in (
                    'InsetIndicator', '_ColorbarSpine'):
                continue
            self.lost.append({'Table': 'a table', 'Quiver': 'arrows of a quiver plot', 'Barbs': 'wind barbs',
                              'AnnotationBbox': 'a picture in a box', 'ConnectionPatch': 'a line between panels'}.get(
                type(a).__name__, f'a {type(a).__name__}'))

    # --- positions ---
    def _kind(self, axis):
        """What an axis counts: plain numbers, matplotlib's dates, or the periods of a pandas time series."""
        if getattr(self.ax, 'freq', None) is not None and axis.axis_name == 'x':
            return 'period'
        known = mdates.DateLocator, mdates.DateFormatter, mdates.AutoDateFormatter, mdates.ConciseDateFormatter
        return 'date' if any(isinstance(v, known) for v in (axis.get_major_locator(),
                                                            axis.get_major_formatter())) else None

    def at(self, v, axis):
        """Positions along an axis as viscose takes them: in cells under a heatmap, as dates, or as they are."""
        v = np.ma.filled(np.ma.asarray(v, dtype = float), np.nan)
        if self.cells is not None:
            edges = self.cells[axis]
            to = np.arange(len(edges), dtype = float)
            if edges[0] > edges[-1]:
                edges, to = edges[::-1], to[::-1]
            i = np.clip(np.searchsorted(edges, v) - 1, 0, len(edges) - 2)
            return to[i] + (v - edges[i]) / (edges[i + 1] - edges[i]) * (to[i + 1] - to[i])
        kind = self.kinds[axis]
        if kind is None:
            return v
        if kind == 'period':
            import pandas as pd
            first = np.floor(np.nanmin(v)) if np.isfinite(v).any() else 0.0
            ends = [pd.Period(ordinal = int(first) + i, freq = self.ax.freq).to_timestamp() for i in (0, 1)]
            days = (pd.PeriodIndex.from_ordinals(np.floor(np.nan_to_num(v, nan = first)).astype(int).ravel(),
                                                 freq = self.ax.freq).to_timestamp().to_numpy())
            days = days + ((v - np.floor(v)) * (ends[1] - ends[0]).total_seconds() * 1e6).ravel().round().astype(
                'timedelta64[us]')
            return np.where(np.isfinite(v), days.reshape(np.shape(v)), np.datetime64('NaT', 'us'))
        start = np.datetime64(mdates.get_epoch()).astype('datetime64[us]')
        return start + np.round(v * 86400e6).astype('timedelta64[us]')

    def one(self, v, axis):
        out = self.at([v], axis)[0]
        return out if isinstance(out, np.datetime64) else float(out)

    def spread(self, width, axis):
        """Lengths along an axis, in its cells under a heatmap."""
        if self.cells is None:
            return width
        return np.abs(self.at(np.asarray(width, dtype = float), axis) - self.at(0.0 * np.asarray(width), axis))

    def spot(self, xy):
        """A position as numbers, which its dates and categories have become."""
        return [float(np.asarray(own.convert_units(v), dtype = float)) for own, v in zip((
            self.ax.xaxis, self.ax.yaxis), xy)]

    def in_data(self, a):
        """Whether an artist's x and y are in data."""
        return tuple(a.get_transform().contains_branch_seperately(self.ax.transData))

    def take(self, *artists):
        gone = {id(a) for a in artists}
        self.left = [a for a in self.left if id(a) not in gone]

    def kept(self, kind):
        return [a for a in self.left if isinstance(a, kind)]

    def add(self, method, *args, rgb = None, label = None, z = 1.0, key = 'color', **given):
        self.marks.append(Mark(method, args, given, rgb, label, z, key))
        return self.marks[-1]

    def named(self, a):
        """What a legend calls an artist by its own label, or None."""
        label = str(a.get_label() or '')
        return None if not label or label[0] == '_' else _said(label)

    def over(self, axis, lo, hi):
        """How far one value lies above another, as a share of the axis on the page."""
        scale, (a, b) = getattr(self.ax, axis + 'axis').get_transform().transform, sorted(getattr(
            self.ax, f'get_{axis}lim')())
        a, b, lo, hi = (float(scale(np.array([u], dtype = float))[0]) for u in (a, b, lo, hi))
        return (hi - lo) / (b - a or 1.0)

    # --- images ---
    def images(self):
        """Images and meshes of values: a heatmap, whose cells everything else on the axes is placed in, or a picture
        for one with colors of its own."""
        meshes = mcoll.QuadMesh, getattr(mcoll, 'PolyQuadMesh', mcoll.QuadMesh)
        found = [a for a in self.kept((mimage.AxesImage, *meshes)) if a.get_array() is not None and not
                 isinstance(a, mimage.FigureImage)]
        if not found:
            return
        im = max(found, key = lambda a: np.size(a.get_array()))
        self.take(im)
        values = np.ma.asarray(im.get_array())
        if isinstance(im, meshes):
            grid = np.ma.filled(np.ma.asarray(im.get_coordinates(), dtype = float), np.nan)
            xs, ys = grid[0, :, 0], grid[:, 0, 1]
            if not (np.allclose(grid[..., 0], xs) and np.allclose(grid[..., 1], ys[:, None])):
                self.lost.append('a mesh whose cells are no rectangles')
                return
            values = values.reshape(len(ys) - 1, len(xs) - 1, *values.shape[2:]) if values.size >= (len(ys) - 1) * (
                len(xs) - 1) and values.shape[:2] != (len(ys), len(xs)) else values[:-1, :-1]
        else:
            left, right, low, high = im.get_extent()
            xs = np.linspace(left, right, values.shape[1] + 1)
            ys = np.linspace(low, high, values.shape[0] + 1) if im.origin == 'lower' else np.linspace(
                high, low, values.shape[0] + 1)
        # Rows from the top of the page down and columns from its left
        (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
        if (xs[-1] > xs[0]) != (x1 > x0):
            xs, values = xs[::-1], values[:, ::-1]
        if (ys[-1] > ys[0]) == (y1 > y0):
            ys, values = ys[::-1], values[::-1]
        # Only the cells that the limits show
        cols, rows = (np.flatnonzero((np.maximum(v[:-1], v[1:]) > min(w) + 1e-9) & (np.minimum(v[:-1], v[1:]) < max(
            w) - 1e-9)) for v, w in ((xs, (x0, x1)), (ys, (y0, y1))))
        if not len(cols) or not len(rows):
            return
        values = values[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        xs, ys = xs[cols[0]:cols[-1] + 2], ys[rows[0]:rows[-1] + 2]
        if values.ndim == 3 or values.dtype.kind in 'uif' and im.get_cmap().name in ('gray', 'grey') and min(
                values.shape) > 32:
            if values.ndim == 3:
                values = values if values.dtype == np.uint8 else np.round(np.clip(values, 0, 1) * 255).astype(np.uint8)
                self.add('picture', np.array(values), z = -2.0)
            else:
                im.norm.autoscale_None(values)
                self.add('picture', np.array(values), levels = (float(im.norm.vmin), float(im.norm.vmax)), z = -2.0)
            # Counted from the picture's top left
            self.cells, self.picture = {'x': xs, 'y': ys}, True
            return
        if isinstance(im.get_cmap(), mcolors.ListedColormap) and im.get_cmap().N < 24 or isinstance(
                im.norm, mcolors.NoNorm):
            self.classes(im, values, xs, ys)
            return
        say, scale, prefix = _scaled(im)
        m = say(values)
        self.cells = {'x': xs, 'y': ys[::-1]}
        self.scale = {**scale, 'prefix': prefix}
        names = {}
        for axis, n in (('x', m.shape[1]), ('y', m.shape[0])):
            at, said = self.ticks(axis)
            own = np.full(n, '', dtype = object)
            at = self.at(at, axis) - 0.5 if len(at) else np.zeros(0)
            whole = [abs(v - round(v)) < 0.02 and 0 <= round(v) < n for v in at.tolist()]
            if len(at) and all(whole) and (self.worded(axis) or len(at) == n):
                own[np.round(at).astype(int)] = said
                names[axis] = own.tolist() if axis == 'x' else own.tolist()[::-1]
        said = self.written(m)
        extra = {} if said is None else {'annot': said.tolist()}
        if self.ax.yaxis.get_ticks_position() != 'right':
            extra['labels_right'] = False
        self.add('heatmap', m, z = -2.0, **scale, xticklabels = names.get('x'), yticklabels = names.get('y'), **extra)

    def classes(self, im, values, xs, ys):
        """A heatmap of categories, as an area of each one's color."""
        rgba = im.to_rgba(np.ma.masked_invalid(values.astype(float)))
        for c in dict.fromkeys(map(tuple, np.round(rgba.reshape(-1, 4), 4).tolist())):
            if c[3] == 0:
                continue
            x, y = [], []
            for r, j in np.argwhere(np.isclose(rgba, c, atol = 1e-3).all(axis = 2)).tolist():
                x += [xs[j], xs[j + 1], xs[j + 1], xs[j], np.nan]
                y += [ys[r], ys[r], ys[r + 1], ys[r + 1], np.nan]
            self.add('fill', np.array(x[:-1]), np.array(y[:-1]), rgb = _rgb(c), alpha = 1.0, z = -2.0)

    def written(self, m):
        """The texts written into a heatmap's cells, as a table of them, or None."""
        found = np.full(m.shape, '', dtype = object)
        mine = []
        for t in self.kept(mtext.Text):
            if isinstance(t, mtext.Annotation) and t.arrow_patch is not None or not t.get_text() or not all(
                    self.in_data(t)):
                continue
            x, y = self.spot(t.get_position())
            j, r = self.one(x, 'x') - 0.5, m.shape[0] - self.one(y, 'y') - 0.5
            if abs(j - round(j)) < 0.15 and abs(r - round(r)) < 0.25 and 0 <= round(j) < m.shape[1] and 0 <= round(
                    r) < m.shape[0]:
                found[int(round(r)), int(round(j))] = _said(t.get_text())
                mine.append(t)
        if len(mine) < 2:
            return None
        self.take(*mine)
        return found

    # --- bars and what stands on them ---
    def bars(self):
        groups, sticks = [], self.intervals()
        for c in self.ax.containers:
            own = [p for p in c if isinstance(p, mpatches.Rectangle)] if isinstance(c, BarContainer) else []
            if not own or not all(p in self.left for p in own):
                continue
            self.take(*own)
            x, y, w, h = np.array([(p.get_x(), p.get_y(), p.get_width(), p.get_height()) for p in own], float).T
            flat = c.orientation == 'horizontal' if getattr(c, 'orientation', None) else (
                len(own) > 1 and np.ptp(x) < 1e-9 * (abs(x[0]) + 1) and np.ptp(y) > 0)
            at, wide, base, v = (y + h / 2, h, x, w) if flat else (x + w / 2, w, y, h)
            groups.append(dict(at = at, wide = np.abs(wide), base = base, v = v, flat = flat, err = c.errorbar,
                               rgb = [_rgb(p.get_facecolor()) or _rgb(p.get_edgecolor()) for p in own],
                               label = self.named(c) or next((self.named(p) for p in own if self.named(p)), None),
                               alpha = own[0].get_facecolor()[3], z = own[0].get_zorder()))
        for i, g in enumerate(groups):
            across, along = 'yx' if g['flat'] else 'xy'
            at, wide, base, v = (g[k] for k in ('at', 'wide', 'base', 'v'))
            lo, hi = np.full((2, len(at)), np.nan)
            if g['err'] is not None:
                self.take(*self.parts(g['err']))
                found = [s for s in self.segments(g['err'].lines[2]) if s[0] != g['flat']]
            else:
                found = [s for s in sticks if s[0] != g['flat']]
            used = []
            for _, place, low, high, _, a in found:
                near = np.flatnonzero((np.abs(at - place) < 0.25 * wide) & (low <= base + v + 1e-9 * np.abs(v)) & (
                    high >= base + v - 1e-9 * np.abs(v)))
                if len(near) and math.isnan(lo[near[0]]):
                    lo[near[0]], hi[near[0]] = low, high
                    used.append(a)
            self.take(*used)
            sticks = [s for s in sticks if not any(s[5] is a for a in used)]
            given = {}
            if np.isfinite(lo).any():
                given['xerr' if g['flat'] else 'yerr'] = [_clean(base + v - lo), _clean(hi - base - v)]
            said = self.numbers(g)
            if said is not None:
                given['number'] = said
            # Bars that touch are a histogram's, between which the palette leaves its gap
            order = np.argsort(at)
            steps = np.diff(at[order])
            touch = len(at) > 2 and np.allclose(steps, (wide[order][1:] + wide[order][:-1]) / 2, rtol = 0.01)
            stacked = any(o is not g and o['flat'] == g['flat'] and len(o['at']) == len(at) and np.allclose(
                o['at'], at) and (np.allclose(o['base'] + o['v'], base) or np.allclose(base + v, o['base'])) for o in
                          groups)
            over = any(o is not g and o['flat'] == g['flat'] and not stacked and (np.abs(
                o['at'][:, None] - at) < 0.9 * (o['wide'][:, None] + wide) / 2).any() for o in groups)
            wide = self.spread(wide * (0.94 if touch else 1.0), across)
            wide = float(wide[0]) if np.ptp(wide) < 1e-6 * wide[0] else wide
            rgb = g['rgb'] if len(set(g['rgb'])) > 1 else g['rgb'][0]
            if np.any(base):
                given['left' if g['flat'] else 'bottom'] = base
            self.add('barh' if g['flat'] else 'bar', self.at(at, across), v, wide, rgb = rgb, label = g['label'],
                     z = g['z'], **given, **({'stacked': True} if stacked else {}),
                     **({'alpha': round(float(g['alpha']), 2)} if over and g['alpha'] < 1 else {}))

    def parts(self, container):
        data, caps, bars = container.lines
        return [a for a in (data, *caps, *bars) if a is not None]

    def segments(self, lines):
        """The intervals of error bars, as (whether they run up the page, place, low, high, color, artist)."""
        out = []
        for a in lines:
            for s in a.get_segments():
                if len(s) == 2:
                    up = abs(s[0][0] - s[1][0]) <= abs(s[0][1] - s[1][1]) * 1e-9
                    low, high = sorted(s[:, 1 if up else 0].tolist())
                    out.append((up, float(s[0][0 if up else 1]), low, high, _rgb(a.get_color()[0]), a))
        return out

    def intervals(self):
        """Lines that each run straight across or up, with or without caps, as seaborn draws its error bars, and the
        error bars drawn on their own, such as over bars."""
        out = []
        for a in self.kept(mlines.Line2D):
            x, y = _xy(a)
            runs = _runs(x, y)
            if all(self.in_data(a)) and a.get_marker() in (None, 'None', '', ' ') and len(runs) in (1, 3) and all(
                    len(u) == 2 for u, _ in runs):
                u, v = runs[len(runs) // 2]
                if (u[0] == u[1]) != (v[0] == v[1]):
                    up = u[0] == u[1]
                    low, high = sorted((v if up else u).tolist())
                    out.append((up, float((u if up else v)[0]), low, high, _rgb(a.get_color()), a))
        for c in self.ax.containers:
            if isinstance(c, ErrorbarContainer) and c.lines[0] is None and all(a in self.left for a in c.lines[2]):
                out += self.segments(c.lines[2])
        return out

    def numbers(self, g):
        """What is written on bars, one text per bar with '' for none, or None."""
        across, along = 'yx' if g['flat'] else 'xy'
        out, mine = [''] * len(g['at']), []
        for t in self.kept(mtext.Text):
            if not t.get_text().strip() or isinstance(t, mtext.Annotation) and t.arrow_patch is not None:
                continue
            x, y = t.xy if isinstance(t, mtext.Annotation) else t.get_position()
            if not all(self.in_data(t)) and not (isinstance(t, mtext.Annotation) and t.xycoords == 'data'):
                continue
            place, v = self.spot((x, y))[::-1 if g['flat'] else 1]
            i = int(np.argmin(np.abs(g['at'] - place)))
            base, end = g['base'][i], g['base'][i] + g['v'][i]
            past = self.over(along, end, v) * (1 if end >= base else -1)
            within = min(base, end) <= v <= max(base, end) and t.get_ha() == 'center'
            if abs(g['at'][i] - place) < 0.2 * g['wide'][i] and (-1e-9 <= past < 0.12 or within) and not out[i]:
                out[i] = _said(t.get_text())
                mine.append(t)
        if not mine or len(mine) < 0.5 * np.count_nonzero(g['v']):
            return None
        self.take(*mine)
        return out

    def errors(self):
        """Points or lines with error bars."""
        for c in self.ax.containers:
            if not isinstance(c, ErrorbarContainer) or not any(a in self.left for a in self.parts(c)):
                continue
            line, _, bars = c.lines
            self.take(*self.parts(c))
            found = self.segments(bars)
            rgb = _rgb(line.get_color()) if line is not None else found[0][4] if found else None
            if line is not None:
                self.line(line, self.named(c))
            for up in (True, False):
                own = [s for s in found if s[0] == up]
                if not own:
                    continue
                place, lo, hi = np.array([s[1:4] for s in own], float).T
                mid = (lo + hi) / 2
                if line is not None:
                    at, v = _xy(line) if up else _xy(line)[::-1]
                    for i, (p, a, b) in enumerate(zip(place, lo, hi)):
                        near = np.flatnonzero((np.abs(at - p) <= 1e-9 * (1 + abs(p))) & (v >= a - 1e-9 * abs(a)) & (
                            v <= b + 1e-9 * abs(b)))
                        mid[i] = v[near[0]] if len(near) else mid[i]
                self.interval(up, place, mid, lo, hi, rgb, c.lines[2][0].get_zorder())

    def interval(self, up, place, mid, lo, hi, rgb, z):
        """Error bars around points, in the color of their series."""
        err = [_clean(mid - lo), _clean(hi - mid)]
        x, y = (place, mid) if up else (mid, place)
        self.add('errorbar', self.at(x, 'x'), self.at(y, 'y'), rgb = rgb, z = z + 0.1,
                 **{'yerr' if up else 'xerr': err})

    def stems(self):
        for c in self.ax.containers:
            if not isinstance(c, StemContainer) or c.markerline not in self.left:
                continue
            x, y = _xy(c.markerline)
            self.take(c.markerline, c.baseline, *np.ravel([c.stemlines]))
            self.add('stem', self.at(x, 'x'), y, rgb = _rgb(c.markerline.get_color()), cap = True, label = self.named(
                c), z = 2.0)

    # --- boxes, violins, and brackets ---
    def boxes(self):
        """Box plots, from the lines and patches that matplotlib, seaborn, and pandas draw them of."""
        lines = [a for a in self.kept(mlines.Line2D) if all(self.in_data(a))]
        data = {id(a): np.array(_xy(a)) for a in lines}
        rects = [(a, data[id(a)]) for a in lines if data[id(a)].shape[1] in (5, 11, 12)]
        rects += [(a, np.asarray(a.get_path().vertices, dtype = float).T) for a in self.kept(mpatches.PathPatch) if all(
            self.in_data(a)) and len(a.get_path().vertices) in (5, 6, 11, 12, 13)]
        pairs = [(a, data[id(a)]) for a in lines if data[id(a)].shape[1] == 2 and a.get_linestyle() not in ('None', '')]
        if not rects or not pairs:
            return
        ends = np.array([v for _, v in pairs])
        found = []
        for a, v in rects:
            if isinstance(a, mpatches.PathPatch) and not np.allclose(v[:, 0], v[:, 4 if v.shape[1] < 7 else 10]):
                continue
            for flat in (False, True):
                (u, w) = (v[1], v[0]) if flat else (v[0], v[1])
                place, along = (ends[:, 1], ends[:, 0]) if flat else (ends[:, 0], ends[:, 1])
                mid, wide, q1, q3 = (u.min() + u.max()) / 2, np.ptp(u), w.min(), w.max()
                tol, tall = 0.02 * wide, 1e-6 * (abs(q1) + abs(q3)) + 1e-12
                own = (np.abs(place - mid) <= tol).all(axis = 1)
                low = [i for i in np.flatnonzero(own) if abs(along[i, 0] - q1) <= tall and along[i, 1] <= q1 + tall]
                high = [i for i in np.flatnonzero(own) if abs(along[i, 0] - q3) <= tall and along[i, 1] >= q3 - tall]
                level = (np.abs(along[:, 0] - along[:, 1]) <= tall) & (np.abs(place.mean(axis = 1) - mid) <= tol)
                median = [i for i in np.flatnonzero(level) if q1 - tall <= along[i, 0] <= q3 + tall and abs(
                    place[i, 0] - place[i, 1]) <= wide * 1.02 and abs(place[i, 0] - place[i, 1]) > 0]
                if not wide or not low or not high or not median:
                    continue
                # Where a box has caps at its own edge, its median is the line that is as wide as the box
                median = max(median, key = lambda i: (abs(place[i, 0] - place[i, 1]), pairs[i][0].get_zorder()))
                w0, w1 = along[low[0], 1], along[high[-1], 1]
                caps = [i for i in np.flatnonzero(level) if min(abs(along[i, 0] - w0), abs(along[i, 0] - w1)) <= tall]
                out, past = [a, *(pairs[i][0] for i in (low[0], high[-1], median, *caps))], []
                for b in lines:
                    p, q = data[id(b)][::-1] if flat else data[id(b)]
                    if b.get_linestyle() in ('None', '') and p.size and np.allclose(p, mid, atol = tol) and (
                            (q < w0) | (q > w1)).all():
                        past += q.tolist()
                        out.append(b)
                found.append((flat, mid, wide, (w0, q1, along[median, 0], q3, w1, past), _rgb(
                    a.get_facecolor()) if isinstance(a, mpatches.PathPatch) else _rgb(a.get_color()), a.get_zorder()))
                self.take(*out)
                break
        for flat in (False, True):
            own = sorted((f for f in found if f[0] == flat), key = lambda f: f[1])
            if own:
                # An empty or a black box takes the palette's first shade
                rgb = [None if c is None or _gray(c) else c for *_, c, _ in own]
                self.add('boxplot', positions = [f[1] for f in own], width = float(own[0][2]), orient = 'h' if flat else
                         'v', stats = [[float(v) for v in f[3][:5]] + ([f[3][5]] if f[3][5] else []) for f in own],
                         rgb = rgb, key = 'colors', z = own[0][5])

    def bands(self, a):
        """A band's (whether it runs up the page, places, one edge, the other) for each of its pieces, or None."""
        out = []
        for path in a.get_paths():
            v = np.asarray(path.vertices, dtype = float)
            n = (len(v) - 3) // 2
            if len(v) != 2 * n + 3 or n < 2:
                return None
            one, other = v[1:n + 1], v[n + 2:2 * n + 2][::-1]
            for up, i in ((False, 0), (True, 1)):
                if np.allclose(one[:, i], other[:, i]) and np.ptp(one[:, i]) > 0:
                    out.append((up, one[:, i], one[:, 1 - i], other[:, 1 - i]))
                    break
            else:
                return None
        return out

    def violins(self):
        """Violin plots, whose bodies are bands around a place on the other axis, with the lines within."""
        found = []
        for a in self.kept(mcoll.PolyCollection):
            band = self.bands(a) if all(self.in_data(a)) and a.get_array() is None else None
            if not band or len(band) > 1 or len(band[0][1]) < 20:
                continue
            up, at, one, other = band[0]
            mid, half = (one + other) / 2, np.abs(other - one) / 2
            if np.ptp(mid) < 1e-6 * half.max() and np.ptp(half) > 1e-3 * half.max():
                found.append([a, up, float(mid.mean()), at, half])
        if len({(f[1], round(f[2], 9)) for f in found}) == 1:
            # One band around a level, such as an expected error, is a violin only as wide as matplotlib or seaborn
            # makes one, with the lines that they add, or over a category
            marked = self.segments(self.kept(mcoll.LineCollection))
            found = [f for f in found if self.worded('x' if f[1] else 'y') or min(
                abs(f[4].max() - v) for v in (0.25, 0.4)) < 1e-3 or any(s[0] == f[1] and abs(
                    s[1] - f[2]) < 1e-9 for s in marked)]
        if not found:
            return
        stats = []
        lines = [a for a in self.kept(mlines.Line2D) if all(self.in_data(a))]
        for a, up, place, at, half in found:
            reach, mine, inner, across, dot = 1.1 * half.max(), [], [], [], None
            for b in lines:
                x, y = _xy(b)
                p, v = (x, y) if up else (y, x)
                off = np.abs(p - place).max() if p.size else math.inf
                if off > reach or v.min() < at.min() - 1e-9 or v.max() > at.max() + 1e-9:
                    continue
                if len(v) == 1 and b.get_marker() in ('_', '|'):
                    dot = float(v[0])
                elif len(v) == 2 and p[0] == p[1] and off < 0.02 * reach:
                    inner.append(sorted(v.tolist()))
                elif len(v) == 2 and v[0] == v[1]:
                    across.append(float(v[0]))
                else:
                    continue
                mine.append(b)
            self.take(a, *mine)
            inner.sort(key = lambda v: v[1] - v[0])
            across.sort()
            stats.append((inner[-1][0], inner[0][0], dot, inner[0][1], inner[-1][1]) if inner and dot is not None else (
                across[0], *across, across[2]) if len(across) == 3 else None)
        # matplotlib's own marks repeat where a violin ends, but for a line at its mean or median
        for a in self.kept(mcoll.LineCollection):
            for up, place, low, high, _, _ in self.segments([a]):
                own = next((f for f in found if f[1] == up and abs(f[2] - place) < 1e-9 or f[1] != up and low <= f[2] <=
                            high and f[3].min() - 1e-9 <= place <= f[3].max() + 1e-9), None)
                if own is None:
                    break
                if up != own[1] and min(abs(place - own[3].min()), abs(place - own[3].max())) > 1e-6 * np.ptp(own[3]):
                    self.add('hlines' if own[1] else 'vlines', [place], [low], [high], rgb = 'paper', lw = 2.0, z = 3.0)
                    self.marks[-1].given['z'] = 5
                self.take(a)
        for up in (True, False):
            own = [(f, s) for f, s in zip(found, stats) if f[1] == up]
            # Boxes drawn into the violins are theirs
            for box in [m for m in self.marks if m.method == 'boxplot' and m.given['orient'] == ('v' if up else 'h')]:
                places = np.array(box.given['positions'])
                held = [int(np.abs(places - f[2]).argmin()) for f, _ in own]
                if own and len(places) == len(own) and all(abs(places[i] - f[2]) < 0.02 * box.given['width'] for i, (
                        f, _) in zip(held, own)):
                    self.marks.remove(box)
                    numbers = [box.given['stats'][i] for i in held]
                    own = [(f, v[:5]) for (f, _), v in zip(own, numbers)]
                    far = np.array([(f[2], u) for (f, _), v in zip(own, numbers) for u in (v[5:] or [[]])[0]])
                    if len(far):
                        x, y = far.T if up else far.T[::-1]
                        self.add('scatter', x, y, rgb = 'muted', s = 12.0, z = 4.0)
            if own:
                whole = all(s is not None for _, s in own)
                self.add('violinplot', positions = [f[2] for f, _ in own], orient = 'v' if up else 'h', shapes = [
                    (f[3], f[4]) for f, _ in own], rgb = [_rgb(f[0].get_facecolor()[0]) for f, _ in own],
                         key = 'colors', z = own[0][0][0].get_zorder(), **({'stats': [[float(v) for v in s] for _, s in
                                                                                      own]} if whole else {}))

    def brackets(self):
        """Brackets between two groups with a text over them, as people draw them from a line and a text."""
        for a in self.kept(mlines.Line2D):
            x, y = _xy(a)
            if not (all(self.in_data(a)) and len(x) == 4 and x[0] == x[1] != x[2] == x[3] and y[1] == y[2] and y[0] ==
                    y[3] != y[1]):
                continue
            near = [t for t in self.kept(mtext.Text) if t.get_text().strip() and all(self.in_data(t)) and abs(
                self.spot(t.get_position())[0] - (x[0] + x[2]) / 2) < 0.1 * abs(x[2] - x[0]) and -0.03 < self.over(
                'y', y[1], self.spot(t.get_position())[1]) < 0.08]
            self.take(a, *near[:1])
            self.add('bracket', *sorted((float(x[0]), float(x[2]))), _said(near[0].get_text()) if near else '', z = 9.0)

    # --- areas and lines ---
    def contours(self):
        for a in self.kept(ContourSet):
            self.take(a)
            self.held = True
            self.quiet |= {id(t) for t in getattr(a, 'labelTexts', [])}
            levels, paths = np.asarray(a.levels, dtype = float), a.get_paths()
            mapped = a.get_array() is not None and getattr(a, 'colors', None) is None
            say, scale, prefix = _scaled(a) if mapped else (None, None, '')
            if a.filled:
                values = np.asarray(a.cvalues, dtype = float)
                colors = a.to_rgba(values) if mapped else a.get_facecolor()
                if mapped:
                    self.valued(a, scale, prefix)
                for i, path in enumerate(paths):
                    if not len(path.vertices) or colors[i % len(colors)][3] == 0:
                        continue
                    x, y = self.loops([path], a.get_transform())
                    shade = _along(scale, float(say(values[i]))) if mapped else _rgb(colors[i % len(colors)])
                    self.add('fill', x, y, rgb = shade, alpha = 1.0, z = a.get_zorder())
                continue
            edges, by = a.get_edgecolor(), {}
            if mapped:
                self.valued(a, scale, prefix)
            for i, path in enumerate(paths):
                if len(path.vertices):
                    shade = _along(scale, float(say(levels[i])), True) if mapped else _rgb(edges[i % len(edges)])
                    by.setdefault(shade, []).append(path)
            for shade, own in by.items():
                x, y = self.loops(own, a.get_transform(), False)
                self.add('plot', x, y, rgb = shade, lw = 1.1, z = a.get_zorder())

    def valued(self, a, scale, prefix):
        """The scale of areas or lines colored by value, which the color bar takes from points, here none."""
        if a.colorbar is not None and self.scale is None:
            self.scale = {**scale, 'prefix': prefix}
            self.add('scatter', [], [], c = [], **_evenly(scale), z = 0.0)

    def loops(self, paths, transform, closed = True):
        """Outlines on matplotlib's page as x and y in data, with a NaN between them, curves as fine as the page shows
        them."""
        x, y = [], []
        if self.ax.name == 'polar':
            # Straight between its points in angle and distance, which the circle bends
            for path in paths:
                v = (transform - self.ax.transData).transform(path.vertices)
                v = v[:-1] if path.codes is not None and path.codes[-1] == path.CLOSEPOLY else v
                x += [*v[:, 0].tolist(), math.nan]
                y += [*v[:, 1].tolist(), math.nan]
            return np.array(x[:-1]), np.array(y[:-1])
        for path in paths:
            for loop in path.to_polygons(transform, closed_only = closed):
                u, v = self.ax.transData.inverted().transform(loop).T
                x += [*u.tolist(), math.nan]
                y += [*v.tolist(), math.nan]
        return self.at(x[:-1], 'x'), self.at(y[:-1], 'y')

    def areas(self):
        """Bands between two curves and other filled areas."""
        for a in self.kept((mcoll.PolyCollection, mcoll.PatchCollection)):
            inside = self.in_data(a)
            if isinstance(a, mcoll.PolyCollection) and a.get_array() is not None and len(a.get_offsets()) > 1:
                self.hexes(a)
                continue
            if inside != (True, True):
                continue
            self.take(a)
            faces, edges = a.get_facecolor(), a.get_edgecolor()
            mapped = a.get_array() is not None
            say, scale, prefix = _scaled(a) if mapped else (None, None, '')
            if mapped:
                self.valued(a, scale, prefix)
            band = self.bands(a) if len(faces) == 1 and not mapped else None
            if band and not any(up for up, *_ in band):
                x = np.concatenate([np.r_[v[1], math.nan] for v in band])[:-1]
                one, other = (np.concatenate([np.r_[v[i], math.nan] for v in band])[:-1] for i in (2, 3))
                lo, hi = (other, one) if np.nanmean(one) >= np.nanmean(other) else (one, other)
                flat = np.nanmax(lo) == np.nanmin(lo)
                rgb, alpha, label = _rgb(faces[0]), round(float(faces[0][3]), 2), self.named(a)
                keep = np.isfinite(x)
                # Pieces of one band join where they meet and are a call each where they do not
                for run, _ in _runs(np.where(keep, np.arange(len(x), dtype = float), math.nan), x):
                    i = run.astype(int)
                    self.add('fill_between', self.at(x[i], 'x'), self.at(hi[i], 'y'), *([] if flat and lo[i[0]] == 0 and
                                                                                       self.cells is None else [
                        self.at(lo[i], 'y')]), rgb = rgb, label = label, alpha = alpha, z = a.get_zorder())
                    label = None
                if len(edges) and _rgb(edges[0]) and edges[0][3] > alpha + 0.2:
                    # A density with an outline is a curve with a band under it
                    self.marks[-1].label = None
                    self.add('plot', self.at(x, 'x'), self.at(hi, 'y'), rgb = rgb, label = self.named(a),
                             z = a.get_zorder() + 0.1)
                continue
            by = {}
            for i, path in enumerate(a.get_paths()):
                if mapped:
                    shade, alpha = _along(scale, float(say(a.get_array()[i]))), 1.0
                elif len(faces):
                    shade, alpha = _rgb(faces[i % len(faces)]), round(float(faces[i % len(faces)][3]), 2)
                else:
                    shade, alpha = _rgb(edges[i % len(edges)]), None
                if shade is not None:
                    by.setdefault((shade, alpha), []).append(path)
            for i, ((shade, alpha), own) in enumerate(by.items()):
                x, y = self.loops(own, a.get_transform(), alpha is not None)
                if alpha and alpha > 0.5 and not mapped:
                    self.filled += [path.transformed(a.get_transform()) for path in own]
                self.add(*(('plot', x, y) if alpha is None else ('fill', x, y)), rgb = shade, z = a.get_zorder(),
                         label = None if i else self.named(a), **({} if alpha is None else {'alpha': alpha}))
                if alpha is not None and not mapped and len(edges) and edges[0][3] > alpha + 0.2 and not _gray(_rgb(
                        edges[0])):
                    # Along a density up the page, the curve without its base
                    for _, at, *sides in band or [(True, y, x)]:
                        for side in sides:
                            if np.ptp(side) > 0:
                                self.add('plot', self.at(side, 'x') if band else side, self.at(at, 'y') if band else at,
                                         rgb = shade, z = a.get_zorder() + 0.1)

    def hexes(self, a):
        """A map of counts in hexagons, each a cell in the shade of its count, a hairline apart as a heatmap's are. A
        cell that counts nothing stays the page's."""
        self.take(a)
        say, scale, prefix = _scaled(a)
        self.valued(a, scale, prefix)
        values, by = np.ma.filled(np.ma.asarray(a.get_array(), dtype = float), np.nan), {}
        for v, at in zip(values, np.asarray(a.get_offsets(), dtype = float)):
            if np.isfinite(v) and (v != 0 or values.min() < 0):
                t = (float(say(v)) - scale['vmin']) / ((scale['vmax'] - scale['vmin']) or 1.0)
                by.setdefault(round(min(max(t, 0.0), 1.0) * 24), []).append(at)
        cell = 0.94 * np.asarray(a.get_paths()[0].vertices, dtype = float)[:6]
        for t, own in sorted(by.items()):
            x, y = np.concatenate([np.r_[cell + at, [[math.nan] * 2]] for at in own])[:-1].T
            self.add('fill', self.at(x, 'x'), self.at(y, 'y'), rgb = _along(scale, scale['vmin'] + t / 24 * (
                scale['vmax'] - scale['vmin'])), alpha = 1.0, z = a.get_zorder())

    def patches(self):
        wedges = self.kept(mpatches.Wedge)
        if len(wedges) > 1 and len({tuple(w.center) for w in wedges}) == 1:
            self.take(*wedges, *self.kept(mtext.Text))
            self.lost.append('a pie chart')
            self.blank = True
            return
        for a in self.kept(mpatches.Patch):
            inside = self.in_data(a)
            if isinstance(a, mpatches.FancyArrowPatch):
                if a._posA_posB is not None and all(inside):
                    self.take(a)
                    # How far it stays off what it joins, such as a network's nodes, beyond matplotlib's 2 points
                    short = tuple(round(v * self.k, 1) for v in (a.shrinkA, a.shrinkB))
                    self.pointer(a, *a._posA_posB, **({'shrink': short} if max(short) > 2 * self.k else {}))
                continue
            self.take(a)
            face = None if not a.get_fill() else _rgb(a.get_facecolor())
            edge = _rgb(a.get_edgecolor()) if a.get_linewidth() else None
            alpha = round(float(a.get_facecolor()[3]), 2)
            if inside == (False, False) or face is None and edge is None:
                # Boxes drawn on the page around a plot are frames, which viscose does without
                continue
            if isinstance(a, mpatches.FancyArrow):
                v = a.get_xy()
                x0, y0, dx, dy = (getattr(a, k) for k in ('_x', '_y', '_dx', '_dy')) if hasattr(a, '_dx') else (
                    *v.min(axis = 0), *np.ptp(v, axis = 0))
                self.add('arrow', self.one(x0, 'x'), self.one(y0, 'y'), self.one(x0 + dx, 'x'), self.one(y0 + dy, 'y'),
                         rgb = face or edge, z = a.get_zorder())
                continue
            box = a.get_path().transformed(a.get_patch_transform()).get_extents() if inside != (True, True) else None
            if box is not None:
                axis, ends = ('x', (box.x0, box.x1)) if inside[0] else ('y', (box.y0, box.y1))
                self.add('axvspan' if axis == 'x' else 'axhspan', *(self.one(v, axis) for v in ends), rgb = face or
                         edge, alpha = alpha, label = self.named(a), z = -1.0)
                continue
            if isinstance(a, (mpatches.Rectangle, mpatches.FancyBboxPatch)) and not getattr(a, 'angle', 0):
                x0, y0, w, h = a.get_x(), a.get_y(), a.get_width(), a.get_height()
                if not w or not h:
                    continue
                (x0, x1), (y0, y1) = (self.at([u, u + v], axis) for u, v, axis in ((x0, w, 'x'), (y0, h, 'y')))
                # A filled one is an area, which a legend can name, and an open one a frame around a part of the plot
                if face is not None:
                    self.add('fill', np.array([x0, x1, x1, x0]), np.array([y0, y0, y1, y1]), rgb = face, alpha = alpha,
                             label = self.named(a), z = a.get_zorder())
                elif self.kinds['x'] is None and self.kinds['y'] is None:
                    self.add('rectangle', float(min(x0, x1)), float(min(y0, y1)), float(abs(x1 - x0)), float(abs(
                        y1 - y0)), 'none', rgb = edge, key = 'edge', lw = a.get_linewidth() * self.k, z = 5.0)
                continue
            x, y = self.loops([a.get_path()], a.get_transform(), face is not None)
            if face is None:
                self.add('plot', x, y, rgb = edge, label = self.named(a), z = a.get_zorder())
            else:
                self.add('fill', x, y, rgb = face, alpha = alpha, label = self.named(a), z = a.get_zorder())

    def pointer(self, a, start, end, **given):
        """An arrow from one point in data to another, with the heads and the bend of its style."""
        back, how = _heads(a)
        if back and 'shrink' in given:
            given['shrink'] = given['shrink'][::-1]
        (x0, y0), (x1, y1) = (end, start) if back else (start, end)
        self.add('arrow', self.one(x0, 'x'), self.one(y0, 'y'), self.one(x1, 'x'), self.one(y1, 'y'), rgb = _rgb(
            a.get_edgecolor()), z = a.get_zorder(), **how, **given)

    def sticks(self):
        """Collections of lines: sticks up or across the page, intervals around points, and anything else as lines."""
        for a in self.kept(mcoll.LineCollection):
            self.take(a)
            segs = [np.asarray(s, dtype = float) for s in a.get_segments() if len(s) > 1]
            if not segs:
                continue
            colors, label = a.get_edgecolor(), self.named(a)
            if a.get_array() is not None:
                say, scale, prefix = _scaled(a)
                self.valued(a, scale, prefix)
                rgb = [_along(scale, float(v), True) for v in np.ravel(say(a.get_array()))]
                segs, rgb = ([v for v, c in zip(own, rgb) if c is not None] for own in (segs, rgb))
            else:
                rgb = [_rgb(colors[i % len(colors)]) for i in range(len(segs))]
            dash = a.get_linestyle()[0][1]
            dash = None if not dash else '-.' if len(dash) > 2 else ':' if dash[0] < 1.5 * dash[1] else '--'
            lw, two = float(np.ravel(a.get_linewidth())[0]), all(len(s) == 2 for s in segs)
            given = {**({'dash': dash} if dash else {}), 'z': a.get_zorder(), 'label': label}
            inside = self.in_data(a)
            if inside != (True, True):
                # A rug, whose sticks are as high as a share of the axes
                to = a.get_transform() - self.ax.transData
                segs = [np.where(inside, s, to.transform(s)) for s in segs]
            for up, method in ((True, 'vlines'), (False, 'hlines')):
                i = 0 if up else 1
                if two and all(s[0][i] == s[1][i] for s in segs):
                    v = np.array([[s[0][i], s[0][1 - i], s[1][1 - i]] for s in segs]).T
                    across, along = 'xy' if up else 'yx'
                    for c in dict.fromkeys(rgb):
                        at, low, high = v[:, [u == c for u in rgb]]
                        self.add(method, self.at(at, across), self.at(low, along), self.at(high, along), rgb = c,
                                 lw = round(max(lw * self.k, 1.0), 2), **given)
                    break
            else:
                by = {}
                for s, c in zip(segs, rgb):
                    by.setdefault(c, []).append(s)
                # Lines beside each other, such as a network's, are thin, and the pieces of one line as wide as it is
                whole = all(np.array_equal(u[-1], v[0]) for u, v in zip(segs, segs[1:])) and (
                    len(segs) > 1 or self.ax.collections[0] is self.ax.collections[-1])
                if not whole:
                    given['under'] = True
                for c, own in by.items():
                    v = np.concatenate([np.r_[s, [[math.nan] * 2]] for s in own])[:-1]
                    self.add('plot', self.at(v[:, 0], 'x'), self.at(v[:, 1], 'y'), rgb = c, lw = self.wide(
                        lw if whole else min(lw, 1.0)), **given)

    def wide(self, lw):
        """A line's width in viscose, None for the palette's where it is about matplotlib's own."""
        return None if 1.2 <= lw <= 2.3 else round(lw * 1.5 * self.k, 2)

    # --- points ---
    def points(self):
        found = []
        for a in self.kept(mcoll.PathCollection):
            on = a.get_offset_transform().contains_branch_seperately(self.ax.transData)
            self.take(a)
            xy = np.ma.filled(np.ma.asarray(a.get_offsets(), dtype = float), np.nan)
            if tuple(on) != (True, True) or not len(xy):
                if len(xy):
                    self.lost.append('marks placed on the axes')
                continue
            n, faces, edges = len(xy), a.get_facecolor(), a.get_edgecolor()
            if a.get_array() is None and len(edges) and edges[:, 3].any() and all(_gray(c) and _tone(
                    c, self.dark) == 'paper' for c in map(_rgb, faces) if c):
                faces = np.array([[*self.open(c), 1.0] for c in map(_rgb, edges) if c])
            if (marker := _marker_of(a.get_paths()[0]) if len(a.get_paths()) == 1 else None) in ('|', '_'):
                for c in dict.fromkeys(map(_rgb, edges)):
                    own = [_rgb(edges[i % len(edges)]) == c for i in range(n)]
                    self.ticked(marker, *xy[own].T, np.sqrt(np.resize(a.get_sizes(), n)[own]), c, float(np.ravel(
                        a.get_linewidth())[0]), self.named(a), a.get_zorder())
                continue
            colors = faces if len(faces) and faces[:, 3].max() > 0 else edges
            if not len(colors) and a.get_array() is None:
                continue
            paths = a.get_paths()
            kinds = [_marker_of(p) for p in paths]
            sizes = np.resize(np.asarray(a.get_sizes(), dtype = float), n)
            # Classes numbered for a color map are categories, not a scale
            mapped = a.get_array() is not None
            if mapped and len(colors) == n:
                own, told = set(map(_rgb, colors)), [e['rgb'] for e in self.entries]
                cmap = a.get_cmap()
                mapped = not (len(own) < 24 and a.colorbar is None and (all(any(_same(c, e) for e in told) for c in own)
                                                                        or isinstance(cmap, mcolors.ListedColormap) and
                                                                        cmap.N < 24))
            found.append(dict(x = xy[:, 0], y = xy[:, 1], s = sizes, marker = [kinds[i % len(kinds)] for i in range(n)],
                              z = a.get_zorder(), label = self.named(a), a = a, rgb = None if mapped else [
                                  _rgb(c) for c in colors] if len(colors) == n else [_rgb(colors[0])] * n,
                              alpha = float(np.max(colors[:, 3])) if len(colors) else 1.0))
        out = []
        for p in found:
            # Strips of one color, which seaborn draws a collection per category of, are one call
            own = None if p['rgb'] is None else set(p['rgb'])
            mate = next((q for q in out if None not in (q['rgb'], own) and q['label'] == p['label'] and q['z'] == p['z']
                         and set(q['s']) == set(p['s']) and set(q['marker']) == set(p['marker']) and len(set(
                             p['s'])) == 1 and (own <= set(q['rgb']) or set(q['rgb']) <= own)), None)
            if mate is None:
                out.append(p)
                continue
            for k in 'xys':
                mate[k] = np.r_[mate[k], p[k]]
            mate['marker'] += p['marker']
            mate['rgb'] += p['rgb']
        alphas = {p['alpha'] for p in out}
        for p in out:
            self.scatter(p, len(alphas) > 1)

    def open(self, edge):
        """The color of a marker that only its outline shows, lighter where filled ones of the same stand beside it."""
        return tuple(round(0.5 + v / 2, 3) for v in edge) if edge in self.solid else edge

    def ticked(self, marker, x, y, size, rgb, lw, label, z):
        """Short sticks up or across the page, as matplotlib's markers '|' and '_' are, `size` points of its page long,
        such as the censored patients on a survival curve or the spikes of a raster."""
        # Longer across a line, which the palette draws about twice as wide
        size = np.asarray(size, dtype = float) * (1.5 if any(m.method in ('plot', 'step') for m in self.marks) else 1.0)
        reach = np.multiply.outer(size / 2 * self.ax.figure.dpi / 72, (0.0, 1.0) if marker == '|' else (1.0, 0.0))
        page = self.ax.transData.transform(np.column_stack([x, y]))
        low, high = (self.ax.transData.inverted().transform(page + way * reach).T for way in (-1, 1))
        i, given = (1, 'yx') if marker == '|' else (0, 'xy')
        self.add('vlines' if marker == '|' else 'hlines', self.at((y, x)[i], given[1]), self.at(low[i], given[0]),
                 self.at(high[i], given[0]), rgb = rgb, lw = round(max(lw * self.k, 1.0), 2), label = label, z = z)

    def scatter(self, p, faint):
        """One scatter, its points' colors, shapes, and sizes as the legend explains them."""
        x, y, given = self.at(p['x'], 'x'), self.at(p['y'], 'y'), {'z': p['z']}
        if faint and p['alpha'] < 1:
            given['alpha'] = round(p['alpha'], 2)
        marks, areas, hued = p['marker'], p['s'], False
        if p['rgb'] is None:
            say, scale, prefix = _scaled(p['a'])
            self.scale = {**scale, 'prefix': prefix}
            given.update(_evenly(scale), c = say(p['a'].get_array()))
        for head, entries in self.sections:
            shades = [e['rgb'] for e in entries]
            if len(set(shades)) > 1 and p['rgb'] is not None and len(set(p['rgb'])) > 1 and not hued:
                known = {c: next((e['label'] for e in entries if _same(e['rgb'], c)), None) for c in set(p['rgb'])}
                if all(known.values()):
                    levels = list(dict.fromkeys(e['label'] for e in entries if e['label'] in known.values()))
                    given.update(hue = [known[c] for c in p['rgb']], hue_order = levels, hue_label = head or None)
                    given['rgb'], given['key'], hued = [next(e['rgb'] for e in entries if e['label'] == k) for k in
                                                        levels], 'colors', True
                elif (values := self.numbered(entries)[0]) is not None and len(entries) > 2:
                    # Numbers, whose legend shows a few of: each point's from where its color lies between theirs
                    given['c'], hued = self.between(np.array(p['rgb']), np.array(shades), values), True
                    light = [_oklch(c)[0] for c in shades]
                    self.scale = dict(cmap = 'sequential' if light[-1] < light[0] else 'sequential_r', vmin = float(
                        given['c'].min()), vmax = float(given['c'].max()), prefix = '')
                    given['cmap'] = self.scale['cmap']
                    self.bar = head
            if len({e['marker'] for e in entries}) > 1 and len(set(marks)) > 1:
                known = {e['marker']: e['label'] for e in entries}
                if set(marks) <= set(known):
                    given.update(style = [known[m] for m in marks], markers = {known[m]: m for m in known},
                                 style_label = head or None)
            sizes = [e['size'] for e in entries]
            if None not in sizes and np.ptp(sizes) > 1 and np.ptp(areas) > 0:
                values, unit = self.numbered(entries)
                if values is not None and len(values) > 1:
                    self.sized = head = f'{head} ({unit})' if head and unit and unit not in head else head or unit
                    slope, start = np.polyfit(sizes, values, 1)
                    given.update(size = np.round(slope * areas + start, 6), size_label = head or None, sizes = (
                        round(float(areas.min() * self.k ** 2), 1), round(float(areas.max() * self.k ** 2), 1)))
                else:
                    known = {round(e['size'], 3): e['label'] for e in entries}
                    if {round(float(v), 3) for v in areas} <= set(known):
                        given.update(size = [known[round(float(v), 3)] for v in areas], size_label = head or None,
                                     sizes = {k: round(float(v * self.k ** 2), 1) for v, k in known.items()})
        explained = {'hue', 'style', 'size'} & set(given)
        if 'size' not in given and not (np.ptp(areas) < 1e-9 and abs(areas[0] - AREA) < 1e-6):
            sized = np.round(areas * self.k ** 2, 2)
            given['s'] = float(sized[0]) if np.ptp(sized) == 0 else sized
        if 'style' not in given and len(set(marks)) == 1 and marks[0] != 'o':
            given['marker'] = marks[0]
        if explained:
            self.hued = True
            given['legend'] = 'right' if self.own and len(self.sections) > 1 else False
        if p['rgb'] is not None and not hued:
            given['rgb'] = p['rgb'][0] if len(set(p['rgb'])) == 1 else p['rgb']
        self.add('scatter', x, y, label = None if explained else p['label'], **given)

    def numbered(self, entries):
        """The numbers that a legend's entries read as, or None, and the unit that all of them end on, such as %."""
        said = [e['label'].replace('−', '-').replace(',', '') for e in entries]
        unit = said[0].lstrip('+-.0123456789')
        try:
            return np.array([float(s.removesuffix(unit)) for s in said]), unit.strip()
        except ValueError:
            return None, ''

    def between(self, rgb, shades, values):
        """The values of colors that lie on the way through some whose values are known, or past their ends."""
        best, out = np.full(len(rgb), math.inf), np.zeros(len(rgb))
        for i, (a, b) in enumerate(zip(shades[:-1], shades[1:])):
            way = b - a
            t = ((rgb - a) @ way) / max(float(way @ way), 1e-12)
            t = np.clip(t, -1.0 if not i else 0.0, 2.0 if i == len(shades) - 2 else 1.0)
            off = ((rgb - a - t[:, None] * way) ** 2).sum(axis = 1)
            near = off < best
            best[near], out[near] = off[near], (values[i] + t * (values[i + 1] - values[i]))[near]
        return np.round(out, 6)

    # --- lines ---
    def lines(self):
        """Lines and points that plot draws, with the intervals that run through their points as error bars."""
        sticks = [s for s in self.intervals()]
        own = self.kept(mlines.Line2D)
        for a in own:
            if _marker_of(a.get_marker()) is None or a not in self.left or not all(self.in_data(a)):
                continue
            x, y = _xy(a)
            for up in (True, False):
                at, v = (x, y) if up else (y, x)
                found = []
                for s in sticks:
                    near = np.flatnonzero((np.abs(at - s[1]) <= 1e-9 * (1 + abs(s[1]))) & (s[2] <= v) & (v <= s[3]))
                    if s[0] == up and len(near) and s[5] is not a and s[4] in (_rgb(a.get_color()), None) and not any(
                            f[0] == near[0] for f in found):
                        found.append((near[0], *s))
                if len(found) > 0.5 * np.isfinite(v).sum():
                    self.take(*(f[6] for f in found))
                    i = np.array([f[0] for f in found])
                    lo, hi = (np.array([f[k] for f in found]) for k in (3, 4))
                    self.interval(up, at[i], v[i], lo, hi, _rgb(a.get_color()), a.get_zorder())
        for a in self.kept(mlines.Line2D):
            self.line(a)

    def line(self, a, label = None):
        self.take(a)
        inside, marker = self.in_data(a), _marker_of(a.get_marker())
        drawn = a.get_linestyle() not in ('None', 'none', '', ' ') and a.get_linewidth() > 0
        rgb, label, dash, z = _rgb(a.get_color()), label or self.named(a), _dash(a), a.get_zorder()
        if isinstance(a, mlines.AxLine):
            (x1, y1), two, slope = a.get_xy1(), a.get_xy2(), a.get_slope()
            self.add('axline', (x1, y1), rgb = rgb, label = label, z = -0.5, **({'slope': float(
                slope)} if two is None else {'xy2': tuple(two)}))
            return
        x, y = _xy(a)
        if not len(x) or not marker and not drawn or rgb is None and marker is None:
            return
        if inside == (False, False):
            # Placed on the axes or the page, such as the slants of a broken axis
            if marker:
                self.lost.append('marks placed on the axes')
                return
            x, y = self.ax.transData.inverted().transform(a.get_transform().transform(np.column_stack([x, y]))).T
        elif inside != (True, True) and marker and not drawn:
            # Points at a height of the axes, such as a rug
            x, y = self.ax.transData.inverted().transform(a.get_transform().transform(np.column_stack([x, y]))).T
        elif inside != (True, True):
            # A guide across the whole plot, or a part of it
            axis, v = ('x', x) if inside[0] else ('y', y)
            self.add('axvline' if axis == 'x' else 'axhline', self.one(v[0], axis), rgb = rgb, label = label, z = -0.5)
            return
        alpha = a.get_alpha()
        given = {'z': z, 'label': label, **({'alpha': round(float(alpha), 2)} if alpha is not None and alpha < 1 else
                                            {})}
        keep = ~(np.isinf(x) | np.isinf(y))
        x, y = x[keep], y[keep]
        if a.get_marker() == '+' and not drawn and any(
                b is not a and b.get_color() == a.get_color() and len(b.get_xdata()) > 2 and b.get_linestyle() not in (
                    'None', '', ' ') for b in self.ax.lines):
            # On a curve of their color, such as the censored patients of a survival curve
            marker = '|'
        if marker in ('|', '_'):
            self.ticked(marker, x, y, np.full(len(x), a.get_markersize()), _rgb(a.get_markeredgecolor()),
                        a.get_markeredgewidth(), None if drawn else label, z + 0.1)
            marker = None
            if not drawn:
                return
        # A guide within an area, such as a quartile across half a violin
        over = len(x) == 2 and any(path.contains_points(a.get_transform().transform(np.column_stack([
            0.9 * (x - x.mean()) + x.mean(), y]))).all() for path in self.filled)
        x, y = self.at(x, 'x'), self.at(y, 'y')
        if not drawn:
            area, face, edge = round((a.get_markersize() * self.k) ** 2, 2), _rgb(a.get_markerfacecolor()), _rgb(
                a.get_markeredgecolor())
            self.add('scatter', x, y, rgb = self.open(edge) if edge and (
                face is None or _tone(face, self.dark) == 'paper' and _gray(face)) else face, **given,
                     **({'marker': marker} if marker != 'o' else {}),
                     **({'s': area} if abs(a.get_markersize() - MARKER) > 0.01 else {}))
            return
        lw = self.wide(a.get_linewidth())
        # A dashed line between two points is a guide, such as the diagonal, as thin as one
        if len(x) == 2 and dash and (_gray(rgb) or label is None):
            rgb, lw = 'paper' if over else 'muted', 1.0
        style = {**({'dash': dash} if dash else {}), **({'lw': lw} if lw is not None else {})}
        how = a.get_drawstyle()
        if how.startswith('steps'):
            self.add('step', x, y, rgb = rgb, where = how.partition('-')[2] or 'pre', **given, **style)
            return
        size = round(1.17 * (a.get_markersize() * self.k) ** 2, 1) if abs(a.get_markersize() - MARKER) > 0.01 else None
        self.add('plot', x, y, rgb = rgb, **given, **style, **({'marker': marker} if marker else {}),
                 **({'ms': size} if marker and size else {}))

    # --- texts ---
    def edge(self, t, end):
        """Where a line from the middle of a text to a point in data leaves the text's box: the middle, in pixels, and
        how far on the page's points the edge is from it."""
        own = mtext.Text.get_window_extent(t)
        mid = np.array([(own.x0 + own.x1) / 2, (own.y0 + own.y1) / 2])
        way = np.abs(self.ax.transData.transform(end) - mid) + 1e-9
        return mid, float(min(own.width / way[0], own.height / way[1], 1.0) / 2 * math.hypot(*way) * 72 / (
            self.ax.figure.dpi) * self.k)

    def texts(self):
        found = [t for t in self.kept(mtext.Text) if t.get_text().strip()]
        for t in self.kept(mtext.Annotation):
            if t not in found and t.arrow_patch is not None and t.arrow_patch._posA_posB is not None:
                # An arrow without a text, from where the text would stand, on the page as drawn
                self.pointer(t.arrow_patch, *self.ax.transData.inverted().transform(t.arrow_patch._posA_posB))
                self.marks[-1].given['z'] = 6
        self.take(*self.kept(mtext.Text))
        spots = [(np.asarray(m.args[0]), np.asarray(m.args[1])) for m in self.marks if m.method == 'scatter' and len(
            m.args[0]) and not any(k in self.kinds.values() for k in ('date', 'period'))]
        spots = np.concatenate([np.stack([np.asarray(v, dtype = float) for v in p], 1) for p in spots]) if spots else (
            None)
        # How wide each of them is, in points of matplotlib's page, and its color
        grounds = [(math.sqrt(size) / self.k, c) for m in self.marks if m.method == 'scatter' and len(m.args[0]) for
                   size, c in zip(np.broadcast_to(m.given.get('s', (MARKER * self.k) ** 2), len(m.args[0])).tolist(), (
                       m.rgb if isinstance(m.rgb, list) and len(m.rgb) == len(m.args[0]) else [m.rgb] * len(
                           m.args[0])))]
        size0 = self.ax.xaxis.label.get_fontsize()
        beside, named = [], []
        for t in found:
            s, inside, box = _said(t.get_text()), self.in_data(t), t.get_window_extent()
            arrow, place = isinstance(t, mtext.Annotation) and t.arrow_patch is not None, t.get_position()
            given = {'ha': t.get_ha(), 'va': {'center_baseline': 'center'}.get(t.get_va(), t.get_va()), 'z': 20.0,
                     'rgb': (0.5, 0.5, 0.5) if id(t) in self.quiet else _rgb(t.get_color())}
            turn = float(t.get_rotation())
            if turn:
                given['rotation'] = turn
                # matplotlib aligns the box around a turned text, viscose the text itself along its line
                if t.get_rotation_mode() != 'anchor' and turn % 90 == 0 and turn % 180:
                    up = turn == 90
                    given['ha'] = {'bottom': 'left' if up else 'right', 'baseline': 'left' if up else 'right',
                                   'top': 'right' if up else 'left'}.get(t.get_va(), 'center')
                    given['va'] = {'left': 'top' if up else 'bottom', 'right': 'bottom' if up else 'top'}.get(
                        t.get_ha(), 'center')
                elif t.get_rotation_mode() != 'anchor':
                    place = t.get_transform().inverted().transform(((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2))
                    given.update(ha = 'center', va = 'center')
            if t.get_fontweight() in ('bold', 'heavy', 'black') or isinstance(t.get_fontweight(), int) and (
                    t.get_fontweight() > 600):
                given['bold'] = True
            if t.get_bbox_patch() is not None:
                # A box around a text keeps it readable over the marks, as a halo does
                given['halo'] = 2.6
            if abs(t.get_fontsize() - size0) > 0.15 * size0:
                given['size'] = round(t.get_fontsize() * self.k, 1)
            left, top = self.ax.transAxes.inverted().transform((box.x0, box.y1))
            if len(s.strip('()')) == 1 and s.strip('()').isalpha() and left < 0.02 and top > 0.95 and not arrow:
                self.letter = s.strip('()')
                continue
            if isinstance(t, mtext.Annotation) and t.xycoords == 'data' and np.isfinite(self.spot(t.xy)).all():
                # In points from what it is about, of matplotlib's page and of this one
                end = self.spot(t.xy)
                x, y = t.get_transform().transform(self.spot(t.get_position()))
                off = (np.array([x, y]) - self.ax.transData.transform(end)) * 72 / self.ax.figure.dpi * self.k
                xy = self.one(end[0], 'x'), self.one(end[1], 'y')
                if np.hypot(*off) < 70 * self.k:
                    size = given.pop('size', None)
                    note = self.add('annotate', s, xy, offset = tuple(np.round(off, 1).tolist()), **given, **(
                        {'pin': True} if arrow else {}), **({'size': size} if size else {}))
                    if not arrow and not turn and np.hypot(*off) < 15 * self.k and spots is not None and (
                            np.abs(spots - xy).max(axis = 1) <= 1e-9 * np.abs(xy).max()).any():
                        named.append(note)
                    continue
                if arrow:
                    u, v = self.ax.transData.inverted().transform((x, y))
                    mid, room = self.edge(t, end)
                    self.pointer(t.arrow_patch, self.ax.transData.inverted().transform(mid), end, shrink = (
                        round(room + 3.0, 1), 4.0))
                    self.marks[-1].given['z'] = 6
                    self.add('text', self.one(u, 'x'), self.one(v, 'y'), s, **{'halo': 2.6, **given})
                    continue
                inside = (True, True)
                place = self.ax.transData.inverted().transform((x, y))
            if inside == (True, True):
                x, y = self.spot(place)
                xy = self.one(x, 'x'), self.one(y, 'y')
                for m in [m for m in self.marks if m.method == 'arrow' and 'shrink' not in m.given and {
                        t.get_ha(), t.get_va()} == {'center'}]:
                    # One drawn from a text's middle, as adjustText does, starts at the text's edge
                    hit = np.isclose((m.args[:2], m.args[2:]), np.array(xy, dtype = float)).all(axis = 1)
                    if hit.any() and not any(k in self.kinds.values() for k in ('date', 'period')):
                        end = m.args[2:] if hit[0] else m.args[:2]
                        ends = [round(self.edge(t, end)[1] + 3.0, 1), 4.0]
                        m.given['shrink'] = tuple(ends if hit[0] else ends[::-1])
                        if np.hypot(*np.diff(self.ax.transData.transform((xy, end)), axis = 0)[0]) * 72 / (
                                self.ax.figure.dpi) * self.k < sum(ends) + 4.0:
                            self.marks.remove(m)
                if spots is not None and not given.get('rotation'):
                    px = self.ax.transData.transform(spots) if self.cells is None else spots * math.nan
                    far = np.hypot(*(px - self.ax.transData.transform((float(x), float(y)))).T) * 72 / (
                        self.ax.figure.dpi)
                    if np.isfinite(far).any() and np.nanmin(far) < 9.0:
                        i = int(np.nanargmin(far))
                        if far[i] < 2.0 and t.get_ha() == 'center' and grounds[i][0] > 0.9 * t.get_fontsize():
                            # Written on a point, such as a network's node
                            self.add('text', *xy, s, **given)
                            self.marks[-1].ground = grounds[i][1]
                            continue
                        beside.append((self.add('annotate', s, tuple(spots[i].tolist()), **given), far[i], xy, int(
                            (far < 9.0).sum()), np.array([x, y]) - spots[i]))
                        continue
                self.add('text', *xy, s, **given)
            elif inside == (False, False):
                x, y = self.ax.transAxes.inverted().transform(t.get_transform().transform(place))
                self.add('text', round(float(x), 4), round(float(y), 4), s, axes_fraction = True, **given)
        # Texts that each lie elsewhere beside the nearest point name many of them, such as a cluster, and stay there
        apart = np.ptp([way for *_, way in beside], axis = 0) if len(beside) > 1 else np.full(2, math.inf)
        spans = [abs(b - a) for a, b in (self.ax.get_xlim(), self.ax.get_ylim())]
        if (apart > 1e-3 * np.array(spans)).any():
            off = sum(far > 0.5 for _, far, *_ in beside) > len(beside) / 2
            for m, far, xy, near, _ in beside:
                if off and (near > 3 or len(beside) > 1):
                    m.method, m.args = 'text', (*xy, m.args[0])
                    m.given['halo'] = 2.6
        # Names of points, each on the free spot nearest its own, where there are several or they lie off the points
        named = named if len(named) > 1 else []
        for m in named + [m for m, far, *_ in beside if m.method == 'annotate' and (
                m.given['ha'] != 'center' or far > 2.0)]:
            m.given.update(spread = 'free')
            for k in ('ha', 'va', 'offset'):
                m.given.pop(k, None)
            # Which brings a line of its own in place of one drawn to where the name stood, as adjustText draws it
            self.marks = [v for v in self.marks if v.method != 'arrow' or not np.isclose(
                (v.args[:2], v.args[2:]), m.args[1]).all(axis = 1).any()]

    # --- the axis ---
    def ticks(self, axis):
        """An axis' ticks within its limits and what is written at them, as (positions, texts)."""
        own, lim = getattr(self.ax, axis + 'axis'), sorted(getattr(self.ax, f'get_{axis}lim')())
        room = 1e-6 * (lim[1] - lim[0])
        found = [(t.get_loc(), _said(t.label1.get_text() or t.label2.get_text())) for t in own.get_major_ticks(len(
            own.get_majorticklocs()))] if len(own.get_majorticklocs()) else []
        found = [(float(v), s) for v, s in found if lim[0] - room <= v <= lim[1] + room]
        return np.array([v for v, _ in found]), [s for _, s in found]

    def worded(self, axis):
        """Whether an axis names categories rather than numbers."""
        _, said = self.ticks(axis)
        return self.kinds[axis] is None and any(s and not s.replace('−', '').replace('.', '').replace(
            ',', '').isdigit() and not s.startswith('$') for s in said)

    def grouped(self, m):
        """What the groups of boxes or violins are called, by the category each stands at and what the legend says of
        its color, or None on an axis of numbers."""
        axis, places = 'x' if m.given['orient'] == 'v' else 'y', np.array(m.given['positions'])
        if not self.worded(axis):
            return None
        at, said = self.ticks(axis)
        near = np.abs(places[:, None] - at).argmin(axis = 1)
        levels = [next((e['label'] for e in self.entries if rgb and _same(e['rgb'], rgb)), '') for rgb in m.rgb]
        # A level that is the category itself, as color by category gives, says nothing more
        lone = len(set(near)) == len(near)
        return [said[i] if lone or level in ('', said[i]) else f'{said[i]}, {level}' for i, level in zip(near, levels)]

    def hidden(self, axis):
        own = getattr(self.ax, axis + 'axis')
        if not own.get_visible():
            return True
        own = own.get_major_ticks(1)
        return bool(own) and not (own[0].label1.get_visible() or own[0].label2.get_visible())


def _shades(colors, pal, dark):
    """Names of the palette's shades for a figure's colors, in the order in which they come. Two hues each go to the
    palette's hue nearest to them, with shades from dark to light, and more take its shades in turn, those that stand
    apart first. Grays become the palette's text colors where the figure has others, and its first shades where not."""
    colors = list(dict.fromkeys(colors))
    vivid, out = [c for c in colors if not _gray(c)], {c: _tone(c, dark) for c in colors if _gray(c)}
    # seaborn fills bars and boxes with a grayer version of the color that its lines and points have
    twins = {}
    for i, c in enumerate(vivid):
        h, light, s = colorsys.rgb_to_hls(*c)
        for other in vivid[:i]:
            hue, level, strong = colorsys.rgb_to_hls(*other)
            if abs(math.remainder(h - hue, 1.0)) < 0.012 and abs(light - level) < 0.012 and 0.7 < s / strong < 1.43:
                twins[c] = twins.get(other, other)
                break
    vivid = [c for c in vivid if c not in twins]
    hues = np.array([_oklch(c)[2] for c in vivid]) % (2 * math.pi)
    turn = np.sort(hues)
    gaps = np.diff(np.r_[turn, turn[:1] + 2 * math.pi])
    cuts = np.argsort(-gaps, kind = 'stable')[:2]
    # One hue, or two with room between them
    groups = []
    if len(vivid) == 1 or len(vivid) and gaps[cuts[0]] > math.radians(300):
        groups = [vivid]
    elif len(vivid) == 2 or len(vivid) and 2 * math.pi - gaps[cuts].sum() < math.radians(60):
        start = turn[(cuts.min() + 1) % len(turn)]
        arc = (turn[cuts.max()] - start) % (2 * math.pi)
        inside = (hues - start) % (2 * math.pi) <= arc + 1e-9
        groups = [[c for c, k in zip(vivid, inside) if k], [c for c, k in zip(vivid, inside) if not k]]
    if groups and all(groups):
        main = [_oklch(pal.color(k))[2] for k in ('a1', 'b1')]
        off = lambda group, hue: abs(math.remainder(_oklch(group[0])[2] - hue, 2 * math.pi))
        if len(groups) == 2 and off(groups[0], main[1]) + off(groups[1], main[0]) < off(groups[0], main[0]) + off(
                groups[1], main[1]):
            groups = groups[::-1]
        for hue, group in zip('ab', groups):
            steps = {1: ['1'], 2: ['1', '2'], 3: ['0', '1', '2']}.get(len(group)) or [
                f'{round(3.0 * i / (len(group) - 1), 2):g}' for i in range(len(group))]
            out.update(zip(sorted(group, key = lambda c: _oklch(c)[0]), (hue + v for v in steps)))
    else:
        rest = vivid or [c for c in colors if out[c] != 'paper']
        pale = [c for c in rest if not vivid and _pale(c, dark)]
        if len(pale) == 1 < len(rest):
            # One light gray beside darker ones is what these stand out from
            out[pale[0]] = 'a3'
            rest.remove(pale[0])
        out.update({c: ORDER[i % len(ORDER)] for i, c in enumerate(rest)})
    return {**out, **{c: out[o] for c, o in twins.items()}}


def _mapped(colors):
    """Whether colors follow each other along one of matplotlib's color maps, as categories' colors do not, which can
    get lighter one after the other too."""
    for name in mpl.colormaps:
        cmap = mpl.colormaps[name]
        if cmap.N < 200:
            continue
        off = np.abs(cmap(np.linspace(0, 1, cmap.N))[None, :, :3] - np.array(colors)[:, None]).max(axis = 2)
        if off.min(axis = 1).max() < 0.006 and len({*np.sign(np.diff(off.argmin(axis = 1))).tolist()}) == 1:
            return True
    return False


def _regions(axes):
    """The part of the page that each axes' cells take, as (left, top, right, bottom) in fractions of it, or None where
    they were placed by hand. A grid within a cell that holds one plot and its color bar is that plot's cell."""
    chains = {}
    for ax in axes:
        spec, chain = ax.get_subplotspec(), []
        while spec is not None:
            chain.append(spec)
            spec = getattr(spec.get_gridspec(), '_subplot_spec', None)
        chains[ax] = chain[::-1]
    if not all(chains.values()):
        return None
    # Two grids on one figure may overlap, so that only their places tell where things are
    grids = {(ax.get_figure(root = False), id(chain[0].get_gridspec())) for ax, chain in chains.items()}
    if len(grids) > len({own for own, _ in grids}):
        return None
    held = {}
    for chain in chains.values():
        for spec in chain:
            held[id(spec.get_gridspec())] = held.get(id(spec.get_gridspec()), 0) + 1
    out = {}
    for ax, chain in chains.items():
        box = ax.get_figure(root = False).bbox.transformed(ax.get_figure(root = True).transFigure.inverted())
        x0, y0, x1, y1 = box.x0, 1 - box.y1, box.x1, 1 - box.y0
        for i, spec in enumerate(chain):
            grid = spec.get_gridspec()
            if i and held[id(grid)] < 2:
                break
            xs, ys = (np.r_[0.0, np.cumsum(v)] / np.sum(v) for v in (grid.get_width_ratios(),
                                                                     grid.get_height_ratios()))
            x0, x1 = (x0 + xs[j] * (x1 - x0) for j in (spec.colspan.start, spec.colspan.stop))
            y0, y1 = (y0 + ys[j] * (y1 - y0) for j in (spec.rowspan.start, spec.rowspan.stop))
        out[ax] = tuple(round(float(v), 5) for v in (x0, y0, x1, y1))
    return out


def _tree_of(panel, n, flip):
    """The linkage that a dendrogram's lines show, over the rows or columns as they stand."""
    segs = [np.asarray(s, dtype = float) for a in panel.ax.collections if isinstance(a, mcoll.LineCollection) for s in
            a.get_segments()]
    if len(segs) != n - 1 or any(len(s) != 4 for s in segs):
        return None
    up = all(s[0][0] == s[1][0] for s in segs)
    links = sorted((([*(s[:, 0] if up else s[:, 1])], [*(s[:, 1] if up else s[:, 0])]) for s in segs), key = lambda v:
                   max(v[1]))
    tops, rows = {}, []
    for x, y in links:
        ends = []
        for i in (0, 3):
            if y[i] == 0:
                place = round((x[i] - 5) / 10)
                ends.append((n - 1 - place if flip else place, 1))
            else:
                ends.append(next((v for (u, h), v in tops.items() if abs(u - x[i]) < 1e-6 and abs(h - y[i]) < (
                    1e-9 * abs(h))), None))
        if None in ends:
            return None
        rows.append([ends[0][0], ends[1][0], float(y[1]), ends[0][1] + ends[1][1]])
        tops[(x[0] + x[3]) / 2, y[1]] = n + len(rows) - 1, ends[0][1] + ends[1][1]
    return rows


class Reader:
    """A matplotlib figure as the panels of a viscose one."""
    def __init__(self, source, palette, size, colors):
        self.source, self.pal, self.lost, self.mapped = source, get_palette(palette), [], set()
        # Positions, limits, and tick labels as the figure shows them
        source.canvas.draw()
        self.dark = _oklch(_rgb(source.get_facecolor()) or (1.0, 1.0, 1.0))[0] < 0.5
        plain = [ax for ax in source.axes if ax.get_visible() and not hasattr(ax, '_colorbar')]
        sizes = [t.get_fontsize() for ax in plain for t in ax.get_xticklabels()[:1]] or [10.0]
        wide, tall = source.get_size_inches()
        # As much larger as the palette's type is than matplotlib's, so that plots keep their room beside it
        self.k = max(self.pal.tick_size / float(np.median(sizes)), 1.0) * 1.15 if size is None else size[0] / wide
        self.size = (wide * self.k, tall * self.k) if size is None else size
        self.groups, inner = [], {}
        for ax in plain:
            box = ax.get_position()
            home = next((g for g in self.groups if ax in g[0]._twinned_axes.get_siblings(g[0]) or (
                g[0].get_position().bounds == box.bounds and any(s.joined(ax, g[0]) for s in (
                    ax.get_shared_x_axes(), ax.get_shared_y_axes())))), None)
            around = next((o for o in plain if o is not ax and ax.get_subplotspec() is None and self.within(
                box, o.get_position())), None)
            if home is not None:
                home.append(ax)
            elif around is not None:
                inner.setdefault(around, []).append(ax)
            else:
                self.groups.append([ax])
        shared = [_sections(v) for v in source.legends]
        self.shared = [v for own in shared for v in own]
        self.panels, self.twins, self.insets = [], {}, []
        for group in self.groups:
            own = [p for p in (self.panel(ax) for ax in group) if p is not None]
            full = [p for p in own if p.marks] or own[:1]
            if not full:
                continue
            first = full[0]
            if len(full) > 1:
                # A second y axis is a plot of its own under the first, on the same x
                self.twins[full[1]] = first
                full[1].names['x'] = full[1].names['x'] or first.names['x']
            elif not first.ax.axison:
                # seaborn draws the histograms of a pair plot on a hidden axes over the one that has the ticks
                first.base = next((p for p in own if p is not first and p.ax.axison), None)
            self.panels += full[:2]
            first.lost += ['a third axis beside the first two'] * (len(full) > 2)
            for p in own:
                if p not in full[:2]:
                    first.names = {axis: s or p.names[axis] for axis, s in first.names.items()}
                for child in [*p.ax.child_axes, *inner.get(p.ax, [])]:
                    if not isinstance(child, mpl.axes.Axes) or type(child).__name__ == 'SecondaryAxis':
                        p.lost.append('a second scale along one axis')
                    elif not hasattr(child, '_colorbar') and child.get_visible():
                        self.insets.append((p, child))
        # A color bar stands beside one plot, at the end of the top row where it serves several
        self.bars = {}
        for c in (c for c in source.axes if hasattr(c, '_colorbar')):
            served = (getattr(c, '_colorbar_info', None) or {}).get('parents', [])
            own = [p.ax for p in self.panels if p.ax in served and p.scale]
            own = max(own, key = lambda ax: (round(ax.get_position().y1, 2), ax.get_position().x1)) if own else getattr(
                c._colorbar.mappable, 'axes', None) or next(iter(served), None)
            self.bars.setdefault(own, c)
        self.names = self.shaded(colors)

    def within(self, box, other):
        return (other.x0 - 1e-3 <= box.x0 and box.x1 <= other.x1 + 1e-3 and other.y0 - 1e-3 <= box.y0 and box.y1 <=
                other.y1 + 1e-3 and box.width * box.height < 0.6 * other.width * other.height)

    def panel(self, ax):
        """What one axes shows, or None for one that shows nothing."""
        if not hasattr(ax, '_left_title') or hasattr(ax, 'get_zlim'):
            self.lost.append((ax, ['a plot in three dimensions' if hasattr(ax, 'get_zlim') else 'an unknown plot']))
            return None
        out = Panel(ax, self.k, self.shared, self.dark)
        empty = not out.marks and (out.blank or not ax.axison and not ax.get_title())
        if empty and out.lost:
            self.lost.append((ax, out.lost))
        return None if empty else out

    def shaded(self, colors):
        """Every color of the figure with what it becomes, those of data first, in the order in which legends list
        them."""
        told = [e for p in self.panels for e in p.entries] + [e for _, v in self.shared for e in v]
        # A legend of one kind lists categories, and one of several what was drawn, whose first two stand out most
        seen = [e['rgb'] for e in told] if len({e['kind'] for e in told}) == 1 else []
        other, plots = [], []
        for p in self.panels:
            plots.append([e['rgb'] for e in p.entries])
            for m in p.marks:
                own = m.rgb if isinstance(m.rgb, list) else [m.rgb]
                if m.method in ('text', 'annotate', 'axhline', 'axvline', 'arrow', 'errorbar'):
                    other += own
                else:
                    seen += own
                    plots[-1] += own
            other += [_rgb(t.get_color()) for axis in 'xy' for t in getattr(p.ax, f'get_{axis}ticklabels')()]
        known = lambda found: [c for c in found if isinstance(c, tuple)]
        # Colors of text alone take a shade where there is one left, and none from the data
        if colors == 'keep':
            return {c: '#%02X%02X%02X' % tuple(round(255 * v) for v in c) for c in known(seen + other)}
        given, ramps = {_rgb(k): v for k, v in (colors or {}).items()}, {}
        self.mapped = {*given}
        for plot in [*plots, seen]:
            # Shades taken from a color map one after the other run through one hue, or from one to the other
            own = [c for c in dict.fromkeys(known(plot)) if c not in given]
            light = np.array([_oklch(c)[0] for c in own])
            steps = np.diff(light)
            turns = np.flatnonzero(np.diff(np.sign(steps[np.abs(steps) > 1e-3])))
            if len(own) > 3 and np.ptp(light) > 0.25 and not len(turns) and np.abs(steps).max() < 0.6 * np.ptp(
                    light) and (len(own) > 5 or _mapped(own)):
                ramps.update({c: f'a{round(3.0 * v, 2):g}' for c, v in zip(own, (light - light.min()) / np.ptp(light))})
            elif len(own) > 6 and len(turns) == 1 and 1 < np.argmax(light) < len(light) - 2 and min(
                    np.ptp(light[:np.argmax(light) + 1]), np.ptp(light[np.argmax(light):])) > 0.15:
                ramps.update({c: f'{"a" if v > 0 else "b"}{round(3.0 - 3.0 * abs(v), 2):g}' for c, v in zip(
                    own, np.linspace(-1, 1, len(own)))})
        given = {**ramps, **given}
        left = [c for c in known(seen) if c not in given] or [c for c in known(other) if c not in given]
        return {**_shades(left + [c for c in known(other) if not _gray(c)], self.pal, self.dark), **given}

    def shade(self, c, data = False):
        """The palette's name for a color of the figure. What it sets in light gray among its data lies back, behind
        what it is about, as the palette's palest shade does."""
        if c is None or isinstance(c, str):
            return c or 'a1'
        name = self.names.get(c) or _tone(c, self.dark)
        return 'a3' if data and name == 'muted' and c not in self.mapped and _pale(c, self.dark) else name

    def draw(self):
        fig = self.clustered()
        if fig is None:
            fig = Figure(*self.size, self.pal)
            self.place(fig)
            for p, v in zip(self.panels, fig.axes):
                self.fill(fig, v, p)
            for p, child in self.insets:
                self.inset(fig.axes[self.panels.index(p)] if p in self.panels else None, p, child)
            rest = [v for p, v in zip(self.panels, fig.axes) if not p.own]
            if self.shared and rest:
                # One legend for the page would take the place of those that plots have of their own
                fig.legend('right', **({} if len(rest) == len(self.panels) else {'of': rest}), **self.headed(
                    self.shared, self.looks))
            elif self.shared:
                self.lost.append((self.panels[0].ax, ["the figure's legend beside those of its plots"]))
        self.head(fig)
        for p in self.panels:
            if p.lost:
                self.lost.append((p.ax, p.lost))
        return fig

    def place(self, fig):
        """The panels' axes, on a grid wherever matplotlib's were on one."""
        regions = _regions([p.ax for p in self.panels])
        if regions is None and len(self.panels) > 1 + len(self.twins):
            for p in self.panels:
                x, y, w, h = p.ax.get_position().bounds
                half = (h * 0.44 if p in self.twins or p in self.twins.values() else h)
                fig.add_axes((x, y + (h - half if p in self.twins.values() else 0.0), w, half))
            return
        boxes = [(0.0, 0.0, 1.0, 1.0) if regions is None else regions[p.ax] for p in self.panels]
        for i, p in enumerate(self.panels):
            if p in self.twins or p in self.twins.values():
                x0, y0, x1, y1 = boxes[i]
                mid = round((y0 + y1) / 2, 5)
                boxes[i] = (x0, mid, x1, y1) if p in self.twins else (x0, y0, x1, mid)
        xs, ys = (sorted({v for b in boxes for v in (b[i], b[i + 2])}) for i in (0, 1))
        rows, cols = len(ys) - 1, len(xs) - 1
        ratio = lambda v: [round(float(u), 3) for u in np.diff(v) / np.diff(v).min()]
        given = dict(width_ratios = ratio(xs), height_ratios = ratio(ys))
        for p, (x0, y0, x1, y1) in zip(self.panels, boxes):
            first = ys.index(y0) * cols + xs.index(x0) + 1
            last = (ys.index(y1) - 1) * cols + xs.index(x1)
            share = {}
            for axis in 'xy':
                joined = getattr(p.ax, f'get_shared_{axis}_axes')().joined
                mate = next((q for q, v in zip(self.panels, fig.axes) if q.cells is None and p.cells is None and joined(
                    p.ax, q.ax) and not (axis == 'y' and q is self.twins.get(p))), None)
                if mate is not None:
                    share['share' + axis] = fig.axes[self.panels.index(mate)]
            fig.add_subplot(rows, cols, first if first == last else (first, last), **share, **given)
            given = {}

    def fill(self, fig, v, p):
        """One panel: its scales, marks, ticks, limits, names, legend, and color bar."""
        ax = p.ax
        if ax.name == 'polar':
            way = ax.get_theta_direction()
            # matplotlib's lines there run straight across the page, unlike its bars and spans
            v.set_polar(top = round(float((math.pi / 2 - ax.get_theta_offset()) * way), 6), clockwise = bool(way < 0),
                        straight = True if any(m.method in ('plot', 'fill', 'fill_between') for m in p.marks) else None)
        for axis in 'xy':
            scale = getattr(ax, f'get_{axis}scale')()
            if scale == 'log':
                getattr(v, f'set_{axis}scale')('log')
            elif scale in ('symlog', 'asinh'):
                how = getattr(ax, axis + 'axis').get_transform()
                width = getattr(how, 'linthresh', None) or how.linear_width
                getattr(v, f'set_{axis}scale')('asinh', width = float(width))
            elif scale != 'linear':
                p.lost.append(f'a {scale} scale, drawn as a linear one')
        self.legend(v, p)
        if any(m.method in ('fill', 'fill_between') and m.given.get('alpha', 0.0) > 0.9 for m in p.marks):
            # A guide shows over an area that hides what lies under it
            for m in p.marks:
                if m.method in ('axhline', 'axvline', 'axline'):
                    m.given['z'] = 2.5
        for m in sorted(p.marks, key = lambda m: m.z):
            self.mark(v, m, p)
        if p.hued and p.own and len(p.sections) == 1:
            # Sizes that count something are listed at round steps of their own, under the same heading
            v.legend('right', **(self.headed(p.sections) if p.sized is None else {'entries': {
                p.sized: 'heading', **dict.fromkeys(s for s, _, kind, *_ in v.legend_items if kind != 'header')}} if
                p.sized else {}))
        for axis in 'xy':
            self.axis(v, p.base or p, axis)
        if p.base is not None:
            # Its height counts something else than the axis beside it
            v.set_yticks([])
        elif not ax.axison:
            v.off()
        aspect, box = ax.get_aspect(), ax.get_box_aspect()
        if not p.picture and ax.name != 'polar' and (aspect != 'auto' or box is not None):
            if box is not None:
                wide, tall = (abs(np.diff(warp(np.array(lim)))[0]) for lim, (warp, _) in (
                    (v.get_xlim(), v._xwarp), (v.get_ylim(), v._ywarp)))
                aspect = box * wide / tall
            elif p.cells is not None:
                # In cells, which count as one each way, however long they are
                aspect *= abs(np.diff(p.cells['y']).mean() / np.diff(p.cells['x']).mean())
            v.set_aspect(float(f'{aspect:.6g}'))
        title = _said(next((t.get_text() for t in (ax.title, ax._left_title, ax._right_title) if t.get_text()), ''))
        # A part of the figure with a title of its own gives it to its first plot
        part = ax.get_figure(root = False)
        if not title and part is not self.source and part._suptitle is not None and p is next(
                q for q in self.panels if q.ax.get_figure(root = False) is part):
            title = _said(part._suptitle.get_text())
        lone = len(self.panels) == 1 and not (self.source._suptitle and self.source._suptitle.get_text())
        letter = title.strip('().') if len(title.strip('().')) == 1 and title.strip('().').isalpha() else p.letter
        if letter and len(self.panels) > 1 and v._cell:
            fig.panel(v, '' if title.strip('().') == letter else title, letter = letter)
        elif title and lone:
            fig.suptitle(*title.split('\n', 1))
        elif title:
            v.set_title(title)
        bar = self.bars.get(ax)
        if bar is not None and not p.scale:
            p.lost.append('a color bar')
        if p.scale and (bar is not None or p.bar is not None):
            said = p.bar if bar is None else bar.get_ylabel() or bar.get_xlabel() or bar.get_title()
            v.colorbar((p.scale['prefix'] + _said(said or '')).strip())

    def mark(self, v, m, p):
        given = {k: u for k, u in m.given.items() if u is not None}
        if given.pop('under', None):
            # A network's edges lie under its nodes
            given['z'] = 2
        if m.method in ('boxplot', 'violinplot'):
            given['labels'] = p.grouped(m)
        if m.label is not None:
            given['label'] = m.label
        quiet = m.method in ('text', 'annotate', 'axhline', 'axvline', 'arrow', 'errorbar', 'axline')
        if isinstance(m.rgb, list):
            given[m.key] = [self.shade(c, not quiet) for c in m.rgb]
            if m.key == 'colors' and len(set(given[m.key])) == 1 and m.method != 'scatter':
                given[m.key] = given[m.key][:1]
        elif m.key == 'edge':
            given['edge'] = (self.shade(m.rgb), round(given.pop('lw'), 2))
        elif m.rgb is not None and not (quiet and isinstance(m.rgb, tuple) and _gray(m.rgb) and _tone(
                m.rgb, self.dark) != 'paper'):
            given['color'] = self.shade(m.rgb, not quiet)
            if m.method in ('fill', 'fill_between') and given['color'] == 'a3' and _gray(m.rgb):
                # An area in light gray lies behind the data, as a band does
                given.update(color = 'a1', alpha = min(given['alpha'], 0.22))
        elif m.method in ('text', 'annotate') and m.rgb and 0.5 < _oklch(m.rgb)[0] < 0.9:
            given['color'] = 'muted'
        elif m.method in ('axhline', 'axvline') and m.rgb and _pale(m.rgb, self.dark):
            # As faint as the grid that it stands for
            given.update(color = 'faint', dash = None)
        if m.ground is not None:
            given['color'] = self.pal.text_on(self.shade(m.ground, True))
        getattr(v, m.method)(*m.args, **given)

    def headed(self, sections, looks = None):
        """What a legend lists under which headings, each entry as `looks` gives it or as its series is drawn, as the
        arguments that ask for it."""
        labels, entries = {e['label'] for _, own in sections for e in own}, {}
        for head, own in sections:
            if head and head not in labels:
                entries[head] = 'heading'
            for e in own:
                entries.setdefault(e['label'], looks and looks(e))
        return {'entries': entries} if looks or len(entries) > len(labels) else {}

    def looks(self, e):
        return self.shade(e['rgb'], True), '-' if e['marker'] in ('|', '_') else e['marker'] if e['kind'] == (
            'point') else e['dash'] or '-' if e['kind'] == 'line' else None

    def legend(self, v, p):
        """Names the marks that a legend names, or writes the legend out where its entries are no one mark each."""
        kinds = {'line': ('plot', 'step', 'axline'), 'point': ('scatter', 'plot'), 'patch': (
            'bar', 'barh', 'fill', 'fill_between', 'plot', 'stem')}
        plain = {id(m): m.label for m in p.marks}
        for m in p.marks:
            m.label = None
        # A scale's color bar says what a legend of a few of its values does
        if not p.own or not p.entries or p.hued or p.bar is not None:
            return
        found = []
        for e in p.entries:
            own = [m for m in p.marks if plain[id(m)] == e['label']] or [m for m in p.marks if m.method in kinds[
                e['kind']] and isinstance(m.rgb, tuple) and _same(m.rgb, e['rgb']) and m.given.get('dash') == e[
                    'dash'] and plain[id(m)] is None]
            own = [m for m in own if not any(m is u for u, _ in found)]
            if not own:
                break
            found.append((min(own, key = lambda m: m.method not in kinds[e['kind']]), e))
        if len(found) < len(p.entries):
            v.legend('right', **self.headed(p.sections, self.looks))
            return
        for m, e in found:
            m.label = e['label']
        # Beside the lines only where they end together, one over the other with room for a name each
        ends = [[np.asarray(u).astype(float) for u in m.args] for m, _ in found if m.method in ('plot', 'step') and len(
            m.args[0])]
        last = sorted(float(y[-1]) for _, y in ends)
        room = min((p.over('y', *u) for u in zip(last, last[1:])), default = 1.0)
        level = len(ends) == len(found) and np.ptp([x[-1] for x, _ in ends]) <= 0.01 * max(np.ptp(x) for x, _ in ends)
        told = self.headed(p.sections)
        v.legend('direct' if level and room > 0.06 and not told else 'right', **told)

    def axis(self, v, p, axis):
        own, along = getattr(p.ax, axis + 'axis'), getattr(v, f'set_{axis}ticks')
        label = p.names[axis] or self.supplied(p, axis)
        if label:
            getattr(v, f'set_{axis}label')(label)
        if p.picture:
            return
        at, said = p.ticks(axis)
        where, how = own.get_major_locator(), own.get_major_formatter()
        own_ticks = type(where).__name__ not in ('AutoLocator', 'LogLocator', 'AutoDateLocator', 'ThetaLocator',
                                                 'RadialLocator', 'PandasAutoDateLocator', 'TimeSeries_DateLocator')
        own_texts = type(how).__name__ not in (
            'ScalarFormatter', 'LogFormatterSciNotation', 'LogFormatterMathtext', 'LogFormatter', 'AutoDateFormatter',
            'PandasAutoDateFormatter', 'TimeSeries_DateFormatter', 'ConciseDateFormatter', 'DateFormatter')
        empty = not len(at) or p.hidden(axis) and len(v._share[axis]) < 2
        if empty:
            if p.cells is None or p.marks[0].given.get(axis + 'ticklabels') is None:
                along([])
        elif p.cells is not None:
            if not (own_ticks or own_texts) and np.allclose(np.mod(p.cells[axis], 1.0), 0.5):
                # Between two cells that are counted from 0 stands no number
                at = np.unique(np.round(at[np.abs(at - np.round(at)) < 1e-9]))
                said = [f'{v:.0f}' for v in at]
            if p.marks and not any(m.method == 'heatmap' and m.given.get(axis + 'ticklabels') for m in p.marks):
                along(p.at(at, axis).tolist(), said)
        elif isinstance(how, mdates.DateFormatter):
            along(fmt = '{:%s}' % how.fmt)
        elif own_texts or p.ax.name == 'polar' and axis == 'x' or type(where).__name__ == 'SymmetricalLogLocator':
            tones = {s: _rgb(t.get_color()) for s, t in zip(said, getattr(p.ax, f'get_{axis}ticklabels')())}
            tones = {s: self.shade(c) for s, c in tones.items() if c and not _gray(c)}
            along(p.at(at, axis), said, **({'emphasis': tones} if tones else {}))
        elif own_ticks and p.kinds[axis] is None:
            along(at)
        lo, hi = getattr(p.ax, f'get_{axis}lim')()
        if p.cells is not None or p.ax.name == 'polar':
            return
        # Around categories, bars, boxes, and violins leave their own room, and points half a place, as in seaborn
        named = p.worded(axis) and len(at) and min(lo, hi) > at.min() - 1 and max(lo, hi) < at.max() + 1
        half = named and np.allclose(sorted((lo, hi)), (at.min() - 0.5, at.max() + 0.5), atol = 0.01)
        named = named and any(m.method in ('bar', 'barh', 'boxplot', 'violinplot') for m in p.marks)
        if (p.held or half or not getattr(p.ax, f'get_autoscale{axis}_on')()) and not named:
            getattr(v, f'set_{axis}lim')(*p.at(sorted((lo, hi)), axis))
        if lo > hi and not getattr(v, f'_{axis}inv'):
            getattr(v, f'invert_{axis}axis')()

    def supplied(self, p, axis):
        """The figure's one name for an axis, for the panels at its edge without a name of their own."""
        t = getattr(self.source, f'_sup{axis}label', None)
        if t is None or not t.get_text():
            return ''
        box, every = p.ax.get_position(), [q.ax.get_position() for q in self.panels]
        edge = box.y0 <= min(b.y0 for b in every) + 0.02 if axis == 'x' else box.x0 <= min(b.x0 for b in every) + 0.02
        return _said(t.get_text()) if edge else ''

    def inset(self, v, p, child):
        """An axes within another, or an enlarged part of it."""
        if v is None:
            return
        box, around = child.get_position(), p.ax.get_position()
        rect = tuple(round(float(u), 4) for u in ((box.x0 - around.x0) / around.width, (box.y0 - around.y0) / (
            around.height), box.width / around.width, box.height / around.height))
        marks = [a for a in p.ax.get_children() if type(a).__name__ == 'InsetIndicator']
        if marks and p.cells is None:
            v.inset(tuple(map(float, child.get_xlim())), tuple(map(float, child.get_ylim())), rect = rect)
            return
        own = Panel(child, self.k, dark = self.dark)
        names = self.names
        self.names = {**_shades([c for m in own.marks for c in (m.rgb if isinstance(m.rgb, list) else [m.rgb]) if
                                 isinstance(c, tuple)], self.pal, self.dark), **names}
        title, inner = child.get_title(), v.inset(rect = rect)
        self.fill(v.figure, inner, own)
        if title:
            inner.set_title(_said(title))

    def head(self, fig):
        """The figure's title, and what is written on its page."""
        top = self.source._suptitle
        if top is not None and top.get_text():
            fig.suptitle(*_said(top.get_text()).split('\n', 1))
        for t in self.source.texts:
            s = _said(t.get_text())
            if not s.strip() or t in (top, getattr(self.source, '_supxlabel', None), getattr(self.source, '_supylabel',
                                                                                             None)):
                continue
            x, y = self.source.transFigure.inverted().transform(t.get_transform().transform(t.get_position()))
            bare = s.strip('().')
            if len(bare) == 1 and bare.isalpha() and len(self.panels) > 1 and all(v._cell for v in fig.axes[:len(
                    self.panels)]):
                i = int(np.argmin([math.hypot(p.ax.get_position().x0 - x, p.ax.get_position().y1 - y) for p in
                                   self.panels]))
                fig.panel(fig.axes[i], letter = bare)
                continue
            fig.text(round(float(x), 4), round(float(y), 4), s, ha = t.get_ha(), va = t.get_va())

    def clustered(self):
        """A heatmap with dendrograms, as vc.clustermap of the matrix as it stands, or None for any other figure."""
        from .figure import clustermap
        heat = next((p for p in self.panels if any(m.method == 'heatmap' for m in p.marks)), None)
        trees = [p for p in self.panels if p is not heat and p.marks and all(len(s) == 4 for a in p.ax.collections if
                                                                            isinstance(a, mcoll.LineCollection) for s
                                                                            in a.get_segments()) and p.ax.collections
                 and isinstance(p.ax.collections[0], mcoll.LineCollection)]
        if heat is None or not trees:
            return None
        call = next(m for m in heat.marks if m.method == 'heatmap')
        m, box, found = call.args[0], heat.ax.get_position(), {}
        for p in trees:
            own = p.ax.get_position()
            top = own.y0 > box.y1 - 0.02
            links = _tree_of(p, m.shape[1] if top else m.shape[0], not top)
            if links is None:
                return None
            found['col_linkage' if top else 'row_linkage'] = links
        for p in self.panels:
            if p is not heat and p not in trees and p.marks:
                self.lost.append((p.ax, ['a strip of colors beside a clustermap']))
        bar = next((c for c in self.source.axes if hasattr(c, '_colorbar')), None)
        names = {k: call.given.get(k) or False for k in ('xticklabels', 'yticklabels')}
        names['annot'] = False if call.given.get('annot') is None else call.given['annot']
        fig, _ = clustermap(m, **names, **found, row_cluster = 'row_linkage' in found, col_cluster = (
            'col_linkage' in found), figsize = self.size, palette = self.pal, colorbar = bar is not None,
                            colorbar_label = '' if bar is None else _said(bar.get_ylabel() or bar.get_title()),
                            xlabel = _said(heat.ax.get_xlabel()), ylabel = _said(heat.ax.get_ylabel()),
                            **{k: v for k, v in heat.scale.items() if k != 'prefix'})
        return fig


def from_matplotlib(figure = None, palette = None, figsize = None, unit = 'in', colors = None):
    """A finished matplotlib figure as a viscose one: `figure` is a Figure, an Axes, which stands for the figure it is
    on, or what a seaborn function returns, and the current figure without one. What it shows is read from its artists
    and drawn again by viscose's own methods, in the palette's manner, so the result changes palette, reopens, and goes
    to the editor, to_code, and PowerPoint as any figure does, and the figure given stays as it is. It reads lines,
    points, bars, histograms, error bars, bands, box and violin plots, heatmaps, images, contours, clustermaps,
    dendrograms, text, annotations, brackets, legends, and color bars on any grid of panels, with their scales, dates,
    limits, and ticks, as matplotlib, seaborn, pandas, and what builds on them draw these, and a warning names whatever
    it leaves out. A second y axis becomes a plot of its own under the first. Each color becomes a shade of the
    palette, one throughout the figure, and grays its text colors; `colors` maps some of them by hand, as {'tab:red':
    'b1'}, or keeps them all with 'keep'. The page takes the figure's proportions, as much larger as the palette's type
    is, or `figsize`, in inches, or millimeters with unit = 'mm'."""
    if figure is None:
        from matplotlib import pyplot
        figure = pyplot.gcf()
    figure = np.ravel(np.asarray(figure, dtype = object))[0] if isinstance(figure, (list, np.ndarray)) else figure
    figure = getattr(figure, 'figure', None) or getattr(figure, 'fig', None) or figure
    figure = figure.get_figure(root = True) if hasattr(figure, 'get_figure') else figure
    if not isinstance(figure, mpl.figure.Figure):
        raise ValueError(f"from_matplotlib takes matplotlib's figure or axes, or what seaborn returns, got "
                         f'{type(figure).__name__}')
    if isinstance(colors, str) and colors != 'keep':
        raise ValueError(f"colors is a dict of matplotlib's colors and the palette's, or 'keep', got {colors!r}")
    _unit(unit, ('in', 'mm'))
    size = None if figsize is None else tuple(float(v) / {'in': 1.0, 'mm': 25.4}[unit] for v in figsize)
    reader = Reader(figure, palette, size, colors)
    if not reader.panels:
        raise ValueError('from_matplotlib found nothing that viscose draws' + (
            ', but ' + ', '.join(sorted({s for _, lost in reader.lost for s in lost})) if reader.lost else ''))
    out = reader.draw()
    if reader.lost:
        several, told = len(figure.axes) > 1, {}
        for ax, lost in reader.lost:
            name = ax.get_title() or f'axes {figure.axes.index(ax) + 1}' if ax in figure.axes and several else ''
            told.setdefault(name, []).extend(s for s in lost if s not in told.get(name, []))
        warnings.warn('from_matplotlib left out ' + '; '.join((f'in {name}: ' if name else '') + ', '.join(
            sorted(set(lost))) for name, lost in told.items()), stacklevel = 2)
    return out
