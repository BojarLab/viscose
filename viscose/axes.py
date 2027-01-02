"""Axes: records what to draw, then lays it out and draws it once the figure is rendered."""
import copy
import datetime
import functools
import inspect
import itertools
import math
import numbers
import os
import re
import threading
from collections.abc import Iterator, MappingView
from dataclasses import replace
from io import BytesIO
import numpy as np
from glycorender import pdfwrite, raster
from . import layouts, marks, text
from .palettes import LC_MARK, LC_TEXT, apart, apca, legible, mix


# Past this many cells a heatmap is one image, as matplotlib's rasterized heatmaps are, not thousands of shapes
HEAT_IMAGE_CELLS = 2500
# The kinds of marks that a highlight keeps in full shade or lets recede
FOCUS_KINDS = ('points', 'line', 'band', 'shape', 'bars', 'box', 'violin', 'heat', 'stems', 'vsegs', 'interval',
               'numbers', 'density', 'field', 'rug', 'venn', 'edges', 'nodes', 'track', 'grounds', 'arrows', 'steps')
# What alt text calls each kind of mark, as (one, several, what it counts), and how many of what it names it lists
DESCRIBED = {'points': ('a scatter plot of %d point', 'a scatter plot of %d points'), 'line': ('a line', '%d lines'),
             'bars': ('a bar chart of %d bar', 'a bar chart of %d bars'),
             'box': ('a box plot of %d group', 'box plots of %d groups'),
             'violin': ('a violin plot of %d group', 'violin plots of %d groups'),
             'strip': ('the values of %d group as points', 'the values of %d groups as points'),
             'ridges': ('a ridgeline plot of %d distribution', 'a ridgeline plot of %d distributions'),
             'stems': ('%d stem', 'a stem plot of %d stems'), 'vsegs': ('%d stick', '%d sticks'),
             'hsegs': ('%d stick', '%d sticks'), 'band': ('a shaded band', '%d shaded bands'),
             'shape': ('a shaded area', '%d shaded areas'),
             'contour': ('contour lines', 'contour lines'), 'image': ('an image', '%d images'),
             'dendro': ('a dendrogram', 'dendrograms'), 'density': ('a density curve', '%d density curves'),
             'field': ('a density map', '%d density maps'), 'venn': ('a Venn diagram', '%d Venn diagrams'),
             'nodes': ('a network', '%d networks'), 'track': ('a protein track', '%d protein tracks'),
             'steps': ('a schematic', '%d schematics'),
             'picture': ('a picture', '%d pictures')}
LISTED = 6
# Those that lie on the page without data axes
DIAGRAMS = ('venn', 'edges', 'nodes', 'picture', 'grounds', 'arrows', 'steps')
# What bends around a circle, with the methods that draw it
POLAR = {'points': 'scatter', 'line': 'plot', 'band': 'fill_between', 'shape': 'fill', 'bars': 'bar',
         'density': 'kdeplot', 'stems': 'stem', 'vsegs': 'vlines', 'hsegs': 'hlines', 'errors': 'errorbar',
         'vline': 'axvline', 'hline': 'axhline', 'vspan': 'axvspan', 'hspan': 'axhspan', 'arrow': 'arrow',
         'text': 'annotate'}
# What a unit of length measures
METERS = {'pm': 1e-12, 'Å': 1e-10, 'nm': 1e-9, 'µm': 1e-6, 'mm': 1e-3, 'cm': 1e-2, 'm': 1.0}
# How far from a picture its bands' ticks start and end, where a tick bends to a label that moved, and where the labels
# start, in points
RUNG = (1.5, 6.0, 11.0, 3.0)
# What an inset of a picture, its lanes, and its scale bar leave to the picture itself
BESIDE_PICTURE = ('scalebar', 'lanes', 'rungs')
# One schematic is laid out at a time
_LAYING = threading.Lock()
# What shines on a dark page: marks slender enough for their light to fall beside them, which that of bars would not
SHINING = ('points', 'line', 'vsegs', 'stems', 'hsegs', 'nodes')
# How far a schematic's arrows stay from a drawing or a plot, in sizes of the type
CLEAR = 0.35
# What a plot in a step of a schematic takes of the palette's sizes
STEP_PLOT = {'tick_size': 0.7, 'label_size': 0.7, 'spacing': 0.7, 'line_width': 0.38, 'point_scale': 0.3,
             'spine_width': 0.7, 'tick_length': 0.6, 'bar_round': 0.5, 'lip': 0.5, 'crust': 0.7}
# How strongly the tint of an inset's ground and of what leads to it shows
INSET_TINT = 0.09
# The contrast (APCA) below which an interval's part over its bar takes the color that reads there
LC_OVER = 30.0
# The intervals that a plot of estimates takes around each, and what its hover and alt text call them
ERRORBARS = {'mean': ('sd', 'sem', 'ci'), 'median': ('iqr', 'ci')}
# OKLab distance that a series' color keeps from the words around its name in a title
NAMED_APART = 0.1
# The confidence levels that a band shows in steps, and the share of a band's opacity that each step adds
STEPS, STEP_ALPHA = (50.0, 80.0, 95.0), 0.77
INTERVALS = {'sd': ('SD', 'standard deviations'), 'sem': ('SEM', 'standard errors'),
             'ci': ('%g%% CI', '%g%% confidence intervals'), 'iqr': ('quartiles', 'quartiles')}
# matplotlib's line styles as dashes in points, those that hold '-' before it, and its other names for them
DASHES = {'--': (4.0, 2.0), '-.': (4.0, 2.0, 1.0, 2.0), ':': (1.0, 2.0), '-': None}
DASH_NAMES = {'solid': '-', 'dashed': '--', 'dashdot': '-.', 'dotted': ':'}
# What viscose calls the arguments and methods that matplotlib and seaborn name otherwise, which its errors point out
ARGUMENTS = {'linewidth': 'lw', 'linestyle': 'dash', 'ls': 'dash', 'zorder': 'z', 'markersize': 'ms', 'ec': 'edge',
             'edgecolor': 'edge = (color, width)', 'edgecolors': 'edge = (color, width)', 'facecolor': 'color',
             'fontsize': 'size', 'fontweight': 'bold', 'rot': 'rotation', 'showfliers': 'fliers', 'widths': 'width',
             'palette': 'colors', 'c': 'color', 'fmt': 'dash and marker', 'cbar': 'colorbar', 'ncol': 'loc',
             'order': 'degree', 'ci': 'errorbar', 'err_style': 'band', 'units': 'names and paired'}
METHODS = {'Axes': {'set_xticklabels': 'set_xticks(ticks, labels)', 'set_yticklabels': 'set_yticks(ticks, labels)',
                    'imshow': 'heatmap(data) or picture(image)',
                    'pcolormesh': 'heatmap(data)', 'contourf': 'contour or heatmap',
                    'bar_label': 'barplot(number = True)', 'swarmplot': 'stripplot(swarm = True)',
                    'set_axis_off': 'off()', 'axis': "off(), set_xlim, set_ylim, and set_aspect('equal')",
                    'set_box_aspect': 'set_aspect(aspect)', 'add_patch': 'rectangle',
                    'semilogx': "plot and set_xscale('log')", 'semilogy': "plot and set_yscale('log')",
                    'loglog': "plot, set_xscale('log'), and set_yscale('log')", 'spines': 'set_spines(left, bottom)',
                    'histplot': 'hist', 'scatterplot': 'scatter', 'rugplot': 'kdeplot(rug = True)',
                    'violin': 'violinplot', 'hexbin': 'kdeplot(x, y)', 'hist2d': 'kdeplot(x, y)',
                    'inset_axes': 'inset(rect = (left, bottom, width, height))',
                    'indicate_inset_zoom': 'inset(xlim, ylim)', 'set_theta_zero_location': 'set_polar(period, top)',
                    'set_theta_offset': 'set_polar(period, top)', 'set_theta_direction': 'set_polar(clockwise = False)',
                    'matshow': 'heatmap(data) or picture(image)',
                    'set_rmax': 'set_ylim(0, top)', 'set_rlim': 'set_ylim(0, top)',
                    'twinx': 'subplots(2, 1, sharex = True), a panel per quantity'},
           'Figure': {'savefig': 'save(path)', 'set_size_inches': 'set_size(width, height)',
                      'colorbar': 'ax.colorbar()', 'supxlabel': 'fig.text(x, y, s)', 'supylabel': 'fig.text(x, y, s)',
                      'tight_layout': 'a layout that makes its own room', 'subplots_adjust':
                      'a layout that makes its own room'}}

# Points per inch and per millimeter
UNITS = {'in': 72.0, 'mm': 72.0 / 25.4}
# How far the white of a drawing's sticker reaches on a dark page, in points
PICTURE_CUT = 2.0
# How wide, in points, an interactive SVG lets the pointer find a named arrow or stick
GRIP = 9.0
LEGEND_ROW = 16.0
COLORBAR_WIDTH = 11.0
LEGEND_SPOTS = ('direct', 'title', 'below', 'right', 'above', 'upper left', 'upper right', 'lower left', 'lower right')
# Those outside the plots, where a legend can stand for several axes, and those of them whose entries run in rows
LEGEND_SIDES, LEGEND_ROWS = ('right', 'below', 'above'), ('below', 'above')
# How wide a point that legend(entries = ...) gives is drawn, as a share of its name's size
LEGEND_POINT = 0.8
# A legend on the right takes at most this share of its cell's width, else it goes below the plot
LEGEND_RIGHT_SHARE = 0.4
# A group of points is named at its middle only where this share of its points lies nearer its own middle than any other
# group's, as the middle of groups that mingle names no place of theirs
DIRECT_OWN = 0.7
# A label pinned where someone put it, as in a figure editor, is joined to its point by a hairline once it stands this
# many points from it
PIN_LEADER = 9.0
# Axis names shrink to fit their cell down to this size, and past it the page grows
LABEL_MIN = 6.5
# Tick labels of words on a page that cannot grow shrink down to this size, about the smallest type a journal prints,
# before they stand turned past their room
TICK_MIN = 5.0
# Names along an axis go down to this share of their type's size before any is dropped, or names of several lines turned
NAMES_SHRINK = 0.8
# Margins may take this share of an axes' cell before the figure grows
PLOT_SHARE_MARGINS = 0.55
# Brackets may stretch the y axis by up to this factor, which leaves the data at least this share of the height
BRACKET_LIFT_MAX = 4.0
# The sizes, as shares of their type's, that spread glyph annotations may take, from the largest that fits
GLYPH_SIZES = (1.75, 1.5, 1.3, 1.15, 1.0, 0.9, 0.8, 0.72, 0.65, 0.58, 0.52, 0.46, 0.4)
# Shares of the smallest of GLYPH_SIZES that spread drawings take only while one lies past the plot's right
GLYPH_BEYOND = (0.88, 0.76, 0.64, 0.5)
# Steps of date ticks, each a number of a unit, of seconds, minutes, hours, days, or months, as days; years follow
DATE_UNITS = {'s': 1 / 86400, 'm': 1 / 1440, 'h': 1 / 24, 'D': 1.0, 'M': 365.25 / 12}
DATE_STEPS = ((1, 's'), (2, 's'), (5, 's'), (10, 's'), (15, 's'), (30, 's'), (1, 'm'), (2, 'm'), (5, 'm'), (10, 'm'),
              (15, 'm'), (30, 'm'), (1, 'h'), (2, 'h'), (3, 'h'), (6, 'h'), (12, 'h'), (1, 'D'), (2, 'D'), (7, 'D'),
              (14, 'D'), (1, 'M'), (2, 'M'), (3, 'M'), (6, 'M'))
# The days of the month a step of days ticks, from the first, leaving out days that would crowd the next month's first
DATE_DAYS = {2: range(1, 30, 2), 7: (1, 8, 15, 22), 14: (1, 15)}
MONTHS = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')


def nice_ticks(lo, hi, n = 6, steps = (1, 2, 5, 10)):
    """Round tick positions covering [lo, hi], about n of them, at a step of one of `steps` times a power of ten, such
    as (1, 2, 2.5, 5, 10) for matplotlib's quarters too."""
    if not math.isfinite(hi - lo) or hi <= lo:
        return [lo]
    mag = 10 ** math.floor(math.log10((hi - lo) / max(n - 1, 1)))
    # The round step whose tick count comes closest to n, counting the ticks that actually fall inside the range
    step = min((s * mag for s in steps),
               key = lambda v: abs(math.floor(hi / v + 1e-9) - math.ceil(lo / v - 1e-9) + 1 - n))
    first = math.ceil(lo / step - 1e-9)
    # Rounded to the step's own scale, which keeps 0.6 from reading 0.6000000000000001 and 3e-12 from reading 0
    digits = 10 - math.floor(math.log10(step))
    return [round(i * step, digits) for i in range(first, int(math.floor(hi / step + 1e-9)) + 1)]


def fmt(v, powers = False, digits = 3):
    """A tick value without trailing zeros or a stray minus zero, with `digits` significant digits beside a power of ten
    and three more without one. `powers` writes it with a power of ten however small it is, for the ticks beside a large
    one."""
    if v and (powers or abs(v) >= 1e5 or abs(v) < 1e-3):
        e = int(math.floor(math.log10(abs(v))))
        m = '%.*g' % (digits, v / 10.0 ** e)
        # Rounding can carry over into the next power of ten
        if m.lstrip('-') == '10':
            m, e = m.replace('10', '1'), e + 1
        return f'{m[:-1]}10^{{{e}}}' if m.lstrip('-') == '1' else f'{m}×10^{{{e}}}'
    s = '%.*g' % (digits + 3, v)
    return '0' if s == '-0' else s


def tick_labels(ticks):
    """Ticks in one notation, as 80000 next to 10^5 or 0.001 next to 8×10^-4 reads badly."""
    powers = any(v and (abs(v) >= 1e5 or abs(v) < 1e-3) for v in ticks)
    # As many digits as it takes to tell the ticks apart, as on an axis from 1234567 to 1234570
    for digits in range(3, 16):
        labels = [fmt(v, powers, digits) for v in ticks]
        if len(set(labels)) == len(set(ticks)):
            break
    return labels


def _days(values):
    """Dates and times as days since 1970, as floats, NaN where one is missing, at their own wall-clock time where
    they carry a time zone, from numpy's datetime64, pandas' dates, or Python's datetime and date, one or many; None
    for anything else."""
    if getattr(getattr(values, 'dtype', None), 'tz', None) is not None:
        values = values.dt.tz_localize(None) if hasattr(values, 'dt') else values.tz_localize(None)
    arr = np.asarray(values)
    if arr.dtype.kind == 'O' and arr.size:
        items = arr.ravel().tolist()
        if not all(isinstance(u, (datetime.date, np.datetime64)) for u in items):
            return None
        # pandas' NaT is a datetime too, and a time zone is left out, as its wall-clock time is what a reader reads
        arr = np.array([np.datetime64('NaT', 's') if type(u).__name__ == 'NaTType' else np.datetime64(
            u.replace(tzinfo = None) if isinstance(u, datetime.datetime) else u, 'us') for u in items]).reshape(
            arr.shape)
    if arr.dtype.kind != 'M':
        return None
    # Months and years cannot be told in days without the calendar, which a cast to days applies
    if np.datetime_data(arr.dtype)[0] in ('Y', 'M', 'generic'):
        arr = arr.astype('datetime64[D]')
    return (arr - np.datetime64('1970-01-01')) / np.timedelta64(1, 'D')


def _spans(values):
    """Spans of time, numpy's timedelta64, pandas' or Python's, one or many, as days, as dates are day numbers, NaN
    where one is missing; anything else as it is."""
    arr = np.asarray(values) if isinstance(values, (datetime.timedelta, np.timedelta64)) or np.iterable(
        values) and not isinstance(values, str) else None
    if arr is not None and arr.dtype.kind == 'O' and any(isinstance(u, datetime.timedelta) for u in arr.ravel()):
        arr = np.array([np.timedelta64('NaT', 's') if _missing(u) else u for u in arr.ravel()],
                       dtype = 'timedelta64[us]').reshape(arr.shape)
    return values if arr is None or arr.dtype.kind != 'm' else arr / np.timedelta64(1, 'D')


def _date(day):
    """A day number as a datetime, to the microsecond."""
    return datetime.datetime(1970, 1, 1) + datetime.timedelta(microseconds = round(day * 86400e6))


def date_ticks(lo, hi, n = 6):
    """Ticks for an axis of dates between two day numbers (days since 1970), about n of them, at a round step: seconds,
    minutes, or hours from midnight, days of the month from its first, months from January, or years, a multiple of
    1, 2, or 5 times a power of ten; under two seconds, round fractions of a second."""
    span = hi - lo
    if not math.isfinite(span) or span <= 0:
        return [lo]
    if span * 86400.0 < 2.0:
        return [v / 86400.0 for v in nice_ticks(lo * 86400.0, hi * 86400.0, n)]
    years = [(k * 10 ** p, 'Y', k * 10 ** p * 365.25) for p in range(int(math.log10(max(span / 365.25, 1.0))) + 2)
             for k in (1, 2, 5)]
    steps = [(k, u, k * DATE_UNITS[u]) for k, u in DATE_STEPS] + years
    k, unit, _ = min(steps, key = lambda s: abs(span / s[2] - n))
    if unit in 'smh':
        step = k * DATE_UNITS[unit] * 86400.0
        first, last = math.ceil(lo * 86400.0 / step - 1e-9), math.floor(hi * 86400.0 / step + 1e-9)
        return [i * step / 86400.0 for i in range(first, last + 1)]
    if unit == 'D' and k == 1:
        return [float(d) for d in range(math.ceil(lo - 1e-9), math.floor(hi + 1e-9) + 1)]
    # Days of the month from its first, months from January, and years by their number, as a calendar counts them
    to = 'Y' if unit == 'Y' else 'M'
    ends = [int(np.datetime64(math.floor(v), 'D').astype(f'datetime64[{to}]').astype(np.int64)) for v in (lo, hi)]
    if unit == 'Y':
        starts = [np.datetime64(y, 'Y') for y in range(ends[0], ends[1] + 1) if (y + 1970) % k == 0]
    elif unit == 'M':
        starts = [np.datetime64(m, 'M') for m in range(ends[0], ends[1] + 1) if m % 12 % k == 0]
    else:
        # The 29th of a February with 28 days would be the first of March
        starts = [day for m in range(ends[0], ends[1] + 1) for d in DATE_DAYS[k]
                  if (day := np.datetime64(m, 'M').astype('datetime64[D]') + np.timedelta64(d - 1, 'D')).astype(
                      'datetime64[M]') == np.datetime64(m, 'M')]
    return [float(v) for v in _days(np.array(starts, dtype = 'datetime64[D]')) if lo - 1e-9 <= v <= hi + 1e-9]


def date_labels(ticks):
    """Labels of dates given as day numbers, in the finest unit any of them needs, a year, a month, a day, or a time,
    with what that leaves unsaid on a second line under the first tick and wherever it changes: the year, or the date
    under times."""
    dates = [_date(v) for v in ticks]
    fraction = max((len(f'{d.microsecond:06d}'.rstrip('0')) for d in dates if d.microsecond), default = 0)
    if fraction or any(d.second for d in dates):
        lines = [(f'{d:%H:%M:%S}' + (f'.{d.microsecond:06d}'[:fraction + 1] if fraction else ''),
                  f'{MONTHS[d.month - 1]} {d.day}, {d.year}') for d in dates]
    elif any(d.hour or d.minute for d in dates):
        lines = [(f'{d:%H:%M}', f'{MONTHS[d.month - 1]} {d.day}, {d.year}') for d in dates]
    elif any(d.day != 1 for d in dates):
        lines = [(f'{MONTHS[d.month - 1]} {d.day}', str(d.year)) for d in dates]
    elif any(d.month != 1 for d in dates):
        lines = [(MONTHS[d.month - 1], str(d.year)) for d in dates]
    else:
        return [str(d.year) for d in dates]
    return [first if i and said == lines[i - 1][1] else f'{first}\n{said}' for i, (first, said) in enumerate(lines)]


def _date_text(day):
    """A day number as a reader says it, with its time where it has one, such as Mar 3, 2024 or Mar 3, 2024 06:30, and
    a missing one (NaT) as no date."""
    if not math.isfinite(day):
        return 'no date'
    d = _date(day)
    time = f' {d:%H:%M:%S}' if d.second or d.microsecond else f' {d:%H:%M}' if d.hour or d.minute else ''
    return f'{MONTHS[d.month - 1]} {d.day}, {d.year}{time}'


def _kde(values, grid, bw):
    """The density of values over a grid by a Gaussian kernel of bandwidth `bw`; many distinct values go through a
    histogram first, far finer than the kernel."""
    spots, weights = np.unique(values, return_counts = True)
    if len(spots) > 5000:
        weights, edges = np.histogram(values, 2000)
        spots = (edges[:-1] + edges[1:]) / 2
    density = np.zeros(len(grid))
    for start in range(0, len(spots), 2000):
        d = (grid[:, None] - spots[None, start:start + 2000]) / bw
        density += (np.exp(-0.5 * d * d) * weights[start:start + 2000]).sum(axis = 1)
    return density / (len(values) * bw * math.sqrt(2 * math.pi))


def _kde_map(x, y, bw_adjust, cut, ends):
    """The density of points in the plane over a grid that reaches `cut` bandwidths past them, or to `ends`, as (grid
    along x, grid along y, density with a row per y), or None for points without spread. The Gaussian kernel has the
    points' own covariance and Scott's bandwidth times `bw_adjust`, as in scipy and seaborn. Points go onto a grid of a
    fifth of the bandwidth first, each shared among its four neighbors, and the kernel over that by Fourier
    transforms, so that many points take as long as few."""
    if len(x) < 3 or not (np.ptp(x) > 0 and np.ptp(y) > 0):
        return None
    cov = np.cov(x, y) * (len(x) ** (-1 / 6) * bw_adjust) ** 2
    sx, sy = math.sqrt(cov[0, 0]), math.sqrt(cov[1, 1])
    # Points along a line have a kernel nearly as thin
    rho = float(np.clip(cov[0, 1] / (sx * sy), -0.995, 0.995))
    spans, at = [], []
    for v, bw, limits in ((x, sx, ends[0]), (y, sy, ends[1])):
        lo, hi = (auto if given is None else given for auto, given in zip((v.min() - cut * bw, v.max() + cut * bw),
                                                                          limits))
        if not hi > lo:
            return None
        n = int(np.clip(math.ceil(5 * (hi - lo) / (bw * math.sqrt(1 - rho * rho))), 48, 400))
        spans.append((lo, (hi - lo) / (n - 1), n))
        at.append((v - lo) / spans[-1][1])
    (x0, dx, nx), (y0, dy, ny) = spans
    held = (at[0] >= 0) & (at[0] <= nx - 1) & (at[1] >= 0) & (at[1] <= ny - 1)
    u, v = at[0][held], at[1][held]
    i, j = np.minimum(u.astype(int), nx - 2), np.minimum(v.astype(int), ny - 2)
    u, v = u - i, v - j
    counts = sum(np.bincount((j + b) * nx + i + a, (u if a else 1 - u) * (v if b else 1 - v), nx * ny)
                 for a in (0, 1) for b in (0, 1)).reshape(ny, nx)
    # The kernel over every offset between two places of the grid, wrapped around as the transform reads it
    off = [np.r_[np.arange(n), 0, np.arange(1 - n, 0)] * step / bw for n, step, bw in ((nx, dx, sx), (ny, dy, sy))]
    kernel = np.exp(-0.5 * (off[0][None] ** 2 - 2 * rho * off[0][None] * off[1][:, None] + off[1][:, None] ** 2) /
                    (1 - rho * rho))
    size = kernel.shape
    found = np.fft.irfft2(np.fft.rfft2(counts, size) * np.fft.rfft2(kernel), size)[:ny, :nx]
    found = np.maximum(found, 0.0) / (len(x) * 2 * math.pi * sx * sy * math.sqrt(1 - rho * rho))
    return x0 + dx * np.arange(nx), y0 + dy * np.arange(ny), found


def _fitted(x, y, degree, levels):
    """A polynomial of `degree` through points by least squares, over an even grid of their x, as (grid, fit, ends) with
    the (low, high) of the fit's exact confidence band at each of `levels`, in percent, by Student's t, or None for
    points that no such curve goes through."""
    if len(np.unique(x)) <= degree:
        return None
    # Around the middle of x and by its reach, so that powers of large values stay apart
    mid, reach = (x.min() + x.max()) / 2, np.ptp(x) / 2
    q, r = np.linalg.qr(np.vander((x - mid) / reach, degree + 1))
    terms = np.linalg.solve(r, q.T @ y)
    grid = np.linspace(x.min(), x.max(), 101)
    powers = np.vander((grid - mid) / reach, degree + 1)
    fit, free = powers @ terms, len(x) - degree - 1
    if not free:
        return grid, fit, [(np.full(101, np.nan), ) * 2 for _ in levels]
    noise = math.sqrt(float(np.sum((y - q @ (q.T @ y)) ** 2)) / free)
    unit = noise * np.linalg.norm(np.linalg.solve(r.T, powers.T), axis = 0)
    return grid, fit, [(fit - _student(free, v) * unit, fit + _student(free, v) * unit) for v in levels]


def _around(pal, rgb, s, inks):
    """The color of a title's words beside the series it names in the colors `inks`: its own, or receded where one of
    those would look no different."""
    named = {name for line in text.spans(s, inks) for _, _, name in line} if inks else ()
    if all(apart(rgb, inks[name]) >= NAMED_APART for name in named):
        return rgb
    return legible(pal.recede(rgb), pal.color('paper'), LC_TEXT)


def _plain(v):
    """Text as it reads, without its markup for sub- and superscripts."""
    return ' '.join(''.join(t for t, _, _ in text.runs(str(v))).split())


def _listed(items, most = LISTED):
    """Items as a sentence lists them, with the Oxford comma, up to `most` and how many more; '' when none has text."""
    items = [_plain(v) for v in dict.fromkeys(items or ()) if _plain(v)]
    more = len(items) - most
    items = items[:most] + (['{:,} more'.format(more)] if more > 0 else [])
    return ('' if not items else items[0] if len(items) == 1 else ' and '.join(items) if len(items) == 2 else
            ', '.join(items[:-1]) + ', and ' + items[-1])


def _minus(pal, labels):
    """Numbers written with the palette's minus sign, such as a true minus where its font has one."""
    return labels if pal.minus == '-' else [s.replace('-', pal.minus) for s in labels]


def _keyset(keys):
    """What a highlight names, as a set of labels: one label or several, or None for no highlight."""
    if keys is None:
        return None
    return {str(keys)} if isinstance(keys, str) or not np.iterable(keys) else {str(k) for k in keys}


def _missing(v):
    """Whether a value stands for one that is missing, as None, pandas' NA and NaT, and NaN do."""
    return v is None or type(v).__name__ in ('NAType', 'NaTType') or isinstance(v, numbers.Real) and v != v


def _gapped(values):
    """An array of objects that are all numbers or missing, as a DataFrame's column of numbers can arrive, as floats
    with NaN for the missing ones, or None for any other."""
    arr = np.asarray(values)
    if arr.dtype != object or not all(isinstance(v, numbers.Number) or _missing(v) for v in arr.ravel()):
        return None
    return np.array([np.nan if _missing(v) else float(v) for v in arr.ravel()], dtype = float).reshape(arr.shape)


def _numeric(values):
    """Whether values are numbers rather than category labels, which a missing one among them does not change."""
    arr = np.asarray(values)
    if arr.dtype != object:
        return arr.dtype.kind in 'fiu'
    return not any(isinstance(v, (bool, np.bool_)) for v in arr.ravel()) and (
        found := _gapped(arr)) is not None and bool(np.isfinite(found).any())


def _floats(values):
    """Values as a flat array of floats, with anything that is not a number, such as a missing value, as NaN."""
    try:
        return np.asarray(values, dtype = float).ravel()
    except (TypeError, ValueError):
        return np.array([float(u) if isinstance(u, numbers.Real) else np.nan
                         for u in np.asarray(values, dtype = object).ravel()], dtype = float)


def _scalable(values):
    """What a color scale runs along, as floats, and whether they are dates, as days since 1970."""
    days = _days(values)
    return (_floats(values), False) if days is None else (np.atleast_1d(days).ravel(), True)


def _scale_ends(vmin, vmax, known):
    """Where a color scale starts and ends: at the numbers or dates given, or else at the least and the most known."""
    ends = (known.min(), known.max()) if known.size else (0.0, 1.0)
    lo, hi = (float(end if v is None else _scalable(v)[0][0]) for v, end in zip((vmin, vmax), ends))
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError(f'vmin and vmax are the numbers or dates that a color scale runs between, got {vmin!r} and '
                         f'{vmax!r}')
    return lo, hi


def _counted(values, axis):
    """_floats of what a plot draws as numbers along `axis`, where nothing but text, or a dict, would otherwise draw
    nothing."""
    found = _floats(values)
    odd = next((v for v in np.asarray(values, dtype = object).ravel() if isinstance(v, (str, dict))), None)
    if odd is not None and not np.isfinite(found).any():
        raise ValueError(f'{axis} holds the values, which have to be numbers, got ' + (
            'text' if isinstance(odd, str) else 'a dict'))
    return found


def _level_name(u, same, dated):
    """The level that an entry of an order names: a number whatever its type, by `same`, and a date as ISO text too."""
    if dated:
        try:
            return _date_text(float(_days(np.datetime64(u if _days(u) is None else _date(float(_days(u)))))))
        except ValueError:
            return str(u)
    try:
        return same.get(float(u), str(u)) if same else str(u)
    except (TypeError, ValueError):
        return str(u)


def _levels(values, order):
    """Category or hue labels as text, None where one is missing, and their levels in order: as given, else a pandas
    categorical's own, else numbers by size and dates by time, else in order of first appearance. A given order may
    leave levels out and name some without values, which keep their place, but not only such."""
    asked = order is not None
    order = list(values.cat.categories) if order is None and hasattr(values, 'cat') else order
    days = _days(values)
    if days is not None:
        days = np.ravel(days)
        labels = np.array([_date_text(d) if math.isfinite(d) else None for d in days], dtype = object)
        found = [_date_text(d) for d in np.unique(days[np.isfinite(days)])]
        levels = found if order is None else [_level_name(u, {}, True) for u in order]
        if asked and found and not set(levels) & set(found):
            raise ValueError(f'The order names {_listed(levels) or "nothing"}, but the values are {_listed(found)}')
        return labels, levels
    raw = list(np.asarray(values, dtype = object).ravel())
    missing = [_missing(u) for u in raw]
    labels = np.array([None if gone else str(u) for u, gone in zip(raw, missing)], dtype = object)
    found = list(dict.fromkeys(s for s in labels if s is not None))
    numeric = all(isinstance(u, numbers.Real) and not isinstance(u, (bool, np.bool_))
                  for u, gone in zip(raw, missing) if not gone)
    if order is not None:
        levels = [_level_name(u, {float(s): s for s in found} if numeric else {}, False) for u in order]
        if asked and found and not set(levels) & set(found):
            raise ValueError(f'The order names {_listed(levels) or "nothing"}, but the values are {_listed(found)}')
        return labels, levels
    return labels, sorted(found, key = float) if numeric else found


def _column(data, v):
    """A column of a table by its name, or `v` itself where it holds the values; a mistyped column would otherwise only
    show its name."""
    if not isinstance(v, str) or data is None:
        return v
    if v not in list(data):
        raise ValueError(f'The data have no column {v!r}, but {_listed([repr(k) for k in data])}')
    return data[v]


def _worded(data, given):
    """A table whose columns have other names than text, such as the numbers of a plain array's, with their text as
    their names, and the arguments in `given` that name one of them likewise. Anything else stays as it is."""
    if not hasattr(data, 'columns') or all(isinstance(k, str) for k in data.columns):
        return data, given
    keys, out = list(data.columns), dict(given)
    for what in ('x', 'y', 'hue', 'style', 'size', 'names', 'col', 'row'):
        v = out.get(what)
        if isinstance(v, (numbers.Real, tuple)) and v in keys:
            out[what] = str(v)
        elif what == 'y' and isinstance(v, list) and v and all(k in keys for k in v):
            out[what] = [str(k) for k in v]
    return data.set_axis([str(k) for k in keys], axis = 1), out


def _own(method, data, **given):
    """Raise where an argument of `method` names a column, but no table came along to hold it."""
    for what, v in given.items():
        if data is None and isinstance(v, str):
            raise ValueError(f"{method} takes {what} = {v!r} as a column's name, but no table as its data")


def _check_bends(a):
    """Raise unless a mark can lie on polar axes, as those that stand on x can, but no line held to a height."""
    if a['kind'] not in POLAR or a.get('horizontal') or a.get('across') or a['kind'] == 'line' and a['frac']:
        raise ValueError(f"Polar axes take {', '.join(POLAR.values())}, standing upright, and no {a['kind']} mark")


def _wound(x, turn):
    """Places along a strip that goes around a circle, `turn` long, with every step over more than half of it taken the
    short way, as where a line closes or passes the circle's start. Without a shorter step, as in an arc from one point
    to another, they stay as given."""
    steps = np.diff(x)
    far = np.abs(steps) > 0.5 * turn * (1.0 + 1e-9)
    if not far.any() or not (~far & (np.abs(steps) > 1e-9 * turn)).any():
        return x
    steps[far] -= turn * np.round(steps[far] / turn)
    return x[0] + np.r_[0.0, np.cumsum(steps)]


def _bridged(x, y, turn, straight):
    """Points along a strip that goes around a circle, `turn` long with the circle's middle at y = 0, between which a
    line can be bent: one from or to the middle runs straight out at the angle of its other end, and with `straight`
    each runs straight across the page to the next, as on a radar chart."""
    here, out = float(x[0]), [(float(x[0]), float(y[0]))]
    near = 1e-9 * turn
    for step, r, s in zip(np.diff(x).tolist(), y[:-1].tolist(), y[1:].tolist()):
        angle = math.tau * step / turn
        if straight:
            r, s, angle = max(r, 0.0), max(s, 0.0), math.remainder(angle, math.tau)
        there = here + angle * turn / math.tau
        if abs(r) <= near < abs(s):
            out.append((there, 0.0))
        elif abs(s) <= near < abs(r):
            out.append((here, 0.0))
        elif straight and abs(r) > near:
            # A chord of the circle, or one through its middle
            n = math.ceil(abs(angle) * 90.0 / math.pi - 1e-6)
            out += [(here + angle * i / n * turn / math.tau, r * s * math.sin(angle) / (
                r * math.sin(angle * i / n) + s * math.sin(angle * (n - i) / n))) for i in range(1, n)] if abs(
                    angle) < math.pi - 1e-6 else [(here, 0.0), (there, 0.0)]
        if abs(s) > near or abs(r) <= near:
            out.append((there, s))
        here = there
    return np.array(out).T


def _turn_ticks(turn, start, most):
    """Ticks around a circle of polar axes, at most about `most` of them, that split a turn evenly at a round step where
    one does, as 24 hours by threes and 360 degrees by 45, and their labels where they are no plain numbers."""
    if abs(turn - math.tau) < 1e-9 and start == 0:
        n = next(k for k in (8, 4, 2) if k <= max(most, 2))
        named = ['0', 'π/4', 'π/2', '3π/4', 'π', '5π/4', '3π/2', '7π/4']
        return [math.tau * i / n for i in range(n)], named[::8 // n]
    whole = turn >= 5 and turn == int(turn)
    for n in (8, 12, 7, 6, 10, 9, 5, 4, 3, 2):
        step = turn / n
        lead = round(step / 10.0 ** math.floor(math.log10(step)), 9)
        if n <= most and lead in (1, 1.5, 2, 2.5, 3, 4, 4.5, 5, 6, 8, 9) and not (whole and step != int(step)):
            first = math.ceil(start / step - 1e-9) * step
            ticks = [round(first + i * step, 12) for i in range(n)]
            break
    else:
        ticks = nice_ticks(start, start + turn, min(most, 8))
        step = ticks[1] - ticks[0] if len(ticks) > 1 else turn
        ticks = [v for v in ticks if v <= start + turn - 0.6 * step]
    # A turn that starts at noon goes on from midnight at 0, not at 24
    return ticks, tick_labels([round(v % turn, 12) for v in ticks]) if start > 0 else None


def _by_protein(what, given, columns, names):
    """What lies on proteins as (row, values) pairs, values holding one for each of `columns`, or None where none is
    given: from a table with those columns, a list of values or tuples, or a {value: next one} dict, and for several
    proteins, whose `names` are given, from a table with a protein column or a dict of any of these by protein."""
    if given is None:
        return []
    if hasattr(given, 'columns'):
        if missing := [k for k in (columns[0], *['protein'] * (names is not None)) if k not in given.columns]:
            raise ValueError(f'The table of {what} has no column {missing[0]!r}')
        rows = [(row.get('protein'), tuple(row.get(k) for k in columns)) for row in given.to_dict('records')]
    else:
        if names is not None and not isinstance(given, dict):
            raise ValueError(f'For several proteins, {what} is a dict by protein, or a table')
        rows = [(name, (*(v if isinstance(v, tuple) else (v, )), *[None] * len(columns))[:len(columns)])
                for name, own in (given.items() if names is not None else [(None, given)])
                for v in (own.items() if isinstance(own, dict) else _in_order(own))]
    if missing := [name for name, _ in rows if names is not None and str(name) not in names]:
        raise ValueError(f'{what} names {missing[0]!r}, which is none of the proteins')
    return [(0 if names is None else names.index(str(name)), v) for name, v in rows]


def _residue(given, chain):
    """A site's residue as its place from 1, given so or by name, as 'N24', in a protein's sequence or length."""
    length = len(chain) if isinstance(chain, str) else chain
    named = re.fullmatch(r'([A-Za-z]*)(\d+)', given) if isinstance(given, str) else None
    r = int(named[2]) if named else given
    if not isinstance(r, numbers.Real) or r != r or r != int(r) or not 1 <= r <= length:
        raise ValueError(f'A site lies on a residue from 1 to {length}, got {given!r}')
    if named and len(named[1]) == 1 and isinstance(chain, str) and chain[r - 1].upper() != named[1].upper():
        raise ValueError(f'Residue {r} of the sequence is {chain[r - 1]}, not {named[1]}')
    return int(r)


def _starts(pattern, chain):
    """The residues of a sequence at which a regular expression starts, also within the last place it was found at, as
    sequons side by side do."""
    try:
        pattern = re.compile(pattern)
    except re.error as err:
        raise ValueError(f'The motif {pattern!r} is no regular expression: {err}') from None
    found, at = [], pattern.search(chain)
    while at:
        found.append(at.start() + 1)
        at = pattern.search(chain, at.start() + 1)
    return found


def _stretch(what, given, length):
    """A stretch of a protein as its first residue, its last, and its name."""
    first, last, name = given
    if not all(isinstance(v, numbers.Real) for v in (first, last)) or not 1 <= first <= last <= length:
        raise ValueError(f'{what} takes a first and a last residue, from 1 to {length}, got {first!r} and {last!r}')
    return int(first), int(last), '' if _missing(name) else str(name)


def _in_order(values):
    """Values to go through, a set's in an order that is the same in every run, as its own is not."""
    return sorted(values, key = repr) if isinstance(values, (set, frozenset)) else values


def _graph(graph):
    """The names of a network's nodes, its edges as pairs of their places, the attributes of each node and of each edge,
    and whether it is directed, or None where it does not say."""
    graph = _kept(graph)
    if hasattr(graph, 'columns'):
        ends = ['source', 'target'] if {'source', 'target'} <= {*graph.columns} else list(graph.columns[:2])
        if len(ends) < 2:
            raise ValueError('A table of edges has a column for where each starts and one for where it ends')
        rest = [k for k in graph.columns if k not in ends]
        graph = [(row[ends[0]], row[ends[1]], {k: row[k] for k in rest}) for row in graph.to_dict('records')]
    nodes, directed = {}, None
    if isinstance(graph, dict):
        nodes, directed, graph = graph.get('nodes', {}), graph.get('directed'), graph.get('edges')
        nodes = dict(nodes) if isinstance(nodes, dict) else {k: {} for k in _in_order(nodes)}
        if graph is None:
            raise ValueError("A network given as a dict holds its 'edges', and may hold 'nodes' and 'directed'")
    edges = [tuple(e) for e in _in_order(graph)]
    if any(len(e) not in (2, 3) or len(e) == 3 and not isinstance(e[2], dict) for e in edges):
        raise ValueError('An edge is a (from, to) pair, or one with a dict of its attributes after it')
    at = {k: i for i, k in enumerate(nodes)}
    for k in (k for e in edges for k in e[:2] if not _missing(k)):
        at.setdefault(k, len(at))
    # Where one end is missing, as a table can list a node that no edge leaves, the other stands alone
    edges = [e for e in edges if not (_missing(e[0]) or _missing(e[1]))]
    pairs = [(at[e[0]], at[e[1]]) for e in edges]
    return (list(at), pairs, [nodes.get(k) or {} for k in at], [e[2] if len(e) == 3 else {} for e in edges], directed)


def _attribute(what, given, keys, own, kind):
    """One value per node or edge, from the name of an attribute, a dict by node or by (from, to), or the values
    themselves, with None where there is none."""
    if isinstance(given, str):
        if not any(given in v for v in own):
            raise ValueError(f'No {kind} has an attribute {given!r} for {what}')
        return [v.get(given) for v in own]
    if isinstance(given, dict):
        if missing := [k for k in given if k not in set(keys)]:
            raise ValueError(f'{what} names {missing[0]!r}, which is no {kind} of the network')
        return [given.get(k) for k in keys]
    if np.size(given) != len(keys):
        raise ValueError(f'{what} takes one value per {kind}, got {np.size(given)} for {len(keys)}')
    return list(given)


def _staged(steps):
    """A schematic's parts from the steps a call gives: a list holds steps in order, a list among them branches side by
    side, a list among those the steps of one branch, and so on in turn, while a dict names groups of steps."""
    several = lambda v: np.iterable(v) and not isinstance(v, (str, dict))
    def one(v):
        if _missing(v) or not str(v).strip():
            raise ValueError(f'A step of a schematic goes by its name, got {v!r}')
        return layouts.Part('step', str(v))
    def groups(v):
        return [layouts.Part('group', str(k), chain(u, f'The group {str(k)!r}')) for k, u in v.items()]
    def chain(v, what = 'A list'):
        out = []
        for u in _in_order(v) if several(v) else [v]:
            if isinstance(u, dict):
                out += groups(u)
            elif several(u):
                ways = [q for w in _in_order(u) for q in (groups(w) if isinstance(w, dict) else [layouts.Part(
                    'chain', '', chain(w))] if several(w) else [one(w)])]
                out += ways[0].parts if len(ways) == 1 and ways[0].kind == 'chain' else ways if len(ways) == 1 else [
                    layouts.Part('branches', '', [q.parts[0] if q.kind == 'chain' and len(q.parts) == 1 else q
                                                  for q in ways])]
            else:
                out.append(one(u))
        if not out:
            raise ValueError(f'{what} of a schematic holds no step')
        return out
    return layouts.Part('chain', '', chain(steps, 'The list'))


def _renamed(steps, old, new):
    """A schematic's steps, as a call gives them, with the one or the group called `old` under another name."""
    if isinstance(steps, dict):
        return {new if str(k) == old else k: _renamed(v, old, new) for k, v in steps.items()}
    if np.iterable(steps) and not isinstance(steps, str):
        return [_renamed(v, old, new) for v in steps]
    return new if str(steps) == old else steps


def _step_drawings(v):
    """What a step of a schematic shows instead of a block, as (maker, label) for text.glyph: glycans by their names, or
    an SVG by its text, its file, or the drawing that gives it."""
    out = []
    for u in [v] if isinstance(v, str) or not np.iterable(v) else v:
        if hasattr(u, 'as_svg'):
            u = u.as_svg()
        if isinstance(u, os.PathLike) or str(u).lower().endswith('.svg'):
            with open(u, encoding = 'utf-8') as f:
                u = f.read()
        kind = 'svg' if '<svg' in str(u) else 'glycan'
        if text.glyph(kind, str(u)) is None:
            raise ValueError(f'glyphs draws glycans in IUPAC-condensed, and SVG files, and could not draw {str(u)!r}')
        out.append((kind, str(u)))
    return out


def _overlaps(sets):
    """The names of several sets, and how many members each combination of them holds that no other set shares, by a
    tuple that says for each set whether it is one of them. They come as {name: members}, as counts by the names that
    share them, or as a table with a yes or no per set and member."""
    if hasattr(sets, 'columns'):
        table, sets = sets, {}
        for k in table.columns:
            held = [0 if _missing(v) else v for v in np.asarray(table[k], dtype = object).tolist()]
            if wrong := [v for v in held if not isinstance(v, (numbers.Real, np.bool_)) or v < 0]:
                raise ValueError(f'A table of sets says by yes or no, or 1 or 0, which members each holds, got '
                                 f'{wrong[0]!r} in {k!r}')
            sets[k] = np.flatnonzero(held).tolist()
    if not isinstance(sets, dict) or not sets:
        raise ValueError('Sets come as a {name: members} dict, or as {(name, name): count}')
    if all(isinstance(v, numbers.Real) for v in sets.values()):
        keys = [k if isinstance(k, tuple) else (k, ) for k in sets]
        names = list(dict.fromkeys(str(n) for k in keys for n in k))
        counts = {}
        for k, v in zip(keys, sets.values()):
            held = tuple(n in map(str, k) for n in names)
            if held in counts or not 0 <= v < math.inf:
                raise ValueError(f'Each combination of sets takes one count from 0 on, got {k} twice' if held in counts
                                 else f'How many members sets share is a number from 0 on, got {v!r} for {k}')
            counts[held] = v
    else:
        names, found = [str(k) for k in sets], {}
        for i, members in enumerate(sets.values()):
            if isinstance(members, (str, numbers.Real)):
                raise ValueError(f'The set {names[i]!r} needs its members, as a set, a list, or a column')
            for m in set(members):
                if not _missing(m):
                    found.setdefault(m, []).append(i)
        counts = {}
        for held in found.values():
            key = tuple(i in held for i in range(len(names)))
            counts[key] = counts.get(key, 0) + 1
    if len(names) <= 3:
        # Every region of a diagram that shows them all, those without members too
        counts = {k: counts.get(k, 0) for k in sorted((tuple(map(bool, k)) for k in np.ndindex(*[2] * len(names)) if
                                                       any(k)), key = lambda k: (sum(k), tuple(not v for v in k)))}
    return names, counts


def _tally(n):
    """How many members sets share, as text: a whole number in full, and a share to what it holds."""
    return '%d' % n if n == int(n) else '%.6g' % n


def _error_columns(data, err):
    """Error bars by the name of their column, or by the names of two, for below and above."""
    if data is not None and isinstance(err, (tuple, list)) and all(isinstance(k, str) for k in err):
        return [_column(data, k) for k in err]
    return _column(data, err)


def _error_kind(estimator, errorbar):
    """What a plot of estimates draws around each, as (kind, confidence level), checked at the call: an interval that
    belongs to its estimator, as an SEM is that of a mean, or None for none."""
    if estimator not in ERRORBARS:
        raise ValueError(f"estimator has to be 'mean' or 'median', got {estimator!r}")
    kind, level = errorbar if isinstance(errorbar, (tuple, list)) and len(errorbar) == 2 else (errorbar, 95.0)
    if kind is None or kind is False:
        return None, 0.0
    kind = 'sem' if kind == 'se' else kind
    if kind not in ERRORBARS[estimator]:
        raise ValueError(f"The errorbar of a {estimator} is {', '.join(map(repr, ERRORBARS[estimator]))}, "
                         f"('ci', 99) for another level, or None, got {errorbar!r}")
    if kind != 'ci' and not isinstance(errorbar, str):
        raise ValueError(f"Only a confidence interval takes a level, as in ('ci', 99), got {errorbar!r}")
    if not isinstance(level, numbers.Real) or not 0 < level < 100:
        raise ValueError(f'A confidence level lies between 0 and 100 percent, got {level!r}')
    return kind, float(level)


def _band_levels(estimator, errorbar):
    """What a band draws around its line, as (kind, its widest level, the levels of the steps within it, widest first).
    A confidence band that names no level shows STEPS, and one that names several shows those."""
    kind, level = errorbar if isinstance(errorbar, (tuple, list)) and len(errorbar) == 2 else (errorbar, None)
    if kind != 'ci':
        return (*_error_kind(estimator, errorbar), ())
    levels = STEPS if level is None else level if isinstance(level, (tuple, list)) and level else (level, )
    for v in levels:
        _error_kind(estimator, ('ci', v))
    first, *steps = sorted({float(v) for v in levels}, reverse = True)
    return kind, first, tuple(steps)


def _percents(level, steps):
    """The levels of a confidence band in words, such as '50, 80, and 95%', for journal too."""
    return _listed([f'{v:g}' for v in (*steps[::-1], level)]) + '%'


@functools.cache
def _student(df, level):
    """How many standard errors a mean's confidence interval of `level` percent reaches to either side, at `df` degrees
    of freedom, which plots of many groups ask for again and again."""
    # Student's t has a closed form for whole degrees of freedom (Abramowitz and Stegun 26.7.3 and 26.7.4), over an
    # angle whose tangent is t / sqrt(df), and nears the normal distribution as those grow (26.7.5)
    k = np.arange(2 + df % 2, df - 1, 2) if df <= 1000 else None
    def within(u):
        if k is None:
            return math.erf(u / math.sqrt(2))
        series = math.sin(u) * (1 + float(np.sum(np.cumprod((k - 1) / k * math.cos(u) ** 2))))
        return series if df % 2 == 0 else 2 / math.pi * (u + math.cos(u) * series * (df > 1))
    lo, hi = 0.0, 40.0 if k is None else math.pi / 2
    for _ in range(64):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if within(mid) < level / 100 else (lo, mid)
    return (math.tan(hi) * math.sqrt(df) if k is not None else
            hi + (hi ** 3 + hi) / (4 * df) + (5 * hi ** 5 + 16 * hi ** 3 + 3 * hi) / (96 * df * df))


def _estimated(v, estimator, kind, level):
    """The mean or median of finite values and the ends of the interval around it, or NaN for ends that so few values do
    not have: a standard deviation, a standard error, a confidence interval, of a mean by Student's t and of a median by
    the order of its values, which assumes no distribution, or the quartiles."""
    n = len(v)
    middle = float(np.mean(v) if estimator == 'mean' else np.median(v)) if n else math.nan
    if kind == 'iqr' and n > 1:
        return (middle, *map(float, np.percentile(v, (25, 75))))
    if kind == 'ci' and estimator == 'median' and n:
        # As many values left out at either end as a fair coin allows: 1 - 2 P(X < r) holds the level, X ~ B(n, 1/2)
        k = np.arange(1, n // 2 + 1)
        tail = np.cumsum(np.exp(np.r_[0.0, np.cumsum(np.log((n - k + 1) / k))] - n * math.log(2)))
        r = int(np.sum(2 * tail <= 1 - level / 100 + 1e-12))
        ends = np.sort(v)
        return (middle, float(ends[r - 1]), float(ends[n - r])) if r else (middle, math.nan, math.nan)
    if kind is None or kind == 'iqr' or n < 2:
        return middle, math.nan, math.nan
    reach = float(np.std(v, ddof = 1)) / (1.0 if kind == 'sd' else math.sqrt(n))
    reach *= _student(n - 1, level) if kind == 'ci' else 1.0
    return middle, middle - reach, middle + reach


def _runs(ok, whole = False):
    """Slices of the stretches where a mask holds, which a NaN breaks a line or a band into, or with `whole` of those
    where it does not as well, all in order."""
    edges = np.flatnonzero(np.diff(np.r_[False, ok, False]))
    if whole:
        edges = np.unique(np.r_[0, edges, len(ok)])
        return [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]
    return [slice(a, b) for a, b in zip(edges[::2], edges[1::2])]


def _named_for(what, given, levels):
    """What a dict gives each level of hue or style, by the level's name."""
    given = {str(k): v for k, v in given.items()}
    lost = [k for k in levels if k not in given]
    if lost:
        raise ValueError(f'{what} has nothing for {_listed(lost)}')
    return {k: given[k] for k in levels}


def _gap(positions):
    """The smallest distance between two positions that differ, as ticks set by hand can repeat."""
    gaps = np.abs(np.diff(positions))
    gaps = gaps[gaps > 0]
    return float(gaps.min()) if gaps.size else math.inf


def _extra_lines(s):
    """How many lines a text has past its first."""
    return str(s).count('\n')


def _wrap_words(s, size, bold, room, tracking = 0.0):
    """The text with each of its lines broken at spaces so that none runs wider than `room` points where its words
    allow; a word wider than the room breaks after its brackets, hyphens, underscores, and slashes where it has them
    (a glycan in IUPAC-condensed, a file name), else stays whole on its own line."""
    out = []
    for line in str(s).split('\n'):
        current = ''
        words = []
        for word in line.split(' '):
            # A word too wide alone goes as its pieces, each joining the line before it without a space
            pieces = re.findall(r'[^)\]\-_/]*[)\]\-_/]*', word)[:-1] or [word]
            wide = len(pieces) > 1 and text.width(word, size, bold, tracking) > room
            words += [(p, k > 0) for k, p in enumerate(pieces)] if wide else [(word, False)]
        for word, joined in words:
            if joined:
                trial = current + word
                if text.width(trial, size, bold, tracking) > room:
                    out.append(current)
                    current = word
                else:
                    current = trial
                continue
            trial = f'{current} {word}' if current else word
            if current and text.width(trial, size, bold, tracking) > room:
                out.append(current)
                current = word
            else:
                current = trial
        out.append(current)
    return '\n'.join(out)


def _wrap_even(s, size, bold, room, tracking = 0.0):
    """The text broken as _wrap_words breaks it, at the narrowest width that takes no more lines than `room` does, so
    that its lines come out about as long as each other."""
    out = _wrap_words(s, size, bold, room, tracking)
    lines = _extra_lines(out)
    # Never narrower than a word that fits, which would break within it
    words = [text.width(word, size, bold, tracking) for word in re.split('[ \n]', str(s))]
    low = max([v for v in words if v <= room], default = room)
    while lines > _extra_lines(s) and room - low > 0.5:
        middle = (low + room) / 2
        trial = _wrap_words(s, size, bold, middle, tracking)
        if _extra_lines(trial) == lines:
            out, room = trial, middle
        else:
            low = middle
    return out


def _same_series(item, items):
    """A legend's item where `items` holds it, else one of its name in its color, the same series in other marks, or
    None."""
    return item if item in items else next((v for v in items if v[:2] == item[:2] and 'header' not in (
        v[2], item[2])), None)


def _unit(unit, allowed):
    """A unit's name, as any other would quietly be read as one of these."""
    if unit not in allowed:
        raise ValueError(f"unit has to be {' or '.join(map(repr, allowed))}, got {unit!r}")
    return unit


def _check_length(name, v):
    """A width or a size, which has to be a number over zero, or None."""
    if v is not None and not (isinstance(v, (numbers.Real, np.number)) and 0.0 < float(v) < math.inf):
        raise ValueError(f'{name} has to be a number over zero, got {v!r}')
    return None if v is None else float(v)


def _check_type(size, rotation = 0.0):
    """Type has to have a size over zero, or the palette's, and turn by a number of degrees."""
    _check_length('size', size)
    if not (isinstance(rotation, (numbers.Real, np.number)) and math.isfinite(rotation)):
        raise ValueError(f'rotation has to be a number of degrees, got {rotation!r}')


def _check_cmap(cmap):
    """A palette brings its color scales; any other name would fail, or worse succeed, as an attribute lookup."""
    if cmap not in ('diverging', 'sequential', 'sequential_r'):
        raise ValueError(f"cmap has to be 'diverging', 'sequential', or 'sequential_r', got {cmap!r}: a palette brings "
                         "these scales")


# Each scale's map from data to even spacing along the axis, and back
WARPS = {'linear': (lambda v: v, lambda u: u),
         'log': (lambda v: np.log10(np.maximum(v, 1e-300)), lambda u: 10.0 ** u),
         'sqrt': (lambda v: np.sign(v) * np.sqrt(np.abs(v)), lambda u: np.sign(u) * u * u)}


def _warp(scale, functions, width):
    """A scale's (forward, inverse) maps; any other name would quietly draw a linear axis."""
    if scale not in (*WARPS, 'asinh', 'function'):
        raise ValueError(f"An axis scale has to be 'linear', 'log', 'sqrt', 'asinh', or 'function', got {scale!r}")
    if (scale == 'function') != (functions is not None):
        raise ValueError("A 'function' scale takes functions = (forward, inverse), and no other scale takes them")
    if width is not None and (scale != 'asinh' or not 0 < width < math.inf):
        raise ValueError(f"width is how far from zero an 'asinh' scale runs evenly, a number above 0, got {width!r} "
                         f'for a {scale} scale')
    if scale == 'asinh':
        span = float(width or 1.0)
        return lambda v: np.arcsinh(np.asarray(v) / span), lambda u: np.sinh(u) * span
    return WARPS[scale] if functions is None else tuple(functions)


def _check_limits(lo, hi):
    """Limits as floats, None for an end that stays automatic, or None for both; a NaN or an infinity would otherwise
    only fail once the figure is saved."""
    if any(v is not None and not math.isfinite(v) for v in (lo, hi)):
        raise ValueError(f'Axis limits have to be finite, got {lo} and {hi}')
    return None if lo is None and hi is None else tuple(None if v is None else float(v) for v in (lo, hi))


def _check_fmt(fmt):
    """A format in another style, such as '%.2f', would write itself at every tick."""
    if fmt and '{' not in fmt if isinstance(fmt, str) else fmt is not None and not callable(fmt):
        raise ValueError(f"fmt is a format string such as '{{:.2f}}' or a function of the value, got {fmt!r}")


def _texts(number, shape, data = None):
    """Texts given in place of the numbers on bars, as an array of `shape`, from a list or by the name of a column of
    `data`, a missing one as none; else a bool, a format, or a function as it is."""
    if isinstance(number, str) and '{' not in number and data is not None:
        number = _column(data, number)
    if isinstance(number, (bool, np.bool_, str)) or number is None or callable(number):
        _check_fmt(None if isinstance(number, (bool, np.bool_)) else number)
        return number
    if np.shape(number) != shape:
        raise ValueError(f'number takes one text per bar, of shape {shape}, got shape {np.shape(number)}')
    said = ['' if _missing(v) else str(v) for v in np.asarray(number, dtype = object).ravel()]
    return np.array(said, dtype = object).reshape(shape)


def _check_marker(marker):
    """Any other name would otherwise only fail once the figure is saved."""
    if marker not in marks.MARKERS:
        raise ValueError(f"Unknown marker {marker!r}; available: {', '.join(marks.MARKERS)}")


def _check_place(ha, va):
    """Where text stands from its point; another name would otherwise only fail once the figure is saved."""
    for name, v, known in (('ha', ha, ('left', 'center', 'right')),
                           ('va', va, ('baseline', 'bottom', 'center', 'top'))):
        if v not in known:
            raise ValueError(f"{name} has to be {', '.join(map(repr, known[:-1]))}, or {known[-1]!r}, got {v!r}")


def _check_tick_labels(ticks, labels):
    """Too few labels would otherwise only fail once the figure is saved, and too many would pass unnoticed."""
    if labels is not None and ticks is None:
        raise ValueError('Tick labels need the ticks they belong to')
    if labels is not None and len(labels) != len(ticks):
        raise ValueError(f'Ticks need one label each, got {len(ticks)} ticks and {len(labels)} labels')


def _check_lengths(x, y):
    """Different lengths would otherwise only fail once the figure is saved."""
    if max(x.ndim, y.ndim) > 1:
        raise ValueError(f'x and y take one series at a time, not a table of shape {(y if y.ndim > 1 else x).shape}; '
                         'draw each column in a call of its own')
    if x.shape != y.shape:
        raise ValueError(f'x and y have to be of the same length, got {x.size} and {y.size} values')


def _matched(method, **values):
    """The ends of a method's segments, one per segment each, where a single value holds for all of them."""
    n = {np.size(v) for v in values.values()} - {1}
    if len(n) > 1:
        raise ValueError('%s takes one value for all segments or one each, got %s' % (
            method, _listed(['%d %s' % (np.size(v), k) for k, v in values.items()])))
    return [np.broadcast_to(np.ravel(v), (next(iter(n), 1), )) for v in values.values()]


def _check_names(names, n):
    """A name per mark, or none, as a wrong count would only fail under the mouse."""
    if names is not None and len(names) != n:
        raise ValueError(f'names needs one name per mark, got {len(names)} for {n}')


def _spread_glyphs(placements, canvas, marks = (), ports = None, pad = 4.0, step = 3.0, radii = None, sure = None):
    """Places each drawing at the free spot nearest its anchor, all clear of each other, with short leaders that do not
    cross, from glycowork's _spread_glycans, which annotate_figure placed glycans with. `placements` holds (x, y, w, h,
    anchor x, anchor y) per drawing, (x, y) being its ink's natural top left corner, in points with y running down
    from the top of `canvas`, (width, height), the room they stay in; `marks` holds (x, y, weight) of what a drawing
    should rather not hide, and `ports` per drawing the (dx, dy, radius) from its corner of the symbols a leader may
    end on, its middle by default, and `radii` each anchor's own, a point's marker, from whose edge nearness counts.
    A drawing that `sure` holds True for hides nothing at its natural spot, where it needs no leader, and leaves it
    only for one that would cross it there.
    Gives the corners, the leaders as (x0, y0, x1, y1) or None, and how many leaders cross another, run through a
    drawing, or run long, and drawings hide the anchor of another or found room only past the canvas's right."""
    P = np.array(placements, dtype = float).reshape(-1, 6)
    n, (cw, ch) = len(P), canvas
    width = cw
    ports = [np.array([(w / 2, h / 2, min(w, h) / 2)]) if q is None or not len(q) else
             np.array(q, dtype = float).reshape(-1, 3) for q, (_, _, w, h, _, _) in zip(ports or [None] * n, P)]
    pos, ends = P[:, :2].copy(), np.full((n, 2), np.nan)
    sure = np.zeros(n, dtype = bool) if sure is None else np.asarray(sure, dtype = bool)
    placed = np.zeros(n, dtype = bool)
    edge, radii = min(2.0, pad), np.zeros(n) if radii is None else np.asarray(radii, dtype = float)
    soft = np.concatenate([np.asarray(marks, dtype = float).reshape(-1, 3),
                           np.column_stack([P[:, 4:6], np.full(n, 150.0)])])
    grid_w, grid_h = int(cw * 3 / step) + 8, int(ch / step) + 8
    cover = np.zeros((grid_h + 1, grid_w + 1))
    inside = ((soft[:, 0] >= 0) & (soft[:, 1] >= 0) & (soft[:, 0] < (grid_w - 1) * step) &
              (soft[:, 1] < (grid_h - 1) * step))
    np.add.at(cover, ((soft[inside, 1] / step).astype(int) + 1, (soft[inside, 0] / step).astype(int) + 1),
              soft[inside, 2])
    cover = cover.cumsum(0).cumsum(1)
    def hits_box(x0, y0, x1, y1, left, top, right, bottom):
        # Whether segments run through boxes, all broadcast together
        dx, dy = x1 - x0, y1 - y0
        lo = np.zeros(np.broadcast(dx, dy, left, right).shape)
        hi, hit = np.ones_like(lo), np.ones_like(lo, dtype = bool)
        for p, q in ((-dx, x0 - left), (dx, right - x0), (-dy, y0 - top), (dy, bottom - y0)):
            with np.errstate(divide = 'ignore', invalid = 'ignore'):
                r = q / p
            hit &= (p != 0) | (q >= 0)
            lo, hi = np.where(p < 0, np.maximum(lo, r), lo), np.where(p > 0, np.minimum(hi, r), hi)
        return hit & (lo <= hi)
    def crossed(x0, y0, x1, y1, u0, v0, u1, v1):
        # Whether segments cross each other, all broadcast together
        side = lambda ax, ay, bx, by, cx, cy: (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        return ((side(u0, v0, u1, v1, x0, y0) * side(u0, v0, u1, v1, x1, y1) < 0) &
                (side(x0, y0, x1, y1, u0, v0) * side(x0, y0, x1, y1, u1, v1) < 0))
    def port(i, xs, ys):
        # The symbol a leader runs to from the ink at (xs, ys), and how far its edge lies
        q = ports[i]
        cx, cy = xs[:, None] + q[:, 0], ys[:, None] + q[:, 1]
        gap = np.hypot(cx - P[i, 4], cy - P[i, 5]) - q[:, 2] - radii[i]
        k, row = gap.argmin(1), np.arange(len(xs))
        return cx[row, k], cy[row, k], np.maximum(gap[row, k], 0.0)
    def solid(i, skip = -1):
        # What the ink of drawing i has to keep clear of
        others = np.flatnonzero(placed & (np.arange(n) != i) & (np.arange(n) != skip))
        return others, np.column_stack([pos[others], pos[others] + P[others, 2:4]])
    def held(i, X, Y):
        # What the ink at (X, Y) would hide, leaving out its own anchor, which it may stand right beside
        gx0 = np.clip(((X - 3.0) / step).astype(int) + 1, 0, grid_w)
        gx1 = np.clip(((X + P[i, 2] + 3.0) / step).astype(int) + 1, 0, grid_w)
        gy0 = np.clip(((Y - 3.0) / step).astype(int) + 1, 0, grid_h)
        gy1 = np.clip(((Y + P[i, 3] + 3.0) / step).astype(int) + 1, 0, grid_h)
        own_x, own_y = int(P[i, 4] / step), int(P[i, 5] / step)
        near = ((gx0 <= own_x) & (own_x < gx1) & (gy0 <= own_y) & (own_y < gy1) if
                0 <= P[i, 4] < (grid_w - 1) * step and 0 <= P[i, 5] < (grid_h - 1) * step else False)
        return cover[gy1, gx1] - cover[gy0, gx1] - cover[gy1, gx0] + cover[gy0, gx0] - 150.0 * near
    def place(i):
        # The best spot for one drawing, given all others placed so far
        x0, y0, w, h, ax, ay = P[i]
        others, boxes = solid(i)
        drawn = others[~np.isnan(ends[others, 0])]
        a0, b0, a1, b1 = P[drawn, 4], P[drawn, 5], ends[drawn, 0], ends[drawn, 1]
        low_x, high_x, low_y, high_y = np.minimum(a0, a1), np.maximum(a0, a1), np.minimum(b0, b1), np.maximum(b0, b1)
        px, py = np.delete(P[:, 4], i), np.delete(P[:, 5], i)
        hi_x, hi_y = max(edge, cw - w - edge), max(edge, ch - h - edge)
        # Its natural spot, if free, right by its point, and hiding next to nothing, needs no search
        at_x, at_y, gap = np.array([x0]), np.array([y0]), 0.0 if sure[i] else pad
        if ((sure[i] or edge <= x0 <= hi_x and edge <= y0 <= hi_y and port(i, at_x, at_y)[2][0] < 9.0 and
             held(i, at_x, at_y)[0] <= 6.0) and not ((boxes[:, 0] - gap < x0 + w) & (boxes[:, 2] + gap > x0) &
                                                     (boxes[:, 1] - gap < y0 + h) & (boxes[:, 3] + gap > y0)).any()
                and not (len(drawn) and hits_box(a0, b0, a1, b1, x0 - 1.0, y0 - 1.0, x0 + w + 1.0,
                                                 y0 + h + 1.0).any())):
            return x0, y0
        best, best_cost, inner = None, np.inf, -1.0
        reach = 60.0 + max(w, h)
        while True:
            whole = edge >= ax - w - reach and hi_x <= ax + reach and edge >= ay - h - reach and hi_y <= ay + reach
            # Far from its point a drawing needs no fine placing, so a wide search looks at about as many places as a
            # narrow one
            size = ((min(hi_x, ax + reach) - max(edge, ax - w - reach)) *
                    (min(hi_y, ay + reach) - max(edge, ay - h - reach)) / step ** 2)
            pitch = step * max(1, int(max(size / 12000.0, 0.0) ** 0.5))
            xs = x0 + pitch * np.arange(np.ceil((max(edge, ax - w - reach) - x0) / pitch),
                                        np.floor((min(hi_x, ax + reach) - x0) / pitch) + 1)
            ys = y0 + pitch * np.arange(np.ceil((max(edge, ay - h - reach) - y0) / pitch),
                                        np.floor((min(hi_y, ay + reach) - y0) / pitch) + 1)
            xs = xs if len(xs) else np.array([min(max(x0, edge), hi_x)])
            ys = ys if len(ys) else np.array([min(max(y0, edge), hi_y)])
            free = np.ones((len(ys), len(xs)), dtype = bool)
            lefts = np.searchsorted(xs, boxes[:, 0] - pad - w, 'right')
            rights = np.searchsorted(xs, boxes[:, 2] + pad, 'left')
            tops = np.searchsorted(ys, boxes[:, 1] - pad - h, 'right')
            bottoms = np.searchsorted(ys, boxes[:, 3] + pad, 'left')
            for k in np.flatnonzero((lefts < rights) & (tops < bottoms)):
                free[tops[k]:bottoms[k], lefts[k]:rights[k]] = False
            rows, columns = np.nonzero(free)
            X, Y = xs[columns], ys[rows]
            d = np.maximum(np.hypot(np.maximum(np.maximum(X - ax, ax - X - w), 0.0),
                                    np.maximum(np.maximum(Y - ay, ay - Y - h), 0.0)) - radii[i], 0.0)
            # What the last, narrower search looked at needs no second look
            X, Y, d = X[d > inner], Y[d > inner], d[d > inner]
            if len(X):
                base = held(i, X, Y) + 0.02 * np.hypot(X - x0, Y - y0) + 30.0 * ((d < 3.0) & ((X != x0) | (Y != y0)))
                bound = base + d + d * d / 60.0
                # Beyond the best spots, a thin sample tells as much as all of them, as neighbors cross the same things
                order = np.argsort(bound, kind = 'stable')
                order = np.concatenate([order[:256], order[256::max(1, (len(order) - 256) // 512)]])
                for start in range(0, len(order), 256):
                    chunk = order[start:start + 256]
                    if bound[chunk[0]] >= best_cost:
                        break
                    gx, gy, gap = port(i, X[chunk], Y[chunk])
                    cost = base[chunk] + gap + gap * gap / 60.0
                    # What already costs more than the best spot so far needs no further look
                    keep = cost < best_cost
                    if not keep.any():
                        continue
                    chunk, gx, gy, gap, cost = chunk[keep], gx[keep], gy[keep], gap[keep], cost[keep]
                    hx, hy, lead = X[chunk], Y[chunk], gap >= 9.0
                    # Only what lies within reach of these spots and their leaders can meet them
                    x_lo, x_hi = min(hx.min(), ax) - 4.0, max(hx.max() + w, ax) + 4.0
                    y_lo, y_hi = min(hy.min(), ay) - 4.0, max(hy.max() + h, ay) + 4.0
                    seen = (low_x <= x_hi) & (high_x >= x_lo) & (low_y <= y_hi) & (high_y >= y_lo)
                    if seen.any():
                        u0, v0, u1, v1 = a0[seen][:, None], b0[seen][:, None], a1[seen][:, None], b1[seen][:, None]
                        cost = cost + 1000.0 * (crossed(u0, v0, u1, v1, ax, ay, gx, gy) & lead).sum(0)
                        cost = cost + 2000.0 * hits_box(u0, v0, u1, v1, hx - 1.0, hy - 1.0, hx + w + 1.0,
                                                        hy + h + 1.0).sum(0)
                    seen = (boxes[:, 0] <= x_hi) & (boxes[:, 2] >= x_lo) & (boxes[:, 1] <= y_hi) & (boxes[:, 3] >= y_lo)
                    if seen.any():
                        cost = cost + 2000.0 * (hits_box(ax, ay, gx, gy, boxes[seen, 0][:, None] - 1.0,
                                                         boxes[seen, 1][:, None] - 1.0, boxes[seen, 2][:, None] + 1.0,
                                                         boxes[seen, 3][:, None] + 1.0) & lead).sum(0)
                    seen = (px >= x_lo) & (px <= x_hi) & (py >= y_lo) & (py <= y_hi)
                    if seen.any():
                        qx, qy, vx, vy = px[seen][:, None], py[seen][:, None], gx - ax, gy - ay
                        k = np.clip(((qx - ax) * vx + (qy - ay) * vy) / np.maximum(vx * vx + vy * vy, 1e-9), 0, 1)
                        cost = cost + 40.0 * ((np.hypot(ax + k * vx - qx, ay + k * vy - qy) < 3.5) & lead).sum(0)
                    j = int(np.argmin(cost))
                    if cost[j] < best_cost:
                        best, best_cost = (hx[j], hy[j]), cost[j]
            if best is not None and (whole or best_cost <= reach + reach * reach / 60.0):
                return best
            if whole:
                # Nowhere left within the canvas: a column of its own to its right
                return max([cw] + [box[2] for box in boxes]) + pad, max(edge, min(y0, ch - h - edge))
            inner, reach = reach, reach * 2
    def settle(i, x, y):
        # Puts drawing i at (x, y), with its leader
        pos[i], placed[i] = (x, y), True
        ex, ey, gap = port(i, np.array([x]), np.array([y]))
        ends[i] = (ex[0], ey[0]) if gap[0] >= 9.0 and not (sure[i] and np.allclose(pos[i], P[i, :2])) else (
            np.nan, np.nan)
    def tangled():
        # Pairs of drawings whose leaders cross, leaders running through another drawing by (drawing, drawing it runs
        # through), drawings over the anchor of another by (drawing, whose anchor), and drawings whose leader runs long
        have = np.flatnonzero(~np.isnan(ends[:, 0]))
        a0, b0, a1, b1 = P[have, 4], P[have, 5], ends[have, 0], ends[have, 1]
        crossing = crossed(a0[:, None], b0[:, None], a1[:, None], b1[:, None], a0, b0, a1, b1)
        through = hits_box(a0[:, None], b0[:, None], a1[:, None], b1[:, None], pos[:, 0], pos[:, 1],
                           pos[:, 0] + P[:, 2], pos[:, 1] + P[:, 3])
        through[np.arange(len(have)), have] = False
        over = ((pos[:, :2, None] < P[:, 4:6].T) & (P[:, 4:6].T < (pos + P[:, 2:4])[:, :, None])).all(axis = 1)
        over[np.arange(n), np.arange(n)] = False
        return ([(have[i], have[j]) for i, j in zip(*np.nonzero(np.triu(crossing, 1)))],
                [(have[i], j) for i, j in zip(*np.nonzero(through))] + list(zip(*np.nonzero(over))),
                have[np.hypot(a1 - a0, b1 - b0) > 0.25 * ch].tolist())
    def score():
        # Tangles first, with drawings past the canvas's right, then how far the leaders run
        return (sum(map(len, tangled())) + int((pos[:, 0] + P[:, 2] > width + 0.5).sum()),
                float(np.hypot(*(ends - P[:, 4:6]).T)[~np.isnan(ends[:, 0])].sum()))
    for _ in range(3):
        moved = False
        for i in sorted(range(n), key = lambda i: (not sure[i], -P[i, 2] * P[i, 3], i)):
            spot = place(i)
            moved |= not (placed[i] and np.allclose(spot, pos[i]))
            settle(i, *spot)
            cw = max(cw, spot[0] + P[i, 2] + edge)
        # Two crossing leaders uncross when their drawings trade places, if each fits where the other stood
        for i, j in tangled()[0]:
            spots = pos[[j, i]] + (P[[j, i], 2:4] - P[[i, j], 2:4]) / 2
            fits = [edge <= x and x + P[k, 2] + edge <= cw and edge <= y and y + P[k, 3] + edge <= ch and not (
                (boxes[:, 0] - pad < x + P[k, 2]) & (boxes[:, 2] + pad > x) & (boxes[:, 1] - pad < y + P[k, 3]) &
                (boxes[:, 3] + pad > y)).any() for k, (x, y), boxes in ((i, spots[0], solid(i, j)[1]),
                                                                       (j, spots[1], solid(j, i)[1]))]
            (xi, yi), (xj, yj) = spots
            if all(fits) and not (xi < xj + P[j, 2] + pad and xj < xi + P[i, 2] + pad and yi < yj + P[j, 3] + pad and
                                  yj < yi + P[i, 3] + pad):
                settle(i, xi, yi)
                settle(j, xj, yj)
                moved = True
        if not moved:
            break
    best = (score(), pos.copy(), ends.copy())
    # Whatever is still tangled, and what stands around a leader too long, starts over among the others, the farthest
    # from its anchor first
    stale = 0
    for attempt in range(4):
        if best[0][0] == 0 or stale == 2:
            break
        pairs, through, far = tangled()
        again = {int(k) for pair in pairs + through for k in pair} | set(far)
        for i in far:
            again |= {int(k) for k in np.argsort(np.hypot(*(pos + P[:, 2:4] / 2 - P[i, 4:6]).T))[:4]}
        again = sorted(again)
        gaps = np.hypot(*(np.nan_to_num(ends, nan = 0.0) - P[:, 4:6]).T) * ~np.isnan(ends[:, 0])
        placed[again], ends[again] = False, np.nan
        for i in sorted(again, key = lambda i: ((-gaps[i] if attempt % 2 == 0 else gaps[i]), i)):
            spot = place(i)
            settle(i, *spot)
            cw = max(cw, spot[0] + P[i, 2] + edge)
        stale += 1
        if (now := score()) < best[0]:
            best, stale = (now, pos.copy(), ends.copy()), 0
    (tangles, _), pos, ends = best
    leaders = [None if np.isnan(ex) else (ax, ay, ex, ey) for (ax, ay), (ex, ey) in zip(P[:, 4:6].tolist(),
                                                                                       ends.tolist())]
    return pos.tolist(), leaders, tangles


class Axes:
    def __init__(self, figure, pal):
        self.figure, self.pal = figure, pal
        self.artists, self.legend_items, self._legend_opts, self._entitled = [], [], None, {}
        # The legend's entries whose points say what a size stands for
        self._measures = set()
        # How far labels that name series directly were moved by hand, by label, in points
        self._legend_size, self._nudge = None, {}
        # The plot's height that notes above the plot took their room from, None until a layout has placed the axes
        self._note_h = None
        # The artists each legend entry names, by its index, for naming them directly; where the legend's entries go
        # once that is settled, those it still shows, and how far labels at line ends reach past the plot
        self._sources, self._legend_fallback = {}, 'below'
        # The artists each legend entry stands for, by its index, which a highlight and an interactive SVG find by its
        # label: those it names directly and more, such as a line's markers, or bars that are named in a legend
        self._members = {}
        self._legend_loc, self._legend_keep, self._direct_room, self._direct_spots = None, [], 0.0, (None, {})
        self._xlim, self._ylim = None, None
        self.xlabel, self.ylabel, self.title_text = '', '', ''
        self._title_fixed, self._title_pad, self._title_raw, self._title_maker = None, None, '', None
        self._xticks, self._yticks, self._xtl, self._ytl = None, None, None, None
        self._tick_size = None
        self._xfmt, self._yfmt = None, None
        self._label_size, self._label_pad = {'x': None, 'y': None}, {'x': None, 'y': None}
        self._xemph, self._yemph = {}, {}
        self._tick_opts, self._spine_set = {'x': {}, 'y': {}}, {}
        self._xrot, self._yright = 0.0, False
        # How far glyph labels of each axis shrank to fit between their ticks, and what a legend's entries draw as
        self._gscale, self._legend_glyphs, self._tick_shrink = {'x': 1.0, 'y': 1.0}, None, {'x': 1.0, 'y': 1.0}
        # Glyph labels of y in one column, or staggered in two where neighbors would crowd
        self._glyph_spots, self._gcols, self._full = (None, {}), 1, {'x': ([], []), 'y': ([], [])}
        # The last placement of spread glyphs made in full: their notes, their points on the page, and their spots,
        # from which a window's gesture moves them
        self._glyph_settled = ((), [], {})
        # The same for labels with spread = 'free'
        self._name_spots, self._name_settled = (None, {}), ((), [], {})
        # Which points the density fields hide, for the page as laid out (see hidden)
        self._hidden_points = (None, {})
        self._xscale, self._yscale = 'linear', 'linear'
        self._xwarp, self._ywarp = WARPS['linear'], WARPS['linear']
        # For polar axes, how much of x one turn is, which x is at the top, and whether x runs clockwise, and the radius
        # that the last placing gave the circle
        self._polar, self._radius, self._around = None, None, False
        # How long a unit of y is beside one of x, where the plot keeps its proportions
        self._aspect = None
        # Whether an axis's tick labels are numbers, set in tabular figures and lined up on their decimal points
        self._numbers = {'x': False, 'y': False}
        self._xinv, self._yinv = False, False
        self._cycle = 0
        self._cats = {'x': {}, 'y': {}}
        # Whether an axis shows dates, which any dates plotted along it make it
        self._dates = {'x': False, 'y': False}
        # How many automatic ticks an axis takes, None for as many as it would by itself, and which dates it leaves out,
        # as fitting their labels last chose
        self._tick_n, self._date_drop = {'x': None, 'y': None}, {'x': set(), 'y': set()}
        # Where a box, strip, or violin of hue sits, by (category, hue level), for brackets
        self._dodged = {}
        self._hidden = set()
        self._xmargin, self._ymargin = 0.05, 0.05
        self._scale, self._cbar = None, None
        # How far brackets stretch the y axis upward on the page, from its other end, in its own scale
        self._lift = {'x': 1.0, 'y': 1.0}
        self._over, self._over_plain = [0.0, 0.0], -math.inf
        self._ridge_labels = None
        self._fixed, self._cell, self._span, self._legend_y, self._align = None, None, (1, 1), None, {}
        # For an inset, the axes it lies on, and whether it shows their marks enlarged
        self._inset, self._small = None, (None, None, None)
        # Whether a schematic on these axes may take as much room as it needs across the page and down it
        self._free = (False, False)
        self.rect = self._room = (0.0, 0.0, 1.0, 1.0)
        # Room over the plot for a composed panel's letter and heading, set by Figure._layout for a panel's top row
        self._lead = 0.0
        # Whether a composed page shows this legend's entries in another panel's legend already (see Figure._layout)
        self._merged = False
        # The axes its legend stands for, how it is set beyond its place, the entries given by hand, the names set in
        # bold with their colors, the plot call that set it, and where it was drawn last
        self._served, self._legend_asked, self._legend_given = [self], {}, None
        self._legend_bold, self._legend_call, self._legend_drawn = {}, None, None
        # The right edge of the cell a title fits where columns lie to its right, from the last placing (_fit_labels)
        self._title_room = None
        # Axes whose limits these share, and whether their tick labels and name stay hidden as an inner panel's
        self._share, self._outer = {'x': [self], 'y': [self]}, {'x': False, 'y': False}
        self.grid_on = pal.grid
        self.show_all = (False, False)
        # What a highlight keeps in full shade, for artists whose own call set none
        self._focus = None
        # The orders of artists that a build-up has not revealed yet (Figure.build): they count for limits, layout, and
        # legend as ever, and only draw nothing, so that every step of a build shares one page
        self._veil = frozenset()

    # --- data helpers ---
    def _next_color(self, color):
        if color is not None:
            return self.pal.color(color)
        c = self.pal.colors(16)[self._cycle % 16]
        self._cycle += 1
        return c

    def _pos(self, vals, axis):
        """Numeric positions; dates become day numbers, and strings categories, in order of first appearance, with their
        own tick labels."""
        days = _days(vals)
        if days is not None:
            self._dates[axis] = True
            return days
        arr = np.asarray(vals)
        if (found := _gapped(arr)) is not None:
            return found
        if arr.dtype.kind in 'US' or arr.dtype == object:
            cats = self._cats[axis]
            for v in arr.ravel():
                cats.setdefault(str(v), len(cats))
            return np.array([cats[str(v)] for v in arr.ravel()], dtype = float).reshape(arr.shape)
        return arr.astype(float)

    def _at(self, v, axis):
        """Values along an axis as floats, one or many, of which dates are day numbers, as `_pos` gives them, and a name
        is the place of a category, of a tick label set by hand, or, as (category, hue level), of a group with hue."""
        if isinstance(v, tuple) and tuple(map(str, v)) in self._dodged:
            return np.asarray(self._dodged[tuple(map(str, v))])
        if isinstance(v, str):
            ticks, labels = (self._xticks, self._xtl) if axis == 'x' else (self._yticks, self._ytl)
            if v in self._cats[axis]:
                return np.asarray(float(self._cats[axis][v]))
            if labels is not None and v in labels:
                return np.asarray(float(ticks[labels.index(v)]))
            try:
                return np.asarray(float(v))
            except ValueError:
                raise ValueError(f'{v!r} is neither a category nor a tick label of {axis}, which has '
                                 f'{_listed([repr(k) for k in labels or self._cats[axis]]) or "none"}') from None
        days = _days(v)
        if days is None:
            return np.asarray(v, dtype = float) if (found := _gapped(v)) is None else found
        self._dates[axis] = True
        return days

    def _several(self, color):
        """The colors of a list of them, or None for a single one, which three or four numbers are too."""
        if isinstance(color, (list, tuple, np.ndarray)) or hasattr(color, 'to_numpy'):
            several = list(color)
            if several and not all(isinstance(v, numbers.Real) for v in several):
                return [self.pal.color(k) for k in several]

    def _shades(self, color, n):
        """One color per mark: a color for all of them, the next of the palette's for None, or several in turn."""
        several = self._several(color)
        return ([self._next_color(color)] * n if several is None else
                [several[i % len(several)] for i in range(n)])

    def _marked(self, axis, ticks, labels, emphasis):
        """Ticks set by hand as positions, of which categories may go by name, their labels as text, and the color of
        each label that stands out, checked at the call."""
        _check_tick_labels(ticks, labels)
        if ticks is not None and _days(ticks) is None and any(isinstance(v, str) for v in ticks):
            labels = ticks if labels is None else labels
            ticks = [float(self._at(v, axis)) for v in ticks]
        elif ticks is not None:
            ticks = list(self._at(ticks, axis) if _days(ticks) is not None else ticks)
        for color in (emphasis or {}).values():
            self.pal.color(color)
        return (ticks, None if labels is None else [str(v) for v in labels],
                {str(k): v for k, v in (emphasis or {}).items()})

    def _dated(self, axis):
        """Whether an axis shows dates, as any of the axes sharing it does."""
        return any(ax._dates[axis] for ax in self._share[axis])

    def _add(self, kind, z, **kw):
        if kw.get('dash') is not None:
            kw['dash'] = _dashed(kw['dash'])
        if self._polar:
            _check_bends(dict(kind = kind, **kw))
        self.artists.append(dict(kind = kind, z = z, order = len(self.artists), **kw))

    def _labeled(self, label, rgb, kind = 'patch', marker = 'o', area = 36.0, source = None, members = None):
        """A legend entry; `marker` holds a point's shape, or a line's dash, `source` the artists it names, where a
        label beside them can name them instead, and `members` all the artists it stands for, by default `source`."""
        if label is not None and rgb is not None:
            marker = _dashed(marker) if kind == 'line' else marker
            self.legend_items.append((str(label), rgb, kind, marker, area))
            if source:
                self._sources[len(self.legend_items) - 1] = source
            if members or source:
                self._members[len(self.legend_items) - 1] = members or source

    def _by_level(self, colors, levels):
        """One color per level of hue: the palette's most distinct ones, a list's in turn, or a dict's by level."""
        if isinstance(colors, dict):
            return [self.pal.color(v) for v in _named_for('colors', colors, levels).values()]
        return self.pal.contrast(len(levels)) if colors is None else self._shades(colors, len(levels))

    # --- plotting ---
    def plot(self, x = None, y = None, color = None, lw = None, label = None, marker = False, alpha = 1.0, dash = None,
             ms = 42, z = 4, clip = True, y_fraction = False, offset = None, label_at = 'end', name = None, data = None,
             hue = None, colors = None, hue_order = None, legend = 'direct', c = None, cmap = 'sequential', vmin = None,
             vmax = None):
        """A line, with markers at its points if `marker` is True or a marker name; a NaN breaks it. Values alone run
        along their count, or a pandas Series along its index. From a table, given first or as `data`, `x`, `y`, and
        `hue` name columns: a line per level of hue, in `hue_order`, or per column where `y` lists several or none is
        named, through the rows as they come, each in its shade of `colors` and named as `legend` has it (False for
        none); lineplot is for a table with several values at one x. `y_fraction` reads y as fractions of the axes'
        height and `offset` moves each point by (dx, dy) points, which together tie a line to a position beyond the
        data. With clip = False it may leave the axes, and shows while all its x are within the x limits. Its label
        names it directly at its right end, or with label_at = 'peak' over its highest point, as a density curve reads.
        `name` is what it belongs to, one name or several, as a leader does to its peak: it is drawn nowhere, but a
        highlight or an interactive SVG lights the line up with what has that name. `c` holds a number or a date per
        point that colors the line along its way through a palette scale, `cmap`, between `vmin` and `vmax`, as in
        scatter: its own y, which has it heat up as it climbs, or time, a temperature, or a distance; call `colorbar` to
        show it."""
        if label_at not in ('end', 'peak'):
            raise ValueError(f"A line's label goes at its 'end' or its 'peak', got {label_at!r}")
        wide = data is not None and (y is None or not isinstance(y, str) and np.ndim(y) == 1 and
                                     all(isinstance(k, str) for k in y))
        if c is not None:
            if wide or hue is not None:
                raise ValueError('c colors one line along its way, so lines for levels of hue or several columns take '
                                 'a call each')
            if dash not in (None, '-', 'solid'):
                raise ValueError('A line colored along its way is solid, as its color would break where its dashes do')
            _check_cmap(cmap)
        if wide or hue is not None:
            if wide and hue is not None:
                raise ValueError('hue splits one column of values, y, into lines')
            along, x = x, _column(data, x) if x is not None else getattr(data, 'index', None)
            if wide:
                keys = [k for k in data if _numeric(data[k]) and not (isinstance(along, str) and k == along)
                        ] if y is None else list(y)
                lines = [(str(k), slice(None), _column(data, k)) for k in keys]
            else:
                values = _column(data, y)
                hues, keys = _levels(_column(data, hue), hue_order)
                x = np.arange(len(values)) if x is None else x
                if not len(hues) == np.size(x) == len(values):
                    raise ValueError(f'plot takes one x, y, and hue per point, got {np.size(x)}, {len(values)}, and '
                                     f'{len(hues)}')
                lines = [(k, np.flatnonzero(hues == k), values) for k in keys]
            shades = self._by_level(colors, [k for k, _, _ in lines])
            for (k, on, values), rgb in zip(lines, shades):
                at = np.arange(len(values)) if x is None else x
                self.plot(np.asarray(at)[on], np.asarray(values)[on], color = rgb, lw = lw, label = k, marker = marker,
                          alpha = alpha, dash = dash, ms = ms, z = z, clip = clip, y_fraction = y_fraction,
                          offset = offset, label_at = label_at, name = name)
            if legend:
                self.legend(legend)
            return self
        x, y = _column(data, x), _column(data, y)
        if x is None and data is not None:
            x = getattr(data, 'index', range(len(y)))
        if x is None:
            raise ValueError('plot takes the values of a line, or x and y')
        if y is None:
            # A pandas Series brings its x along, while a list's `index` is a method
            index = getattr(x, 'index', None)
            x, y = np.arange(len(x)) if index is None or callable(index) else index, x
        x, y = np.atleast_1d(self._pos(x, 'x')), np.atleast_1d(self._pos(y, 'y'))
        _check_lengths(x, y)
        graded = {}
        if c is not None:
            c, dated = _scalable(_column(data, c))
            if c.shape != x.shape:
                raise ValueError(f'c has to hold one number per point, got {np.size(c)} for {x.size} points')
            seen = np.isfinite(c) & np.isfinite(x) & np.isfinite(y)
            lo, hi = _scale_ends(vmin, vmax, c[seen])
            self._scale = dict(cmap = cmap, lo = lo, hi = hi, dated = dated)
            graded = dict(c = (c - lo) / (hi - lo if hi > lo else 1.0), cmap = cmap, mapped = True)
            shade = lambda t: tuple(float(v) for v in getattr(self.pal, cmap)(min(max(float(t), 0.0), 1.0)))
            # Its name takes the color that the line has where the name stands
            last = 0 if not seen.any() else np.flatnonzero(seen)[-1 if label_at == 'end' else np.argmax(y[seen])]
            rgb = shade(graded['c'][last]) if seen.any() else self.pal.color(self.pal.muted)
        else:
            rgb = self._next_color(color)
        self._add('line', z, x = x, y = y, rgb = rgb, lw = lw, alpha = alpha, dash = dash, clip = clip,
                  frac = y_fraction, offset = None if offset is None else
                  np.broadcast_to(np.asarray(offset, dtype = float), (len(x), 2)),
                  at = label_at, names = _names(name), **graded)
        line, made = self.artists[-1], len(self.artists)
        if marker:
            marker = 'o' if marker is True else marker
            _check_marker(marker)
            # Placed as the line is, and part of what it belongs to; on a line with a scale, a step of it at a time
            steps = np.round(np.clip(graded['c'], 0.0, 1.0) * 24) if graded else np.zeros(x.size)
            for step in np.unique(steps[np.isfinite(steps)]):
                on = slice(None) if not graded else steps == step
                self._add('points', z + 1, x = x[on], y = y[on], s = ms, rgb = shade(step / 24) if graded else rgb,
                          alpha = alpha, marker = marker, edge = None, gid = None, clip = clip, frac = y_fraction,
                          offset = None if line['offset'] is None else line['offset'][on], of = line['names'],
                          rides = line['order'], **({'mapped': True} if graded else {}))
        self._labeled(label, rgb, 'line', dash, source = [line], members = [line] + self.artists[made:])
        return self

    def step(self, x, y, where = 'pre', color = None, lw = None, label = None, alpha = 1.0, dash = None, z = 4,
             clip = True, data = None):
        """A line of steps, as in matplotlib, for counts, cumulative distributions, and survival curves: with where =
        'pre' each y holds from the x before it up to its own, with 'post' from its own x up to the next, and with 'mid'
        between the midpoints around it. From a table, `data`, x and y name columns."""
        if where not in ('pre', 'post', 'mid'):
            raise ValueError(f"A step's where has to be 'pre', 'post', or 'mid', got {where!r}")
        x, y = _column(data, x), _column(data, y)
        x, y = np.atleast_1d(self._pos(x, 'x')), np.atleast_1d(self._pos(y, 'y'))
        _check_lengths(x, y)
        if where == 'mid' and x.size > 1:
            edges = np.r_[x[0], (x[:-1] + x[1:]) / 2, x[-1]]
            xs, ys = np.repeat(edges, 2)[1:-1], np.repeat(y, 2)
        elif where == 'pre':
            # Each corner repeats a point, taking its x from one neighbor and its y from the other
            xs, ys = np.repeat(x, 2)[:-1], np.repeat(y, 2)[1:]
        else:
            xs, ys = np.repeat(x, 2)[1:], np.repeat(y, 2)[:-1]
        return self.plot(xs, ys, color = color, lw = lw, label = label, alpha = alpha, dash = dash, z = z, clip = clip)

    def scatter(self, x, y, s = 30, color = None, c = None, label = None, alpha = 1.0, cmap = 'sequential', vmin = None,
                vmax = None, z = 3, marker = 'o', edge = None, gid = None, hue = None, style = None, size = None,
                sizes = (20.0, 160.0), colors = None, markers = None, hue_label = None, style_label = None,
                size_label = None, legend = 'direct', names = None, rasterized = False, density = True,
                highlight = None, hue_order = None, data = None, size_norm = None, annotate = None):
        """Points, as in seaborn's scatterplot. From a table, given first or as `data`, `x`, `y`, `hue`, `style`,
        `size`, `names`, `s`, and `c` may name columns. `hue`, `style`, and `size` hold one value per point and map to
        color, marker shape, and area. Each color's points are named in its color at their middle, where they hold
        together apart from the others, and the rest in a legend at the right, or all of it in a legend at `legend`, a
        legend's place. `s` is their area, for all or one each, as `color` may be. Numbers in `size` run over the areas
        in `sizes`, from their smallest to their largest or between the two in `size_norm`, and names take areas
        between those in turn, or from a {value: area} dict. Numeric `hue` with many
        values, or `c`, maps through a palette scale; call `colorbar` to show it. `colors` and `markers` are lists or
        {value: name} dicts. `edge` is (color, width), which with color = 'none' draws hollow rings. `names` holds one
        label per point, which draws nothing but tells a viewer such as slate what the point under the mouse is. Hue
        levels follow `hue_order`, else a categorical's own order, else numbers by size, else first appearance, as in
        boxplot, and points without one are gray. Where `style` or `size` repeats `hue`, one legend entry per level
        shows them together. `annotate` writes the names it lists beside their points, or with True
        all of them, each on the free spot nearest its point (see annotate's spread = 'free'), as a volcano's top genes.
        `rasterized` makes all the points one image in PDF and SVG, at 300 dpi
        for True or at the dpi given, which keeps tens of thousands of points light, while axes and text stay vector.
        Where points pile up past telling them apart, a map of their density takes over from them, in bands of their
        color's shades set apart by hairlines of the page, while points stay wherever the data are sparse; `density =
        False` keeps every point, as does a color scale from `c`, whose colors are data. `highlight` keeps the hue
        levels or points it names, by their `names`, in full shade, and the rest recede (see Axes.highlight)."""
        if data is not None:
            # A legend of several sections heads each with its column's name
            hue_label, style_label, size_label = (v or (k if isinstance(k, str) else None) for v, k in (
                (hue_label, hue), (style_label, style), (size_label, size)))
        x, y, s, c, hue, style, size, names = (_column(data, v) for v in (x, y, s, c, hue, style, size, names))
        x, y = np.atleast_1d(self._pos(x, 'x')), np.atleast_1d(self._pos(y, 'y'))
        _check_lengths(x, y)
        if names is not None:
            names = np.atleast_1d(np.asarray(names, dtype = object))
            if names.shape != x.shape:
                raise ValueError(f'names has to hold one label per point, got {names.size} for {x.size} points')
        if annotate is not None and annotate is not False:
            if names is None:
                raise ValueError('annotate writes the names of points, which `names` gives')
            chosen = {str(v) for v in names} if annotate is True else set(_names(annotate))
            if missing := sorted(chosen - {str(v) for v in names}):
                raise ValueError(f'annotate lists {missing[0]!r}, which none of the points is called')
            for px, py, name in zip(x, y, names):
                if str(name) in chosen and not _missing(name) and math.isfinite(px + py):
                    self.annotate(str(name), (px, py), spread = 'free')
        _check_marker(marker)
        if np.ndim(alpha):
            raise ValueError('scatter takes one alpha for all its points; draw points of another alpha in a scatter '
                             'call of their own')
        # A point whose size is missing or below zero is left out, as one of zero is
        s = float(s) if np.ndim(s) == 0 else np.maximum(np.nan_to_num(_floats(s), nan = 0.0), 0.0)
        for what, v in (('hue', hue), ('style', style), ('size', size)):
            if v is not None and np.size(v) != x.size:
                raise ValueError(f'{what} has to hold one value per point, got {np.size(v)} for {x.size} points')
        if np.size(s) not in (1, x.size):
            raise ValueError(f'scatter takes one size for all its points or one each, got {np.size(s)} for {x.size}')
        several = self._several(color)
        if several is not None and len(several) not in (1, x.size):
            raise ValueError(f'scatter takes one color for all its points or one each, got {len(several)} for '
                             f'{x.size}; hue colors them by group')
        edge = None if edge is None else (self.pal.color(edge[0]), edge[1])
        # The resolution, and the call's first artist, which draws the image for all of them
        raster = (300.0 if rasterized is True else float(rasterized), len(self.artists)) if rasterized else None
        if hue is not None and _numeric(hue) and len(np.unique(_floats(hue))) > 8:
            c, hue = hue, None
        # The call's first artist, which lays the fields of where its points pile up under all of them
        crowd = len(self.artists) if density and c is None else None
        if hue is None and style is None and size is None and c is None:
            # Points of one color together, as they pile up into one field, in the order their colors first appear
            shades = [self._next_color(color)] if several is None else list(dict.fromkeys(several))
            for rgb in shades:
                on = slice(None) if len(shades) == 1 else np.array([v == rgb for v in several])
                self._add('points', z, x = x[on], y = y[on], s = s if np.ndim(s) == 0 or np.size(s) == 1 else s[on],
                          rgb = rgb, alpha = alpha, marker = marker, edge = edge, gid = gid,
                          names = None if names is None else names[on], raster = raster, crowd = crowd,
                          focus = _keyset(highlight))
            self._labeled(label, shades[0], 'point', marker, source = self.artists[-len(shades):])
            return self
        if several is not None and len(several) > 1:
            raise ValueError('A color for each point leaves none for hue, style, size, or c to give; colors names '
                             "hue's")
        n = len(x)
        if c is not None:
            _check_cmap(cmap)
            given, (c, dated) = c, _scalable(c)
            if any(isinstance(u, str) for u in np.asarray(given, dtype = object).ravel()[np.isnan(c)]):
                raise ValueError('c gives each point a number, which cmap colors; color takes the colors themselves, '
                                 'one for all points or one each')
            if c.size not in (1, x.size):
                raise ValueError(f'c has to hold one number per point, got {c.size} for {x.size} points')
            c = np.broadcast_to(c, x.shape)
            lo, hi = _scale_ends(vmin, vmax, c[np.isfinite(c)])
            levels = np.round((c - lo) / (hi - lo if hi > lo else 1.0) * 24)
            self._scale = dict(cmap = cmap, lo = lo, hi = hi, dated = dated)
        (hues, hue_levels), (styles, style_levels) = [
            (np.full(n, '', dtype = object), ['']) if v is None else _levels(v, order)
            for v, order in ((hue, hue_order), (style, None))]
        if isinstance(colors, dict):
            hue_rgb = {k: self.pal.color(v) for k, v in _named_for('colors', colors, hue_levels).items()}
        elif colors is not None:
            hue_rgb = dict(zip(hue_levels, self._shades(colors, len(hue_levels))))
        elif hue is not None:
            hue_rgb = dict(zip(hue_levels, self.pal.contrast(len(hue_levels))))
        else:
            hue_rgb = {'': self.pal.color(self.pal.muted) if c is not None else
                       several[0] if several else self._next_color(color)}
        if style is None:
            style_marker = {'': marker}
        elif isinstance(markers, dict):
            style_marker = _named_for('markers', markers, style_levels)
        else:
            order = list(marks.MARKERS) if markers is None else list(markers)
            style_marker = {k: order[i % len(order)] for i, k in enumerate(style_levels)}
        for v in style_marker.values():
            _check_marker(v)
        # Points without a level stay, unnamed, in gray and in the call's own marker
        hue_rgb[None], style_marker[None] = self.pal.color(self.pal.muted), marker
        area = np.broadcast_to(np.asarray(s, dtype = float), x.shape)
        size_key, size_of = [], None
        if size is not None:
            if _numeric(size):
                v = _floats(size)
                known = v[np.isfinite(v)]
                low, high = size_norm or ((known.min(), known.max()) if known.size else (0.0, 0.0))
                span = (sizes[1] - sizes[0]) / (high - low if high > low else 1.0)
                scale = lambda u: sizes[0] + (np.asarray(u) - low) * span
                area = np.where(np.isfinite(v), scale(v), 0.0)
                ticks = nice_ticks(float(low), float(high), 4) if known.size else []
                size_key = [(name, float(scale(t))) for name, t in zip(tick_labels(ticks), ticks)]
            else:
                # Not `names`, which holds the points' own labels; a point without a level has no size
                size_of, kinds = _levels(size, None)
                steps = _named_for('sizes', sizes, kinds) if isinstance(sizes, dict) else dict(zip(
                    kinds, np.linspace(*sizes, max(len(kinds), 2)).tolist()))
                area = np.array([0.0 if u is None else steps[u] for u in size_of], dtype = float)
                size_key = [(k, float(v)) for k, v in steps.items()]
        by_hue, seen = {}, set()
        for h in [*hue_levels, None]:
            for st in [*style_levels, None]:
                m = (hues == h) & (styles == st)
                # A mapped color makes one group per step of its scale
                groups = [(m, hue_rgb[h])] if c is None else [
                    (m & (levels == level), tuple(getattr(self.pal, cmap)(level / 24)))
                    for level in np.unique(levels[m & np.isfinite(levels)])]
                for chosen, rgb in groups:
                    if chosen.any():
                        self._add('points', z, x = x[chosen], y = y[chosen], s = area[chosen], rgb = rgb, alpha = alpha,
                                  marker = style_marker[st], edge = edge, gid = gid,
                                  names = None if names is None else names[chosen], raster = raster, crowd = crowd,
                                  mapped = c is not None, focus = _keyset(highlight))
                        by_hue.setdefault(h, []).append(self.artists[-1])
                        seen.add(st)
        # Where one grouping sets several of color, shape, and area, as color and shape together tell groups apart for
        # every reader, one entry per level shows them all
        styled = style is not None and hue is not None and np.array_equal(hues, styles)
        first = hues if hue is not None else styles if style is not None else None
        sized = size_of is not None and first is not None and np.array_equal(first, size_of)
        areas = dict(size_key) if sized else {}
        sections = (hue is not None) + (style is not None and not styled) + (size is not None and not sized)
        plain = self.pal.color(self.pal.muted) if hue is not None else hue_rgb['']
        if hue is None:
            self._labeled(label, plain, 'point', marker, source = by_hue.get(''))
        if hue is not None:
            if sections > 1 and any(h in by_hue for h in hue_levels):
                self.legend_items.append((hue_label or 'Color', None, 'header', 'o', 0.0))
            for h in (h for h in hue_levels if h in by_hue):
                self._labeled(h, hue_rgb[h], 'point', style_marker[h] if styled else marker, areas.get(h, 36.0),
                              source = by_hue[h])
        if style is not None and not styled:
            if sections > 1 and any(st in seen for st in style_levels):
                self.legend_items.append((style_label or 'Shape', None, 'header', 'o', 0.0))
            for st in (st for st in style_levels if st in seen):
                self._labeled(st, plain, 'point', style_marker[st], areas.get(st, 36.0) if hue is None else 36.0)
        if size is not None and not sized:
            # Numbers alone would not say of what
            if (sections > 1 or size_label) and size_key:
                self.legend_items.append((size_label or 'Size', None, 'header', 'o', 0.0))
            for name, a in size_key:
                self._labeled(name, plain, 'point', marker, a)
        if size is not None:
            self._measures |= {name for name, _ in size_key}
        if legend and sections:
            self.legend(legend)
            self._legend_fallback = 'right'
        return self

    def bar(self, x = None, height = None, width = None, bottom = 0.0, color = None, label = None, alpha = 1.0,
            stacked = False, z = 3, highlight = None, data = None, y = None, hue = None, colors = None, order = None,
            hue_order = None, yerr = None, number = False, legend = 'right'):
        """Vertical bars; several colors go to the bars in turn, and string positions become category labels. `width`
        can hold one value per bar, and on an axis of dates a span of time. A {category: height} dict or a pandas Series
        brings both. From a table, given first or as `data`, `x`, `y` (or `height`), `hue`, and `yerr` name columns of
        one row per bar, in the `order` of categories given: the levels of hue stand side by side in each category, or
        with `stacked` on top of each other, in `hue_order` and `colors`, under a `legend`; barplot draws bars from the
        replicates themselves. `yerr` puts an error bar on each, one length for all, one per bar, or two rows of those,
        for below and above. `number` writes each height on top of its bar, or within it where they are stacked, to
        three digits, or as a format such as '{:.1f}' or a function gives it, or what a text per bar says, given as a
        list or by its column's name. `highlight` keeps the categories it names
        in full shade, or all with the bars' label, and the rest recede (see Axes.highlight)."""
        return self._bars(False, x, y if height is None else height, width, bottom, color, label, alpha, stacked, z,
                          highlight, data, hue, colors, order, hue_order, yerr, number, legend)

    def barh(self, y = None, width = None, height = None, left = 0.0, color = None, label = None, alpha = 1.0,
             stacked = False, z = 3, highlight = None, data = None, x = None, hue = None, colors = None, order = None,
             hue_order = None, xerr = None, number = False, legend = 'right'):
        """Horizontal bars; `height` can hold one value per bar. With dates as `left` and spans of time as `width`, they
        are the tasks of a schedule. All else is as in bar, with a table's values named by `x` (or `width`), whose bars
        then start at the top, and `xerr` for the error bars."""
        return self._bars(True, y, x if width is None else width, height, left, color, label, alpha, stacked, z,
                          highlight, data, hue, colors, order, hue_order, xerr, number, legend)

    def _bars(self, horizontal, at, v, width, base, color, label, alpha, stacked, z, highlight, data, hue, colors,
              order, hue_order, err, number, legend):
        """The bars of bar and barh, at `at` and as long as `v`, from `base`."""
        method, axis, along, length = ('barh', 'y', 'x', 'width') if horizontal else ('bar', 'x', 'y', 'height')
        if at is None and v is None and isinstance(data, dict):
            at, v, data = list(data), list(data.values()), None
        elif v is None and not callable(getattr(at, 'index', len)):
            at, v = at.index, at
        if at is None or v is None:
            raise ValueError(f'{method} takes a position and a {length} for each bar')
        _own(method, data, **{along: v}, hue = hue)
        turned = horizontal and data is not None
        if hue is not None or order is not None:
            values, width, base = _floats(_spans(_column(data, v))), _column(data, width), _column(data, base)
            number = _texts(number, values.shape, data)
            kinds, levels = _levels(_column(data, at), order)
            plain = np.full(values.size, '', object), ['']
            hues, tints = plain if hue is None else _levels(_column(data, hue), hue_order)
            if not len(kinds) == len(hues) == values.size:
                raise ValueError(f'{method} takes one {length}, category, and level of hue per bar, got {values.size}, '
                                 f'{len(kinds)}, and {len(hues)}')
            shades = None
            if hue is not None and tints == levels and np.array_equal(hues, kinds):
                # A hue that is the category itself colors each bar where it stands, as the axis names them
                hue, shades, (hues, tints) = None, self._by_level(colors, tints), plain
            elif hue is not None and any(np.size(u) > 1 for u in (width, base)):
                raise ValueError(f'{method} takes one width and one base for all bars of a hue')
            # Which row holds each bar, one past the last where none does
            found = np.full((len(levels), len(tints)), values.size)
            for i, kind in enumerate(levels):
                for j, tint in enumerate(tints):
                    on = np.flatnonzero((kinds == kind) & (hues == tint))
                    if on.size > 1:
                        raise ValueError(f'{method} draws one value per bar, and {", ".join([kind, tint]).strip(", ")} '
                                         f'has {on.size}; barplot draws the mean of several')
                    found[i, j] = on[0] if on.size else values.size
            v = np.r_[values, np.nan][found]
            number = np.append(number, '')[found] if isinstance(number, np.ndarray) else number
            if err is not None:
                err = _spans(_error_columns(data, err))
                err = [_floats(u) for u in (err if np.ndim(err) == 2 and len(err) == 2 else (err, err))]
                if any(u.size not in (1, values.size) for u in err):
                    raise ValueError(f'{method} takes one error for all bars, one per bar, or two rows of those')
                err = np.array([np.r_[np.broadcast_to(u, values.size), np.nan][found] for u in err])
            if hue is None:
                # What each bar brings of its own goes with it to its place
                row = np.minimum(found[:, 0], values.size - 1)
                width, base = (np.asarray(_spans(u))[row] if np.size(u) == values.size > 1 else u for u in (width,
                                                                                                            base))
                several = self._several(color) or []
                color = shades or ([several[i] for i in row] if len(several) == values.size > 1 else color)
                at, v, err, data = levels, v[:, 0], None if err is None else err[:, :, 0], None
                number = number[:, 0] if isinstance(number, np.ndarray) else number
            elif stacked:
                if err is not None:
                    raise ValueError(f'{method} puts error bars on bars side by side, not on stacked ones')
                self._yinv = self._yinv or horizontal
                if isinstance(hue, str):
                    self.legend_items.append((hue, None, 'header', 'o', 0.0))
                up, down = (np.full(len(levels), float(self._at(base, along))) for _ in range(2))
                width = (0.42 if self.pal.bar == 'needle' else self.pal.bar_width) if width is None else width
                number = self._writer(number, v)
                for j, (u, rgb, tint) in enumerate(zip(v.T, self._by_level(colors, tints), tints)):
                    self._bars(horizontal, levels, u, width, np.where(u < 0, down, up), rgb, tint, alpha, True, z,
                               highlight, None, None, None, None, None, None,
                               number[:, j] if isinstance(number, np.ndarray) else number, None)
                    up, down = up + np.where(u > 0, u, 0.0), down + np.where(u < 0, u, 0.0)
                if legend:
                    self.legend(legend)
                return self
            else:
                # Side by side, as the groups of box plots stand
                cells = np.repeat(np.array(levels, object), len(tints)), v.ravel()
                sides = np.tile(np.array(tints, object), len(levels))
                g = self._groups({hue: sides} if isinstance(hue, str) else None, *cells[::-1 if horizontal else 1],
                                 hue if isinstance(hue, str) else sides, None, levels, tints,
                                 'h' if horizontal else 'v', None, None, colors, 1.5,
                                 self.pal.bar_width if width is None else width, 'patch', legend)
                self._add('bars', z, x = g['x'], h = v.ravel(), b = np.full(v.size, float(base)), w = g['w'],
                          rgb = g['rgb'], alpha = alpha, horizontal = horizontal, stacked = False,
                          focus = _keyset(highlight), groups = g['groups'])
                self._bar_ends(None if err is None else err.reshape(2, -1),
                               number.ravel() if isinstance(number, np.ndarray) else number)
                return self
        at, v, width, base = (_column(data, u) for u in (at, v, width, base))
        err = _error_columns(data, err)
        if turned and _days(at) is None and not _numeric(at):
            # A table's first row on top, where reading starts
            self._yinv = True
        if data is not None and _days(at) is None and not _numeric(at):
            kinds = [str(u) for u in at]
            if twice := [k for k in dict.fromkeys(kinds) if kinds.count(k) > 1]:
                raise ValueError(f'{method} draws one value per bar, and {twice[0]} has {kinds.count(twice[0])}; '
                                 'barplot draws the mean of several')
        x = np.atleast_1d(self._pos(at, axis))
        number = _texts(number, x.shape, data)
        if np.size(v) not in (1, x.size):
            raise ValueError(f'{method} needs one {length} per bar, got {x.size} bars and {np.size(v)} {length}s')
        h = np.broadcast_to(_counted(_spans(v), along), x.shape)
        b = np.broadcast_to(self._at(base, along), x.shape)
        # A bar running from one infinity to the other has no end, and is left out as a missing one is
        h = np.where(np.isinf(b) & np.isinf(h) & (np.sign(b) != np.sign(h)), np.nan, h)
        width = np.broadcast_to(np.asarray(self.pal.bar_width if width is None else _spans(width), dtype = float),
                                x.shape)
        cols, n = self._shades(color, len(x)), len(self.artists)
        self._add('bars', z, x = x, h = h, b = b, w = width, rgb = cols, alpha = alpha, horizontal = horizontal,
                  stacked = stacked, focus = _keyset(highlight))
        self._bar_ends(err, number)
        self._labeled(label, cols[0] if cols else None, members = self.artists[n:],
                      source = [self.artists[n]] if stacked and not horizontal else None)
        return self

    def _bar_ends(self, err, number):
        """The error bars and the numbers on the bars just drawn."""
        a = self.artists[-1]
        n, ends, ink = len(a['x']), a['b'] + a['h'], self.pal.color('ink')
        about = dict(x = a['x'], w = a['w'],
                     groups = a.get('groups') or [(k[0] if k else '', '') for k in self._own(a)],
                     horizontal = a['horizontal'], focus = a['focus'], alpha = a['alpha'], est = ends, words = None)
        lo = hi = np.full(n, np.nan)
        if err is not None:
            below, above = err if np.ndim(err) == 2 and len(err) == 2 else (err, err)
            if any(np.size(u) not in (1, n) for u in (below, above)):
                raise ValueError(f'Bars take one error for all, one per bar, or two rows of those, got {np.shape(err)} '
                                 f'for {n} bars')
            with np.errstate(invalid = 'ignore'):
                lo, hi = ends - _floats(_spans(below)), ends + _floats(_spans(above))
            self._add('interval', a['z'] + 2, rgb = [ink] * n, mark = None, over = a['rgb'], lo = lo, hi = hi,
                      told = 'error bars', **about)
        if isinstance(number, np.ndarray) or number:
            # Over the bar, or within its segment where that is stacked
            self._add('numbers', a['z'] + 2, rgb = ink, clip = False, s = self._numbered(number, a['h']),
                      over = [([u, h, b], [], 0.0) for u, h, b in zip(ends, hi, a['b'])],
                      within = (a['b'], a['rgb']) if a['stacked'] else None, **about)

    def _writer(self, number, values):
        """How the numbers over bars and groups write any of these values, as a function: to three digits of the
        largest, or fewer decimals where those say all, and to two digits of its own one that this would change by over
        a fifth, such as one far below it, or as `number`, a format or a function, gives them. Texts given for them
        stay."""
        if callable(number) or isinstance(number, np.ndarray) or not number:
            return number
        if number is not True:
            return number.format
        known = np.abs(values[np.isfinite(values)])
        top = float(known.max()) if known.size else 0.0
        if top and not 1e-3 <= top < 1e5:
            return lambda v: fmt(v, True)
        most = max(0, 2 - math.floor(math.log10(top))) if top else 0
        places = next((k for k in range(most) if np.allclose(np.round(known, k), known, rtol = 1e-9, atol = 0.0)), most)
        def write(v):
            s = '%.*f' % (places, v)
            if abs(float(s) - v) <= 0.2 * abs(v):
                return s
            return fmt(float('%.2g' % v), abs(v) < 1e-3)
        return write

    def _numbered(self, number, values):
        """Each value as its number over a bar or a group, or the text given for it."""
        write = self._writer(number, values)
        if isinstance(write, np.ndarray):
            return [s if math.isfinite(v) else '' for s, v in zip(write.tolist(), values.tolist())]
        return _minus(self.pal, [str(write(v)) if math.isfinite(v) else '' for v in values.tolist()])

    def stacked_bar(self, x, values = None, labels = None, colors = None, width = None, highlight = None, alpha = 1.0,
                    number = False):
        """Bars stacked from a (bars, segments) array, positive segments up from zero and negative ones down from it,
        and a missing one (NaN) left out. A DataFrame alone holds a bar per row and a segment per column; bar(stacked =
        True) takes long form. `number` writes each value within its segment where it fits, or what an array of texts of
        the same shape says, as in bar. Pass colors =
        pal.groups(3, 2) to group segments by hue. `highlight` keeps the bars it names by category, or the segments it
        names by label, in full shade (see Axes.highlight)."""
        if values is None and hasattr(x, 'columns'):
            x, values, labels = x.index, x, list(x.columns) if labels is None else labels
        values = np.asarray(values, dtype = float)
        if values.ndim != 2 or values.shape[0] != np.size(x):
            raise ValueError(f'stacked_bar needs a (bars, segments) array with a row per bar, got {np.size(x)} bars '
                             f'and an array of shape {values.shape}')
        n = values.shape[1]
        if labels is not None and len(labels) != n:
            raise ValueError(f'stacked_bar takes one label per segment, got {len(labels)} for {n} segments')
        colors = self.pal.colors(n) if colors is None else self._shades(colors, n)
        # A segment needs more room than a needle to show its color
        width = (0.42 if self.pal.bar == 'needle' else self.pal.bar_width) if width is None else width
        up, down = np.zeros(values.shape[0]), np.zeros(values.shape[0])
        number = self._writer(_texts(number, values.shape), values)
        for j, (v, color, label) in enumerate(zip(values.T, colors, labels if labels is not None else [None] * n)):
            self.bar(x, v, bottom = np.where(v < 0, down, up), color = color, width = width, label = label,
                     alpha = alpha, stacked = True, highlight = highlight,
                     number = number[:, j] if isinstance(number, np.ndarray) else number)
            up, down = up + np.where(v > 0, v, 0.0), down + np.where(v < 0, v, 0.0)
        return self

    def hist(self, x = None, bins = 20, color = None, label = None, density = False, alpha = 1.0, frequency = False,
             data = None, hue = None, colors = None, hue_order = None, legend = 'right', y = None):
        """A histogram, with its bars touching except for the palette's gap. `density` scales it to an area of one, and
        `frequency` gives counts per unit of x. It takes one sample, so several take a call each. From a table, given
        first or as `data`, `x` names a column, and `hue` another whose levels stack in each bin, so that the outline is
        that of all values, in `hue_order` and `colors`, under a `legend`. With `y` in place of x, bars run across the
        page."""
        if (x is None) == (y is None):
            raise ValueError('hist takes its values as x, or as y for bars across the page')
        _own('hist', data, x = x, y = y, hue = hue)
        axis, draw = ('x', self.bar) if y is None else ('y', self.barh)
        named, x, hue = hue, _column(data, y if x is None else x), _column(data, hue)
        try:
            shape = np.shape(x)
        except ValueError:
            # Samples of different lengths
            shape = (2, 2)
        if len(shape) > 1 and min(shape) > 1:
            raise ValueError('hist takes one sample: call it once for each, with a label and the same bins')
        x = self._at(x, axis)
        bins = self._at(bins, axis) if np.ndim(bins) else bins
        if hue is not None:
            hues, levels = _levels(hue, hue_order)
            if len(hues) != x.size:
                raise ValueError(f'hue has to hold one value per value of x, got {len(hues)} for {x.size}')
            edges = np.histogram_bin_edges(x[np.isfinite(x) & np.isin(hues, levels)], bins = bins)
            counts = np.array([np.histogram(x[np.isfinite(x) & (hues == k)], bins = edges)[0] for k in levels])
            counts = counts / (np.diff(edges) * (counts.sum() or 1)) if density else counts / (np.diff(edges) if
                                                                                              frequency else 1)
            if isinstance(named, str):
                self.legend_items.append((named, None, 'header', 'o', 0.0))
            for v, base, rgb, k in zip(counts, np.cumsum(counts, axis = 0) - counts, self._by_level(colors, levels),
                                       levels):
                draw(edges[:-1] + np.diff(edges) / 2, v, np.diff(edges) * 0.94, base, rgb, k, alpha, True)
                # Bins have no right end where a level's name could stand
                self._sources.pop(len(self.legend_items) - 1, None)
            if legend:
                self.legend(legend)
            return self
        counts, edges = np.histogram(x[np.isfinite(x)], bins = bins, density = density)
        n = len(self.legend_items)
        draw(edges[:-1] + np.diff(edges) / 2, counts / np.diff(edges) if frequency else counts, np.diff(edges) * 0.94,
             color = color, label = label, alpha = alpha)
        # Named over its highest bar
        if len(self.legend_items) > n:
            self._sources[n] = self._members[n] = [self.artists[-1]]
        return self

    def fill_between(self, x, y1, y2 = 0.0, color = None, alpha = 0.22, label = None, z = 2, data = None):
        """A band between two curves; the band behind a line takes the line's color. From a table, `data`, the three may
        name columns. Lists of several curves, from the widest band in, make one band in steps, such as a fit's 95, 80,
        and 50 percent intervals: fill_between(x, [low95, low80, low50], [high95, high80, high50])."""
        _own('fill_between', data, y1 = y1, y2 = y2)
        x, within = self._pos(_column(data, x), 'x'), []
        if all(isinstance(v, (list, tuple, np.ndarray)) and len(v) and all(np.ndim(_column(data, u)) for u in v)
               for v in (y1, y2)):
            if len(y1) != len(y2):
                raise ValueError('A band in steps takes as many lower curves as upper ones, got '
                                 f'{len(y1)} and {len(y2)}')
            (y1, *lows), (y2, *highs) = y1, y2
            within = [tuple(self._at(_column(data, u), 'y') for u in v) for v in zip(lows, highs)]
            if any(np.shape(u) != np.shape(x) for v in within for u in v):
                raise ValueError('Each curve of a band in steps takes one y for each x')
        y1, y2 = _column(data, y1), _column(data, y2)
        for v in (y1, y2):
            if np.size(v) not in (1, x.size):
                raise ValueError(f'fill_between takes one y for all x or one each, got {np.size(v)} for {x.size}')
        y1, y2 = (np.broadcast_to(self._at(v, 'y'), x.shape) for v in (y1, y2))
        for k, (low, high) in enumerate(within):
            outer = (y1, y2) if k == 0 else within[k - 1]
            reach = 1e-9 * max(float(np.nanmax(np.abs(v), initial = 0.0)) for v in outer)
            if np.any(np.fmin(low, high) < np.fmin(*outer) - reach) or np.any(
                    np.fmax(low, high) > np.fmax(*outer) + reach):
                raise ValueError('The steps of a band go from the widest in, each within the one before')
        rgb = self._next_color(color)
        self._add('band', z, x = x, y1 = y1, y2 = y2, rgb = rgb, alpha = alpha, within = within)
        self._labeled(label, rgb, source = [self.artists[-1]])
        return self

    def fill(self, x, y, color = None, alpha = 0.22, label = None, z = 2, data = None):
        """The area within the outline through these points, which closes by itself, as in matplotlib: a gate drawn
        around cells, a region of a map, or a band between two curves that run up the page. A NaN starts another
        outline, and where one lies within another it is a hole. From a table, `data`, x and y name columns."""
        x, y = _column(data, x), _column(data, y)
        x, y = np.atleast_1d(self._pos(x, 'x')), np.atleast_1d(self._pos(y, 'y'))
        _check_lengths(x, y)
        rgb = self._next_color(color)
        self._add('shape', z, x = x, y = y, rgb = rgb, alpha = alpha)
        self._labeled(label, rgb, source = [self.artists[-1]])
        return self

    def _samples(self, method, data, x, y, hue, hue_order):
        """The samples of a plot of distributions, as their names, their finite values, and whether they run up the
        page. They come as one list of values, a list or a dict of several, a table's numeric columns, or in long form,
        where `x` or `y` names the column of values and `hue` that of their groups."""
        _own(method, data, x = x, y = y, hue = hue)
        if x is None and y is None:
            if hue is not None:
                raise ValueError(f'{method} takes hue with long-form data, whose values x or y names')
            if hasattr(data, 'columns'):
                data = {k: data[k] for k in data if _numeric(data[k])}
            if not isinstance(data, dict):
                several = np.ndim(next(iter(data))) if data is not None and len(data) else 0
                data = dict(enumerate(data)) if several else {'': [] if data is None else data}
            found = {str(k): self._at(v, 'x') for k, v in data.items()}
        else:
            axis = 'y' if x is None else 'x'
            v, hues = _column(data, y if x is None else x), _column(data, hue)
            v = self._at(v, axis)
            of, levels = (np.full(v.size, '', object), ['']) if hues is None else _levels(hues, hue_order)
            if len(of) != v.size:
                raise ValueError(f'hue has to hold one entry per value, got {len(of)} for {v.size} values')
            found = {k: v[of == k] for k in levels}
        return list(found), [v[np.isfinite(v)] for v in found.values()], y is not None and x is None

    def kdeplot(self, data = None, x = None, y = None, hue = None, bw_adjust = 1.0, cut = 2.0, clip = None, fill = True,
                common_norm = True, rug = False, points = True, levels = 5, thresh = 0.05, color = None, colors = None,
                label = None, lw = None, alpha = None, z = 3, hue_order = None, legend = 'direct', highlight = None):
        """The density of values as a smooth curve over its filled area, as in seaborn: by a Gaussian kernel of Scott's
        bandwidth times `bw_adjust`, running `cut` bandwidths past the extremes but not past `clip`, the ends of what
        is possible, such as (0, None) for lengths. `data` is one list of values, a dict or list of several, or a
        table, whose numeric columns each make a curve, or of which `x` names one and `hue` its groups; with `y` in
        place of x, curves run up the page. With `common_norm`, all curves of a call share an area of one by their
        numbers of values, else each has one of its own. Without `fill`, curves are lines, and `rug` marks every value
        at the base.
        With both x and y, the density of points in the plane, drawn as a crowded scatter plot draws it: `levels` bands
        from the palest shade outside to the strongest at the core, the outermost leaving out the share `thresh` of the
        points, and with `points` every point beyond it. An axis made logarithmic before the call takes the density of
        the logarithms. `colors` and `highlight` are as in boxplot."""
        if not bw_adjust > 0 or not cut >= 0:
            raise ValueError(f'bw_adjust has to be above 0 and cut at least 0, got {bw_adjust!r} and {cut!r}')
        focus = _keyset(highlight)
        if x is not None and y is not None:
            return self._kde_fields(data, x, y, hue, bw_adjust, cut, clip, points, levels, thresh, color, colors, label,
                                    alpha, z, hue_order, legend, focus)
        names, samples, upright = self._samples('kdeplot', data, x, y, hue, hue_order)
        forward, inverse = self._ywarp if upright else self._xwarp
        if (self._yscale if upright else self._xscale) == 'log':
            # Values at zero or below have no place there
            samples = [v[v > 0] for v in samples]
        shades = [self._next_color(color)] if len(names) == 1 and colors is None else self._by_level(colors, names)
        total, first = sum(map(len, samples)), len(self.artists)
        ends = [None if v is None else float(forward(np.float64(self._at(v, 'y' if upright else 'x'))))
                for v in clip or (None, None)]
        # Curves over each other let each other through
        alpha = (1.0 if len(names) == 1 else 0.55) if alpha is None else alpha
        for name, v, rgb in zip(names, samples, shades):
            u = forward(v)
            bw = float(np.std(u, ddof = 1)) * len(u) ** -0.2 * bw_adjust if len(u) > 1 else 0.0
            if not bw > 0:
                # A single value or equal ones have no spread to draw
                continue
            lo, hi = (auto if v is None else v for auto, v in zip((u.min() - cut * bw, u.max() + cut * bw), ends))
            if not hi > lo:
                continue
            grid = np.linspace(lo, hi, 256)
            n, at = len(self.artists), inverse(grid)
            tall = _kde(u, grid, bw) * (len(u) / total if common_norm else 1.0)
            if fill:
                self._add('density', z, x = at, y = tall, rgb = rgb, alpha = alpha, horizontal = upright, focus = focus,
                          n = len(v), names = (name, ) if name else ())
            # Over the areas of all curves
            self._add('line', z + 1, x = tall if upright else at, y = at if upright else tall, rgb = rgb, lw = lw,
                      alpha = 1.0, dash = None, clip = True, frac = False, offset = None, names = (), focus = focus,
                      at = 'end' if upright else 'peak', told = '' if fill else 'a density curve')
            source = self.artists[-1:]
            if rug:
                self._add('rug', z + 1, x = v, horizontal = upright, focus = focus,
                          rgb = self.pal.color(self.pal.on(rgb)) if fill and alpha == 1.0 else self.pal.shades(rgb)[0])
            self._labeled(name or label, rgb, 'patch' if fill else 'line', 'o' if fill else None, source = source,
                          members = self.artists[n:])
        if legend and len(self.artists) > first and (len(names) > 1 or label):
            self.legend(legend)
        return self

    def _kde_fields(self, data, x, y, hue, bw_adjust, cut, clip, points, levels, thresh, color, colors, label, alpha, z,
                    hue_order, legend, focus):
        """The densities of points in the plane that kdeplot draws of x and y."""
        if np.ndim(levels) == 0:
            if not 0 <= thresh < 1 or levels < 1:
                raise ValueError(f'levels has to be at least 1 and thresh a share below 1, got {levels!r} and '
                                 f'{thresh!r}')
            levels = np.linspace(thresh, 1.0, int(levels) + 1)[:-1]
        levels = np.sort(np.asarray(levels, dtype = float))
        if not levels.size or not (0 <= levels[0] and levels[-1] < 1):
            raise ValueError('levels lists shares of the points, from 0 to below 1')
        _own('kdeplot', data, x = x, y = y, hue = hue)
        xs, ys, hues = self._at(_column(data, x), 'x'), self._at(_column(data, y), 'y'), _column(data, hue)
        _check_lengths(xs, ys)
        of, names = (np.full(xs.size, '', object), ['']) if hues is None else _levels(hues, hue_order)
        if len(of) != xs.size:
            raise ValueError(f'hue has to hold one entry per point, got {len(of)} for {xs.size} points')
        clip = clip or (None, None)
        clip = clip if any(np.ndim(v) for v in clip) else (clip, clip)
        warps = self._xwarp, self._ywarp
        ends = [[None if v is None else float(warp[0](np.float64(self._at(v, axis)))) for v in side or (None, None)]
                for warp, axis, side in zip(warps, 'xy', clip)]
        shades = [self._next_color(color)] if len(names) == 1 and colors is None else self._by_level(colors, names)
        known = np.isfinite(xs) & np.isfinite(ys) & ((xs > 0) | (self._xscale != 'log')) & (
            (ys > 0) | (self._yscale != 'log'))
        alpha = 1.0 if alpha is None else alpha
        for name, rgb in zip(names, shades):
            on, n = known & (of == name), len(self.artists)
            u, v = warps[0][0](xs[on]), warps[1][0](ys[on])
            found, bands, under = _kde_map(u, v, bw_adjust, cut, ends), [], np.zeros(len(u), dtype = bool)
            out = ~under
            if found is not None:
                gx, gy, m = found
                # The density that each share of the points lies below
                order = np.sort(m, axis = None)
                mass = np.cumsum(order)
                cuts = order[np.minimum(np.searchsorted(mass, levels * mass[-1]), order.size - 1)]
                # Bordered below every level, so that each outline closes on itself, at the grid's edge at the latest
                grid = np.pad(m, 1, constant_values = -1.0)
                for level in cuts:
                    bands.append([(warps[0][1](np.interp(i - 1, np.arange(len(gx)), gx)),
                                   warps[1][1](np.interp(j - 1, np.arange(len(gy)), gy)))
                                  for i, j in marks.isolines(grid, max(level, 1e-12 * m.max()))])
                at = m[np.clip(np.round((v - gy[0]) / (gy[1] - gy[0])).astype(int), 0, len(gy) - 1),
                       np.clip(np.round((u - gx[0]) / (gx[1] - gx[0])).astype(int), 0, len(gx) - 1)]
                out = at < cuts[0]
                # Under the outer bands, which let them show through, a grain of the points there
                veiled = ~out & (at < cuts[min(len(marks.CROWD_VEIL), len(cuts) - 1)]) & (len(cuts) > 1)
                spread = np.cumsum(veiled) * 0.6180339887498949 % 1.0
                under = veiled & (spread < 400.0 / max(int(veiled.sum()), 1))
            size = 30.0 * min(1.0, math.sqrt(300.0 / max(int(out.sum()), 1)))
            for pick, over in ((under, False), (None, True), (out, True)):
                if pick is None and bands:
                    self._add('field', z, bands = bands, rgb = rgb, focus = focus, n = int(on.sum()),
                              names = (name, ) if name else ())
                elif pick is not None and points and pick.any():
                    self._add('points', z, x = xs[on][pick], y = ys[on][pick], s = size, rgb = rgb, alpha = alpha,
                              marker = 'o', edge = None, gid = None, focus = focus, of = (name, ) if name else None,
                              told = '')
            drawn = self.artists[n:]
            if drawn:
                self._labeled(name or label, rgb, source = [a for a in drawn if a['kind'] == 'field'] or drawn[-1:],
                              members = drawn)
        if legend and (len(names) > 1 or label):
            self.legend(legend)
        return self

    def ecdfplot(self, data = None, x = None, y = None, hue = None, stat = 'proportion', complementary = False,
                 color = None, colors = None, label = None, lw = None, dash = None, alpha = 1.0, z = 4,
                 hue_order = None, legend = 'right'):
        """The share of values at or below each value, as a line of steps that shows every one of them without bins or
        smoothing, as in seaborn. `stat` counts them as a 'proportion', a 'percent', or a 'count', and `complementary`
        those above each value instead. Data comes as in kdeplot, whose curves of several groups these compare more
        exactly."""
        scales = {'proportion': 1.0, 'percent': 100.0, 'count': None}
        if stat not in scales:
            raise ValueError(f"stat has to be 'proportion', 'percent', or 'count', got {stat!r}")
        names, samples, upright = self._samples('ecdfplot', data, x, y, hue, hue_order)
        shades = [self._next_color(color)] if len(names) == 1 and colors is None else self._by_level(colors, names)
        first = len(self.artists)
        if isinstance(hue, str) and legend not in (False, None, 'direct'):
            self.legend_items.append((hue, None, 'header', 'o', 0.0))
        for name, v, rgb in zip(names, samples, shades):
            if not v.size:
                continue
            at, counts = np.unique(v, return_counts = True)
            share = np.r_[0, np.cumsum(counts)] / (1.0 if stat == 'count' else v.size / scales[stat])
            share = share[-1] - share if complementary else share
            if (self._yscale if upright else self._xscale) == 'log':
                # What has no place there still counts toward the shares
                off = np.searchsorted(at, 0.0, side = 'right')
                at, counts, share = at[off:], counts[off:], share[off:]
                if not at.size:
                    continue
            if len(at) > 2000:
                # Of steps finer than a page shows, the last within each two-thousandth of either axis
                u = (self._ywarp if upright else self._xwarp)[0](at)
                cell = np.column_stack([(u - u[0]) / (u[-1] - u[0]), np.cumsum(counts) / v.size]) * 2000
                last = np.r_[np.any(np.diff(cell.astype(int), axis = 0), axis = 1), True]
                last[0] = True
                at, share = at[last], np.r_[share[0], share[1:][last]]
            along, up = np.repeat(at, 2), np.repeat(share, 2)[1:-1]
            self.plot(*((up, along) if upright else (along, up)), color = rgb, lw = lw, label = name or label,
                      alpha = alpha, dash = dash, z = z)
            self.artists[-1]['told'] = ''
        told = {'proportion': 'proportion', 'percent': 'percentage', 'count': 'number'}[stat]
        if len(self.artists) > first:
            self.artists[-1]['told'] = ('cumulative distributions' if len(names) > 1 else 'a cumulative distribution'
                                        ) + f", the {told} of values {'above' if complementary else 'up to'} each"
        if legend and (len(names) > 1 or label):
            self.legend(legend)
        return self

    def regplot(self, data = None, x = None, y = None, hue = None, degree = 1, errorbar = 'ci', points = True, s = 30,
                color = None, colors = None, label = None, lw = None, dash = None, alpha = 1.0, z = 4, names = None,
                hue_order = None, legend = 'direct', highlight = None):
        """Points with the line that fits them best by least squares, as in seaborn, or with a higher `degree` such a
        polynomial, and the confidence band around it, in steps of 50, 80, and 95 percent unless `errorbar` says
        ('ci', 99), ('ci', (68, 95)), or None for no band. The band is exact, by Student's t, for points scattered
        evenly around the curve. `x`, `y`, and `names`
        name columns of the table `data` or hold a value per point, and each level of `hue` has a line of its own. On
        axes made logarithmic before the call, the fit is of the logarithms, so that a power law is a straight line.
        `points` = False draws the lines alone. `highlight` keeps the lines or points it names in full shade."""
        kind, level, steps = _band_levels('mean', errorbar)
        if kind not in ('ci', None):
            raise ValueError(f"A fit's errorbar is 'ci', ('ci', 99) for another level, or None, got {errorbar!r}")
        if not isinstance(degree, numbers.Integral) or degree < 1:
            raise ValueError(f'degree has to be a whole number from 1 on, got {degree!r}')
        if x is None or y is None:
            raise ValueError('regplot takes x and y, as columns of a table or one entry per point')
        _own('regplot', data, x = x, y = y, hue = hue, names = names)
        xs, ys, hues, tags = self._at(_column(data, x), 'x'), self._at(_column(data, y), 'y'), _column(
            data, hue), _column(data, names)
        _check_lengths(xs, ys)
        for what, v in (('hue', hues), ('names', tags)):
            if v is not None and np.size(v) != xs.size:
                raise ValueError(f'{what} has to hold one entry per point, got {np.size(v)} for {xs.size} points')
        of, levels = (np.full(xs.size, '', object), ['']) if hues is None else _levels(hues, hue_order)
        shades = [self._next_color(color)] if len(levels) == 1 and colors is None else self._by_level(colors, levels)
        focus, (fx, bx), (fy, by), drawn = _keyset(highlight), self._xwarp, self._ywarp, 0
        with np.errstate(invalid = 'ignore', divide = 'ignore'):
            known = np.isfinite(xs) & np.isfinite(ys) & ((xs > 0) | (self._xscale != 'log')) & (
                (ys > 0) | (self._yscale != 'log'))
        for name, rgb in zip(levels, shades):
            on, n = known & (of == name), len(self.artists)
            if points and on.any():
                self.scatter(xs[on], ys[on], s, color = rgb, alpha = alpha, z = z - 1,
                             names = None if tags is None else np.asarray(tags, dtype = object).ravel()[on],
                             highlight = highlight)
            found = _fitted(fx(xs[on]), fy(ys[on]), degree, (level, *steps) if kind else ()) if on.any() else None
            if found is not None:
                grid, fit, ends = bx(found[0]), by(found[1]), [tuple(map(by, v)) for v in found[2]]
                if ends and np.isfinite(ends[0][0]).any():
                    self._add('band', z - 2, x = grid, y1 = ends[0][0], y2 = ends[0][1], rgb = rgb,
                              alpha = 0.22 * alpha, focus = focus, told = '', within = ends[1:])
                self._add('line', z, x = grid, y = fit, rgb = rgb, lw = lw, alpha = alpha, dash = _dashed(dash),
                          clip = True, frac = False, offset = None, at = 'end', names = (), focus = focus, told = '')
                drawn += 1
            made = self.artists[n:]
            if made:
                self._labeled(name or label, rgb, 'line' if found is not None else 'point', dash, source = made[-1:],
                              members = made)
        if drawn:
            many, curve = 's' * (drawn > 1), 'regression line' if degree == 1 else 'polynomial fit'
            band = f'{_percents(level, steps)} confidence bands' if many or steps else f'a {level:g}% confidence band'
            self.artists[-1]['told'] = f'{drawn if many else "a"} {curve}{many}' + (
                f' of degree {degree}' if degree > 1 else '') + (f' with {band}' if kind else '')
        if legend and (len(levels) > 1 or label):
            self.legend(legend)
        return self

    def venn(self, sets, colors = None, number = True, scale = True, z = 3, highlight = None):
        """A Venn diagram of two or three sets, with areas in proportion to how many members each region holds. `sets`
        is a {name: members} dict, or a dict of counts by the names that share them, such as {('A', ): 10, ('B', ): 4,
        ('A', 'B'): 3}. Each set is named beside its circle with how many members it has, and `number` writes how many
        each region holds, beside it where it is too narrow, as a format or function where it is no bool. Three circles
        can only come close to every area, as the alt text says, and where a region would have no place at all, or
        with `scale` = False, circles of one size show every region. `colors` is a list or a {name: color} dict, and
        `highlight` keeps the sets it names, or the regions, as 'A and B', in full shade. More sets go to vc.upset."""
        names, counts = _overlaps(sets)
        if len(names) not in (2, 3):
            raise ValueError(f'A Venn diagram shows two or three sets, got {len(names)}; vc.upset shows more')
        totals = [sum(n for held, n in counts.items() if held[i]) for i in range(len(names))]
        circles, off = layouts.venn(counts) if scale and all(totals) else (layouts.level(len(names)), None)
        # Of three sets, none in the shades that Palette.overlaps gives to what they share
        shades = self._by_level(['a1', 'b1', 'a2'] if colors is None else colors, names)
        if None in shades:
            raise ValueError("A Venn diagram fills its circles, so that none of their colors can be 'none'")
        self._add('venn', z, circles = circles, sets = names, counts = counts, regions = layouts.regions(circles),
                  shades = shades, write = _tally if number is True else self._writer(number, np.zeros(0)),
                  focus = _keyset(highlight), told = 'a Venn diagram of ' + _listed(
                      f'{k} ({_tally(n)})' for k, n in zip(names, totals)) +
                  (', its areas not to scale' if off is None else f', its areas off by up to {off:.0%} of the whole' if
                   off >= 0.005 else '') + ': ' + ', '.join(
                      f'{_tally(n)} in {_listed(k for k, h in zip(names, held) if h)}{" alone" * (sum(held) == 1)}'
                      for held, n in counts.items()))
        return self.off()

    def protein(self, sequence, domains = None, sites = None, spans = None, motifs = None, glyphs = None, hue = None,
                size = None, sizes = (20.0, 160.0), colors = None, site_colors = None, color = 'a3', site_color = 'b1',
                residues = True, legend = 'right', z = 3, highlight = None):
        """A protein along its residues, or several as a {name: sequence} dict in rows: a backbone as long as
        `sequence`, which is the sequence itself or how many residues it has, with what lies on it.

        `domains` are (first, last, name) blocks, named within them, or under them where that is too narrow, each name
        in its shade of `colors`. `sites` stand on pins at their residues, as a list of residues, each as 297 or 'N297',
        or a {residue: label} dict, such as {297: glycan} with `glyphs` = 'glycan', which draws each upright from its
        reducing end at the protein, or in any way that tick_params takes. `residues` names each site by its residue,
        with its letter where the sequence is known. `hue` puts sites into groups as a {residue: group} dict, in
        `site_colors`, and `size` gives their dots an area by a number, over the range in `sizes`. `spans` are (first,
        last, label) stretches under the backbone, such as where a site is not localized, and `motifs` marks on it where
        a regular expression, or each of a {name: expression} dict as {'Sequon': 'N[^P][ST]'}, starts. For several
        proteins, each of these is a dict by protein, or a table with a protein column beside first, last, and name (or
        label), or beside residue, label, hue, and size. Bars of what each site holds go to axes above that share x.
        `highlight` keeps the domains, sites, and proteins it names in full shade."""
        text.check_glyphs(glyphs)
        several = isinstance(sequence, dict)
        chains = [(str(k), v) for k, v in sequence.items()] if several else [('', sequence)]
        if not chains:
            raise ValueError('A protein track needs at least one protein')
        for name, v in chains:
            if not v or not isinstance(v, (str, numbers.Integral)) or not isinstance(v, str) and v < 1:
                raise ValueError(f'A protein is its sequence or its length, got {v!r}' + f' for {name}' * several)
        lengths = [len(v) if isinstance(v, str) else int(v) for _, v in chains]
        names = [k for k, _ in chains]
        found = lambda what, given, columns: _by_protein(what, given, columns, names if several else None)
        blocks, stretches = [[(i, *_stretch(what, v, lengths[i])) for i, v in found(what, given, columns)]
                             for what, given, columns in (('domains', domains, ('first', 'last', 'name')),
                                                          ('spans', spans, ('first', 'last', 'label')))]
        by_residue = [{(i, _residue(v[0], chains[i][1])): v[1] for i, v in found(what, given, ('residue', what))}
                      for what, given in (('hue', hue), ('size', size))]
        pins = []
        for i, (r, label, *own) in found('sites', sites, ('residue', 'label', 'hue', 'size')):
            # A length has no letters, so the site's name brings its own
            own_letter, r = r.rstrip('0123456789') if isinstance(r, str) else '', _residue(r, chains[i][1])
            letter = chains[i][1][r - 1] if isinstance(chains[i][1], str) else own_letter
            named = letter + str(r) if residues else ''
            pins.append((i, r, '' if _missing(label) else str(label), named, *(
                None if _missing(v) else v for v in (given.get((i, r), u) for given, u in zip(by_residue, own)))))
        for what, given in zip(('hue', 'size'), by_residue):
            if lost := [r for i, r in given if (i, r) not in {v[:2] for v in pins}]:
                raise ValueError(f'{what} names residue {lost[0]}, where there is no site')
        levels = list(dict.fromkeys(v[3] for v in blocks))
        shades = dict(zip(levels, self._by_level(colors, levels)))
        groups, order = _levels([v[4] for v in pins], None) if any(v[4] is not None for v in pins) else (
            [None] * len(pins), [])
        tints = dict(zip(order, self._by_level(['b1', 'b2', 'b0', 'a1', 'a2', 'a0'] if site_colors is None else
                                               site_colors, order)))
        given = _floats([v[5] for v in pins])
        known = given[np.isfinite(given)]
        area = np.full(len(pins), 46.0) if not known.size else np.where(np.isfinite(given), sizes[0] + (
            given - known.min()) * (sizes[1] - sizes[0]) / (np.ptp(known) or 1.0), sizes[0])
        if motifs and not any(isinstance(v, str) for _, v in chains):
            raise ValueError('motifs are found in a sequence, and only a length was given')
        by = {str(k): v for k, v in motifs.items()} if several and isinstance(motifs, dict) else {}
        by = by if by and {*by} <= {*names} else dict.fromkeys(names, motifs)
        marked = [(i, k, _starts(pattern, v)) for i, (name, v) in enumerate(chains) if isinstance(v, str)
                  for k, pattern in ({by[name]: by[name]} if isinstance(by.get(name), str) else
                                     by.get(name) or {}).items()]
        # The first motif is a line across the backbone, and each further one that is found has a shape of its own
        kinds = {k: 'X^sDv*P'[i % 7] if i else None for i, k in enumerate(dict.fromkeys(v[1] for v in marked if v[2]))}
        marked = [v for v in marked if v[2]]
        track = dict(names = names, lengths = lengths, glyphs = glyphs, marked = marked, kinds = kinds,
                     blocks = [(i, a, b, k, shades[k]) for i, a, b, k in blocks], spans = stretches,
                     pins = [(i, r, label, named, tints.get(g, self.pal.color(self.pal.muted if order else site_color)),
                              float(u)) for (i, r, label, named, _, _), g, u in zip(pins, groups, area)],
                     about = [v[4:] for v in pins])
        parts = ['%d %s%s' % (len(v), kind, 's' * (len(v) != 1)) for v, kind in (
            (blocks, 'domain'), (pins, 'site'), (stretches, 'span')) if v]
        said = [v[3] for v in blocks] + [v[2] or v[3] for v in track['pins']]
        self._add('track', z, rgb = self.pal.color(color), track = track, focus = _keyset(highlight),
                  y = self._pos(np.array(names, dtype = object), 'y') if several else np.zeros(1),
                  told = (f'{len(chains)} proteins, {_listed(names)}' if several else
                          f'a protein of {lengths[0]:,} residues') + (', with ' + _listed(parts) if parts else '') + (
                              f' ({_listed(said)})' if any(said) else ''))
        self._yinv = True
        if not several:
            self.set_yticks([])
        self.set_spines(left = False)
        self.grid(False)
        self.tick_params('y', length = 0)
        self.set_xlabel(self.xlabel or 'Residue')
        for k in order if legend else ():
            self._labeled(k, tints[k], 'point')
        for k, shape in kinds.items() if legend else ():
            self._labeled(k, self.pal.color('ink'), 'point' if shape else 'line', shape or '-')
        if legend and (order or marked):
            self.legend(legend)
        return self

    def network(self, graph, layout = None, labels = True, glyphs = None, size = None, hue = None, color = None,
                edge_labels = None, edge_glyphs = None, edge_width = None, edge_hue = None, edge_color = None,
                directed = None, direction = None, colors = None, edge_colors = None, hue_order = None,
                sizes = (30.0, 240.0), widths = (0.6, 2.6), legend = 'right', z = 3, highlight = None):
        """A network of nodes and the edges between them, from a networkx graph, a list of (from, to) pairs, each with
        a dict of attributes after it where it has any, a table whose first two columns, or those called source and
        target, hold them, or a dict of 'nodes', 'edges', and whether it is 'directed'.

        `layout` 'layered' puts each node a layer after the ones it comes from, as for a biosynthesis, with edges that
        go around the nodes, and is the default of a directed network, running down or to the 'right', whichever shows
        its nodes larger, or in the `direction` given. 'spring' puts nodes as far apart as edges lie between them,
        'circle' puts them around one, and a {node: (x, y)} dict puts them by hand. `glyphs` = 'glycan' draws the nodes'
        names as glycowork's SNFG drawings, or in any way that tick_params takes, `edge_glyphs` the edges' labels.

        `size`, `hue`, and `edge_width`, `edge_hue`, and `edge_labels` name an attribute, or hold a {node: value} dict
        (of (from, to) pairs for edges), or one value for each, as `labels` does where it is not True or False. Numbers
        run over the areas in `sizes` and the widths in `widths`, and hue levels take `colors` and are named in a
        legend, while `size` and `edge_width` as one number and `color` and `edge_color` hold for all. `highlight`
        keeps the nodes it names in full shade, with the edges between them, and the edges it names by their labels."""
        names, pairs, own, edge_own, known = _graph(graph)
        directed = known if directed is None else directed
        directed = layout == 'layered' if directed is None else bool(directed)
        layout = layout or ('layered' if directed else 'spring')
        if not isinstance(layout, dict) and layout not in ('layered', 'spring', 'circle'):
            raise ValueError(f"layout is 'layered', 'spring', 'circle', or a {{node: (x, y)}} dict, got {layout!r}")
        if direction not in (None, 'down', 'right'):
            raise ValueError(f"direction has to be 'down' or 'right', got {direction!r}")
        text.check_glyphs(glyphs)
        text.check_glyphs(edge_glyphs)
        if not names:
            # Nothing left of a filtered network draws as nothing, as points and lines without data do
            return self.off()
        whole, kept = len(pairs), range(len(pairs))
        if not directed:
            # An edge is the same both ways, so that one listed again, from either end, is no second one, unless it
            # says something else
            told = [(min(e), max(e), *sorted(map(repr, own.items()))) for e, own in zip(pairs, edge_own)]
            kept = sorted({k: j for j, k in reversed(list(enumerate(told)))}.values())
        pairs, edge_own = [pairs[j] for j in kept], [edge_own[j] for j in kept]
        keys = [(names[u], names[v]) for u, v in pairs]
        node = lambda what, given: _attribute(what, given, names, own, 'node')
        def edge(what, given):
            if isinstance(given, dict) and not directed:
                listed = set(keys)
                given = {k if k in listed or not isinstance(k, tuple) else k[::-1]: v for k, v in given.items()}
            elif not isinstance(given, (str, dict)) and len(given) == whole:
                given = list(map(list(given).__getitem__, kept))
            return _attribute(what, given, keys, edge_own, 'edge')
        n, m, said = len(names), len(pairs), [str(k) for k in names]
        shown = said if labels is True else [''] * n if labels is False or labels is None else [
            '' if _missing(v) else str(v) for v in node('labels', labels)]
        notes = [''] * m if edge_labels is None else ['' if _missing(v) else str(v) for v in edge(
            'edge_labels', edge_labels)]
        if isinstance(layout, dict):
            if missing := [k for k in names if k not in layout]:
                raise ValueError(f'layout has no place for node {missing[0]!r}')
            spots = np.array([layout[k] for k in names], dtype = float)
            if spots.shape != (n, 2) or not np.isfinite(spots).all():
                raise ValueError('layout takes one (x, y) per node')
        elif layout == 'circle':
            turn = math.pi / 2 - 2 * math.pi * np.arange(n) / n
            spots = np.column_stack([np.cos(turn), np.sin(turn)])
        else:
            spots = layouts.sprung(n, pairs) if layout == 'spring' else None
        def scaled(values, span):
            known = values[np.isfinite(values)]
            return np.where(np.isfinite(values), span[0] + (values - known.min(initial = math.inf)) * (
                span[1] - span[0]) / (np.ptp(known) or 1.0), np.nan) if known.size else np.full(len(values), np.nan)
        # A node without a value keeps the smallest dot, and an edge without one the thinnest line
        area = None if size is None else np.full(n, float(size)) if isinstance(size, numbers.Real) else np.nan_to_num(
            scaled(_floats(node('size', size)), sizes), nan = sizes[0])
        thick = np.full(m, 1.0 if edge_width is None else float(edge_width)) if edge_width is None or isinstance(
            edge_width, numbers.Real) else np.nan_to_num(scaled(_floats(edge('edge_width', edge_width)), widths),
                                                         nan = widths[0])
        plain = self._next_color(None) if color is None else self.pal.color(color)
        rgb, entries = [plain] * n, []
        if hue is not None:
            groups, levels = _levels(node('hue', hue), hue_order)
            shades = dict(zip(levels, self._by_level(colors, levels)))
            rgb = [shades.get(g, self.pal.color(self.pal.muted)) for g in groups]
            entries += [(k, v, 'point') for k, v in shades.items() if k in set(groups)]
        lines = [self.pal.color('muted' if edge_color is None else edge_color)] * m
        if edge_hue is not None:
            groups, levels = _levels(edge('edge_hue', edge_hue), None)
            # As pale as Figure._legible leaves a thin line, so that it has none to move past another
            shades = {k: v if edge_colors else legible(v, self.pal.color('paper'), 2 * LC_MARK) for k, v in zip(
                levels, self._by_level(edge_colors, levels))}
            lines = [shades.get(g, self.pal.color(self.pal.muted)) for g in groups]
            entries += [(k, v, 'line') for k, v in shades.items() if k in set(groups)]
        net = dict(names = said, pairs = pairs, labels = shown, notes = notes, glyphs = glyphs,
                   edge_glyphs = edge_glyphs, area = area, thick = thick, directed = directed, direction = direction,
                   dots = glyphs is None or any(v is not None for v in (size, hue, color)), spots = spots)
        about = dict(net = net, focus = _keyset(highlight))
        if m:
            self._add('edges', z - 1, rgb = lines, **about)
        self._add('nodes', z, rgb = rgb, told = 'a network of %d node%s and %d edge%s: ' % (
            n, 's' * (n != 1), m, 's' * (m != 1)) + _listed(said), **about)
        for label, shade, kind in entries if legend else ():
            self._labeled(label, shade, kind, None if kind == 'line' else 'o')
        if entries and legend:
            self.legend(legend)
        return self.off()

    def schematic(self, steps, links = None, notes = None, glyphs = None, plots = None, colors = None, direction = None,
                  number = False, arrows = True, z = 3, highlight = None):
        """A workflow of steps with arrows from each to the next, such as ['Serum', 'PNGase F', 'PGC-LC-MS/MS'], which
        finds the places, sizes, and ways of them all. A list among the steps holds branches, as in ['Serum',
        ['N-glycans', 'O-glycans'], 'PGC-LC-MS/MS'], a list among the branches the steps of one, and a dict names a
        group of steps, which stand on a ground of their own, as in {'Wet lab': ['Lysis', 'Digestion']}.

        `links` adds arrows from one step or group to another by name, as (from, to) or (from, to, label), or all of
        them as {(from, to): label}, and labels the ones between neighbors; one that leads back is dashed. `notes`
        holds smaller text under a name, {name: text}, and `colors` a color for a step or for all that a group holds.
        `glyphs` draws a step instead of a block, {step: glycan}, as glycowork's SNFG drawing of a glycan in
        IUPAC-condensed, of several in a list, or as an SVG, such as an icon, from its file or text. `plots` names
        steps that hold a plot, or gives its least size in sizes of the type, {step: (width, height)}, and
        inset(at = step) returns the axes in it.

        The whole runs to the 'right' or 'down', whichever shows it larger, and a group within it as `direction` says,
        {group: 'down'}. `number` counts the steps, `arrows` = False leaves only those in `links`, and `highlight`
        keeps the steps and groups that it names in full shade."""
        given = {k: v for k, v in locals().items() if k not in ('self', 'steps')}
        root = _staged(steps)
        found, held = [p for p in root.walk() if p.kind == 'step'], [p for p in root.walk() if p.kind == 'group']
        named = {}
        for p in found + held:
            named.setdefault(p.name, []).append(p)
        def checked(what, given, of = named):
            given = {str(k): v for k, v in (given or {}).items()}
            if lost := [k for k in given if k not in of]:
                raise ValueError(f'{what} names {lost[0]!r}, which is no step{" or group" * (of is named)} of the '
                                 'schematic')
            return given
        single = {p.name: p for p in found}
        ways = direction if isinstance(direction, dict) else {} if direction is None else {'': direction}
        if wrong := [v for v in ways.values() if v not in ('right', 'down')]:
            raise ValueError(f"direction is 'right' or 'down', or says so by group, got {wrong[0]!r}")
        checked('direction', {k: v for k, v in ways.items() if k}, {p.name for p in held})
        notes, drawn = checked('notes', notes), checked('glyphs', glyphs, single)
        rooms = plots if isinstance(plots, dict) else dict.fromkeys([plots] if isinstance(plots, str) else plots or ())
        rooms = checked('plots', rooms, single)
        for k, v in rooms.items():
            if k in drawn or len(named[k]) > 1:
                raise ValueError(f'The step {k!r} holds a drawing already, and so no plot' if k in drawn else
                                 f'plots names {k!r}, which several steps are called: give each its own name')
            if v is not None and (np.shape(v) != (2, ) or not min(v) > 0 or not np.isfinite(v).all()):
                raise ValueError(f'The plot in {k!r} takes its (width, height) in sizes of the type, got {v!r}')
        shades = {k: self.pal.color(v) for k, v in checked('colors', colors).items()}
        base = self.pal.color('a1')
        shade = lambda p: next((shades[q.name] for q in p.line() if q.name in shades), base)
        joints = []
        for v in [(*k, u) for k, u in links.items()] if isinstance(links, dict) else links or ():
            v = (v, ) if isinstance(v, str) else tuple(v)
            if len(v) not in (2, 3):
                raise ValueError(f'A link is (from, to) or (from, to, label), got {v!r}')
            ends = []
            for k in map(str, v[:2]):
                if len(named.get(k, ())) != 1:
                    raise ValueError(f'links names {k!r}, which is no step or group of the schematic' if k not in named
                                     else f'links names {k!r}, which several steps are called: give each its own name')
                ends.append(named[k][0])
            if layouts.meeting(*ends) is None:
                raise ValueError(f'No arrow leads from {v[0]!r} to {v[1]!r}, as one of them holds the other')
            joints.append((*ends, '' if len(v) == 2 or _missing(v[2]) else str(v[2])))
        drawn = {k: _step_drawings(v) for k, v in drawn.items()}
        # The log keeps what was read, so that the figure draws again without the files
        given['glyphs'] = {k: v[0][1] if len(v) == 1 else [u for _, u in v] for k, v in drawn.items()} or None
        usual = inspect.signature(Axes.schematic).parameters
        self.figure._noted = (steps, ), {k: v for k, v in given.items() if v is not usual[k].default}
        flow = dict(root = root, steps = found, groups = held, notes = {k: str(v) for k, v in notes.items()},
                    glyphs = drawn, rooms = rooms, number = bool(number),
                    ways = {k: v == 'right' for k, v in ways.items()}, links = layouts.joined(root, joints, arrows),
                    text = [q.name for q in found])
        about = dict(flow = flow, focus = _keyset(highlight))
        if held:
            self._add('grounds', z - 2, rgb = [shade(p) for p in held], **about)
        if flow['links']:
            self._add('arrows', z - 1, rgb = self.pal.color(self.pal.muted), **about)
        n = len(found)
        self._add('steps', z, rgb = [shade(p) for p in found], told = f'a schematic of {n} step{"s" * (n != 1)}: ' + (
            _listed(flow['text'])), **about)
        return self.off()

    def contour(self, x, y, values, levels = 5, color = 'muted', lw = 0.7, alpha = 1.0, dash = None, label = None,
                z = 2):
        """Lines of equal value over a grid, where `values` has one row per y and one column per x. `levels` is how many
        evenly spaced levels to draw between the extremes, or a list of levels."""
        x, y, m = self._pos(x, 'x'), self._pos(y, 'y'), _floats(values).reshape(np.shape(values))
        if m.shape != (len(y), len(x)):
            raise ValueError(f'values have to have one row per y and one column per x, got {m.shape} for {len(y)} y '
                             f'and {len(x)} x')
        known = np.isfinite(m)
        if np.ndim(levels) == 0:
            levels = np.linspace(m[known].min(), m[known].max(), int(levels) + 2)[1:-1] if known.any() else []
        # Grid units to data along each axis, where a straight line between grid points says
        lines = [(np.interp(u, np.arange(len(x)), x), np.interp(v, np.arange(len(y)), y)) for level in levels
                 for u, v in marks.isolines(m, level)]
        rgb = self.pal.color(color)
        self._add('contour', z, x = x, y = y, lines = lines, rgb = rgb, lw = lw, alpha = alpha, dash = dash)
        self._labeled(label, rgb, 'line', dash)
        return self

    def errorbar(self, x, y, yerr = None, color = 'ink', lw = 1.2, capsize = 3.0, z = 5, xerr = None, data = None):
        """Error bars around y, and with `xerr` around x, as beside horizontal bars; each is one value, one per point,
        or two rows of those, for below and above, and around dates spans of time. From a table, `data`, all four may
        name columns, and an error two of them, for below and above."""
        x, y, yerr, xerr = _column(data, x), _column(data, y), _error_columns(data, yerr), _error_columns(data, xerr)
        x, y = np.atleast_1d(self._pos(x, 'x')), np.atleast_1d(self._pos(y, 'y'))
        _check_lengths(x, y)
        for err, at, v, across in ((yerr, x, y, False), (xerr, y, x, True)):
            if err is None:
                continue
            below, above = err if np.ndim(err) == 2 and len(err) == 2 else (err, err)
            if any(np.size(u) not in (1, v.size) for u in (below, above)):
                raise ValueError(f'errorbar takes one error, one per point, or two rows of those, got {np.shape(err)} '
                                 f'for {v.size} points')
            # An infinite value and error give no bar, as a missing one does, without a warning
            with np.errstate(invalid = 'ignore'):
                lo, hi = v - _floats(_spans(below)), v + _floats(_spans(above))
            self._add('errors', z, x = at, lo = lo, hi = hi, rgb = self.pal.color(color), lw = lw, cap = capsize,
                      across = across)
        return self

    def _groups(self, data, x, y, hue, names, order, hue_order, orient, positions, labels, colors, whis, width, kind,
                legend, paired = False, paler = False):
        """Groups of values for box, strip, and violin plots, as a dict of their positions, widths, colors, values,
        names, and stats, each group's (category, hue level), and whether they lie across the page. Data comes as a
        list of value lists, a {label: values} dict, a {label: {hue: values}} dict, or in long form, where `x` and
        `y` name columns of a table such as a DataFrame, or hold one entry per value themselves, and so do `hue` and
        `names`. Values run along the numeric one of x and y, unless `orient` says otherwise. Categories and hue
        levels follow `order` and `hue_order`, else a categorical's own order, else numbers by size, else first
        appearance; a category takes its place on the axis as any category does, so that panels sharing the axis
        place it alike. With hue, a category's groups stand side by side across 0.8 of it, each as wide as 0.8 of its
        share or as `width`, whichever is less, with a legend of the levels, or with `paler` of the paler shades that
        bars have under their points. Stats per group are its lower whisker, quartile, median, quartile, upper whisker,
        and the values beyond the whiskers, or None for a group without values. With `paired`, `units` numbers the
        sample of each value, and `pairs` holds what joins two groups, as (group, group, places in the one, places in
        the other): the values of one sample, by their names, else the index of a pandas Series, else their place in
        the group. They join across a category's hue levels where a sample has a value in several of them, else across
        the categories."""
        if orient not in (None, 'v', 'h'):
            raise ValueError(f"orient has to be 'v' or 'h', got {orient!r}")
        if x is not None or y is not None:
            _own('A plot of groups', data, x = x, y = y, hue = hue, names = names)
            xs, ys, hues, tags = (_column(data, v) for v in (x, y, hue, names))
            if orient is None:
                orient = 'h' if ys is None or xs is not None and _numeric(xs) and not _numeric(ys) else 'v'
            cats, vals = (ys, xs) if orient == 'h' else (xs, ys)
            if vals is None:
                raise ValueError(f"Long-form data needs its values as {'x' if orient == 'h' else 'y'}")
            vals = _counted(vals, 'x' if orient == 'h' else 'y')
            for what, v in (('categories', cats), ('hue', hues), ('names', tags)):
                if v is not None and np.size(v) != len(vals):
                    raise ValueError(f'{what} has to hold one entry per value, got {np.size(v)} for {len(vals)} values')
            cat_of, cat_levels = _levels(cats, order) if cats is not None else (np.full(len(vals), '', object), [''])
            hue_of, hue_levels = (_levels(hues, hue_order) if hue is not None else
                                  (np.full(len(vals), '', object), ['']))
            if hue is not None and hue_levels == cat_levels and np.array_equal(hue_of, cat_of):
                # A hue that is the category itself colors each group where it stands, as the axis names them
                hue, hue_of, hue_levels = None, np.full(len(vals), '', object), ['']
            tags = None if tags is None else np.asarray(tags, dtype = object).ravel()
            parts = [(vals[m], None if tags is None else tags[m]) for c in cat_levels for h in hue_levels
                     for m in [(cat_of == c) & (hue_of == h)]]
            labeled, nested, groups = cats is not None or labels is not None, hue is not None, cat_levels
            cat_levels = cat_levels if labels is None else [str(k) for k in labels]
        else:
            if hue is not None:
                raise ValueError('hue takes long-form data, with x and y, or a {category: {hue: values}} dict')
            if hasattr(data, 'columns'):
                # A table in wide form holds a group per numeric column, as seaborn takes it
                data = {k: data[k] for k in data if _numeric(data[k])}
            if isinstance(data, dict):
                by = {str(k): v for k, v in data.items()}
                keys = [str(k) for k in (order if order is not None else data)]
                cat_levels = keys if labels is None else [str(k) for k in labels]
                if lost := [k for k in keys if k not in by]:
                    raise ValueError(f'order names {_listed(lost)}, but the groups are {_listed(by)}')
                groups = [by[k] for k in keys]
                named = {str(k): v for k, v in names.items()} if isinstance(names, dict) else None
                tags = names if named is None else [named.get(k) for k in keys]
            else:
                if order is not None:
                    raise ValueError('order takes groups with names, as a dict or in long form')
                groups, tags = list(data), names
                # Values on their own are one group
                if groups and all(isinstance(v, numbers.Real) or _missing(v) for v in groups):
                    groups, tags = [groups], None if names is None else [names]
                cat_levels = list(range(len(groups))) if labels is None else [str(k) for k in labels]
            tags = [None] * len(groups) if tags is None else list(tags)
            if len(tags) != len(groups):
                raise ValueError(f'names has to hold one list per group, got {len(tags)} for {len(groups)} groups')
            labeled, nested = isinstance(data, dict) or labels is not None, any(isinstance(g, dict) for g in groups)
            hue_levels = (([str(k) for k in hue_order] if hue_order is not None else
                           list(dict.fromkeys(str(k) for g in groups if isinstance(g, dict) for k in g)))
                          if nested else [''])
            parts = []
            for g, t in zip(groups, tags):
                g, t = ({str(k): v for k, v in g.items()}, {str(k): v for k, v in (t or {}).items()}) if nested else (
                    {'': g}, {'': t})
                parts += [(g.get(h, []), t.get(h)) for h in hue_levels]
        for what, given in (('labels', cat_levels), ('positions', positions)):
            if given is not None and len(given) != len(groups):
                raise ValueError(f'{what} has to hold one entry per group, got {len(given)} for {len(groups)} groups')
        horizontal, axis = orient == 'h', 'y' if orient == 'h' else 'x'
        values, tags, stats, units = [], [], [], []
        # What tells the samples of paired groups apart
        rows = [getattr(v, 'index', None) for v, _ in parts if len(v)] if paired else []
        rows = all(hasattr(u, 'is_unique') and u.is_unique for u in rows)
        if paired and x is not None and any(t is None for _, t in parts):
            raise ValueError('paired joins the values of one sample, which names tells in long-form data')
        for i, (v, t) in enumerate(parts):
            if paired:
                own = (t if t is not None else v.index if rows and len(v) else
                       ['%d %d' % (i // len(hue_levels) if nested else 0, k) for k in range(len(v))])
                # A value without a name is a sample of its own
                units.append(['\0%d %d' % (i, k) if _missing(u) else str(u)
                              for k, u in enumerate(np.asarray(own, dtype = object).ravel())])
            v = _floats(v)
            if t is not None and np.size(t) != len(v):
                raise ValueError(f'names has to hold one label per value, got {np.size(t)} for {len(v)} values')
            ok = np.isfinite(v)
            if paired:
                units[-1] = [u for u, known in zip(units[-1], ok) if known]
            v = v[ok]
            values.append(v)
            tags.append(None if t is None else np.asarray(t, dtype = object).ravel()[ok])
            if not v.size:
                stats.append(None)
                continue
            q1, median, q3 = np.percentile(v, (25, 50, 75))
            # With short whiskers a few values can leave none within reach, and then they end at the box
            within = v[(v >= q1 - whis * (q3 - q1)) & (v <= q3 + whis * (q3 - q1))]
            low, high = (within.min(), within.max()) if within.size else (q1, q3)
            stats.append((low, q1, median, q3, high, v[(v < low) | (v > high)]))
        joined = {}
        if paired:
            grid = np.arange(len(parts)).reshape(-1, len(hue_levels))
            if not rows and all(t is None for _, t in parts):
                for run in grid if nested else grid.T:
                    if len(sizes := sorted({len(parts[i][0]) for i in run} - {0})) > 1:
                        raise ValueError('paired joins the values at the same place of each group, and these hold '
                                         f'{_listed(sizes)}; names tells which sample each value is of')
            seen = [set(u) for u in units]
            within = nested and any(len(set().union(*(seen[i] for i in run))) < sum(len(seen[i]) for i in run)
                                    for run in grid)
            pairs = {}
            for run in grid if within else grid.T:
                last = {}
                for i in run.tolist():
                    for k, u in enumerate(units[i]):
                        j, at = last.get(u, (i, None))
                        if at is not None and j == i:
                            raise ValueError(f'paired takes one value per sample and group, and {u} has several')
                        if at is not None:
                            pairs.setdefault((j, i), []).append((at, k))
                        last[u] = i, k
            if not pairs and sum(map(bool, units)) > 1:
                raise ValueError('paired found no sample in two groups; names tells which sample each value is of')
            # Samples in order of their mean, by which those that lie close stand apart
            means = {}
            for v, own in zip(values, units):
                for u, k in zip(v.tolist(), own):
                    means.setdefault(k, []).append(u)
            rank = {u: i for i, u in enumerate(sorted(means, key = lambda u: (math.fsum(means[u]) / len(means[u]), u)))}
            joined = dict(units = [np.array([rank[u] for u in own], dtype = int) for own in units],
                          pairs = [(*k, *np.array(v).T) for k, v in pairs.items()])
        # A category is one place on an axis, so groups whose labels are the same stand by their number
        if positions is not None or labeled and len(set(cat_levels)) < len(cat_levels):
            if isinstance(positions, str):
                raise ValueError(f'Name the columns of a table as x = and y =, such as x = {positions!r}')
            base = np.arange(len(cat_levels), dtype = float) if positions is None else np.asarray(
                positions, dtype = float)
            if labeled:
                (self.set_yticks if horizontal else self.set_xticks)(base, cat_levels)
        elif labeled:
            base = self._pos(np.array(cat_levels, dtype = object), axis)
        else:
            base = np.arange(len(cat_levels), dtype = float)
        n = len(hue_levels)
        slot = 0.8 / max(n, 1)
        spots = np.array([b + (j - (n - 1) / 2) * slot * nested for b in base for j in range(n)], dtype = float)
        if nested and labeled:
            self._dodged.update({(c, h): float(b + (j - (n - 1) / 2) * slot) for c, b in zip(cat_levels, base)
                                 for j, h in enumerate(hue_levels)})
        keys = hue_levels if nested else cat_levels
        if isinstance(colors, dict):
            shades = [self.pal.color(v) for v in _named_for('colors', colors, [str(k) for k in keys]).values()]
        else:
            shades = self.pal.contrast(len(keys)) if colors is None else [self.pal.color(k) for k in colors]
        rgbs = [shades[(j if nested else i) % len(shades)] for i in range(len(cat_levels)) for j in range(n)]
        if nested:
            entries = [(hue, None, 'header', 'o', 0.0)] if isinstance(hue, str) else []
            entries += [(h, self._paired(rgb)[0] if paler else rgb, kind, 'o', 36.0)
                        for h, rgb in zip(hue_levels, itertools.cycle(shades))]
            # A plot drawn over another of the same groups, such as points over boxes, adds no entries twice
            self.legend_items += [e for e in entries if e not in self.legend_items]
            if legend:
                self.legend(legend)
        if horizontal and positions is None:
            # The first group on top, where reading starts
            self._yinv = True
        return dict(x = spots, w = np.full(len(spots), min(width, 0.8 * slot) if nested else float(width)), rgb = rgbs,
                    values = values, names = None if all(t is None for t in tags) else tags, stats = stats,
                    horizontal = horizontal, groups = [(str(c), h) for c in cat_levels for h in hue_levels],
                    **joined)

    def _strip(self, values, spread, size, units = None):
        """Each group's points spread across a share of its width, `spread` per value, by a golden-ratio sequence over
        the values in order, so that values close in size lie apart, and the same on every draw; those of paired groups
        over the samples in order, `units`, so that a sample has one place in all of them."""
        offsets = []
        for i, (v, share) in enumerate(zip(values, spread)):
            rank = np.empty(len(v)) if units is None else units[i]
            if units is None:
                rank[np.argsort(v, kind = 'stable')] = np.arange(len(v))
            offsets.append(((rank * 0.6180339887498949 + 0.5) % 1.0 - 0.5) * share)
        # Many points get smaller, so that a crowd still reads as points
        sizes = [float(size) if size is not None else 16.0 * min(1.0, math.sqrt(150.0 / max(len(v), 1))) + 2.0
                 for v in values]
        return offsets, sizes

    def boxplot(self, data = None, positions = None, labels = None, width = 0.5, colors = None, whis = 1.5,
                fliers = True, alpha = 1.0, z = 3, points = True, jitter = 0.7, point_size = None, x = None, y = None,
                hue = None, names = None, order = None, hue_order = None, orient = None, swarm = False,
                legend = 'right', highlight = None, paired = False, stats = None):
        """Box plots of several groups, in the palette's manner, as in seaborn: `data` is a list of value lists, a
        {label: values} dict, a {label: {hue: values}} dict, or a table such as a DataFrame whose columns `x`, `y`, and
        `hue` name, as in boxplot(df, x = 'stage', y = 'abundance', hue = 'condition'); x and y can also hold the
        values themselves. With hue, each category's boxes stand side by side, with a legend of the levels at `legend`
        (False for none). orient = 'h' lays the boxes across the page with the categories down the y axis, first on
        top, which is what long names read best in, and comes by itself when x holds the numbers and y the labels.
        A box spans the quartiles with its median marked, and whiskers reach the last value within `whis` box heights.
        With `points`, every value shows as a point over its box, spread across `jitter` of its width, or with `swarm`
        packed side by side so that none overlap, and the box takes a paler shade; without, `fliers` shows the values
        beyond the whiskers. `names` holds a label per value, in the shape of the data or as a column, which draws
        nothing but tells a viewer such as slate which sample a point is. Groups sit at 0, 1, 2, and so on, unless
        `positions` says otherwise; `order` and `hue_order` choose and order categories and levels. `colors` are per
        group, or per hue level with hue, as a list or a {label: color} dict. `highlight` keeps the categories, hue
        levels, or values it names, by `names`, in full shade, and the rest recede (see Axes.highlight). `paired` joins
        the points of each sample by a line, from group to group, or between a category's hue levels where it has a
        value in several: the values that share a name, or without `names` the index of a pandas Series, or else those
        at the same place in each group. Where only the numbers are known, as from a published table, `stats` takes
        them in place of data: a list or a {label: numbers} dict of (lower whisker, first quartile, median, third
        quartile, upper whisker) per group, and after those a list of the values beyond the whiskers where there are
        any."""
        if stats is not None:
            if any(v is not None for v in (data, x, y, hue, names)) or paired:
                raise ValueError('stats takes the place of the data, whose values it stands for')
            data = {k: list(v)[:5] for k, v in stats.items()} if isinstance(stats, dict) else [list(v)[:5] for v in
                                                                                             stats]
            points = False
        if paired and not points:
            raise ValueError('paired joins points, which points = False leaves out')
        g = self._groups(data, x, y, hue, names, order, hue_order, orient, positions, labels, colors, whis, width,
                         'patch', legend, paired)
        if stats is not None:
            g = self._given_stats(g, self._by_group('stats', stats, order))
        offsets, sizes = self._strip(g['values'], g['w'] * jitter, point_size, g.get('units'))
        self._add('box', z, **g, alpha = alpha, fliers = fliers, offsets = offsets if points else None, sizes = sizes,
                  box = True, swarm = bool(swarm and points), focus = _keyset(highlight))
        return self

    def stripplot(self, data = None, positions = None, labels = None, width = None, colors = None, alpha = 1.0, z = 3,
                  jitter = 0.7, point_size = None, x = None, y = None, hue = None, names = None, order = None,
                  hue_order = None, orient = None, swarm = False, legend = 'right', highlight = None, paired = False):
        """Every value of several groups as a point, spread across `jitter` of the group's `width` so that equal values
        stay apart, as in seaborn's stripplot, or with `swarm` packed side by side within the width so that none
        overlap, as in its swarmplot, which reads best for 20 to 100 values a group. The width is 0.5, or 0.8 for a
        swarm, which needs the room, unless given. Data, hue, orientation, names, colors, highlight, and paired are
        as in boxplot."""
        width = (0.8 if swarm else 0.5) if width is None else width
        g = self._groups(data, x, y, hue, names, order, hue_order, orient, positions, labels, colors, 1.5, width,
                         'point', legend, paired)
        offsets, sizes = self._strip(g['values'], g['w'] * jitter, point_size, g.get('units'))
        self._add('box', z, **g, alpha = alpha, fliers = False, offsets = offsets, sizes = sizes, box = False,
                  swarm = bool(swarm), focus = _keyset(highlight))
        return self

    def violinplot(self, data = None, positions = None, labels = None, width = 0.8, colors = None, alpha = 1.0, z = 3,
                   inner = 'box', bw_adjust = 1.0, cut = 2.0, point_size = None, x = None, y = None, hue = None,
                   names = None, order = None, hue_order = None, orient = None, legend = 'right',
                   density_norm = 'area', highlight = None, shapes = None, stats = None):
        """Violin plots of several groups, in the palette's manner: each group's density, by a Gaussian kernel of
        Scott's bandwidth times `bw_adjust`, mirrored around its position and running `cut` bandwidths past its
        extremes, as in seaborn. `density_norm` scales them as seaborn does: 'area' gives all one scale, so that each
        holds the same area, 'count' an area in proportion to its number of values, and 'width' each the same width,
        which keeps every violin readable beside a narrow one. The widest is `width` across. An axis made logarithmic
        before the call takes the density of the logarithms. `inner` is 'box' for the
        quartiles and median inside, 'points' for every value spread across the violin's width at its height, 'swarm'
        for every value packed side by side without overlap, or None. Data, hue, orientation, names, colors, and
        highlight are as in boxplot. Densities known already, as from another program, come as `shapes` in place of
        data: per group the values it is known at and half the violin's width at each, in units of x, with the numbers
        for the box inside as `stats`, as in boxplot, or without one."""
        if shapes is not None:
            if any(v is not None for v in (data, x, y, hue, names)):
                raise ValueError('shapes takes the place of the data, whose density it is')
            # A dict's groups go by their names, in the order of `order`
            named = {str(k): at for k, (at, _) in shapes.items()} if isinstance(shapes, dict) else None
            shapes = [(_floats(at), _floats(half)) for at, half in self._by_group('shapes', shapes, order)]
            if stats is not None and len(stats) != len(shapes) or any(u.size != v.size or u.size < 2 for u, v in
                                                                      shapes):
                raise ValueError('shapes holds (values, half widths) of one length per group, and stats as many groups')
            g = self._groups([at for at, _ in shapes] if named is None else named, None, None, None, None, order, None,
                             orient, positions, labels, colors, 1.5, 2.0 * max(v.max() for _, v in shapes), 'patch',
                             legend)
            g = self._given_stats(g, self._by_group('stats', stats, order if named is None else order or list(named))
                                  if stats else [(at.min(), *[math.nan] * 3, at.max()) for at, _ in shapes])
            self._add('violin', z, **g, shapes = shapes, alpha = alpha, inner = 'box' if stats else None,
                      offsets = [np.zeros(len(v)) for v in g['values']], sizes = [0.0] * len(shapes), swarm = False,
                      focus = _keyset(highlight))
            return self
        if inner not in ('box', 'points', 'swarm', None):
            raise ValueError(f"A violin's inner has to be 'box', 'points', 'swarm', or None, got {inner!r}")
        if density_norm not in ('area', 'count', 'width'):
            raise ValueError(f"density_norm has to be 'area', 'count', or 'width', got {density_norm!r}")
        g = self._groups(data, x, y, hue, names, order, hue_order, orient, positions, labels, colors, 1.5, width,
                         'patch', legend)
        (forward, inverse), scale = (self._xwarp, self._xscale) if g['horizontal'] else (self._ywarp, self._yscale)
        shapes = []
        for v in g['values']:
            # A single value or equal ones have no spread to draw
            u = forward(v[v > 0] if scale == 'log' else v)
            bw = np.std(u, ddof = 1) * len(u) ** -0.2 * bw_adjust if len(u) > 1 else 0.0
            if not bw > 0:
                shapes.append(None)
                continue
            grid = np.linspace(u.min() - cut * bw, u.max() + cut * bw, 128)
            shapes.append((inverse(grid), _kde(u, grid, bw)))
        heights = [None if s is None else s[1] * (len(v) if density_norm == 'count' else
                                                  1.0 / s[1].max() if density_norm == 'width' else 1.0)
                   for s, v in zip(shapes, g['values'])]
        peak = max([u.max() for u in heights if u is not None], default = 1.0)
        shapes = [None if s is None else (s[0], u / peak * w / 2) for s, u, w in zip(shapes, heights, g['w'])]
        unit, sizes = self._strip(g['values'], [1.0] * len(g['values']), point_size)
        # Spread as wide as the violin is at each value, within it, and as a strip's where it has no shape
        offsets = [u * 0.7 * w if s is None else u * 1.6 * np.interp(v, s[0], s[1]) if inner == 'points' else u
                   for u, v, s, w in zip(unit, g['values'], shapes, g['w'])]
        self._add('violin', z, **g, shapes = shapes, alpha = alpha, inner = inner, offsets = offsets, sizes = sizes,
                  swarm = inner == 'swarm', focus = _keyset(highlight))
        return self

    def _by_group(self, what, given, order):
        """What a list holds per group, or a dict by their names, in `order` if there is one."""
        return list(given) if not isinstance(given, dict) else list((given if order is None else _named_for(
            what, given, [str(k) for k in order])).values())

    def _given_stats(self, g, stats):
        """What _groups gives for groups of which only the numbers are known, whose values are those beyond the
        whiskers."""
        rows = []
        for v in map(list, stats):
            known = [float(u) for u in v[:5]]
            if len(known) < 5 or known != sorted(known) and math.isfinite(known[0] + known[2] + known[4]):
                raise ValueError('Each group of stats is (low, first quartile, median, third quartile, high), in '
                                 f'rising order, and the values beyond the whiskers if it has any, got {v!r}')
            rows.append((*known, _floats(v[5]) if len(v) > 5 else np.zeros(0)))
        return {**g, 'stats': rows, 'values': [v[5] for v in rows], 'names': None, 'given': True}

    def _told(self, what, kind, level, points, paired, steps = ()):
        """What a plot of estimates shows, for alt text: `what`, and what it draws around and over it."""
        more = ([INTERVALS[kind][1].replace('%g%%', _percents(level, steps))] if kind else []) + (
            ['every value as a point'] if points else []) + (["each sample's values joined"] if paired else [])
        return what + (', with ' + _listed(more) if more else '')

    def _estimates(self, g, bars, estimator, errorbar, points, number, alpha, z, jitter, point_size, swarm, highlight):
        """The artists of barplot and pointplot from the groups `g`: bars or not, every value over them, the lines that
        join a sample's, the interval around each estimate, with the estimate's own mark where it has no bar, and its
        number."""
        kind, level = _error_kind(estimator, errorbar)
        if g.get('pairs') is not None and not points:
            raise ValueError('paired joins points, which points = False leaves out')
        _check_fmt(None if isinstance(number, (bool, np.bool_)) else number)
        found = np.array([_estimated(v, estimator, kind, level) for v in g['values']], dtype = float).reshape(-1, 3)
        est, lo, hi = found.T
        # As a box under its points
        shades = [self._paired(rgb) if bars and points else (rgb, rgb) for rgb in g['rgb']]
        fills, dots = [fill for fill, _ in shades], [dot for _, dot in shades]
        ink = self.pal.color('ink')
        focus, groups, horizontal = _keyset(highlight), g['groups'], g['horizontal']
        about = dict(groups = groups, horizontal = horizontal, focus = focus, alpha = alpha, est = est, lo = lo,
                     hi = hi, n = [len(v) for v in g['values']],
                     words = (estimator, INTERVALS[kind][0].replace('%g%%', '%g%%' % level) if kind else None))
        n = int(np.isfinite(est).sum())
        told = self._told('%s the %ss of %d group%s' % ('a bar chart of' if bars else '', estimator, n, 's' * (n != 1)),
                          kind if np.isfinite(lo).any() else None, level, points, g.get('pairs') is not None).strip()
        if bars:
            self._add('bars', z, x = g['x'], h = est, b = np.zeros(len(est)), w = g['w'], rgb = fills,
                      stacked = False, told = told, **about)
        if points:
            wide = np.maximum(g['w'], np.minimum(0.5, g['w'] * 3)) if bars else g['w']
            offsets, sizes = self._strip(g['values'], wide * jitter, point_size, g.get('units'))
            self._add('box', z + 1, **{**g, 'w': wide, 'rgb': dots}, alpha = alpha,
                      fliers = False, offsets = offsets, sizes = sizes, box = False, swarm = bool(swarm), focus = focus,
                      told = '' if bars else told)
        self._add('interval', z + 2, x = g['x'], w = g['w'], rgb = [ink] * len(est) if bars or points else g['rgb'],
                  mark = None if bars else 'dash' if points else 'dot', over = fills if bars else None,
                  told = '' if bars or points else told, **about)
        if number:
            self._add('numbers', z + 2, x = g['x'], w = g['w'], rgb = ink, clip = False, told = '',
                      s = self._numbered(number, est), over = [
                          ([m, l, h] + [0.0] * bars, v if points else [], size) for m, l, h, v, size in
                          zip(est, lo, hi, g['values'], sizes if points else [0.0] * len(est))], **about)
        return self

    def barplot(self, data = None, positions = None, labels = None, width = None, colors = None, estimator = 'mean',
                errorbar = 'ci', points = True, paired = False, number = False, alpha = 1.0, z = 3, jitter = 0.7,
                point_size = None, x = None, y = None, hue = None, names = None, order = None, hue_order = None,
                orient = None, swarm = False, legend = 'right', highlight = None):
        """Bars of the mean of several groups of values, or with estimator = 'median' of their median, as in seaborn's
        barplot, with every value as a point over its bar and an interval around each mean. `errorbar` is 'ci', the 95%
        confidence interval, or ('ci', 99) for another level, 'sem', the standard error, 'sd', the standard deviation,
        or None; of a median it is 'ci' or 'iqr', the quartiles. The interval of a mean is Student's t, and that of a
        median comes from the order of its values, which takes six of them for 95%; a group with too few values for one
        goes without. `number` writes each estimate on top of all that its group draws, to three digits, or as a format
        such as '{:.2f}' or a function of it gives it, and brackets clear them. `paired` joins each sample's points, and
        data, hue, orientation, names, colors, swarm, and highlight are as in boxplot."""
        width = (0.42 if self.pal.bar == 'needle' else self.pal.bar_width) if width is None else width
        g = self._groups(data, x, y, hue, names, order, hue_order, orient, positions, labels, colors, 1.5, width,
                         'patch', legend, paired, points)
        return self._estimates(g, True, estimator, errorbar, points, number, alpha, z, jitter, point_size, swarm,
                               highlight)

    def pointplot(self, data = None, positions = None, labels = None, width = 0.5, colors = None, estimator = 'mean',
                  errorbar = 'ci', points = True, paired = False, number = False, alpha = 1.0, z = 3, jitter = 0.7,
                  point_size = None, x = None, y = None, hue = None, names = None, order = None, hue_order = None,
                  orient = None, swarm = False, legend = 'right', highlight = None):
        """Every value of several groups as a point, with a line across each group at its mean or median and the
        interval around it, which suits few values a group and scales without a zero, such as logarithms; with points =
        False, the estimates alone as dots with their intervals. All arguments are as in barplot."""
        g = self._groups(data, x, y, hue, names, order, hue_order, orient, positions, labels, colors, 1.5, width,
                         'point', legend, paired)
        return self._estimates(g, False, estimator, errorbar, points, number, alpha, z, jitter, point_size, swarm,
                               highlight)

    def lineplot(self, data = None, x = None, y = None, hue = None, estimator = 'mean', errorbar = 'ci', band = True,
                 points = True, paired = False, marker = False, color = None, colors = None, label = None, lw = None,
                 dash = None, alpha = 1.0, z = 4, point_size = None, names = None, order = None, hue_order = None,
                 legend = 'direct', highlight = None):
        """A line through the mean, or with estimator = 'median' the median, of the values at each x, as in seaborn's
        lineplot, with the interval around it as a band, or with band = False as error bars, and every value as a
        point: a time course or a dose response with its replicates. A confidence band shows 50, 80, and 95 percent in
        steps, or the levels that `errorbar` names, as in ('ci', (68, 95)), or a single one as in ('ci', 95). Data comes
        in long form, where `x`, `y`, `hue`, and `names` name columns of a table or hold one entry per value, or
        as tables with a row per x and a column per replicate, `y` for one line or a {label: table} dict for
        several, over `x` or else their count. x can be numbers, dates, or categories, in `order`. Each level of
        hue has a line of its own, named at its end, or in a legend at `legend` (False for none). `errorbar` is
        as in barplot, and an x with too few values for an interval leaves a gap in the band. `paired` draws a
        thin line through each sample's values, by its name in long form or a table's column, and `marker` marks
        each estimate. `highlight` keeps the lines or samples it names in full shade (see Axes.highlight)."""
        kind, level, steps = _band_levels(estimator, errorbar) if band else (*_error_kind(estimator, errorbar), ())
        if marker:
            marker = 'o' if marker is True else marker
            _check_marker(marker)
        tables = {'': y} if data is None and np.ndim(y) == 2 else data if isinstance(data, dict) and y is None else None
        if tables is not None:
            # Replicates side by side, in long form
            if hue is not None or names is not None:
                raise ValueError('A table with a column per replicate names its lines by its dict and has no hue or '
                                 'names')
            tables = {str(k): np.asarray(v, dtype = float) for k, v in tables.items()}
            tables = {k: v[:, None] if v.ndim == 1 else v for k, v in tables.items()}
            x = np.arange(max((len(v) for v in tables.values()), default = 0)) if x is None else np.asarray(x)
            for k, v in tables.items():
                if v.ndim != 2 or len(v) != len(x):
                    raise ValueError(f'lineplot takes a table with a row per x, got {len(x)} x and a table of shape '
                                     f"{v.shape}{' for ' + k if k else ''}")
            hue_order = list(tables) if hue_order is None else hue_order
            hues = np.concatenate([np.zeros(0, object)] + [np.full(v.size, k, object) for k, v in tables.items()])
            tags = np.concatenate([np.zeros(0, object)] + [np.tile(np.arange(v.shape[1]), len(v)).astype(str).astype(
                object) for v in tables.values()])
            xs = np.concatenate([x[:0]] + [np.repeat(x, v.shape[1]) for v in tables.values()])
            vals = np.concatenate([np.zeros(0)] + [v.ravel() for v in tables.values()])
            named = False
        else:
            _own('lineplot', data, x = x, y = y, hue = hue, names = names)
            xs, vals, hues, tags = (_column(data, v) for v in (x, y, hue, names))
            if xs is None or vals is None:
                raise ValueError('lineplot takes x and y, as columns of a table or one entry per value')
            vals, named = _counted(vals, 'y'), tags is not None
            if paired and not named:
                raise ValueError('paired joins the values of one sample, which names tells in long-form data')
        for what, v in (('x', xs), ('hue', hues), ('names', tags)):
            if v is not None and np.size(v) != len(vals):
                raise ValueError(f'{what} has to hold one entry per value, got {np.size(v)} for {len(vals)} values')
        if _days(xs) is None and not _numeric(xs):
            # Categories in their own order, of which a missing one has no place
            kinds, levels = _levels(xs, order)
            place = dict(zip(levels, self._pos(np.array(levels, dtype = object), 'x')))
            at = np.array([place.get(u, np.nan) for u in kinds], dtype = float)
        else:
            at = np.ravel(self._pos(xs, 'x'))
        hue_of, hue_levels = _levels(hues, hue_order) if hues is not None else (np.full(len(vals), '', object), [''])
        tags = None if tags is None else np.asarray(tags, dtype = object).ravel()
        if len(hue_levels) == 1 and colors is None:
            shades = {hue_levels[0]: self._next_color(color)}
        elif isinstance(colors, dict):
            shades = {k: self.pal.color(v) for k, v in _named_for('colors', colors, hue_levels).items()}
        else:
            shades = dict(zip(hue_levels, self._shades(colors, len(hue_levels)) if colors is not None else
                              self.pal.contrast(len(hue_levels))))
        focus, known, drawn, around = _keyset(highlight), np.isfinite(at) & np.isfinite(vals), [], set()
        for h in hue_levels:
            on = np.flatnonzero(known & (hue_of == h))
            on = on[np.argsort(at[on], kind = 'stable')]
            spots, first = np.unique(at[on], return_index = True)
            if not spots.size:
                continue
            found = np.array([_estimated(v, estimator, kind, level) for v in np.split(vals[on], first[1:])])
            est, lo, hi = found.T
            rgb, members = shades[h], []
            if paired:
                # Each sample's own line, a gap between one and the next
                ends = {}
                for i in on.tolist():
                    if not _missing(tags[i]):
                        ends.setdefault(str(tags[i]), []).append(i)
                for tag, own in ends.items():
                    self._add('line', z - 2, x = at[own], y = vals[own], rgb = rgb, alpha = alpha, dash = None,
                              clip = True, lw = max(0.3 * self.pal.line_width, 0.5), frac = False, offset = None,
                              at = 'end', names = (tag, ) if named else (), focus = focus, told = '')
                    members.append(self.artists[-1])
            held = np.isfinite(lo)
            if band:
                # An interval between neighbors without one has no width as a band, so it shows as an error bar
                wide = held & (np.r_[False, held[:-1]] | np.r_[held[1:], False])
                held &= ~wide
                if wide.any():
                    low, high = (np.where(wide, v, np.nan) for v in (lo, hi))
                    # A step may hold where the widest has too few values, so all of them end where that one does
                    within = [tuple(np.where(wide, v, np.nan) for v in np.array([_estimated(
                        v, estimator, kind, step) for v in np.split(vals[on], first[1:])]).T[1:]) for step in steps]
                    self._add('band', z - 2, x = spots, y1 = low, y2 = high, rgb = rgb, alpha = 0.22 * alpha,
                              focus = focus, told = '', within = within)
                    around.add('band')
                    members.append(self.artists[-1])
            if points and len(on) > len(spots):
                size = 14.0 * min(1.0, math.sqrt(150.0 / len(on))) + 4.0 if point_size is None else float(point_size)
                self._add('points', z - 1, x = at[on], y = vals[on], s = size, rgb = rgb, alpha = alpha, marker = 'o',
                          edge = None, gid = None, focus = focus, names = tags[on] if named else None, told = '')
                members.append(self.artists[-1])
            self._add('line', z, x = spots, y = est, rgb = rgb, lw = lw, alpha = alpha, dash = dash, clip = True,
                      frac = False, offset = None, at = 'end', names = (), focus = focus, told = '')
            line = self.artists[-1]
            members.append(line)
            if held.any():
                width = 0.5 * _gap(spots) if len(spots) > 1 else 0.5
                mid, low, high = (np.where(held, v, np.nan) for v in (est, lo, hi))
                self._add('interval', z, x = spots, w = np.full(len(spots), width), rgb = [rgb] * len(spots),
                          mark = None, over = None, groups = [('', h)] * len(spots), horizontal = False, focus = focus,
                          alpha = alpha, est = mid, lo = low, hi = high, n = np.diff(np.r_[first, len(on)]).tolist(),
                          words = (estimator, INTERVALS[kind][0].replace('%g%%', '%g%%' % level)), told = '')
                around.add('interval')
                members.append(self.artists[-1])
            if marker:
                self._add('points', z + 1, x = spots, y = est, s = 42, rgb = rgb, alpha = alpha, marker = marker,
                          edge = None, gid = None, focus = focus, told = '')
                members.append(self.artists[-1])
            for a in members:
                if a['kind'] == 'points':
                    a['rides'] = line['order']
            self._labeled(h or label, rgb, 'line', dash, source = [line], members = members)
            drawn.append(line)
        if drawn:
            what = ('a line' if len(drawn) == 1 else f'{len(drawn)} lines') + f' through the {estimator}s'
            replicated = np.unique(at[known]).size < known.sum()
            # What few values leave without an interval is not said to have one
            drawn[0]['told'] = self._told(what, kind if around else None, level, points and replicated, paired,
                                          steps if 'band' in around else ())
            if legend and (hues is not None and hue_levels != ['']):
                self.legend(legend)
        return self

    def stem(self, x, y, color = None, lw = 3.0, label = None, cap = False, z = 4, names = None, highlight = None,
             data = None):
        """Vertical sticks from zero, as in a mass spectrum. `names` labels each stick, which draws nothing but names it
        under the mouse, with None for a stick without a name, and `highlight` keeps the sticks it names in full shade
        while the rest recede (see Axes.highlight). An interactive SVG gives each stick's place to the decimals that
        tell its neighbors apart, so a peak's m/z reads to four. From a table, `data`, x, y, and names may name
        columns."""
        x, y, names = (_column(data, v) for v in (x, y, names))
        x, y = np.atleast_1d(self._pos(x, 'x')), np.atleast_1d(self._at(y, 'y'))
        _check_lengths(x, y)
        _check_names(names, x.size)
        rgb = self._next_color(color)
        self._add('stems', z, x = x, y = y, rgb = rgb, lw = lw, cap = cap, names = names, focus = _keyset(highlight))
        self._labeled(label, rgb, members = [self.artists[-1]])
        return self

    def hlines(self, y, x0, x1, color = None, lw = 1.5, alpha = 1.0, dash = None, label = None, z = 2):
        """Horizontal segments, under the points, such as the intervals of a forest plot."""
        y, x0, x1 = _matched('hlines', y = self._pos(y, 'y'), x0 = self._at(x0, 'x'), x1 = self._at(x1, 'x'))
        rgb = self._next_color(color)
        self._add('hsegs', z, y = y, x0 = x0, x1 = x1, rgb = rgb, lw = lw, alpha = alpha, dash = dash)
        self._labeled(label, rgb, 'line', dash)
        return self

    def vlines(self, x, y0, y1, color = None, lw = 1.0, alpha = 1.0, dash = None, label = None, z = 3, names = None,
               highlight = None):
        """Vertical segments of exactly this width, as many sticks need; `stem` draws them in the palette's manner. A
        list of colors gives each its own, in turn. `names` and `highlight` are as in stem, such as for a spectrum's
        peaks."""
        x, y0, y1 = _matched('vlines', x = self._pos(x, 'x'), y0 = self._at(y0, 'y'), y1 = self._at(y1, 'y'))
        _check_names(names, x.size)
        rgb = self._shades(color, len(x))
        self._add('vsegs', z, x = x, y0 = y0, y1 = y1, rgb = rgb, lw = lw, alpha = alpha, dash = dash, names = names,
                  focus = _keyset(highlight))
        self._labeled(label, rgb[0] if rgb else None, 'line', dash, members = [self.artists[-1]])
        return self

    def axvspan(self, x0, x1, color = 'a2', alpha = 0.25, label = None, z = 1):
        """A band across the axes' height between two x values."""
        rgb = self.pal.color(color)
        self._add('vspan', z, x0 = float(self._at(x0, 'x')), x1 = float(self._at(x1, 'x')), rgb = rgb, alpha = alpha)
        self._labeled(label, rgb)
        return self

    def axhspan(self, y0, y1, color = 'a2', alpha = 0.25, label = None, z = 1):
        """A band across the axes' width between two y values."""
        rgb = self.pal.color(color)
        self._add('hspan', z, y0 = float(self._at(y0, 'y')), y1 = float(self._at(y1, 'y')), rgb = rgb, alpha = alpha)
        self._labeled(label, rgb)
        return self

    def image(self, pixels, x, y, width, height, offset = (0.0, 0.0), y_fraction = False, z = 6):
        """An array of rows and columns, gray or with RGB or RGBA channels, first row at the top, in integers up to 255,
        floats up to 1, or True and False as white and black, with its center at a data position, moved by `offset`
        points. `width` and `height` are in points. `y_fraction` reads y as a fraction of the axes' height. It may leave
        the axes, and shows while its position is within the limits."""
        px = np.asarray(pixels)
        px = ((np.clip(px.astype(float), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8) if px.dtype.kind in 'fb' else
              px.astype(np.uint8))
        px = np.dstack([px] * 3) if px.ndim == 2 else px
        alpha = px[..., 3].tobytes() if px.shape[2] == 4 else None
        self._add('image', z, x = float(self._at(x, 'x')), y = float(y) if y_fraction else float(self._at(y, 'y')),
                  w = float(width), h = float(height), dx = offset[0],
                  dy = offset[1], frac = y_fraction, nx = px.shape[1], ny = px.shape[0],
                  rgb = px[..., :3].tobytes(), alpha = alpha)
        return self

    def picture(self, image, crop = None, levels = None, pixel_size = None, page = None, edge = None, z = 0):
        """A picture that viscose did not draw, such as a micrograph, a blot, a gel, or a schematic: a TIFF, PNG, JPEG,
        or SVG file, its bytes, or an array of rows and columns, gray or with RGB or RGBA channels. It fills the axes in
        its own proportions, and its data positions are the pixels of the whole picture counted from its top left, as
        ImageJ counts them, or an SVG's own units, so that annotate, arrow, text, rectangle, and inset(xlim, ylim),
        which enlarges a part of it, name places on it, which stay where they are whatever the crop. `crop` shows a part
        of it, as (x, y, width, height). Its pixels are never altered: 8-bit shades are drawn as they are, in every
        palette, and deeper ones, as of a 16-bit camera, in an even ramp between two `levels`, the values drawn black
        and white, by default the darkest and the brightest of the whole picture. The file the figure is saved to holds
        the crop, the levels, and the name and checksum of the original. `pixel_size` is what a pixel measures in µm, or
        with its unit, as (0.4, 'nm'), for scale_bar, and is read from a TIFF by ImageJ or OME. `page` chooses one
        picture of a stack, counted from 0. `edge` is (color, width) for a thin line around it, as around a pale blot on
        a white page. Reading a JPEG takes Pillow."""
        from . import pictures
        if self._polar or any(a['kind'] == 'picture' for a in self.artists):
            raise ValueError('Polar axes take no picture' if self._polar else 'These axes show a picture already: give '
                             'each picture axes of its own, or merge them into one')
        pic = pictures.read(image, crop, levels, pixel_size, page)
        # The log keeps what was read, so that the figure draws again without the file
        given = dict(edge = edge) if edge is not None else {}
        self.figure._noted = (pic, ), {**given, **({'z': z} if z else {})}
        self._yinv, self.grid_on = True, False
        self._hidden |= {'spines', 'ticks', 'grid'}
        self._xticks, self._yticks = [], []
        self._add('picture', z, pic = pic, edge = None if edge is None else (self.pal.color(edge[0]), edge[1]))
        return self

    def _pictured(self):
        """The artist of the picture that the axes show, or of the one that an inset enlarges, or None."""
        found = next((a for a in self.artists if a['kind'] == 'picture'), None)
        return found or (self._inset[0]._pictured() if self._inset and self._inset[1] else None)

    def _on_picture(self, what):
        """The Picture of the axes, which `what` needs."""
        if self._pictured() is None:
            raise ValueError(f'{what} needs a picture on these axes: call picture first')
        return self._pictured()['pic']

    def scale_bar(self, length = None, label = None, loc = 'lower right', color = None, size = None, lw = None):
        """A scale bar on a picture, as long as `length` in the unit of its pixel size, such as 20 for 20 µm, or in
        another as (500, 'nm'), and about a fifth of the picture's width without one. It keeps that length on the sample
        however the picture is cropped, enlarged, or printed. Its `label` reads '20 µm' unless given, and False leaves
        it out. `loc` is a corner, and the color, without one, whichever of white and the palette's ink shows there.
        `size` is the label's in points, and `lw` how thick the bar is. An inset that enlarges a part takes a bar of its
        own."""
        pic = self._on_picture('A scale bar')
        if pic.pixel_size is None:
            raise ValueError('A scale bar needs to know what a pixel measures: give picture its pixel_size, such as '
                             "0.108 for µm or (0.4, 'nm')")
        if loc not in ('lower right', 'lower left', 'upper right', 'upper left'):
            raise ValueError(f"loc is a corner, such as 'lower right', got {loc!r}")
        each, unit = pic.pixel_size
        value, own = length if isinstance(length, (tuple, list)) else (length, unit)
        own = 'µm' if own in ('um', 'μm') else own
        if own not in METERS or value is not None and not (isinstance(value, numbers.Real) and math.isfinite(
                value) and value > 0):
            raise ValueError(f'A scale bar is as long as 20, in the unit of the pixel size, or (500, "nm"), got '
                             f'{length!r}')
        if value is not None and value * METERS[own] / METERS[unit] / each > pic.crop[2]:
            raise ValueError(f'A scale bar of {value:g} {own} is longer than the picture is wide, which is '
                             f'{pic.crop[2] * each:g} {unit}')
        self._add('scalebar', 8, length = None if value is None else (float(value), own), label = label, loc = loc,
                  color = None if color is None else self.pal.color(color), size = size, lw = lw)
        return self

    def lanes(self, labels, at = None, span = None, size = None):
        """What ran in the lanes of a gel or blot, written over the picture. A list names each lane, in names that turn
        where they would meet; a dict gives rows of conditions by name, such as {'PNGase F': '-+-+', 'Cells': ['WT',
        'WT', 'KO', 'KO']}, with a sign, number, or word per lane, where neighbors of one word share it over a line. The
        lanes lie evenly spaced across the picture, or within `span`, the left and right end of the lanes in the
        picture's pixels, or with their middles at `at`. `size` is the type's in points."""
        left, _, wide, _ = self._on_picture('Lanes').crop
        rows = {str(k): [str(u) for u in v] for k, v in (labels if isinstance(labels, dict) else {'': labels}).items()}
        counts = sorted({len(v) for v in rows.values()})
        if len(counts) != 1 or not counts[0]:
            raise ValueError(f'Every row of lanes takes one entry per lane, got rows of '
                             f'{" and ".join(map(str, counts)) or "none"}')
        if at is None:
            lo, hi = (left, left + wide) if span is None else map(float, span)
            at = lo + (np.arange(counts[0]) + 0.5) * (hi - lo) / counts[0]
        at = [float(v) for v in at]
        if len(at) != counts[0]:
            raise ValueError(f'{counts[0]} lanes need as many places in `at`, got {len(at)}')
        if isinstance(labels, dict):
            self._add('lanes', 5, rows = list(rows.items()), x = np.array(at), size = size)
            return self
        self._xticks, self._xtl, self._xemph = self._marked('x', at, rows[''], None)
        self._tick_opts['x'].update(top = True, **({} if size is None else {'labelsize': size}))
        return self

    def ladder(self, at, unit = 'kDa', side = 'left', size = None, color = None):
        """The sizes of a marker's bands beside a gel or blot: `at` maps each to its height in the picture's pixels,
        such as {250: 112, 150: 190, 100: 268}, with the `unit` over them. Labels that would meet move apart, each
        joined to its band."""
        return self._rungs(at, side, size, color or self.pal.tick_color or self.pal.muted, str(unit or ''), 'A ladder')

    def bands(self, at, side = 'right', size = None, color = 'ink'):
        """Names of bands beside a gel or blot: `at` maps each to its height in the picture's pixels, as in ladder, or
        to both ends of a smear, such as {'RBM12': 204, 'N-glycosylated': (90, 150)}."""
        return self._rungs(at, side, size, color, '', 'Bands')

    def _rungs(self, at, side, size, color, unit, what):
        self._on_picture(what)
        if side not in ('left', 'right'):
            raise ValueError(f"side is 'left' or 'right', got {side!r}")
        found = [(self._number(k) if isinstance(k, numbers.Real) else str(k),
                  *([float(v)] * 2 if np.ndim(v) == 0 else sorted(map(float, v)))) for k, v in at.items()]
        if any(len(v) != 3 or not all(map(math.isfinite, v[1:])) for v in found):
            raise ValueError('Each band lies at one height, or between two as (top, bottom), in the pixels of the '
                             'picture')
        _, tall = self._pictured()['pic'].size
        if out := [v for v in found if v[1] < 0 or v[2] > tall]:
            raise ValueError(f'The band {out[0][0]!r} lies at {out[0][1]:g}, outside the picture, whose pixels go from '
                             f'0 at the top to {tall:g}')
        self._add('rungs', 5, at = found, side = side, size = size, rgb = self.pal.color(color), unit = unit)
        return self

    def arrow(self, x0, y0, x1, y1, color = 'muted', lw = 1.0, alpha = 1.0, gid = None, z = 2, head = None,
              shrink = (0.0, 0.0), bend = 0.0, name = None, both = False):
        """An arrow between two data points, with a head at its end or, with `both`, at either end, as of a distance;
        `gid` names it in SVG output, for hover text. `head` is the head's length in points, or 0 for a plain leader
        line, `shrink` how many points it stays short of its start and its end, as beside a marker or a label, and
        `bend` turns it into an arc whose middle stands that share of its length to its left. `name` is what it stands
        for, such as a reaction, which an interactive SVG shows under the mouse, lighting every arrow of that name."""
        self._add('arrow', z, x0 = float(self._at(x0, 'x')), y0 = float(self._at(y0, 'y')),
                  x1 = float(self._at(x1, 'x')), y1 = float(self._at(y1, 'y')),
                  rgb = self.pal.color(color), lw = lw, alpha = alpha, gid = gid, head = head,
                  shrink = tuple(float(v) for v in shrink), bend = float(bend), name = name, both = bool(both),
                  plain = color in ('ink', 'muted'))
        return self

    def axline(self, xy, slope = None, xy2 = None, color = 'muted', lw = 0.8, dash = (1, 3), label = None, z = 1):
        """A straight line through a data point at a slope, per day along an axis of dates, or through a second point,
        across the whole axes, such as the diagonal of observed against predicted values; it leaves the limits to the
        data."""
        if (slope is None) == (xy2 is None):
            raise ValueError('axline takes a slope or a second point, and only one of them')
        x1, y1 = float(self._at(xy[0], 'x')), float(self._at(xy[1], 'y'))
        x2, y2 = (x1 + 1.0, y1 + slope) if xy2 is None else (self._at(xy2[0], 'x'), self._at(xy2[1], 'y'))
        self._add('aline', z, x0 = x1, y0 = y1, x1 = float(x2), y1 = float(y2),
                  rgb = self.pal.color(color), lw = lw, dash = dash)
        self._labeled(label, self.pal.color(color), 'line', dash)
        return self

    def rectangle(self, x, y, width, height, color = 'faint', edge = None, radius = 0.0, alpha = 1.0, z = 1,
                  axes_fraction = False):
        """A rectangle from its lower left corner, in data units or with axes_fraction = True in fractions of the
        axes, such as a box in a schematic or a card behind text. `edge` is (color, width), `radius` rounds its corners
        by that many points, and color = 'none' leaves only the edge."""
        self._add('rect', z, x = float(x) if axes_fraction else float(self._at(x, 'x')),
                  y = float(y) if axes_fraction else float(self._at(y, 'y')), w = float(_spans(width)),
                  h = float(_spans(height)), rgb = self.pal.color(color),
                  edge = None if edge is None else (self.pal.color(edge[0]), edge[1]),
                  radius = float(radius), alpha = alpha, frac = axes_fraction)
        return self

    def axhline(self, y = 0.0, color = 'muted', lw = 0.8, dash = (1, 3), label = None, z = 1):
        """A line across the axes at a y value, such as a threshold; dash = None draws it solid."""
        self._add('hline', z, v = float(self._at(y, 'y')), rgb = self.pal.color(color), lw = lw, dash = dash)
        self._labeled(label, self.pal.color(color), 'line', dash, source = [self.artists[-1]])
        return self

    def axvline(self, x = 0.0, color = 'muted', lw = 0.8, dash = (1, 3), label = None, z = 1):
        """A line up the axes at an x value, as axhline draws one across."""
        self._add('vline', z, v = float(self._at(x, 'x')), rgb = self.pal.color(color), lw = lw, dash = dash)
        self._labeled(label, self.pal.color(color), 'line', dash, source = [self.artists[-1]])
        return self

    def heatmap(self, data, xticklabels = None, yticklabels = None, cmap = 'diverging', vmin = None, vmax = None,
                center = 0.0, labels_right = True, show_all = False, colorbar = False, colorbar_label = '',
                annot = False, fmt = '.2f', annot_size = None, names = None, highlight = None, boxed = None):
        """A matrix of cells, first row at the top, where NaN is left empty. Labels are given per column and row, or
        come with a DataFrame that names them, True numbers them, and False leaves them out. `cmap` is diverging,
        sequential, or sequential_r, which puts the darkest color at the lowest value. `vmin` and `vmax` are the scale's
        ends; a diverging one runs equally far to both sides of `center`, as far as the farther of them. Too many labels
        are thinned unless show_all, which can also be a pair for the x and y axes; the page grows for those that must
        all show. `annot` writes each cell's value into it, formatted by `fmt`, a format spec or a function of the
        value, in whichever of ink or white reads over the cell, or what a table of the data's shape holds, its
        numbers formatted alike and its texts as they are, such as vc.stars of the p-values. `boxed`, a table of that
        shape too, outlines the cells where it is true, such as those a study set out to test. `names` holds the rows'
        and the columns' labels as a pair, by default the tick labels, which draws nothing but tells a viewer such as
        slate what the cell under the mouse is. `highlight` keeps the rows and columns it names, by those names, in full
        shade, and the other cells recede (see Axes.highlight)."""
        _check_cmap(cmap)
        m = _floats(data).reshape(np.shape(data))
        if m.ndim != 2 or not m.size:
            raise ValueError(f'A heatmap needs rows and columns of at least one cell, got an array of shape {m.shape}')
        # As seaborn takes them: True numbers the rows or columns, False leaves them unlabeled, and a table brings its
        # own, unless those only count
        own = [None if names is not None or type(v).__name__ == 'RangeIndex' else list(v) for v in (
            data.columns, data.index)] if hasattr(data, 'columns') else [None, None]
        xticklabels, yticklabels = [list(range(n)) if v is True else None if v is False else given if v is None else v
                                    for v, n, given in zip((xticklabels, yticklabels), m.shape[::-1], own)]
        rows, columns = (yticklabels, xticklabels) if names is None else names
        for given, n, what in ((rows, m.shape[0], 'row'), (columns, m.shape[1], 'column')):
            if names is not None and given is not None and len(given) != n:
                raise ValueError(f'names has to hold one label per {what}, got {len(given)} for {n} {what}s')
        self.show_all = show_all if isinstance(show_all, tuple) else (show_all, show_all)
        known = m[np.isfinite(m)]
        if cmap == 'diverging':
            # An end at the center says nothing of how far the scale runs, which the values then do
            d = max(abs(v - center) for v in (vmin, vmax, center) if v is not None) or np.max(np.abs(known - center),
                                                                                              initial = 0.0)
            d = float(d) if d else 1.0
            t = 0.5 + (m - center) / (2 * d)
            lo, hi = center - d, center + d
        else:
            lo = vmin if vmin is not None else known.min() if known.size else 0.0
            hi = vmax if vmax is not None else known.max() if known.size else 1.0
            t = (m - lo) / (hi - lo if hi > lo else 1.0)
        self._scale = dict(cmap = cmap, lo = float(lo), hi = float(hi), dated = False)
        rgb = getattr(self.pal, cmap)(t)
        self._add('heat', 2, m = m, rgb = rgb, rows = None if rows is None else [str(v) for v in rows],
                  columns = None if columns is None else [str(v) for v in columns], focus = _keyset(highlight))
        if boxed is not None:
            if np.shape(boxed) != m.shape:
                raise ValueError(f'boxed marks the cells of a table of shape {m.shape}, got shape {np.shape(boxed)}')
            # A missing mark is none
            on = np.array([[not _missing(v) and bool(v) for v in row] for row in np.asarray(boxed, dtype = object)])
            self._add('boxes', 3, cells = np.argwhere(on & np.isfinite(m)), rows = m.shape[0],
                      rgb = self.pal.color('ink'))
        said = m if isinstance(annot, (bool, np.bool_)) or annot is None else np.asarray(annot, dtype = object)
        if said.shape != m.shape:
            raise ValueError(f'annot writes into the cells of a table of shape {m.shape}, got shape {said.shape}')
        if said is not m or annot:
            whole = not callable(fmt) and fmt.endswith('d')
            for r, j in np.argwhere(np.isfinite(m)):
                v = said[r, j]
                if _missing(v) or v == '':
                    continue
                if not isinstance(v, str):
                    v = int(v) if whole and v == int(v) else v
                    v = fmt(v) if callable(fmt) else format(v, fmt)
                self.annotate(v, (j + 0.5, m.shape[0] - r - 0.5), size = annot_size or 8.0 * self.pal.spacing,
                              halo = 0.0, color = self.pal.text_on(rgb[r, j]), ha = 'center', clip = True)
                self.artists[-1]['cell'] = r, j
        self.set_xlim(0, m.shape[1])
        self.set_ylim(0, m.shape[0])
        # An empty list of labels means none, as None does
        named = xticklabels is not None and len(xticklabels) > 0
        turned = 90.0 if named and max(len(str(v)) for v in xticklabels) > 2 else 0.0
        self.set_xticks(list(np.arange(m.shape[1]) + 0.5), xticklabels, turned) if named else self.set_xticks([])
        if yticklabels is not None and len(yticklabels) > 0:
            self.set_yticks(list(np.arange(m.shape[0]) + 0.5), [str(v) for v in yticklabels][::-1])
        else:
            self.set_yticks([])
        self._yright = labels_right
        self._hidden |= {'spines', 'grid', 'ticks'}
        self.grid_on = False
        if colorbar:
            self.colorbar(colorbar_label)
        return self

    def colorbar(self, label = '', loc = 'right', source = None, integer = False):
        """Show the color scale of this axes, or of `source`: to its right, or filling it with loc = 'fill'. `integer`
        keeps whole numbers only on its ticks, for counts."""
        if loc not in ('right', 'fill'):
            raise ValueError(f"A colorbar's place has to be right or fill, got {loc!r}")
        self._cbar = dict(label = label, loc = loc, source = source or self, integer = integer)
        return self

    def ridgeline(self, x, curves, labels = None, overlap = 2.05):
        """Distributions stacked with overlap, from the back (first) to the front (last)."""
        x = self._at(x, 'x')
        heights = [np.nan_to_num(_floats(y), posinf = 0.0, neginf = 0.0) for y in curves]
        for y in heights:
            _check_lengths(x, y)
        # A curve of zeros stays flat
        curves = [y / (y.max(initial = 0.0) or 1.0) for y in heights]
        n = len(curves)
        if labels is not None and len(labels) != n:
            raise ValueError(f'ridgeline needs one label per curve, got {n} curves and {len(labels)} labels')
        self._add('ridges', 5, x = x, curves = curves, overlap = overlap, labels = labels)
        self.set_ylim(-0.1, n + overlap - 0.9)
        # Curves without points leave x to the rest of the axes
        if x.size:
            self.set_xlim(float(x.min()), float(x.max()))
        self._yticks = []
        self._hidden.add('left')
        self.grid_on = False
        if labels is not None:
            self._ridge_labels = [str(v) for v in labels]
        return self

    def dendrogram(self, icoord, dcoord, orientation = 'top', n = None, labels = None, scale = False, colors = None,
                   show_all = False):
        """Link lines as scipy gives them; heights run away from the matrix that sits on the given side. `labels` name
        the leaves, which too many of are thinned unless show_all, `scale` keeps ticks on the height axis, and `colors`
        gives each link its own color, to mark clusters."""
        if orientation not in ('top', 'left'):
            raise ValueError(f"A dendrogram's orientation has to be 'top' or 'left', got {orientation!r}")
        self._add('dendro', 3, ic = icoord, dc = dcoord, orient = orientation,
                  rgb = None if colors is None else [self.pal.color(k) for k in colors])
        self.show_all = (show_all, show_all)
        depth = max(max(d) for d in dcoord) or 1.0
        span = (0, n if n is not None else max(max(i) for i in icoord) / 10 + 0.5)
        if orientation == 'left':
            self.set_xlim(depth, 0)
            self.set_ylim(*span)
        else:
            self.set_ylim(0, depth)
            self.set_xlim(*span)
        self._hidden |= {'spines', 'grid', 'ticks'}
        self._xticks, self._yticks = [], []
        self.grid_on = False
        if labels is not None:
            spots = list(np.arange(len(labels)) + 0.5)
            self.set_yticks(spots, labels) if orientation == 'left' else self.set_xticks(spots, labels)
            self._yright = orientation == 'left'
        if scale and orientation == 'left':
            self._xticks = None
        elif scale:
            self._yticks = None
        return self

    def text(self, x, y, s, size = None, color = 'ink', bold = None, ha = 'left', va = 'center', rotation = 0.0,
             halo = 0.0, z = 20, axes_fraction = False, linespacing = 1.25, width = None):
        """Text at a data position, or at a fraction of the axes with axes_fraction = True; several lines are
        `linespacing` sizes apart. `width`, in points, breaks it at its words into lines no wider, about as long as each
        other."""
        _check_place(ha, va)
        _check_type(size, rotation)
        self._add('text', z, x = float(x) if axes_fraction else float(self._at(x, 'x')),
                  y = float(y) if axes_fraction else float(self._at(y, 'y')), s = str(s), size = size,
                  rgb = self.pal.color(color), bold = bold, ha = ha, va = va, rotation = rotation, halo = halo,
                  dx = 0.0, dy = 0.0, frac = axes_fraction, tag = False, clip = False, spread = False,
                  linespacing = linespacing, placed = True, glyph = None, plain = color in ('ink', 'muted'),
                  wide = _check_length('width', width))
        return self

    def annotate(self, s, xy, offset = (0.0, 0.0), size = None, color = 'ink', bold = None, ha = 'left', va = 'center',
                 rotation = 0.0, halo = None, z = 20, svg_label = False, clip = True, spread = False,
                 linespacing = 1.25, glyph = None, y_fraction = False, vertical = False, pin = False, name = None,
                 width = None):
        """Text next to a data point, offset in points, with a halo of the page's color that keeps it readable over the
        marks. With svg_label = True, SVG output writes it the way matplotlib writes text, so that glycowork's
        annotate_figure can replace it with a glycan drawing. As in matplotlib, it shows only while its point is within
        the limits, which a zoom or limits set by hand can leave behind, and with clip = False wherever its point lies.
        Labels with spread = True on one side of their points, such as names at the ends of lines, move apart vertically
        as little as it takes for none to overlap, within the axes' height, each joined to its point by a hairline where
        it had to move, while with spread = 'free' each goes to the free spot nearest its point on any side of it, clear
        of the other labels and, as far as it can, of the marks, as drawings spread in either case do. Without a size it
        takes 8.6 points, and its halo 2.6, both scaled by the palette's spacing; on a picture it takes the shade of its
        color that shows there, and a halo only where the picture is light under one part of it and dark under another.
        `glyph` draws the label instead, such as 'glycan' for its SNFG drawing (see tick_params), its root symbol level
        with the point, its box's edge there with va 'top' or 'bottom', over a die-cut halo of the page's color, or
        white as a sticker on a dark page. `y_fraction` reads y as a share of the axes' height, as in plot and image,
        which keeps a label, such as a fragment's drawing over its peak, in its band through zooming; such a label takes
        no part in the limits and shows while its x is within them. vertical = True draws a glyph's vertical drawing, a
        glycan's reducing end lowest, narrow where drawings stand side by side, as under bars. pin = True keeps the
        label exactly where its offset puts it, as a figure editor leaves a label someone dragged: on that side of its
        point whatever room there is, and joined to the point by a hairline once it stands apart. A highlight or an
        interactive SVG links the label to the point, stick, or other mark whose name it reads as; `name` gives that
        name, or several, where it reads otherwise, as a drawing does or a part of a label. `width`, in points, breaks
        a label at its words into lines no wider, about as long as each other."""
        if spread not in (True, False, 'free'):
            raise ValueError(f"spread has to be True, False, or 'free', got {spread!r}")
        free = spread == 'free' and not glyph
        if free:
            ha, va, offset, rotation = 'left', 'center', (0.0, 0.0), 0.0
        if spread and y_fraction:
            raise ValueError('A label spread among the points needs its point in data, not y_fraction')
        _check_place(ha, va)
        _check_type(size, rotation)
        k = self.pal.spacing
        self._add('text', z, x = float(self._at(xy[0], 'x')), y = float(xy[1]) if y_fraction else
                  float(self._at(xy[1], 'y')), s = str(s), size = 8.6 * k if size is None else size,
                  rgb = self.pal.color(color), bold = bold, ha = ha, va = va, rotation = rotation,
                  halo = (0.0 if self._pictured() else 2.6 * k) if halo is None else halo, dx = offset[0],
                  dy = offset[1], frac = False,
                  tag = svg_label, clip = clip, spread = bool(spread) if glyph else spread is True,
                  free = free, linespacing = linespacing,
                  glyph = text.check_glyphs(glyph), grow = size is None, yfrac = bool(y_fraction),
                  vertical = bool(vertical), pin = bool(pin), names = _names(name),
                  plain = color in ('ink', 'muted'), wide = _check_length('width', width))
        return self

    def _anchor(self, a):
        """Where a text artist's point lies on the page: in data, in fractions of the axes, or with y_fraction at its x
        in data and a share of the axes' height."""
        x0, y0, w, h = self.rect
        if a['frac']:
            return x0 + a['x'] * w, y0 + a['y'] * h
        return tuple(float(v) for v in self._onto(a['x'], a['y'], a.get('yfrac')))

    def bracket(self, x0, x1, text = '', color = None, lw = None, size = None, tip = None, z = 6):
        """A bracket from the group at x0 to the one at x1 with text above it, such as 'p = 0.003' or stars, or a
        p-value given as a number, which it writes as 'p = 0.003', or with a power of ten below 0.001. It sits above the
        data from x0 to x1, and brackets that would meet stack, the narrower lower, while the y limits grow to hold them
        all, unless set by hand. Positions are numbers, categories, a group's label, or (category, hue level) for a
        group of a box, strip, or violin plot with hue. Line and type follow the
        palette's whiskers and text; `tip` is how far its ends reach down, in points."""
        pal = self.pal
        ends = []
        for v in (x0, x1):
            if isinstance(v, tuple) and tuple(map(str, v)) not in self._dodged:
                raise ValueError(f'A bracket names a group of hue by (category, level), and {v!r} is not one of x')
            try:
                ends.append(float(self._at(v, 'x')))
            except ValueError as err:
                raise ValueError(f'A bracket runs from one group to another, and {err}') from None
        if not math.isfinite(ends[0] + ends[1]) or ends[0] == ends[1]:
            raise ValueError(f'A bracket runs between two different finite positions, got {x0!r} and {x1!r}')
        if isinstance(text, numbers.Real) and not isinstance(text, bool):
            p = float(text)
            text = 'p = ' + _minus(pal, ['%.2g' % p if p >= 1e-3 or p <= 0 else fmt(p, True, 2)])[0]
        self._add('bracket', z, x0 = min(ends), x1 = max(ends), s = str(text),
                  rgb = pal.color(color or pal.spine_color or pal.ink),
                  lw = max(pal.line_width * 0.5, 0.9) if lw is None else lw,
                  size = pal.tick_size if size is None else size, tip = 4.0 * pal.spacing if tip is None else tip,
                  bold = pal.text_bold, clip = False)
        return self

    # --- settings ---
    def set_xlabel(self, s, size = None, pad = None):
        """The x axis's name, at `size` points or the palette's size for axis names, `pad` points below the tick labels
        if given, as matplotlib's labelpad. An inner panel of axes sharing x keeps it hidden, as matplotlib does."""
        self.xlabel, self._label_size['x'], self._label_pad['x'] = '' if self._outer['x'] else s, size, pad
        return self

    def set_ylabel(self, s, size = None, pad = None):
        """The y axis's name, at `size` points or the palette's size for axis names, `pad` points beside the tick labels
        if given, as matplotlib's labelpad. An inner panel of axes sharing y keeps it hidden, as matplotlib does."""
        self.ylabel, self._label_size['y'], self._label_pad['y'] = '' if self._outer['y'] else s, size, pad
        return self

    def set_title(self, s, size = None, pad = None, glyph = None):
        """The axes' title; without a size it takes 15 points, less where it would not fit, and axes that share an axis
        take one size for theirs. `pad` is the points from the axes to its baseline, eight scaled by the palette's
        spacing unless given. `glyph` draws the title instead, such as 'glycan' for its SNFG drawing (see tick_params),
        and one that names no such drawing stays text."""
        text.check_glyphs(glyph)
        self.title_text, self._title_fixed, self._title_pad, self._title_raw = s, size, pad, s
        self._title_maker = glyph
        return self

    def set_xlim(self, lo, hi = None):
        """The x limits, numbers or dates, as two values or a pair; None for an end keeps it automatic, as for an axis
        that starts at zero and leaves its top to the data and to what brackets need above them. Axes sharing x share
        them."""
        lo, hi = lo if hi is None and isinstance(lo, (tuple, list, np.ndarray)) else (lo, hi)
        limits = _check_limits(*(None if v is None else float(self._at(v, 'x')) for v in (lo, hi)))
        # On an axis turned around already, limits as get_xlim gives them, high to low, keep it turned
        if limits and any(ax._xinv or ax._pictured() for ax in self._share['x']) and None not in limits:
            limits = tuple(sorted(limits))
        for ax in self._share['x']:
            ax._xlim = limits
        return self

    def set_ylim(self, lo, hi = None):
        """The y limits, as set_xlim takes them."""
        lo, hi = lo if hi is None and isinstance(lo, (tuple, list, np.ndarray)) else (lo, hi)
        limits = _check_limits(*(None if v is None else float(self._at(v, 'y')) for v in (lo, hi)))
        if limits and any(ax._yinv or ax._pictured() for ax in self._share['y']) and None not in limits:
            limits = tuple(sorted(limits))
        for ax in self._share['y']:
            ax._ylim = limits
        return self

    def set_xticks(self, ticks = None, labels = None, rotation = 0.0, fmt = None, emphasis = None):
        """Ticks at these positions, numbers or dates, or automatic ones with ticks = None, with these labels or their
        values, whose labels turn by `rotation` degrees. `fmt` writes the values, as a format string such as '{:.0%}'
        or a function of the value, which on an axis of dates is a datetime, as in '{:%b %Y}'. `emphasis` maps labels to
        a color they are set in, bold, such as the method a figure is about."""
        _check_fmt(fmt)
        self._xticks, self._xtl, self._xemph = self._marked('x', ticks, labels, emphasis)
        self._xrot, self._xfmt = rotation, fmt
        return self

    def set_yticks(self, ticks = None, labels = None, fmt = None, emphasis = None):
        """Ticks at these positions, numbers or dates, or automatic ones with ticks = None, with these labels or their
        values. `fmt` writes the values, as in set_xticks. `emphasis` maps labels to a color they are set in, bold."""
        _check_fmt(fmt)
        self._yticks, self._ytl, self._yemph = self._marked('y', ticks, labels, emphasis)
        self._yfmt = fmt
        return self

    def set_tick_size(self, size):
        """The size of the tick labels in points, which otherwise the palette decides."""
        self._tick_size = size
        return self

    def tick_params(self, axis = 'both', length = None, labelsize = None, pad = None, labels = None, top = None,
                    fit = None, glyphs = None, labelrotation = None):
        """Ticks of the x axis, the y axis, or both, as in matplotlib: their `length` and the `pad` between them and
        their labels in points, the labels' size, and labels = False to leave the labels out, as beside a panel
        that shares them, or labels = True to show them on an inner panel that would leave them to it. top = True writes
        the x labels above the axes, as over a table of scores, where a positive `labelrotation` turns them up and to
        the right. fit = False keeps every label as set, level or turned as asked, where viscose would otherwise turn
        or thin labels that crowd. `glyphs` draws the labels instead, where it
        can: 'glycan' as glycowork's SNFG drawings, or a name given to register_glyphs, or a function of (label,
        vertical) returning SVG; glyphs = False turns it off. A glyph's root, such as a glycan's reducing end, sits
        at its tick, its symbols as tall as the labels' type, shrinking to fit between ticks, while x labels that still
        crowd run up the page, as text would turn. `labelrotation` turns the x labels by that many degrees, as
        set_xticks' rotation does, keeping the ticks and labels as they are. What is not given stays as it was."""
        if axis not in ('x', 'y', 'both'):
            raise ValueError(f"tick_params takes axis = 'x', 'y', or 'both', got {axis!r}")
        if top is not None and axis != 'x' or labelrotation is not None and axis == 'y':
            raise ValueError(f"Only the x labels can {'go on top' if top is not None else 'turn'}, with axis = 'x'")
        if labelrotation is not None:
            self._xrot = float(labelrotation)
        for name in ('x', 'y') if axis == 'both' else (axis, ):
            given = dict(length = length, labelsize = labelsize, pad = pad, labels = labels, top = top, fit = fit,
                         glyphs = text.check_glyphs(glyphs))
            self._tick_opts[name].update({k: v for k, v in given.items() if v is not None})
        return self

    def set_spines(self, left = None, bottom = None):
        """Show or hide the left and the bottom axis line, with their ticks; None keeps the palette's choice."""
        self._spine_set.update({k: bool(v) for k, v in (('left', left), ('bottom', bottom)) if v is not None})
        return self

    def _check_led(self):
        """Raise where an inset that enlarges a part of its axes is asked for a scale or a direction of its own."""
        if self._inset and self._inset[1]:
            raise ValueError('An inset that enlarges a part of its axes has their scales and directions, set there')

    def _check_scaled(self, s):
        """A picture or a diagram holds no values, which another scale would bend."""
        if s != 'linear' and any(a['kind'] in DIAGRAMS for a in self.artists):
            raise ValueError(f'A {"picture" if self._pictured() else "diagram"} holds no values for a {s} scale')

    def set_xscale(self, s, functions = None, width = None):
        """'linear', 'log', 'sqrt' (signed, so zero and below keep their place), 'asinh', or 'function' with
        functions = (forward, inverse), two maps over arrays from data to even spacing along the axis and back. 'asinh'
        runs evenly within `width` of zero, 1 by default, and as a log scale beyond it on both sides, for values over
        many decades with zeros and negatives among them, such as a flow cytometer's. Axes sharing x share it."""
        self._check_led()
        if self._polar and s != 'linear':
            raise ValueError('Polar axes take x on a linear scale; set_yscale sets that of the distance to the middle')
        warp = _warp(s, functions, width)
        self._check_scaled(s)
        for ax in self._share['x']:
            ax._xwarp, ax._xscale = warp, s
        return self

    def set_polar(self, period = 2.0 * math.pi, top = 0.0, clockwise = True, straight = None):
        """Bend x around a circle, on which what repeats closes, such as the hours of a day or a compass's directions,
        with y running outward from its middle: `period` is one turn in x's own units, as 24 for hours or 360 for
        degrees, `top` the x at the top, and x runs `clockwise` from there. Categories share the turn evenly, whatever
        the period. Points, lines, bands, bars, histograms, density curves, stems, sticks, error bars, arrows, guides,
        and text lie on such axes, so that hist draws a rose diagram and axvspan(12, 24) shades the night. A line goes
        around with x from one point to the next, and straight across from one category to the next, between which there
        is nothing, as on a radar chart; `straight` set to True or False decides it for either. Limits and ticks of y,
        labels, and a scale are set as on straight axes."""
        if not isinstance(period, numbers.Real) or not 0 < period < math.inf or not math.isfinite(top):
            raise ValueError(f'One turn of polar axes is a number above zero, in units of x, got {period!r}')
        if self._xscale != 'linear' or any(ax._inset and ax._inset[1] and self in (ax, ax._inset[0])
                                           for ax in self.figure.axes):
            raise ValueError('Polar axes take x on a linear scale, and no inset that enlarges a part of them')
        for a in self.artists:
            _check_bends(a)
        self._polar, self._aspect = (float(period), float(top), bool(clockwise), straight), None
        # Rings and spokes are all that a circle is read by
        self.grid_on = True
        return self

    def set_aspect(self, aspect = 'equal'):
        """How long one unit of y is on the page beside one of x, as in matplotlib: 'equal' where both count the same,
        such as rates, components, or places on a map, a number for that many times as long, or 'auto' for a plot that
        fills its room, as it does without it. On a log axis the unit is a power of ten. The plot takes the largest
        area of that shape from the top left of its room, and rows that hold only such plots and pictures make the page
        as tall as they need, which for plots is at most as much as the page is wide or tall already."""
        if aspect not in ('equal', 'auto') and not (isinstance(aspect, numbers.Real) and 0 < aspect < math.inf):
            raise ValueError(f"aspect has to be 'equal', 'auto', or a number above zero, got {aspect!r}")
        if self._polar or self._pictured():
            raise ValueError('Polar axes are round already' if self._polar else "A picture's pixels are square already")
        self._aspect = {'equal': 1.0, 'auto': None}[aspect] if isinstance(aspect, str) else float(aspect)
        return self

    def _shape(self):
        """How long a unit of y is beside one of x where the axes keep their proportions, as those of a picture and an
        enlarged part of such a plot do too, else None."""
        if self._pictured():
            return 1.0
        return self._aspect or (self._inset[0]._aspect if self._inset and self._inset[1] else None)

    def inset(self, xlim = None, ylim = None, rect = None, size = (0.42, 0.42), zoom = None, at = None, scale = None):
        """Axes within these, returned to plot on or, with `xlim` or `ylim`, an enlarged part of these: their marks as
        they stand whenever the page is drawn, between those limits, with y fitted to what shows there unless `ylim`
        says otherwise, and a tint that leads from that part to the inset. `rect` places its plot area as (left, bottom,
        width, height) in fractions of these axes; without it, an inset of that `size`, its tick labels included, goes
        where the fewest marks lie. `zoom` = True enlarges without limits, to set them on the inset. `at` names a step
        of a schematic that holds a plot, and the inset is that plot, whose type and marks are smaller, by `scale` if
        not as the schematic itself is drawn. It takes every method of axes, so that annotate names what it shows."""
        zoom = xlim is not None or ylim is not None if zoom is None else bool(zoom)
        if self._inset or zoom and self._polar:
            raise ValueError('An inset takes no inset of its own' if self._inset else
                             'An inset enlarges a part of straight axes, not of polar ones')
        if at is not None:
            rooms = {k for a in self.artists if a['kind'] == 'steps' for k in a['flow']['rooms']}
            if at not in rooms or zoom or rect is not None:
                raise ValueError(f'No step {at!r} of a schematic on these axes holds a plot, as its plots = [{at!r}] '
                                 f'makes room for' if at not in rooms else 'An inset at a step fills the room there')
            if any(ax._inset and ax._inset[0] is self and at in ax._inset[2:] for ax in self.figure.axes):
                raise ValueError(f'The step {at!r} holds a plot already')
            fitted, fixed = (self._flow_scaled(), False) if scale is None else (float(scale), True)
        elif scale is not None:
            raise ValueError('scale is for the plot in a step of a schematic, which at names')
        given = size if rect is None else rect
        if np.shape(given) != ((2, ) if rect is None else (4, )) or not np.isfinite(given).all() or not (
                min(given[-2:]) > 0):
            raise ValueError('An inset takes rect = (left, bottom, width, height) or size = (width, height) in '
                             f'fractions of its axes, with a width and a height above zero, got {given!r}')
        ax = type(self)(self.figure, self.figure.pal)
        ax._fixed = (*((None, None) if rect is None else ()), *map(float, given), 'inset')
        ax._set_in(self, zoom, *(() if at is None else (at, fitted, fixed)))
        if zoom:
            # What it shows stands at the places of these axes, categories included
            ax._cats = self._cats
        self.figure.axes.append(ax)
        try:
            if xlim is not None:
                ax.set_xlim(*xlim)
            if ylim is not None:
                ax.set_ylim(*ylim)
        except Exception:
            self.figure.axes.remove(ax)
            raise
        return ax

    def _set_in(self, parent, zoom, *at):
        """Make these an inset of `parent`. In a step of a schematic, `at` is its name, the scale of type and marks
        there, and whether that was given rather than the schematic's own."""
        self._inset = (parent, zoom, *at)
        self.pal = self._sized(self.pal)

    def _sized(self, pal):
        """The page's palette as these axes take it: in a step of a schematic, with its type and marks made smaller, as
        far as a medium takes the type."""
        if not self._inset or not self._inset[2:]:
            return pal
        least = self.figure._type_range()[1] or 0.0
        if self._small[0] is not pal or self._small[1] != least:
            sized = {k: v * self._inset[3] * getattr(pal, k) for k, v in STEP_PLOT.items()}
            sized.update({k: max(sized[k], least) for k in ('tick_size', 'label_size')})
            self._small = pal, least, replace(pal, **sized)
        return self._small[2]

    def set_yscale(self, s, functions = None, width = None):
        """'linear', 'log', 'sqrt' (signed, so zero and below keep their place), 'asinh', which runs evenly within
        `width` of zero and as a log scale beyond it (see set_xscale), or 'function' with functions = (forward,
        inverse), two maps over arrays from data to even spacing along the axis and back. Axes sharing y share it."""
        self._check_led()
        warp = _warp(s, functions, width)
        self._check_scaled(s)
        for ax in self._share['y']:
            ax._ywarp, ax._yscale = warp, s
        return self

    def set(self, **settings):
        """Several settings at once, as in matplotlib: xlabel, ylabel, title, xlim, ylim, xscale, yscale, tick_size."""
        for name, value in settings.items():
            method = getattr(self, 'set_' + name)
            method(*value) if name in ('xlim', 'ylim') else method(value)
        return self

    def invert_xaxis(self):
        """The x axis from right to left; calling it again changes nothing."""
        self._check_led()
        self._xinv = True
        return self

    def invert_yaxis(self):
        """The y axis from top to bottom, as heatmaps and groups that lie across the page have it already, their first
        on top; calling it again changes nothing."""
        self._check_led()
        self._yinv = True
        return self

    def margins(self, x = 0.05, y = None):
        """Space around the data, as a share of its range, of all axes that share an axis with these."""
        for ax in self._share['x']:
            ax._xmargin = x
        for ax in self._share['y']:
            ax._ymargin = x if y is None else y
        return self

    def grid(self, on = True):
        """Grid lines behind the marks, on or off, whatever the palette's own choice."""
        self.grid_on = on
        return self

    def legend(self, loc = 'direct', glyphs = None, nudge = None, rest = 'below', of = None, entries = None,
               columns = None, width = None, size = None, ha = None, emphasis = None, unit = 'mm'):
        """Name what the plot shows. By default directly, each label in its series' color beside what it names: at a
        line's or a band's right end, moving apart as little as it takes, with a hairline to each one that moved; at
        the middle of a group of points, wherever the groups hold together, on the free spot nearest it; over a
        histogram's highest bar; at the right of stacked bars; and along reference lines. With 'title', a title that
        names the series is their legend: in 'High dose outlasts low dose', over the axes, its panel, or the figure,
        or in the line under it, each name takes its series' color, and only series that no title names are labeled
        directly. Whatever has no such place goes into a legend below the axes, or right of them with rest = 'right',
        as scatter's legend has it. A place, below, right of, or above the axes, or inside at upper left, upper right,
        lower left, or lower right, puts everything into one legend there, and so does a place on the page, (x, y) in
        millimeters from its top left, or with unit = 'fraction' in figure fractions from its lower left, where the
        legend's top lies, and its left end, its middle, or its right end, as `ha` says. `glyphs` draws the entries'
        names as glyphs where it can, such as 'glycan' (see tick_params), in a legend. `nudge` moves labels that name
        series directly from where they are placed, as {label: (right, up)} in points, as a figure editor does with one
        dragged. `of` is a list of axes that this one legend stands for: it names each of their series once, and they
        show no legend of their own, as Figure.legend sets it for a whole page.

        `entries` says what a legend with a place names, and in which order: series by their labels, as in
        ['Treated', 'Control'], or names with a color each, as in {'Exact': 'b3', 'Missed': 'muted'}, for what was
        colored by hand; (color, marker) shows a point, (color, dash) a line, a color alone a swatch, None the series
        of that label as drawn, and 'heading' a heading over the names after it, as in {'Tissue': 'heading', 'Healthy':
        None, 'Tumor': None}. Entries run in rows that end at the plots' right, at the page's for a legend
        placed on it, or at `width` in `unit`, or in so many `columns` that line up. `size` sets the names, and all else
        in proportion. `emphasis` sets names in bold, in their entry's color for a list of them, or in the colors of a
        dict, as in set_xticks."""
        # As the `legend` of a plot method that only says yes
        loc = 'right' if loc is True else loc
        # Any other name would quietly land at the lower left
        placed = not isinstance(loc, str) and np.shape(loc) == (2, )
        if placed:
            loc = float(loc[0]), float(loc[1])
        elif loc not in LEGEND_SPOTS:
            raise ValueError(f"A legend's place has to be one of {', '.join(LEGEND_SPOTS)}, or (x, y) on the page, got "
                             f'{loc!r}')
        if rest not in ('below', 'right'):
            raise ValueError(f"What a legend cannot name directly goes 'below' or 'right', got {rest!r}")
        if of is not None and not placed and loc not in LEGEND_SIDES:
            raise ValueError("A legend of several axes goes 'right', 'below', 'above', or to (x, y) on the page, got "
                             f'{loc!r}')
        if of is not None and not all(ax in self.figure.axes for ax in of):
            raise ValueError("A legend's `of` lists axes of its figure")
        if entries is not None and loc in ('direct', 'title'):
            raise ValueError("`entries` fill a legend with a place, such as 'above'; labels beside the series name "
                             'what is drawn there')
        if columns is not None and (not isinstance(columns, (int, np.integer)) or columns < 1):
            raise ValueError(f'columns has to be a whole number over zero, got {columns!r}')
        if ha is not None:
            _check_place(ha, 'center')
        given = None if entries is None else []
        for name, v in (() if given is None else entries.items() if isinstance(entries, dict) else
                        [(v, None) for v in ([entries] if isinstance(entries, str) else entries)]):
            if isinstance(v, str) and v == 'heading':
                given.append((str(name), None, 'header', 'o', 0.0))
                continue
            color, shape = v if isinstance(v, (tuple, list)) and len(v) == 2 else (v, None)
            kind = ('patch' if shape is None else 'point' if isinstance(shape, str) and shape in marks.MARKERS else
                    'line')
            given.append((str(name), None if color is None else self.pal.color(color), kind,
                          _dashed(shape) if kind == 'line' else shape or 'o', None))
        bold = emphasis if isinstance(emphasis, dict) else dict.fromkeys([emphasis] if isinstance(emphasis, str) else
                                                                         emphasis or ())
        for ax in of or ():
            # A later legend of these axes takes the place of an earlier one
            ax._served = [ax]
        for ax in self.figure.axes if of is not None else ():
            ax._served = [v for v in ax._served if v is ax or v not in of]
        self._served = [self] if of is None else [ax for ax in self.figure.axes if ax is self or ax in of]
        self._legend_opts, self._legend_glyphs = loc, text.check_glyphs(glyphs)
        self._legend_fallback, self._nudge = rest, {str(k): (float(v[0]), float(v[1])) for k, v in (nudge or
                                                                                                      {}).items()}
        self._legend_given, self._legend_call = given, len(self.figure._calls)
        self._legend_bold = {str(k): None if v is None else self.pal.color(v) for k, v in bold.items()}
        self._legend_asked = dict(columns = columns, width = _check_length('width', width),
                                  size = _check_length('size', size), ha = ha, unit = _unit(unit, ('fraction', 'mm')))
        return self

    def highlight(self, keys):
        """Keep what `keys` name in full shade and let everything else on the axes recede toward the page, each in its
        own hue: a series by its label, such as a line's or a hue level's, the categories and hue levels of bars,
        boxes, and violins, points and values by their `names`, and a heatmap's rows and columns by theirs. The focus
        draws over the context, which casts no shadow, and the legend and the labels that name series directly follow.
        A plot call's own `highlight` takes over for its marks, and None ends it."""
        self._focus = _keyset(keys)
        return self

    def off(self):
        """Hide axis lines, ticks and grid, for figures whose position axes carry no meaning."""
        self._hidden |= {'spines', 'ticks', 'grid'}
        self._xticks, self._yticks = [], []
        self.grid_on = False
        return self

    # --- positions ---
    def boxes(self):
        """What the axes draw, as rows of (left, bottom, right, top) in page points once `Figure.layout` has placed
        them: one per point, per piece of a line or a bracket about a point long, per bar and rectangle, per line of
        text at its unspread place, and per glyph where it is drawn, for placing labels, keys, and cards clear of it
        all. Bands and spans are left out, as the ground under the data."""
        return self._boxes(set())

    def _boxes(self, skip):
        """boxes(), without the artists whose ids are in `skip`."""
        # Single boxes as rows, and those of many points or line pieces as arrays, which stay arrays, all in order
        pal, out = self.pal, []
        x0, y0, w, h = self.rect
        lo_x, hi_x = sorted(self.xlim)
        lo_y, hi_y = sorted(self.ylim)
        pieces = []
        for a in self.artists:
            k = a['kind']
            if id(a) in skip:
                continue
            if k == 'points':
                x, y = np.atleast_1d(a['x']), np.atleast_1d(a['y'])
                keep = np.isfinite(x) & np.isfinite(y) & (x >= lo_x) & (x <= hi_x)
                keep &= a.get('frac', False) | (y >= lo_y) & (y <= hi_y)
                area = np.broadcast_to(np.asarray(a['s'], dtype = float), x.shape)
                r = np.sqrt(np.maximum(area, 0) * pal.point_scale) / 2
                r = r[keep] + (a['edge'][1] / 2 if a['edge'] else 0.0)
                px, py = self._spots(a, keep)
                out.append(np.column_stack([px - r, py - r, px + r, py + r]))
            elif k == 'line':
                px, py = self._onto(a['x'], a['y'], a['frac'])
                if a['offset'] is not None:
                    px, py = px + a['offset'][:, 0], py + a['offset'][:, 1]
                pieces.append((px, py, pal.line_width if a['lw'] is None else a['lw']))
            elif self._polar:
                # Labels on polar axes keep clear of points and lines alone
                continue
            elif k == 'density':
                across, along, _, _ = self._across(a)
                px, py, base = across(a['x']), along(a['y']), float(along(np.float64(0.0)))
                found = np.column_stack([px[:-1], np.fmin(py[:-1], base), px[1:], np.fmax(py[1:], base)])
                out.append(found[:, [1, 0, 3, 2]] if a['horizontal'] else found)
            elif k == 'field':
                for xs, ys in a['bands'][0]:
                    pieces.append((self._tx(xs), self._ty(ys), pal.line_width))
            elif k in ('hline', 'vline'):
                v = float(self._ty(a['v']) if k == 'hline' else self._tx(a['v']))
                ends = ([x0, x0 + w], [v, v]) if k == 'hline' else ([v, v], [y0, y0 + h])
                pieces.append((*map(np.array, ends), a['lw']))
            elif k == 'aline':
                if (found := self._slant(a)) is not None:
                    # As much of it as lies within the axes
                    xs, ys = (np.linspace(*v, int(math.hypot(*np.ptp(found, axis = 1))) + 2) for v in found)
                    inside = (xs >= x0) & (xs <= x0 + w) & (ys >= y0) & (ys <= y0 + h)
                    if inside.any():
                        pieces.append((xs[inside][[0, -1]], ys[inside][[0, -1]], a['lw']))
            elif k == 'hsegs':
                for y, xa, xb in zip(self._ty(a['y']), self._tx(a['x0']), self._tx(a['x1'])):
                    pieces.append((np.array([xa, xb]), np.array([y, y]), a['lw']))
            elif k == 'vsegs':
                for x, ya, yb in zip(self._tx(a['x']), self._ty(a['y0']), self._ty(a['y1'])):
                    pieces.append((np.array([x, x]), np.array([ya, yb]), a['lw']))
            elif k == 'bars':
                for x, b, v, bw in zip(a['x'], a['b'], a['h'], a['w']):
                    xs, ys = (self._tx([self._base(b, self._xscale, self.xlim), b + v]), self._ty([
                        x - bw / 2, x + bw / 2])) if a['horizontal'] else (
                        self._tx([x - bw / 2, x + bw / 2]), self._ty([self._base(b, self._yscale, self.ylim), b + v]))
                    out.append([min(xs), min(ys), max(xs), max(ys)])
            elif k in ('box', 'violin'):
                # Each group as one box around what it draws
                for x, w, stats, v, shape in zip(a['x'], a['w'], a['stats'], a['values'],
                                                 a.get('shapes', [None] * len(a['x']))):
                    if stats is None:
                        continue
                    half = w / 2 if shape is None else float(shape[1].max())
                    shown = v if k == 'violin' or a['offsets'] is not None or a['fliers'] else []
                    ys = [*([stats[0], stats[4]] if k == 'box' and a['box'] else []), *shown,
                          *(shape[0][[0, -1]] if shape is not None else [])]
                    across, along = [x - half, x + half], [min(ys), max(ys)]
                    xs, ys = (self._tx(along), self._ty(across)) if a['horizontal'] else (self._tx(across),
                                                                                          self._ty(along))
                    out.append([min(xs), min(ys), max(xs), max(ys)])
            elif k == 'interval':
                cap = 4.0 * pal.spacing
                for x, w, est, lo, hi in zip(a['x'], a['w'], a['est'], a['lo'], a['hi']):
                    if math.isfinite(est):
                        across, along, _, _ = self._across(a)
                        half = cap if a['mark'] is None else abs(float(across(x + w / 2) - across(x)))
                        ends, mid = [float(along(v)) for v in (est, lo, hi) if math.isfinite(v)], float(across(x))
                        xs, ys = marks.turn(a['horizontal'], [mid - half, mid + half], [min(ends), max(ends)])
                        out.append([min(xs), min(ys), max(xs), max(ys)])
            elif k == 'numbers':
                with text.family(pal.font, *self.figure._type_range()):
                    for _, s, x, y, size, _ in self._number_spots(a):
                        tw, th = text.width(s, size, pal.text_bold), text.CAP_HEIGHT * size
                        x -= 0.0 if a['horizontal'] and not a.get('within') else tw / 2
                        y -= th / 2 if a['horizontal'] or a.get('within') else 0.0
                        out.append([x, y, x + tw, y + th])
            elif k == 'bracket':
                # Its line, as pieces, and its text as one box per line
                with text.family(pal.font, *self.figure._type_range()):
                    placed = self._bracket_plan().get(id(a))
                    if placed is None:
                        continue
                    left, right, line, top = placed
                    pieces.append((np.array([left, left, right, right]),
                                   np.array([line - a['tip'], line, line, line - a['tip']]), a['lw']))
                    lines = str(a['s']).split('\n') if a['s'].strip() else []
                    for i, s in enumerate(lines):
                        tw, base = text.width(s, a['size'], a['bold']), line + 2.0 * pal.spacing + 0.22 * a['size']
                        base += (len(lines) - 1 - i) * 1.25 * a['size']
                        out.append([(left + right - tw) / 2, base - 0.22 * a['size'], (left + right + tw) / 2,
                                    base + text.CAP_HEIGHT * a['size']])
            elif k == 'scalebar':
                with text.family(pal.font, *self.figure._type_range()):
                    out.append(self._bar(a)[0])
            elif k == 'rect':
                xs = [x0 + a['x'] * w, x0 + (a['x'] + a['w']) * w] if a['frac'] else self._tx([a['x'], a['x'] + a['w']])
                ys = [y0 + a['y'] * h, y0 + (a['y'] + a['h']) * h] if a['frac'] else self._ty([a['y'], a['y'] + a['h']])
                out.append([min(xs), min(ys), max(xs), max(ys)])
            elif (k == 'text' and a.get('glyph') and math.isfinite(a['x'] + a['y'])
                  and (box := self._note_size(a)[1]) is not None):
                # A glyph as drawn: where spreading put it, or beside its point
                left, bottom, right, top = box
                if a['spread']:
                    # One whose point a zoom left outside the limits is not drawn
                    if id(a) not in (spots := self._place_glyphs()):
                        continue
                    px, py, _, pts = spots[id(a)]
                    g, _, cut = self._note(a)
                    left, bottom, right, top = g.extent(pts, cut)
                else:
                    px, py = self._anchor(a)
                    px, py = px + a.get('_dx', a['dx']), py + a['dy']
                    px -= {'left': left, 'center': (left + right) / 2, 'right': right}[a.get('_ha', a['ha'])]
                    py -= {'top': top, 'bottom': bottom, 'baseline': bottom}.get(a['va'], 0.0)
                out.append([px + left, py + bottom, px + right, py + top])
            elif k == 'text' and not a['rotation'] and math.isfinite(a['x'] + a['y']):
                px, py = self._anchor(a)
                if a.get('direct') in ('cloud', 'peak'):
                    with text.family(pal.font, *self.figure._type_range()):
                        px, py = self._place_direct().get(id(a), (px, py))
                if a.get('free'):
                    # One whose point a zoom left outside the limits is not drawn
                    with text.family(pal.font, *self.figure._type_range()):
                        found = self._place_names().get(id(a))
                    if found is None:
                        continue
                    px, py = found[:2]
                size, bold = a['size'] or pal.tick_size, pal.text_bold if a['bold'] is None else a['bold']
                lines = str(a['s']).split('\n')
                # As text.draw sets them: the block's lift, then each line's baseline and its glyphs' reach
                lift = {'center': 0.5, 'bottom': 1.0}.get(a['va'], 0.0) * (len(lines) - 1)
                shift = {'baseline': 0.0, 'center': -text.CAP_HEIGHT * size / 2, 'top': -text.CAP_HEIGHT * size,
                         'bottom': 0.22 * size}[a['va']]
                with text.family(pal.font, *self.figure._type_range()):
                    for i, line in enumerate(lines):
                        tw = text.width(line, size, bold, a.get('tracking', 0.0))
                        ha = a.get('_ha', a['ha'])
                        left = px + a.get('_dx', a['dx']) - {'left': 0.0, 'center': tw / 2, 'right': tw}[ha]
                        base = py + a['dy'] - (i - lift) * size * a['linespacing'] + shift
                        out.append([left, base - 0.22 * size, left + tw, base + text.CAP_HEIGHT * size])
        for px, py, lw in pieces:
            ends = np.column_stack([px[:-1], py[:-1], px[1:], py[1:]]).astype(float)
            ends = ends[np.isfinite(ends).all(axis = 1)]
            xa, ya, xb, yb = ends.T
            # Each piece at as many even steps as it is points long, all pieces in one go
            count = np.maximum(2, np.hypot(xb - xa, yb - ya).astype(int) + 1)
            last = np.cumsum(count) - 1
            t = (np.arange(count.sum()) - np.repeat(last - count + 1, count)) * np.repeat(1.0 / (count - 1), count)
            t[last] = 1.0
            sx = np.repeat(xa, count) + t * np.repeat(xb - xa, count)
            sy = np.repeat(ya, count) + t * np.repeat(yb - ya, count)
            out.append(np.column_stack([sx - lw / 2, sy - lw / 2, sx + lw / 2, sy + lw / 2]))
        return np.concatenate([np.reshape(np.asarray(v, dtype = float), (-1, 4)) for v in out] + [np.zeros((0, 4))])

    def get_xlim(self):
        """The x limits as drawn, whether set or automatic."""
        self._range()
        return self.xlim

    def get_ylim(self):
        """The y limits as drawn, whether set or automatic."""
        self._range()
        return self.ylim

    def page(self, x, y):
        """Data positions in page points, from the page's lower left, once `Figure.layout` has placed the axes."""
        return self._onto(x, y)

    def data(self, px, py):
        """Page points as data positions, the reverse of `page`."""
        x0, y0, w, h = self.rect
        out = []
        if self._polar:
            # Back onto straight axes: the way around as a share of the width, and the way out of the height
            across, up = np.asarray(px, dtype = float) - x0 - w / 2, np.asarray(py, dtype = float) - y0 - h / 2
            # A place at the top is the turn's start, whichever side of it rounding leaves the angle
            angle = np.round(np.arctan2(across, up) * (1 if self._polar[2] else -1), 12)
            px, py = x0 + np.mod(angle, math.tau) / math.tau * w, y0 + 2.0 * np.hypot(across, up)
        for v, start, size, (lo, hi), (forward, inverse) in ((px, x0, w, self.xlim, self._xwarp),
                                                              (py, y0, h, self.ylim, self._ywarp)):
            t = (np.asarray(v, dtype = float) - start) / size
            lo, hi = forward(np.float64(lo)), forward(np.float64(hi))
            out.append(inverse(lo + t * (hi - lo)))
        return tuple(out)

    # --- limits and ticks ---
    def _extent(self, axis):
        lo, hi = [], []
        sticky = []
        if self._pictured():
            # A picture ends where it does, whatever is written on it
            start, size = self._pictured()['pic'].crop['xy'.index(axis)::2]
            return float(start), float(start + size), [float(start), float(start + size)]
        log = (self._xscale if axis == 'x' else self._yscale) == 'log'
        for a in self.artists + (self._enlarged(axis) if self._inset and self._inset[1] else []):
            k = a['kind']
            if axis == 'x' and k in ('line', 'points', 'stems', 'band', 'shape', 'vsegs'):
                vals = a['x']
            elif k == 'track':
                vals = np.array([0.5, max(a['track']['lengths']) + 0.5] if axis == 'x' else [
                    min(a['y']) - a['track']['share'], max(a['y']) + 1.0 - a['track']['share']])
                sticky += vals.tolist()
            elif axis == 'y' and k in ('line', 'points') and a.get('frac'):
                continue
            elif axis == 'y' and k in ('line', 'points', 'shape', 'hsegs'):
                vals = a['y']
            elif axis == 'y' and k == 'vsegs':
                vals = np.r_[a['y0'], a['y1']]
            elif axis == 'x' and k == 'vspan':
                vals = np.array([a['x0'], a['x1']])
            elif axis == 'y' and k == 'hspan':
                vals = np.array([a['y0'], a['y1']])
            elif axis == 'y' and k == 'band':
                vals = np.r_[a['y1'], a['y2']]
            elif axis == 'y' and k == 'stems':
                vals = np.r_[a['y'], 0.0]
                sticky.append(0.0)
            elif k == 'errors':
                vals = a['x'] if (axis == 'x') != a['across'] else np.r_[a['lo'], a['hi']]
            elif axis == 'x' and k == 'hsegs':
                vals = np.r_[a['x0'], a['x1']]
            elif k == 'arrow':
                vals = np.array([a[axis + '0'], a[axis + '1']])
            elif k == 'rect' and not a['frac']:
                vals = np.array([a[axis], a[axis] + a['w' if axis == 'x' else 'h']])
            elif k == 'contour':
                vals = a[axis]
            elif k == 'density' and (axis == 'x') == a['horizontal']:
                vals = np.r_[a['y'], 0.0]
                sticky.append(0.0)
            elif k == 'density':
                vals = a['x']
            elif k == 'field':
                vals = np.concatenate([loop['xy'.index(axis)] for loop in a['bands'][0]])
            elif k in ('box', 'violin', 'interval') and (axis == 'y') == a['horizontal']:
                vals = np.r_[a['x'] - a['w'] * 0.66, a['x'] + a['w'] * 0.66]
            elif k == 'interval':
                vals = np.r_[a['est'], a['lo'], a['hi']]
            elif k == 'box' and a['offsets'] is not None:
                vals = np.concatenate([np.zeros(0)] + a['values'])
            elif k == 'box':
                # Fliers the plot does not show take up no room in it
                vals = np.array([u for v in a['stats'] if v for u in (v[0], v[4], *(v[5] if a['fliers'] else ()))])
            elif k == 'violin':
                # On a log axis, a kernel's lower end can lie at zero or below, and then the values set the limit
                vals = np.concatenate([np.zeros(0)] + [v if s is None else np.r_[v, s[0][[0, -1]]]
                                                       for v, s in zip(a['values'], a['shapes'])])
            elif k == 'bars' and (axis == 'x') != a['horizontal']:
                # A little room beside the outer bars, in their own scale, as a histogram's can be of any
                vals = np.r_[a['x'] - a['w'] * 0.6, a['x'] + a['w'] * 0.6]
            elif k == 'bars':
                vals = np.r_[a['b'], a['b'] + a['h']]
                sticky.extend(np.unique(a['b']).tolist())
            elif k == 'hline' and axis == 'y' or k == 'vline' and axis == 'x':
                vals = np.array([a['v']])
            elif k == 'text' and not a['frac'] and not a.get('direct') and not a.get('yfrac'):
                vals = np.array([a[axis]])
            elif k == 'bracket' and axis == 'x':
                vals = np.array([a['x0'], a['x1']])
            else:
                continue
            vals = np.asarray(vals, dtype = float)
            # A log axis has no place for zero or below, where the base of a bar usually is
            vals = vals[np.isfinite(vals) & (vals > 0)] if log else vals[np.isfinite(vals)]
            if vals.size:
                lo.append(vals.min())
                hi.append(vals.max())
        return (min(lo), max(hi), sticky) if lo else None

    def _enlarged(self, axis):
        """The marks an inset enlarges, for the limits of an axis: for y, only what lies within its x limits."""
        found = self._inset[0].artists
        if axis == 'x':
            return found
        out, (lo, hi), (fx, _), (fy, by) = [], sorted(self.xlim), self._xwarp, self._ywarp
        for a in found:
            k, flat = a['kind'], a.get('horizontal') or a.get('across')
            if k in ('line', 'band', 'density') and not flat and not a.get('frac'):
                # Where a line or a curve crosses the limits, it shows up to them
                with np.errstate(invalid = 'ignore', divide = 'ignore'):
                    u, ends = fx(np.asarray(a['x'], dtype = float)), fx(np.array([lo, hi], dtype = float))
                    runs = {}
                    for name in (name for name in ('y', 'y1', 'y2') if np.ndim(a.get(name)) == 1):
                        v = fy(np.asarray(a[name], dtype = float))
                        runs[name] = [v[(u >= ends[0]) & (u <= ends[1])]]
                        for d in (u - end for end in ends):
                            i = np.flatnonzero(d[:-1] * d[1:] < 0)
                            runs[name].append(v[i] + d[i] / (d[i] - d[i + 1]) * (v[i + 1] - v[i]))
                    out.append({**a, **{name: by(np.concatenate(v)) for name, v in runs.items()}})
                continue
            if k == 'errors' and flat:
                first, last = a['lo'], a['hi']
            elif k in ('points', 'stems', 'vsegs', 'errors'):
                first = last = a['x']
            elif k in ('hsegs', 'arrow'):
                first, last = np.minimum(a['x0'], a['x1']), np.maximum(a['x0'], a['x1'])
            elif k == 'bars' and flat:
                first, last = np.minimum(a['b'], a['b'] + a['h']), np.maximum(a['b'], a['b'] + a['h'])
            elif k in ('bars', 'box', 'violin', 'interval') and not flat:
                first, last = a['x'] - a['w'] / 2, a['x'] + a['w'] / 2
            elif k == 'rect' and not a['frac']:
                first, last = sorted((a['x'], a['x'] + a['w']))
            elif k == 'shape':
                first, last = (f(a['x'], initial = v) for f, v in ((np.nanmin, math.inf), (np.nanmax, -math.inf)))
            elif k == 'text' and not a['frac']:
                first = last = a['x']
            else:
                out.append(a)
                continue
            keep = np.atleast_1d((np.asarray(last) >= lo) & (np.asarray(first) <= hi))
            if np.ndim(first):
                a = {**a, **{name: v[keep] if isinstance(v, np.ndarray) else list(itertools.compress(v, keep))
                             for name, v in a.items() if isinstance(v, (list, np.ndarray)) and len(v) == len(keep)}}
            if np.ndim(first) or keep[0]:
                out.append(a)
        return out

    def _range(self):
        """The limits of both axes, as set or from the data, of all the axes they share an axis with."""
        for axis, scale, margin in (('x', self._xscale, self._xmargin), ('y', self._yscale, self._ymargin)):
            group = self._share[axis]
            found = [e for e in (ax._extent(axis) for ax in group) if e is not None]
            lo, hi, sticky = ((min(e[0] for e in found), max(e[1] for e in found), [v for e in found for v in e[2]])
                              if found else (0.0, 1.0, []))
            # Limits set on one of them, or turned around, hold for all
            fixed = next((v for v in (getattr(ax, '_' + axis + 'lim') for ax in group) if v is not None), None)
            if fixed is None and axis == 'y' and self._inset and self._inset[1] and self._inset[0]._ylim:
                # What the axes enlarged start at by hand, such as zero, the inset starts at too
                fixed = self._inset[0]._ylim[0], None
            inverted, dated = any(getattr(ax, '_' + axis + 'inv') for ax in group), self._dated(axis)
            if scale == 'log':
                # Nothing above zero leaves one decade to show
                lo = lo if lo > 0 else 1.0
                hi = hi if hi > lo else lo * 10
                span = 0.03 * math.log10(hi / lo)
                lo, hi = 10 ** (math.log10(lo) - span), 10 ** (math.log10(hi) + span)
            else:
                # The margin is a share of the axis as drawn, so measured after the scale's map
                forward, inverse = self._xwarp if axis == 'x' else self._ywarp
                ends = forward(np.array([lo, hi, *sticky], dtype = float))
                lo, hi, sticky = float(ends[0]), float(ends[1]), ends[2:]
                stuck = any(abs(lo - s) < 1e-12 for s in sticky)
                # Data without a range spans a tenth of its value, or one (a day of dates), and unless it is a
                # bar's base the margin holds around that too, so that no tick lands on a corner, where the x and y
                # labels meet
                pad = (hi - lo) * margin if hi > lo else (1.0 if dated else abs(lo) * 0.1 or 1.0) * (
                    1.0 + 2.0 * margin * (not stuck))
                # Bars of no height stick to both ends, and the axis still needs a range
                lo, hi = (lo if stuck else lo - pad,
                          hi if hi > lo and any(abs(hi - s) < 1e-12 for s in sticky) else hi + pad)
                lo, hi = (float(v) for v in inverse(np.array([lo, hi])))
            if fixed is not None:
                # An end left None stays automatic, and so does a log axis's zero or negative end, which it has none of
                lo, hi = [auto if v is None or (v <= 0 and scale == 'log') else v for v, auto in zip(fixed, (lo, hi))]
                pad = 1.0 if dated else abs(lo) * 0.1 or 1.0
                lo, hi = (lo - pad, hi + pad) if lo == hi else (lo, hi)
            if self._polar and axis == 'x':
                # One turn, whatever the data, shared by the categories if there are any
                turn, start = (len(self._cats['x']), 0.0) if self._cats['x'] else self._polar[:2]
                self.xlim = start, start + turn
                continue
            if self._polar and scale == 'linear' and found:
                # From the middle, unless there are values below zero, out to the first ring past the data
                lo = min(0.0, *(e[0] for e in found)) if fixed is None or fixed[0] is None else lo
                if fixed is None or fixed[1] is None:
                    rings, top = nice_ticks(lo, hi, 4), max(e[1] for e in found)
                    step = rings[1] - rings[0] if len(rings) > 1 else hi - lo
                    hi = rings[0] + math.ceil((top - rings[0]) / step - 1e-9) * step if top > lo else hi
            # Brackets and numbers lift only an end that is automatic
            low = inverted and not self._hangs(axis)
            free = fixed is None or fixed[0 if low else 1] is None
            lift = max(ax._lift[axis] for ax in group) if free else 1.0
            if lift != 1.0:
                # They stretch the end at the page's top or right away from the other one, the low end on a turned axis,
                # or its high end for numbers alone
                forward, inverse = self._xwarp if axis == 'x' else self._ywarp
                f0, f1 = forward(np.array([hi, lo] if low else [lo, hi], dtype = float))
                top = float(inverse(np.array([f0 + lift * (f1 - f0)]))[0])
                lo, hi = (top, hi) if low else (lo, top)
            setattr(self, axis + 'lim', (hi, lo) if inverted else (lo, hi))

    def _limits(self):
        self._over = [0.0, 0.0]
        self._legend_size, self._note_h, self._title_room, self._radius = None, None, None, None
        if self._cbar and self._cbar['source']._scale is None:
            raise ValueError('A colorbar shows the color scale of a heatmap or of scatter(c = ...), and these axes '
                             'have neither')
        # What fitting the labels turned or moved last time starts over, as limits or a size may have changed
        self.xrot = self._xrot
        if self._inset and self._inset[1]:
            for name in ('_xscale', '_yscale', '_xwarp', '_ywarp', '_xinv', '_yinv', '_cats'):
                setattr(self, name, getattr(self._inset[0], name))
            self._dates = dict(self._inset[0]._dates)
            if self._pictured():
                self._hidden |= {'spines', 'ticks', 'grid'}
                self._xticks, self._yticks = self._xticks or [], self._yticks or []
        self._gscale, self._gcols, self._tick_shrink = {'x': 1.0, 'y': 1.0}, 1, {'x': 1.0, 'y': 1.0}
        self._tick_n, self._date_drop = {'x': None, 'y': None}, {'x': set(), 'y': set()}
        self.title_text = self._title_raw
        for a in self.artists:
            if a['kind'] == 'text':
                a['_ha'], a['_dx'] = a['ha'], a['dx']
                a['s'] = a.get('raw', a['s'])
                if a.get('wide') and self._note(a)[0] is None:
                    a['raw'] = a['s']
                    a['s'] = _wrap_even(a['s'], a['size'] or self.pal.tick_size,
                                        self.pal.text_bold if a['bold'] is None else a['bold'], a['wide'])
            elif a['kind'] == 'track':
                a['track']['share'] = 0.5
        self._range()
        self._ticks('x')
        self._ticks('y')
        self._direct()

    def _direct(self):
        """Labels that name what the legend's entries name, beside it, for the limits as they stand, as text artists
        made anew at each layout, and the entries a legend still shows: those with no such place, and the headers of
        their sections."""
        self.artists = [a for a in self.artists if not a.get('direct')]
        items, self._direct_room, self._direct_spots = self._items(), 0.0, (None, {})
        self._entitled = {}
        if self._legend_opts == 'title':
            # Those that a title names: the axes' own, the panel's heading, the figure's, or the line under one of these
            said = [self._title_raw if self._title_glyph() is None else '', *self.figure._titles()[:2]] + [
                str(t.get(k) or '') for t in self.figure._texts if t.get('lead') and any(
                    ax is self for ax in t['panel']) for k in ('title', 'subtitle')]
            inks = {s: rgb for s, rgb, kind, _, _ in items if kind != 'header' and rgb is not None}
            found = {name for s in said if s for line in text.spans(s, inks) for _, _, name in line}
            # Every entry of that name and color, such as a line's and its points'
            self._entitled = {i: s for i, (s, rgb, kind, _, _) in enumerate(items) if kind != 'header' and
                              s in found and rgb == inks[s]}
        self._legend_keep, self._legend_loc = [] if self._merged else [
            i for i in range(len(items)) if i not in self._entitled], self._legend_opts
        if self._polar and self._legend_opts in ('direct', 'title'):
            self._legend_loc = 'right'
        if self._legend_opts not in ('direct', 'title') or self._merged or self._polar:
            return
        pal, k = self.pal, self.pal.spacing
        size, track, _ = self._legend_entries(())
        fx, fy = self._xwarp[0], self._ywarp[0]
        # Where on the axes a value lies, from 0 at the left or bottom to 1 at the right or top, however turned
        across = lambda v, f, lim: (f(np.asarray(v, dtype = float)) - f(np.float64(lim[0]))) / (
            f(np.float64(lim[1])) - f(np.float64(lim[0])))
        seen = lambda x, y: (np.isfinite(across(x, fx, self.xlim)) & np.isfinite(across(y, fy, self.ylim)) &
                             (across(x, fx, self.xlim) >= 0) & (across(x, fx, self.xlim) <= 1) &
                             (across(y, fy, self.ylim) >= 0) & (across(y, fy, self.ylim) <= 1))
        clouds, made = {}, []
        for i, (s, rgb, kind, marker, area) in enumerate(items):
            source = self._sources.get(i)
            if not source or self._legend_glyphs or self._yright or i in self._entitled:
                continue
            a = source[0]
            spot = None
            if a['kind'] == 'line' and a['clip'] and not a['frac'] and a['offset'] is None:
                ok = seen(a['x'], a['y']) & (a['x'] > 0 if self._xscale == 'log' else True) & (
                    a['y'] > 0 if self._yscale == 'log' else True)
                if ok.any() and a.get('at') == 'peak':
                    j = np.flatnonzero(ok)[np.argmax(fy(a['y'][ok]))]
                    spot = ('peak', a['x'][j], a['y'][j], 0.0)
                elif ok.any():
                    j = np.flatnonzero(ok)[np.argmax(across(a['x'][ok], fx, self.xlim))]
                    # Clear of the line's own width and of a marker at its end
                    lw = pal.line_width if a['lw'] is None else a['lw']
                    spot = ('end', a['x'][j], a['y'][j], lw / 2 + 4.0 * k)
            elif a['kind'] == 'band':
                mid = (np.asarray(a['y1'], dtype = float) + np.asarray(a['y2'], dtype = float)) / 2
                ok = seen(a['x'], mid)
                if ok.any():
                    j = np.flatnonzero(ok)[np.argmax(across(np.asarray(a['x'])[ok], fx, self.xlim))]
                    spot = ('end', a['x'][j], mid[j], 4.0 * k)
            elif a['kind'] == 'shape':
                ok = seen(a['x'], a['y'])
                if ok.any():
                    j = np.flatnonzero(ok)[np.argmax(across(a['x'][ok], fx, self.xlim))]
                    spot = ('end', a['x'][j], a['y'][j], 4.0 * k)
            elif a['kind'] == 'field':
                # Over its outline's highest point or beside its rightmost, whichever lies farther from other fields
                xs, ys = (np.concatenate(v) for v in zip(*a['bands'][0]))
                ok = seen(xs, ys)
                if ok.any():
                    u, v = across(xs[ok], fx, self.xlim), across(ys[ok], fy, self.ylim)
                    cores = [[float(np.mean(across(np.concatenate(w), f, lim))) for w, f, lim in zip(
                        zip(*b['bands'][-1]), (fx, fy), (self.xlim, self.ylim))] for b in self.artists
                        if b['kind'] == 'field' and b is not a]
                    # Beside it only where no point lies on, which a name over it can keep clear of
                    far = int(np.argmax(u))
                    lies = any(np.any((across(b['x'], fx, self.xlim) > u[far]) & (np.abs(
                        across(b['y'], fy, self.ylim) - v[far]) < 0.04)) for b in self.artists if b['kind'] == 'points')
                    where, j = max([('peak', int(np.argmax(v)))] + [('end', far)] * (not lies), key = lambda c: min(
                        [math.hypot(u[c[1]] - cu, v[c[1]] - cv) for cu, cv in cores], default = 0.0))
                    spot = (where, xs[ok][j], ys[ok][j], 4.0 * k if where == 'end' else 0.0)
            elif a['kind'] == 'hline' and seen(self.xlim[1], a['v']):
                spot = ('end', self.xlim[1], a['v'], 4.0 * k)
            elif a['kind'] == 'vline' and seen(a['v'], self.ylim[1]):
                spot = ('top', a['v'], self.ylim[1], a['lw'] / 2 + 3.0 * k)
            elif a['kind'] == 'bars' and a['stacked'] and not a['horizontal']:
                top = np.asarray(a['b']) + np.asarray(a['h']) / 2
                ok = seen(a['x'], top) & (np.asarray(a['h']) != 0)
                if ok.any():
                    j = np.flatnonzero(ok)[np.argmax(across(np.asarray(a['x'])[ok], fx, self.xlim))]
                    spot = ('end', a['x'][j] + a['w'][j] / 2, top[j], 4.0 * k)
            elif a['kind'] == 'bars' and not a['horizontal']:
                tops = np.asarray(a['b']) + np.asarray(a['h'])
                ok = seen(a['x'], tops)
                if ok.any():
                    j = np.flatnonzero(ok)[np.argmax(fy(tops[ok]))]
                    spot = ('peak', a['x'][j], tops[j], 0.0)
            elif a['kind'] == 'points' and not a.get('mapped'):
                xs = np.concatenate([np.atleast_1d(b['x']) for b in source])
                ys = np.concatenate([np.atleast_1d(b['y']) for b in source])
                ok = seen(xs, ys)
                if ok.any():
                    u, v = across(xs[ok], fx, self.xlim), across(ys[ok], fy, self.ylim)
                    clouds[i] = np.column_stack([u, v])
                    mx, my = float(np.median(u)), float(np.median(v))
                    # The middle on the axes as drawn, back in data
                    back = lambda t, warp, lim: float(warp[1](np.array([warp[0](np.float64(lim[0])) + t * (
                        warp[0](np.float64(lim[1])) - warp[0](np.float64(lim[0])))]))[0])
                    spot = ('cloud', back(mx, self._xwarp, self.xlim), back(my, self._ywarp, self.ylim), 0.0)
            if spot is not None:
                made.append((i, spot))
        # Groups of points that mingle have no middle of their own, so all of them keep the legend
        if len(clouds) > 1:
            middles = np.array([np.median(c, axis = 0) for c in clouds.values()])
            for n, c in enumerate(clouds.values()):
                near = np.argmin(((c[:, None, :] - middles[None]) ** 2).sum(-1), axis = 1)
                if (near == n).mean() < DIRECT_OWN:
                    made = [(i, spot) for i, spot in made if i not in clouds]
                    break
        for i, (where, x, y, gap) in made:
            # Groups' names stand centered where _place_direct puts them, and the others start beside their mark
            ha, gap = ('center', 0.0) if where in ('cloud', 'peak') else ('left', gap)
            self.artists.append(dict(
                kind = 'text', z = 20, order = 10 ** 9 + i, x = float(x), y = float(y),
                s = text.spaced(pal, items[i][0]), size = size, rgb = items[i][1], bold = pal.text_bold, ha = ha,
                va = 'top' if where == 'top' else 'center', rotation = 0.0, halo = 2.6 * k, dx = gap,
                dy = -2.0 * k if where == 'top' else 0.0, frac = False, tag = False, clip = False,
                spread = where == 'end', linespacing = 1.25, placed = True, glyph = None, tracking = track,
                direct = where, peaked = self._sources[i][0]['kind'] != 'field', _ha = ha, _dx = gap))
        named = {i for i, _ in made} | {*self._entitled}
        keep = [i for i in range(len(items)) if i not in named]
        # A header stays with the entries of its section that the legend still shows
        heads = [i for i in keep if items[i][2] == 'header']
        self._legend_keep = [] if self._merged else [i for i in keep if items[i][2] != 'header' or any(
            j > i and items[j][2] != 'header' and not any(i < h < j for h in heads) for j in keep)]
        self._legend_loc = self._legend_fallback if self._legend_keep else None

    def _title_inks(self):
        """The color of each series that a title names, as its label beside it would have it, by name; those that a
        build-up has not revealed yet stay in the title's own."""
        pal, out = self.pal, {}
        for i, name in self._entitled.items():
            if not self._veiled(i):
                rgb = pal.recede(self._items()[i][1]) if self._receding(i) else self._items()[i][1]
                out[name] = legible(rgb, pal.color('paper'), LC_TEXT) if self.figure.legible else tuple(rgb)
        return out

    def _counting(self, axis):
        """Whether bars along an axis, on any axes that share it, all stand for whole numbers, without error bars."""
        own = [a for ax in self._share[axis] for a in ax.artists]
        bars = [a for a in own if a['kind'] == 'bars' and a['horizontal'] == (axis == 'x')]
        return bool(bars) and not any(a['kind'] in ('errors', 'interval') for a in own) and all(
            bool((~np.isfinite(a[k]) | (a[k] == np.round(a[k]))).all()) for a in bars for k in 'hb')

    def _ticks(self, axis):
        """An axis's ticks and their labels, for its limits as they stand; automatic ones as many, and on an axis of
        dates without those, that fitting their labels chose (_tick_n, _date_drop)."""
        ticks, labels, form = ((self._xticks, self._xtl, self._xfmt) if axis == 'x' else
                               (self._yticks, self._ytl, self._yfmt))
        cats, dated = self._cats[axis], self._dated(axis)
        lo, hi = sorted(getattr(self, axis + 'lim'))
        most = self._tick_n[axis]
        n = most or (4 if self._polar else 6)
        if self._polar and axis == 'x':
            # Each place on the circle once, as 0 and 24 hours are the same one
            turn = hi - lo
            ticks, own = _turn_ticks(turn, lo, most or 12) if ticks is None and not cats else (
                list(cats.values()) if ticks is None else ticks, labels or list(cats) or None)
            labels = own if labels is None and (cats or form is None and not dated) else labels
            spots = {round((v - lo) / turn % 1.0, 9): i for i, v in reversed(list(enumerate(ticks)))}
            kept = sorted(spots.values())
            ticks, labels = [ticks[i] for i in kept], None if labels is None else [labels[i] for i in kept]
        elif ticks is None and cats:
            # Categories that zooming or limits set by hand leave behind take no tick, as their labels would run off
            shown = [(v, k) for k, v in cats.items() if lo - 1e-9 * (hi - lo) <= v <= hi + 1e-9 * (hi - lo)]
            ticks, labels = [v for v, _ in shown], [k for _, k in shown]
        elif ticks is None and dated:
            # Ends left out keep at least two dates, from a finer step where the coarser one would leave fewer
            kept = lambda n: [t for t in date_ticks(lo, hi, n) if t not in self._date_drop[axis]]
            ticks = next((kept(k) for k in range(n, n + 6) if len(kept(k)) > 1), kept(n))
        elif ticks is None and (self._xscale if axis == 'x' else self._yscale) == 'log':
            powers = range(int(math.floor(math.log10(lo))), int(math.ceil(math.log10(hi))) + 1)
            shown = [e for e in powers if lo <= 10.0 ** e <= hi]
            ticks = [10.0 ** e for e in shown]
            if len(ticks) > max(most or len(ticks), 2):
                # Every second, third, or later power of ten, from the ones that divide by it where those are enough
                for k in range(2, len(shown)):
                    ticks = [10.0 ** e for e in shown if e % k == 0]
                    ticks = ticks if len(ticks) > 1 else [10.0 ** e for e in shown[::k]]
                    if len(ticks) <= max(most, 2):
                        break
            # Less than a decade holds too few powers of ten to read the axis by
            if len(ticks) < 2:
                ticks = [m * 10.0 ** e for e in powers for m in (1, 2, 5) if lo <= m * 10.0 ** e <= hi]
                if len(ticks) < 2 or len(ticks) > (most or len(ticks)):
                    ticks = nice_ticks(lo, hi, n)
        elif ticks is None and (self._xscale if axis == 'x' else self._yscale) == 'asinh':
            # Zero and the powers of ten that stand apart from it, on both sides, every so many where there is no room
            forward, inverse = self._xwarp if axis == 'x' else self._ywarp
            first = math.ceil(math.log10(float(inverse(1.0))) - 1e-9)
            powers = [10.0 ** e for e in range(first, max(first, math.ceil(math.log10(max(abs(lo), abs(hi), 1e-300)))) +
                                               1)]
            for k in range(1, len(powers) + 1):
                ticks = sorted({0.0, *powers[::-1][::k], *(-v for v in powers[::-1][::k])})
                ticks = [v for v in ticks if lo <= v <= hi]
                if len(ticks) <= max(n, 3):
                    break
            ticks = ticks if len(ticks) > 2 else nice_ticks(lo, hi, n)
        elif ticks is None:
            ticks = nice_ticks(lo, hi, n)
            if len(ticks) > 1 and ticks[1] - ticks[0] < 1.0 and self._counting(axis):
                # There is no half of what was counted
                whole = [v for v in ticks if v == int(v)]
                ticks = whole if len(whole) > 1 else ticks
        else:
            # Ticks set by hand can lie beyond limits that zooming narrowed
            shown = [i for i, v in enumerate(ticks) if lo - 1e-9 * (hi - lo) <= v <= hi + 1e-9 * (hi - lo)]
            ticks, labels = [ticks[i] for i in shown], None if labels is None else [labels[i] for i in shown]
        # Only numbers take the palette's minus sign, not labels given, categories, or dates
        numbers = labels is None and not dated
        if labels is None and form is not None:
            # A date is written from its datetime
            labels = [form(u) if callable(form) else form.format(u) for u in (map(_date, ticks) if dated else ticks)]
        setattr(self, axis + 'ticks', ticks)
        labels = labels if labels is not None else date_labels(ticks) if dated else tick_labels(ticks)
        # Ticks without labels, as beside a panel that shares them, unless asked for there
        if not self._tick_opts[axis].get('labels', not self._outer[axis]):
            labels = []
        setattr(self, axis + 'labels', _minus(self.pal, labels) if numbers else labels)
        self._numbers[axis] = numbers
        # All of them, as fitting may leave some out, while the page grows for all
        self._full[axis] = (getattr(self, axis + 'ticks'), getattr(self, axis + 'labels'))

    def _tx(self, v):
        x0, y0, w, h = self.rect
        forward = self._xwarp[0]
        lo, hi = forward(np.float64(self.xlim[0])), forward(np.float64(self.xlim[1]))
        return x0 + (forward(np.asarray(v, dtype = float)) - lo) / (hi - lo) * w

    def _ty(self, v):
        x0, y0, w, h = self.rect
        forward = self._ywarp[0]
        lo, hi = forward(np.float64(self.ylim[0])), forward(np.float64(self.ylim[1]))
        return y0 + (forward(np.asarray(v, dtype = float)) - lo) / (hi - lo) * h

    def _onto(self, x, y, share = False):
        """Data positions in page points, y as a share of the axes' height if `share`: along both axes, or on polar ones
        at x's angle and as far from the middle as y lies up the axis."""
        x0, y0, w, h = self.rect
        px, py = self._tx(x), y0 + np.asarray(y) * h if share else self._ty(y)
        if self._polar is None:
            return px, py
        # Nothing lies nearer to the middle than the middle
        angle, r = (px - x0) / w * math.tau * (1 if self._polar[2] else -1), np.maximum(py - y0, 0.0) / 2
        return x0 + w / 2 + r * np.sin(angle), y0 + h / 2 + r * np.cos(angle)

    # --- layout ---
    def _tick_sizes(self):
        """Tick label sizes for the x and y axes; a heatmap's labels are many, so they are smaller."""
        if self._tick_size is not None:
            sizes = self._tick_size, self._tick_size
        elif self._inset:
            sizes = (0.85 * self.pal.tick_size, ) * 2
        elif any(a['kind'] == 'heat' for a in self.artists):
            sizes = 8.2 * self.pal.spacing, 8.0 * self.pal.spacing
        else:
            sizes = self.pal.tick_size, self.pal.tick_size
        sizes = tuple(self._tick_opts[axis].get('labelsize', v) for axis, v in zip('xy', sizes))
        return sizes[0] * self._tick_shrink['x'], sizes[1] * self._tick_shrink['y']

    def _smaller(self, axis, share):
        """Whether an axis's tick labels, names rather than numbers, now take `share` of the size they had, as they do
        where that leaves them NAMES_SHRINK of the palette's or more, and one its medium still prints, unless their size
        was set by hand."""
        size, least = self._tick_sizes()[axis == 'y'] * share, self.figure._type_range()[1] or 0.0
        if (self._tick_size is not None or 'labelsize' in self._tick_opts[axis] or size < max(least, TICK_MIN) or
                share * self._tick_shrink[axis] < NAMES_SHRINK):
            return False
        self._tick_shrink[axis] *= share - 1e-6
        return True

    def _spines(self):
        """The axis lines drawn, by the palette's choice unless set_spines changed it."""
        if 'spines' in self._hidden:
            return ()
        return tuple(s for s in ('left', 'bottom')
                     if self._spine_set.get(s, s in self.pal.spines and s not in self._hidden))

    def _tick_room(self, axis):
        """The spine's offset, the tick's length, and how far from the plot an axis's tick labels start, in points."""
        pal, spines = self.pal, self._spines()
        off = pal.spine_offset if spines else 0.0
        # Ticks ride their axis line, so a hidden line takes its ticks along
        drawn = {'x': 'bottom', 'y': 'left'}[axis] in spines and 'ticks' not in self._hidden
        tl = self._tick_opts[axis].get('length', pal.tick_length) if drawn else 0.0
        return off, tl, off + tl + self._tick_opts[axis].get('pad', 5.0 * pal.spacing)

    def _title_glyph(self):
        """The drawing that stands for the title, or None where it is text."""
        return text.glyph(self._title_maker, self._title_raw) if self._title_maker and self._title_raw else None

    def _title_mates(self):
        """The axes whose titles go with this one's: those that share an axis with it and have a title."""
        return [ax for ax in {id(v): v for v in (self, *self._share['x'], *self._share['y'])}.values() if ax._title_raw]

    def _title_size(self):
        """A long title shrinks to fit the figure's width, or its cell where other columns lie to its right, down to a
        readable size; past that the page grows. The titles of axes that share an axis, text or drawings, take the
        smallest of their sizes, so that a row of panels reads as one. A drawing's is its symbols' height."""
        if self._title_fixed is not None:
            return self._title_fixed
        drawn, k, sizes = self._title_glyph() is not None, self.pal.spacing, []
        for ax in self._title_mates():
            g = ax._title_glyph()
            if ax._title_fixed is not None or (g is not None) != drawn:
                continue
            # On a page that cannot grow, a drawing goes as small as it takes
            most, least = (11.0 * k, 0.0 if ax.figure._held else 5.0 * k) if drawn else (15.0 * k, 9.0 * k)
            box = g.extent(most, ax._cut) if drawn else (0.0, 0.0, text.width(ax._title_raw, most, ax.pal.title_bold))
            right = min(ax.figure._base[0] - 3.0 * k, math.inf if ax._title_room is None else ax._title_room)
            sizes.append(max(least, min(most, most * (right - ax.rect[0]) / ((box[2] - box[0]) or 1.0))))
        return min(sizes, default = 15.0 * k)

    def _title_drop(self):
        """How far a title's drawing, or one beside it, reaches below its root symbol."""
        beside = [(ax, ax._title_glyph()) for ax in self._title_mates() if ax is self or ax._cell and self._cell and
                  ax._cell[0] == self._cell[0]]
        return max(-g.extent(ax._title_size(), ax._cut)[1] for ax, g in beside if g is not None)

    def _title_extent(self):
        """How wide the title runs and how tall it stands over its baseline. Drawings beside each other stand with their
        root symbols on one level, over the one that reaches down the farthest."""
        g, size = self._title_glyph(), self._title_size()
        if g is not None:
            left, _, right, top = g.extent(size, self._cut)
            return right - left, top + self._title_drop()
        return (text.width(self.title_text, size, self.pal.title_bold),
                13.0 * self.pal.spacing + 1.25 * size * _extra_lines(self.title_text))

    def _axis_name_widths(self, size):
        """How long the x and y axis names run at a size."""
        pal, track = self.pal, 0.9 if self.pal.caps else 0.0
        return [text.width(text.spaced(pal, s), size, pal.label_bold, track) for s in (self.xlabel, self.ylabel)]

    def _tick_glyph(self, axis, s):
        """The drawing a tick label shows, or None where it stays text; x labels run up the page once turned."""
        maker = self._tick_opts[axis].get('glyphs')
        return text.glyph(maker, s, axis == 'x' and bool(self.xrot)) if maker else None

    @property
    def _cut(self):
        """Whether glyphs take the room of a sticker's cut: on a dark page, and on a light one laid out with its dark
        version, as an SVG of both themes has one page for both."""
        return self.pal.is_dark or getattr(self.figure, '_stickers', False)

    def _glyph_extent(self, axis, g):
        """A tick label's glyph's (left, bottom, right, top) around its tick on the page, as drawn: its symbols as tall
        as the labels' type, by how far they shrank, and cut out as a sticker on a dark page."""
        size = self._tick_sizes()['xy'.index(axis)]
        return g.extent(size * text.GLYPH_SYMBOL * self._gscale[axis], self._cut)

    def _note(self, a):
        """A text artist's glyph, its points per symbol, and whether it takes the room of a cut, a halo or a sticker
        on a dark page; no glyph where it stays text."""
        g = text.glyph(a['glyph'], a['s'], a.get('vertical', False)) if a.get('glyph') else None
        return g, (a['size'] or self.pal.tick_size) * text.GLYPH_SYMBOL, self._cut or a['halo'] > 0

    def _note_size(self, a):
        """A text artist's width on the page, and a glyph's (left, bottom, right, top) around its anchor, or None."""
        g, pts, cut = self._note(a)
        if g is None:
            return text.width(a['s'], a['size'] or self.pal.tick_size,
                              self.pal.text_bold if a['bold'] is None else a['bold'], a.get('tracking', 0.0)), None
        box = g.extent(pts, cut)
        return box[2] - box[0], box

    def _place_glyphs(self):
        """Where spread glyph annotations go, as {id: (x, y, leader, scale)}, with (x, y) the glyph's root on the page,
        `leader` the segment drawn from the point to a drawing that stands apart, or None, and `scale` its points per
        symbol. `_spread_glyphs` places them inside the axes, glycowork's way: each at the free spot nearest its point,
        its root beside it to the left where that is free, clear of the other drawings and of what the axes draw, with
        short leaders ending on a symbol that cross nothing. Drawings take the largest of `GLYPH_SIZES` at which no
        leader is long or tangled, as annotate_figure's did, and never cover more than a fifth of the axes. Kept for
        the page as laid out. While a window's gesture runs (Figure._draft), each drawing and its leader move with
        their point from the last placement made in full, which takes microseconds where placing takes up to half a
        second, and the window places them in full once the gesture pauses."""
        x0, y0, w, h = self.rect
        lo, hi = sorted(self.ylim)
        notes = [a for a in self.artists if a['kind'] == 'text' and a['spread'] and a.get('glyph') and not a['frac']
                 and math.isfinite(a['x'] + a['y']) and not (a['clip'] and not (self._in_x(a['x']) and lo <= a['y'] <=
                                                                                  hi)) and self._note(a)[0] is not None]
        key = (self.rect, tuple(self.xlim), tuple(self.ylim), tuple(id(a) for a in notes))
        if self._glyph_spots[0] == key:
            return self._glyph_spots[1]
        points = [tuple(float(v) for v in self._onto(a['x'], a['y'])) for a in notes]
        if moved := self._moved(notes, points, self._glyph_settled):
            return moved
        spots = {}
        if notes:
            k, top = self.pal.spacing, y0 + h
            gap = 4.0 * k
            # Spreading works from the axes' top left with y running down, and what the axes draw weighs as
            # annotate_figure weighed it: a point 12, a line 3 every 6 points
            # Every spread drawing is left out, also those that zooming hid, which are not drawn, and placing them here
            # again would never end; a label its maker cannot draw stays text, which counts as any text does
            marks, drawn = [], self._boxes({id(a) for a in self.artists if a.get('free') or a['kind'] == 'text' and
                                            a['spread'] and a.get('glyph') and self._note(a)[0] is not None})
            for l, b, r, t in drawn:
                if r - l > 3.0 and t - b > 3.0 and max(r - l, t - b) <= 24.0:
                    marks.append(((l + r) / 2 - x0, top - (b + t) / 2, 12.0))
                elif max(r - l, t - b) <= 24.0:
                    marks.append(((l + r) / 2 - x0, top - (b + t) / 2, 0.25))
                else:
                    marks += [(u - x0, top - v, 3.0) for u in np.arange(l, r, 6.0) for v in np.arange(b, t, 6.0)]
            # Unlike annotate_figure's anchors, which sat at a label beside its point, these are the points: each weighs
            # enough that no drawing hides one, its own included, and a drawing's natural place starts past its marker
            marks += [(px - x0, top - py, 60.0) for px, py in points]
            reach = [max([(r - l) / 2 for l, b, r, t in drawn if l <= px <= r and b <= py <= t and r - l <= 24.0],
                         default = 0.0) for px, py in points]
            # A large marker counts to its rim, or a drawing would hide the half of it that its middle leaves free
            marks += [(px - x0 + (v - 3.0) * math.cos(u), top - py + (v - 3.0) * math.sin(u), 30.0)
                      for (px, py), v in zip(points, reach) if v > 3.0 for u in np.arange(8) * math.pi / 4]
            sizes = [v for v in GLYPH_SIZES if v <= 1.0 or all(a.get('grow') for a in notes)]
            # Past the smallest, down to half of it, only while a drawing finds room only past the plot's right, which
            # on a composed page is the next panel's
            sizes += [sizes[-1] * f for f in GLYPH_BEYOND]
            best = None
            for share in sizes:
                if share < GLYPH_SIZES[-1] and not best[4]:
                    break
                placements, ports, shapes = [], [], []
                for a, (px, py), radius in zip(notes, points, reach):
                    g, pts, cut = self._note(a)
                    pts *= share
                    left, bottom, right, top_ = g.extent(pts, cut)
                    # Naturally beside its point on the left, its root level with it, as a reducing end faces it there
                    gx = px - radius - gap - right
                    placements.append((gx + left - x0, top - (py + top_), right - left, top_ - bottom, px - x0,
                                       top - py))
                    ports.append([(u * pts - left, top_ - v * pts, r * pts) for u, v, r in g.symbols])
                    shapes.append((left, top_, pts))
                # More ink than a fifth of the axes leaves no way through for leaders
                if share > GLYPH_SIZES[-1] and sum(p[2] * p[3] for p in placements) > 0.2 * w * h:
                    continue
                corners, leaders, tangles = _spread_glyphs(placements, (w, h), marks, ports, pad = gap, radii = reach)
                past = any(c[0] + p[2] > w + 0.5 for c, p in zip(corners, placements))
                if best is None or tangles < best[0] or best[4] and not past:
                    best = (tangles, corners, leaders, shapes, past)
                # A stray crossing among many drawings is not worth smaller ones
                if tangles <= len(notes) // 25 and not best[4]:
                    break
            _, corners, leaders, shapes, _ = best
            for a, (px, py), (cx, cy), line, (left, top_, pts) in zip(notes, points, corners, leaders, shapes):
                leader = None
                if line is not None:
                    ex, ey = line[2] + x0, top - line[3]
                    far = math.hypot(ex - px, ey - py)
                    leader = (px + 2.0 * k * (ex - px) / far, py + 2.0 * k * (ey - py) / far, ex, ey)
                spots[id(a)] = (cx + x0 - left, top - cy - top_, leader, pts)
        self._glyph_spots = (key, spots)
        self._glyph_settled = (key[3], points, spots)
        return spots

    def _moved(self, notes, points, settled):
        """While a window's gesture runs (Figure._draft), where labels placed at `points` go, each moved with its point
        from the last placement made in full, `settled` as (ids, points, spots); else nothing."""
        # Those a zoom keeps within the limits move too, as their placement in full holds them
        ids, was, spots = settled
        was, moved = dict(zip(ids, was)), {}
        if getattr(self.figure, '_draft', False) and all(id(a) in was for a in notes):
            for a, (px, py) in zip(notes, points):
                x, y, leader, pts = spots[id(a)]
                dx, dy = px - was[id(a)][0], py - was[id(a)][1]
                moved[id(a)] = (x + dx, y + dy, None if leader is None else (
                    leader[0] + dx, leader[1] + dy, leader[2] + dx, leader[3] + dy), pts)
        return moved

    def _place_names(self):
        """Where labels with spread = 'free' go, as {id: (x, y, leader, None)}, the left end of their line's middle on
        the page and the segment from the point to a label that stands apart, or None: each right beside its point where
        a side of it is free (`_at_points`), else at the free spot nearest it, by `_spread_glyphs`, clear of each other
        and of as many marks as it can. Drawings and labels that name series have settled before. Kept for the page as
        laid out."""
        x0, y0, w, h = self.rect
        lo, hi = sorted(self.ylim)
        notes = [a for a in self.artists if a.get('free') and math.isfinite(a['x'] + a['y']) and not (
            a['clip'] and not (self._in_x(a['x']) and lo <= a['y'] <= hi))]
        key = (self.rect, tuple(self.xlim), tuple(self.ylim), tuple(id(a) for a in notes))
        if self._name_spots[0] == key:
            return self._name_spots[1]
        points = [tuple(float(v) for v in self._onto(a['x'], a['y'])) for a in notes]
        if moved := self._moved(notes, points, self._name_settled):
            return moved
        spots, top, gap = {}, y0 + h, 3.0 * self.pal.spacing
        if notes:
            own, placements, sizes = {id(a) for a in self.artists if a.get('free')}, [], []
            weights = self._weights(own, 0.0, 6.0)
            # A label starts past its point's marker
            dots = self._boxes({id(a) for a in self.artists if a['kind'] != 'points'})
            reach = [float(np.max((dots[:, 2] - dots[:, 0]) / 2, initial = 0.0, where = (
                dots[:, 0] <= px) & (px <= dots[:, 2]) & (dots[:, 1] <= py) & (py <= dots[:, 3]))) for px, py in points]
            for a, (px, py), radius in zip(notes, points, reach):
                tw, size = self._note_size(a)[0], a['size']
                bh = (text.CAP_HEIGHT + 0.22 + a['linespacing'] * _extra_lines(a['s'])) * size
                placements.append((px + radius + gap - x0, top - (py + bh / 2), tw, bh, px - x0, top - py))
                sizes.append((tw, bh, size))
            sure = self._at_points(own, points, reach, sizes, gap)
            for i, (left, high) in sure.items():
                placements[i] = (left - x0, top - high, *placements[i][2:])
            # A label's hairline ends at the nearest place along it
            ports = [[(x, bh / 2, bh / 2) for x in np.linspace(bh / 2, max(tw - bh / 2, bh / 2), int(tw / bh) + 1)]
                     for tw, bh, _ in sizes]
            corners, _, _ = _spread_glyphs(placements, (w, h), weights, ports, pad = gap, radii = reach,
                                           sure = [i in sure for i in range(len(notes))])
            for i, (a, (px, py), radius, (cx, cy), (tw, bh, size)) in enumerate(zip(notes, points, reach, corners,
                                                                                    sizes)):
                left, high, leader = cx + x0, top - cy, None
                if i not in sure or not np.allclose((left, high), sure[i]):
                    # From the point's edge to the nearest place of the label's box
                    ex, ey = min(max(px, left), left + tw), min(max(py, high - bh), high)
                    far = math.hypot(ex - px, ey - py)
                    if far > radius + gap:
                        out = (radius + 1.0) / far
                        leader = (px + out * (ex - px), py + out * (ey - py), ex, ey)
                # The block's middle, as va = 'center' sets it, a little above the box's for the descenders
                spots[id(a)] = (left, high - bh / 2 + 0.11 * size, leader, None)
        self._name_spots, self._name_settled = (key, spots), (key[3], points, spots)
        return spots

    def _at_points(self, own, points, radii, sizes, gap):
        """The labels, each (width, height, font size) in `sizes`, that fit right beside their `points`, whose markers
        have `radii`, as {place in `points`: (left, top)}: on the first side, from the right on, where one lies clear
        of every mark, line, and text but the artists in `own` and nearer its own point than any other, else a little
        farther out, else where it is about as near. Those with the fewest such places choose first."""
        x0, y0, w, h = self.rect
        kinds = {id(a): a['kind'] for a in self.artists if id(a) not in own}
        thin = ('line', 'hline', 'vline', 'aline', 'hsegs', 'vsegs', 'field')
        dots, lines, words, solid = (self._boxes({id(a) for a in self.artists if not among(kinds.get(id(a)))})
                                     for among in (lambda k: k == 'points', lambda k: k in thin, lambda k: k == 'text',
                                                   lambda k: k and k != 'points' and k != 'text' and k not in thin))
        def clear(boxes, cand, beside = 0.0):
            # How far each place lies from the nearest of the boxes, and from one on its own line `beside` less
            if not len(boxes):
                return np.full(len(cand), np.inf)
            dx = np.maximum(boxes[:, None, 0] - cand[:, 2], cand[:, 0] - boxes[:, None, 2]) - beside
            dy = np.maximum(boxes[:, None, 1] - cand[:, 3], cand[:, 1] - boxes[:, None, 3])
            return np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0)).min(0)
        found, held = [], {}
        for (px, py), radius, (tw, bh, size) in zip(points, radii, sizes):
            near, cand = min(gap, 0.35 * size), []
            for far in (radius + near, radius + near + 2.5 * self.pal.spacing):
                # The eight sides, then those halfway between them, along which the label slides past its point
                for ux, uy in ((1, 0), (1, -1), (1, 1), (0, -1), (0, 1), (-1, -1), (-1, 1), (-1, 0), (1, -0.5),
                               (1, 0.5), (0.5, -1), (0.5, 1), (-0.5, -1), (-0.5, 1), (-1, -0.5), (-1, 0.5)):
                    k = far / (math.sqrt(2) if abs(ux) == abs(uy) else 1.0)
                    left = px + k * ux - tw * (1 - ux) / 2
                    # A line's box reaches below its letters, which count over a point
                    low = py + k * uy - bh * (1 - uy) / 2 - 0.22 * size * max(uy, 0)
                    cand.append((left, low, left + tw, low + bh))
            cand = np.array(cand)
            l, b, r, t = cand.T
            mine = np.hypot(np.maximum(np.maximum(l - px, px - r), 0.0), np.maximum(np.maximum(b - py, py - t), 0.0))
            # The point's own marker and the lines through it are in nobody's way
            others = [v[~((v[:, 0] <= px) & (v[:, 2] >= px) & (v[:, 1] <= py) & (v[:, 3] >= py))]
                      for v in (dots, lines)]
            edge, away = min(2.0, gap), clear(others[0], cand)
            good = ((l >= x0 + edge) & (r <= x0 + w - edge) & (b >= y0 + edge - 0.22 * size) & (t <= y0 + h - edge) &
                    (away >= 0.8) & (clear(others[1], cand) >= 0.8) & (clear(solid, cand) >= 0.8) &
                    (clear(words, cand) >= near))
            first, next_best = away >= mine - radius + 1.0, away >= 0.8 * (mine - radius)
            found.append(np.concatenate([cand[good & first], cand[good & ~first & next_best]]))
        for i in sorted(range(len(found)), key = lambda i: len(found[i])):
            # Two names side by side need more room than two lines, or they read as one
            size = sizes[i][2]
            free = np.flatnonzero(clear(np.array([*held.values()]), found[i], 0.6 * size) >= 0.35 * size)
            if len(free):
                held[i] = found[i][free[0]]
        return {i: (float(box[0]), float(box[3])) for i, box in held.items()}

    def _weights(self, away, em, thin = 0.25):
        """What the axes draw, but for the artists whose ids are in `away`, as rows of (x, y from the top, weight) in
        points from the plot area's upper left, for `_spread_glyphs` to keep labels off: a label had rather move off its
        group than hide its points, so a point weighs more than for a drawing, however small it is drawn, and a piece of
        a line `thin`. Text already there is no place for a label at all, nor within two `em` beside it, where the two
        would read as one."""
        x0, y0, _, h = self.rect
        top, points = y0 + h, {id(a) for a in self.artists if a['kind'] == 'points'}
        dots = self._boxes({id(a) for a in self.artists if id(a) not in points})
        dots = np.column_stack([(dots[:, 0] + dots[:, 2]) / 2 - x0, top - (dots[:, 1] + dots[:, 3]) / 2,
                                np.full(len(dots), 40.0)])
        boxes = self._boxes(away | points)
        l, b, r, t = boxes.T
        small = np.maximum(r - l, t - b) <= 24.0
        single = np.column_stack([(l + r) / 2 - x0, top - (b + t) / 2,
                                  np.where((r - l > 3.0) & (t - b > 3.0), 40.0, thin)])
        # A box past 24 points as marks 6 points apart, and all in the boxes' order
        marks = []
        for run in _runs(small, whole = True):
            if small[run.start]:
                marks += single[run].tolist()
                continue
            for l, b, r, t in boxes[run]:
                marks += [(u - x0, top - v, 12.0) for u in np.arange(l, r, 6.0) for v in np.arange(b, t, 6.0)]
        for l, b, r, t in self._boxes(away | {id(a) for a in self.artists if a['kind'] != 'text'}):
            marks += [(u - x0, top - v, 150.0) for u in np.arange(l - 2.0 * em, r + 2.0 * em + 3.0, 3.0)
                      for v in np.arange(b - 0.3 * em, t + 0.3 * em + 3.0, 3.0)]
        return np.concatenate([dots, np.reshape(marks, (-1, 3))])

    def _place_direct(self):
        """Where labels that name groups of points or a histogram go, as {id: (x, y)}, the middle of their line on the
        page: each at the free spot nearest the middle of its group, or over its highest bar, by `_spread_glyphs`, clear
        of each other, of the other groups' middles, and of as many marks as it can. Kept for the page as laid out."""
        x0, y0, w, h = self.rect
        key = (self.rect, tuple(self.xlim), tuple(self.ylim))
        if self._direct_spots[0] == key:
            return self._direct_spots[1]
        notes = [a for a in self.artists if a.get('direct') in ('cloud', 'peak')]
        spots, top, k = {}, y0 + h, self.pal.spacing
        if notes:
            # Spread glyphs and names settle after these labels and keep clear of them, so they are no marks here (each
            # placement asking for the other's never ended)
            weights = self._weights({id(a) for a in self.artists if a.get('direct') in ('cloud', 'peak') or a.get(
                'free') or a['kind'] == 'text' and a.get('spread') and a.get('glyph')}, notes[0]['size'])
            if any(a['kind'] == 'field' for a in self.artists):
                # A density leaves out only stray points, whose edges count too, as nothing else hides a name's touch
                l, b, r, t = self._boxes({id(a) for a in self.artists if a['kind'] != 'points'}).T
                weights = np.concatenate([weights, *(np.column_stack([u - x0, top - v, np.full(len(l), 40.0)]) for u, v
                                                     in ((l, (b + t) / 2), (r, (b + t) / 2), ((l + r) / 2, b),
                                                         ((l + r) / 2, t)))])
            placements = []
            for a in notes:
                tw, size = self._note_size(a)[0], a['size']
                bh = (text.CAP_HEIGHT + 0.22) * size
                px, py = float(self._tx(a['x'])), float(self._ty(a['y']))
                # Over its middle, or standing on its bar, and under one that hangs from a turned axis
                lift = (bh / 2 + 3.0 * k) * (-1 if self.ylim[0] > self.ylim[1] and a['peaked'] else 1) if (
                    a['direct'] == 'peak') else 0.0
                placements.append((px - tw / 2 - x0, top - (py + lift + bh / 2), tw, bh, px - x0, top - py))
            corners, _, _ = _spread_glyphs(placements, (w, h), weights, pad = 3.0 * k)
            for a, (cx, cy), (_, _, tw, bh, _, _) in zip(notes, corners, placements):
                # The line's middle, as va = 'center' sets it, a little above the box's middle for the descenders
                spots[id(a)] = (cx + x0 + tw / 2, top - cy - bh + 0.22 * a['size'] + text.CAP_HEIGHT * a['size'] / 2)
        self._direct_spots = (key, spots)
        return spots

    def _ytick_width(self, s, size):
        g = self._tick_glyph('y', s)
        if g is None:
            return text.width(s, size, self.pal.tick_bold, tabular = self._numbers['y'])
        left, _, right, _ = self._glyph_extent('y', g)
        return right - left

    def _ytick_columns(self, size):
        """How wide the y tick labels run from their pad, and where each starts past it, in label order: all at once
        in one column, or, staggered, every other label down the axis a column farther out, so that tall glyphs need
        clear only the next label but one."""
        split = self._decimals(self.ylabels, size)
        if split:
            return max(a for a, _ in split) + max(b for _, b in split), [0.0] * len(split)
        widths = [self._ytick_width(s, size) for s in self.ylabels]
        if self._gcols == 1 or len(widths) < 2:
            return max(widths, default = 0.0), [0.0] * len(widths)
        rank = np.argsort(np.argsort(self._ty(self.yticks), kind = 'stable'), kind = 'stable') % 2
        near, far = (max((w for w, r in zip(widths, rank) if r == side), default = 0.0) for side in (0, 1))
        return near + 0.5 * size + far, [near + 0.5 * size if r else 0.0 for r in rank]

    def _decimals(self, labels, size, numbers = None):
        """For y tick labels, or with `numbers` True any column of numbers, that line up on their decimal points: each
        one's width before that point and from it on, in tabular figures, else None."""
        split = text.decimal(labels) if (self._numbers['y'] if numbers is None else numbers) else None
        if not split or self._tick_opts['y'].get('glyphs'):
            return None
        bold = [s in self._yemph or self.pal.tick_bold for s in labels]
        return [(text.width(a, size, b, tabular = True), text.width(rest, size, b, tabular = True))
                for (a, rest), b in zip(split, bold)]

    def _tick_need(self, axis):
        """How long an axis must be for all its tick labels to show, glyphs at their least size: the plot's length as it
        stands, stretched until its closest ticks hold the most that any label reaches toward its neighbor and that
        neighbor reaches back, as categories lie evenly apart. Pairs are what count, as a tall glycan beside a short one
        needs less than two tall ones would."""
        size = self._tick_sizes()['xy'.index(axis)]
        ticks, labels = (self.xticks, self.xlabels) if axis == 'x' else (self.yticks, self.ylabels)
        if not self._tick_opts[axis].get('glyphs') or len(labels) != len(ticks):
            return len(ticks) * size * 1.05
        # Fitting may have left labels out, but the page grows for all, or each pass would leave out more
        ticks, labels = self._full[axis]
        if len(labels) != len(ticks):
            return len(ticks) * size * 1.05
        # Ticks as shares of the axis, from its own scale rather than the page the last layout left, so that a page
        # grown for them comes out the same however often it is laid out
        forward, lim = (self._xwarp[0], self.xlim) if axis == 'x' else (self._ywarp[0], self.ylim)
        lo, hi = forward(np.float64(lim[0])), forward(np.float64(lim[1]))
        pos = (forward(np.asarray(ticks, dtype = float)) - lo) / (hi - lo)
        reach = []
        for s in labels:
            g = self._tick_glyph(axis, s)
            if g is None:
                reach.append((0.6 * size, 0.6 * size))
                continue
            left, bottom, right, top = g.extent(size * text.GLYPH_SYMBOL * text.GLYPH_MIN, self._cut)
            low, high = (bottom, top) if axis == 'y' else (left, right) if self.xrot else ((left - right) / 2,
                                                                                          (right - left) / 2)
            reach.append((-low, high))
        # Staggered labels meet the next but one in their column, twice as far off
        order, step = np.argsort(pos, kind = 'stable'), self._gcols if axis == 'y' else 1
        need = max((reach[a][1] + reach[b][0] for a, b in zip(order[:-step], order[step:])), default = 1.2 * size)
        closest = _gap(pos) * step
        return (need + 0.35 * size) / (closest if math.isfinite(closest) else 1.0)

    def _glyph_room(self, axis):
        """How far an axis's tick labels may reach across from their pad on a page that cannot grow for them: from axes
        at a fixed place to within the page's margin, and on a page held to a window's size, as far as margins may take
        of their cell, as on a page held to its width for labels across it. Infinite where the page grows."""
        held = self.figure._held
        if self._fixed is None and (not held or held == 'width' and axis == 'x'):
            return math.inf
        (left, right, bottom, top), (x, y, w, h) = self._margins(), self.rect
        if axis == 'y':
            labels = self._ytick_columns(self._tick_sizes()[1])[0]
            if self._fixed is None:
                return PLOT_SHARE_MARGINS * self._room[2] - left - right + labels
            return (self.figure.width - x - w - right if self._yright else x - left) + labels
        labels = self._xtick_height()
        if self._fixed is None:
            return PLOT_SHARE_MARGINS * self._room[3] - bottom - top + labels
        return (self.figure.height - y - h - top if self._tick_opts['x'].get('top', False) else y - bottom) + labels

    def _fit_glyphs(self, axis):
        """Shrinks an axis's glyph labels to fit between their ticks, turns x's to run up the page and staggers y's in
        two columns where they still crowd at their least size, and past that leaves out labels as text would, unless
        all must show. On a page that cannot grow, labels also keep within the room it has across: y's stagger only
        where both columns fit there, and labels shrink past their least size, down to half of it, before any is left
        out. True if anything changed."""
        pal, i = self.pal, 'xy'.index(axis)
        ticks, labels = (self.xticks, self.xlabels) if axis == 'x' else (self.yticks, self.ylabels)
        if len(ticks) < 2 or not labels or not self._tick_opts[axis].get('fit', True):
            return False
        size, maker = self._tick_sizes()[i], self._tick_opts[axis]['glyphs']
        pos = np.asarray(self._tx(ticks) if axis == 'x' else self._ty(ticks), dtype = float)
        order = np.argsort(pos, kind = 'stable')
        before = (self._gscale[axis], self.xrot, len(ticks), self._gcols)
        room = self._glyph_room(axis)
        def fits(turned, step):
            # Each label's reach before and after its tick along the axis, the part that scales with the glyph and the
            # part that does not, then the least share of their full size that fits between all neighbors, each pair's
            # need, and the closest gap; on a page that cannot grow, also the largest share whose labels fit across
            reach, across = [], []
            for s in labels:
                g = text.glyph(maker, s, turned)
                if g is None:
                    half = text.width(s, size, pal.tick_bold) / 2 if axis == 'x' and not turned else 0.6 * size
                    reach.append((0.0, 0.0, half, half))
                    if math.isfinite(room):
                        wide = text.width(s, size, pal.tick_bold, tabular = self._numbers[axis])
                        across.append((0.0, wide if axis == 'y' else wide + 0.4 * size if turned else
                                       size * (1.0 + 1.25 * _extra_lines(s))))
                    continue
                left, bottom, right, top = g.extent(size * text.GLYPH_SYMBOL, self._cut)
                reach.append((-bottom, top, 0.0, 0.0) if axis == 'y' else (-left, right, 0.0, 0.0) if turned else
                             ((right - left) / 2, (right - left) / 2, 0.0, 0.0))
                across.append((right - left if axis == 'y' else top - bottom, 0.0))
            share, pairs, least = math.inf, [], math.inf
            for a, b in zip(order[:-step], order[step:]):
                gap = pos[b] - pos[a]
                if gap <= 0:
                    continue
                scaled, fixed = reach[a][1] + reach[b][0], reach[a][3] + reach[b][2] + 0.35 * size
                if scaled:
                    share = min(share, (gap - fixed) / scaled)
                pairs.append((scaled, fixed))
                least = min(least, gap)
            if not math.isfinite(room):
                return share, math.inf, pairs, least
            if step == 1:
                # Text that runs off by itself is no glyph's to make room for
                most = max(v for v, _ in across)
                return share, room / most if most else math.inf, pairs, least
            # Staggered, every other label down the axis lies a column farther out, half the type's size beyond
            rank = np.empty(len(labels), dtype = int)
            rank[order] = np.arange(len(labels)) % 2
            deep = lambda f: size / 2 + sum(max((max(v * f, t) for (v, t), r in zip(across, rank) if r == side),
                                                default = 0.0) for side in (0, 1))
            if deep(1.0) <= room:
                return share, math.inf, pairs, least
            low, high = 0.0, 1.0
            for _ in range(50):
                low, high = ((low + high) / 2, high) if deep((low + high) / 2) <= room else (low, (low + high) / 2)
            return share, low if deep(low) <= room else 0.0, pairs, least
        # A page grown to exactly what the labels need gives back their least size within rounding
        floor = text.GLYPH_MIN * (1 - 1e-9)
        if math.isfinite(room):
            # A page that cannot grow takes the first of one column and two, or of x's lying and turned, that holds the
            # labels at their least size both along the axis and across it, else whichever holds them largest, which
            # may be below that size, down to half of it, before any is left out, as this page has no other way to
            # show them all
            ways = ([(True, 1)] if self._xrot else [(False, 1), (True, 1)]) if axis == 'x' else [(False, 1)] + (
                [(False, 2)] if len(ticks) > 2 else [])
            best = None
            for turned, step in ways:
                found = fits(turned, step)
                if best is None or min(found[:2]) > min(best[2][:2]):
                    best = (turned, step, found)
                if min(found[:2]) >= floor:
                    break
            turned, step, (share, wide, pairs, least) = best
            if axis == 'y':
                self._gcols = step
            elif not self._xrot:
                self.xrot = 90.0 if turned else 0.0
            self._gscale[axis] = min(1.0, max(min(share, wide), text.GLYPH_MIN / 2))
            thin, need = share < self._gscale[axis] * (1 - 1e-9), self._gscale[axis]
        else:
            share, _, pairs, least = fits(axis == 'x' and bool(self.xrot), self._gcols if axis == 'y' else 1)
            turned = share < floor and axis == 'x' and not self.xrot
            if turned:
                self.xrot = 90.0
                share, _, pairs, least = fits(True, 1)
            staggered = share < floor and axis == 'y' and self._gcols == 1 and len(ticks) > 2
            if staggered:
                self._gcols = 2
                share, _, pairs, least = fits(False, 2)
            self._gscale[axis] = min(1.0, max(share, text.GLYPH_MIN))
            # Labels go only once the page has grown all it may, which it does for turned or staggered ones next pass
            thin, need = share < floor and not turned and not staggered, text.GLYPH_MIN
        if thin and not self.show_all[i]:
            k = max(2, int(math.ceil(max((scaled * need + fixed for scaled, fixed in pairs), default = 0.0) / least)))
            setattr(self, axis + 'ticks', ticks[::k])
            setattr(self, axis + 'labels', labels[::k])
        return (abs(self._gscale[axis] - before[0]) > 0.01 * before[0] or self.xrot != before[1]
                or len(getattr(self, axis + 'ticks')) != before[2] or self._gcols != before[3])

    def _lean(self):
        """How far turned x tick labels lie across the page rather than up it, 0 for those that run straight up."""
        return round(abs(math.cos(math.radians(self.xrot))), 12)

    def _xtick_height(self):
        """How far the x tick labels reach below their start."""
        sx = self._tick_sizes()[0]
        labels, tall = self.xlabels, 0.0
        if self._tick_opts['x'].get('glyphs'):
            glyphs = [self._tick_glyph('x', s) for s in labels]
            tall = max((top - bottom for _, bottom, _, top in (self._glyph_extent('x', g) for g in glyphs if g)),
                       default = 0.0)
            labels = [s for s, g in zip(labels, glyphs) if g is None]
            if not labels:
                return tall
        if self.xrot:
            sin, cos = abs(math.sin(math.radians(self.xrot))), self._lean()
            return max(tall, max((text.width(s, sx, self.pal.tick_bold, tabular = self._numbers['x']) * sin +
                                  1.25 * sx * _extra_lines(s) * cos for s in labels), default = 0.0)
                       + sx * 0.4 + text.CAP_HEIGHT * sx * cos)
        return max(tall, sx * (1.0 + 1.25 * max(map(_extra_lines, labels), default = 0)))

    def _coarser(self, axis, n, drop = ()):
        """Automatic ticks along an axis, about n of them and, of dates, without those in `drop`, on every axes sharing
        it, so that their ticks and grid stay one whether or not their labels show."""
        for ax in self._share[axis]:
            ax._tick_n[axis], ax._date_drop[axis] = n, ax._date_drop[axis] | set(drop)
            ax._ticks(axis)

    def _ridge_width(self):
        """Room the ridges' names take left of the axes, or nothing without any."""
        pal = self.pal
        if not self._ridge_labels:
            return 0.0
        k = pal.spacing
        return 8.0 * k + max(text.width(text.spaced(pal, s), 7.8 * k if pal.caps else pal.tick_size + k,
                                        pal.text_bold, 0.9 if pal.caps else 0.0) for s in self._ridge_labels)

    def _ylabel_room(self):
        """Room the y axis name takes beside the tick labels."""
        size, pad = self._label_size['y'] or self.pal.label_size, self._label_pad['y']
        if not self.ylabel:
            return 0.0
        lines = 1.25 * _extra_lines(self.ylabel)
        # The name's baseline sits `pad` beyond the tick labels, and its glyphs a size beyond that
        # `pad` runs to the name's lowest glyph, which faces the tick labels: a descender, or deeper, a subscript
        low = 0.37 if any(rise < 0 for _, rise, _ in text.runs(self.ylabel)) else 0.22
        return size * (1.7 + lines) if pad is None else pad + size * (1.0 + lines + low)

    def _scale_labels(self, ticks, stacked = False):
        """What a color bar's ticks say: numbers, or dates with what each leaves unsaid where that changes, such as the
        year, on a line of its own if `stacked`."""
        if not self._cbar['source']._scale['dated']:
            return _minus(self.pal, tick_labels(ticks))
        if stacked:
            return date_labels(ticks)
        said = [s.split('\n') for s in date_labels(ticks)]
        return [' '.join(v[::-1]) if ':' in v[0] else (', ' if ' ' in v[0] else ' ').join(v) for v in said]

    def _colorbar_width(self):
        """Room a colorbar at the right takes, past the tick labels: bar, its ticks, and its label."""
        source = self._cbar['source']
        dated = source._scale['dated']
        ticks = (date_ticks if dated else nice_ticks)(source._scale['lo'], source._scale['hi'], 5)
        label = self.pal.label_size * 1.6 if self._cbar['label'] else 0.0
        k = self.pal.spacing
        labels = self._scale_labels(ticks)
        split = self._decimals(labels, 8.4 * k, not dated)
        widest = (max(a for a, _ in split) + max(b for _, b in split) if split else
                  max(text.width(s, 8.4 * k, tabular = True) for s in labels))
        return 12.0 * k + COLORBAR_WIDTH * k + 5.0 * k + widest + label

    def _margins(self):
        """Room the decorations need around the plot area, in points: left, right, bottom, top."""
        pal = self.pal
        off, xtl, xpad = self._tick_room('x')
        _, ytl, ypad = self._tick_room('y')
        sy = self._tick_sizes()[1]
        yw = self._ytick_columns(sy)[0]
        k = pal.spacing
        left, right, bottom, top = 3.0 * k, 3.0 * k, 3.0 * k, 3.0 * k
        if self._pictured():
            left, right, bottom, top = self._beside('left'), self._beside('right'), 0.0, 0.0
        if self._polar:
            left, right, bottom, top = (3.0 * k + v for v in self._rim()[2])
        # Ticks left without labels still reach out from their axis line
        yside = ypad + yw if self.ylabels else off + ytl
        if self.yticks is not None and len(self.yticks) and not self._polar:
            if self._yright:
                right += yside
            else:
                left += yside
        above = self._tick_opts['x'].get('top', False)
        if self._polar:
            pass
        elif len(self.xticks) and above:
            bottom += off + xtl
            top += self._tick_opts['x'].get('pad', 5.0 * k) + self._xtick_height() if self.xlabels else 0.0
        elif len(self.xticks):
            bottom += xpad + self._xtick_height() if self.xlabels else off + xtl
        if self.ylabel and not self._polar:
            # A spine held away from the data takes room even without tick labels
            room = self._ylabel_room() + (0.0 if len(self.yticks) else off)
            if self._yright:
                right += room
            else:
                left += room
        if self.xlabel:
            size, gap = self._label_size['x'] or pal.label_size, self._label_pad['x']
            lines = 1.25 * _extra_lines(self.xlabel)
            bottom += size * (1.7 + lines) if gap is None else gap + size * (1.15 + lines)
            bottom += 0.0 if len(self.xticks) else off
        left += self._ridge_width()
        # Text placed at an axes fraction above the plot, such as a note over it, takes its room as a title does
        top += self._notes_above()
        if self.title_text:
            pad = 8.0 * k if self._title_pad is None else self._title_pad
            top += self._title_extent()[1] + pad
        if self._legend_keep and self._legend_loc in ('below', 'right'):
            tw, th = self._legend_size or self._legend_natural()
            if self._legend_loc == 'below':
                bottom += th + 8.0 * k
            else:
                right += tw + 18.0 * k
        # Labels at line ends reach past the plot on its right, ahead of a legend or a color bar there
        right += self._direct_room
        if self._cbar and self._cbar['loc'] == 'right':
            right += self._colorbar_width()
        return left, right, bottom, top + self._lead

    def _rim(self):
        """What stands around polar axes' circle: each tick label as (label, drawing, x and y of its middle from the
        circle's, width, height), clear of the axis line, where y's name starts, and how far past the circle's square
        all of it reaches, as (left, right, bottom, top). The circle is as large as the last placing made it, or a
        guess before the first."""
        pal, R = self.pal, self._radius or 100.0
        size, clear = self._tick_sizes()[0], R + self._tick_room('x')[2]
        out, over = [], [0.0] * 4
        def reach(x, y, w, h):
            ends = w / 2 - x - R, x + w / 2 - R, h / 2 - y - R, y + h / 2 - R
            over[:] = [max(u, v) for u, v in zip(over, ends)]
        for (ux, uy), s in zip(self._ways(), self.xlabels):
            g = self._tick_glyph('x', s)
            left, bottom, right, top = self._glyph_extent('x', g) if g else (
                0.0, 0.0, text.width(s, size, pal.tick_bold, tabular = self._numbers['x']),
                (text.CAP_HEIGHT + 1.25 * _extra_lines(s)) * size)
            tw, th = right - left, top - bottom
            # As near as its box comes without its nearest corner or side passing the line
            low, far = clear, clear + tw + th
            for _ in range(30):
                mid = (low + far) / 2
                near = math.hypot(max(abs(ux) * mid - tw / 2, 0.0), max(abs(uy) * mid - th / 2, 0.0))
                low, far = (mid, far) if near < clear else (low, mid)
            out.append((s, g, ux * far, uy * far, tw, th))
            reach(ux * far, uy * far, tw, th)
        way, size = self._scale_way(), self._label_size['y'] or pal.label_size
        name = math.sin(way) * (clear + 0.8 * size), math.cos(way) * (clear + 0.8 * size)
        if self.ylabel:
            tw = self._axis_name_widths(size)[1]
            reach(name[0] + tw / 2, name[1], tw, size)
        return out, name, over

    def _ways(self):
        """The way each x tick of polar axes lies from the middle, as (x, y) of length 1."""
        lo, hi = self.xlim
        angles = [(v - lo) / (hi - lo) * math.tau * (1 if self._polar[2] else -1) for v in self.xticks]
        return [(math.sin(v), math.cos(v)) for v in angles]

    def _fit_rim(self):
        """Fit polar axes' tick labels to the circle as the last placing made it: a coarser step where numbers would
        meet. True if anything changed."""
        was, self._radius = self._radius, float(self.rect[2] / 2)
        boxes = [v[2:] for v in self._rim()[0]]
        room = 4.0 * self.pal.spacing
        meet = len(boxes) > 3 and any(abs(a[0] - b[0]) < (a[2] + b[2]) / 2 + room and
                                      abs(a[1] - b[1]) < (a[3] + b[3]) / 2 + 1.0
                                      for a, b in zip(boxes, boxes[1:] + boxes[:1]))
        if meet and self._xticks is None and not self._cats['x']:
            self._tick_n['x'] = len(boxes) - 1
            self._ticks('x')
            return True
        return was is None or abs(self._radius - was) > 0.5

    def _scale_way(self):
        """The angle, clockwise from the top, at which polar axes write y's numbers: midway between two ticks on the
        right, where the fewest marks lie, and of those the one nearest to the upper right."""
        lo, hi = self.xlim
        way = 1 if self._polar[2] else -1
        turn = lambda v: np.mod((np.asarray(v, dtype = float) - lo) / (hi - lo) * way, 1.0) * math.tau
        at = np.sort(turn(self.xticks)) if len(self.xticks) else np.array([0.0])
        mids = np.mod(at + np.diff(np.r_[at, at[0] + math.tau]) / 2, math.tau)
        mids = mids[np.sin(mids) > 0.3] if (np.sin(mids) > 0.3).any() else np.array([math.pi / 4])
        # What lies within reach of each, where a bar covers its whole width
        held = [turn(np.atleast_1d(a['x'])) for a in self.artists if a['kind'] in ('points', 'vsegs', 'stems')]
        held += [turn(np.add.outer(a['x'], np.linspace(-0.5, 0.5, 9) * np.max(a['w'], initial = 0.0)).ravel())
                 for a in self.artists if a['kind'] == 'bars']
        held = np.concatenate(held or [np.zeros(0)])
        held = held[np.isfinite(held)]
        near = [int((np.abs(np.mod(held - m + math.pi, math.tau) - math.pi) < 0.12).sum()) for m in mids]
        return float(mids[min(range(len(mids)), key = lambda i: (near[i], abs(mids[i] - math.pi / 4)))])

    def _draw_rim(self, c):
        """Polar axes' tick labels around the circle and y's numbers on its rings, with y's name past the rim."""
        pal, (x0, y0, w, _), (labels, name, _) = self.pal, self.rect, self._rim()
        cx, cy, (size, ysize) = x0 + w / 2, y0 + w / 2, self._tick_sizes()
        rgb = pal.color(pal.tick_color or pal.muted)
        for s, g, x, y, tw, th in labels:
            n = len(c.ops)
            if g:
                left, bottom, _, _ = self._glyph_extent('x', g)
                text.draw_glyph(c, g, cx + x - tw / 2 - left, cy + y - th / 2 - bottom, size * text.GLYPH_SYMBOL *
                                self._gscale['x'], (1.0, 1.0, 1.0) if pal.is_dark else None)
            else:
                text.draw(c, cx + x, cy + y, s, size, pal.color(self._xemph[s]) if s in self._xemph else rgb,
                          s in self._xemph or pal.tick_bold, ha = 'center', va = 'center', tabular = self._numbers['x'])
            marks.tag(c, n, name = 'x label ' + s)
            if getattr(c, 'hover', False) and s and not self._numbers['x']:
                marks.tag(c, n, hover = ((s, ), ()), tick = True)
        # Within the rim where that is an axis line, which a number on it would cut, and from there inward each number
        # that stands clear of the last
        way, last = self._scale_way(), math.inf
        most = w / 2 + (self._tick_room('x')[0] - 0.9 * ysize - pal.spine_width if 'bottom' in self._spines() else 0.0)
        for r, s in sorted(((min(float(self._ty(v) - y0) / 2, most), s) for v, s in zip(self.yticks, self.ylabels)),
                           reverse = True):
            if last - r > 1.2 * ysize and r > 0.5 * ysize:
                last, n = r, len(c.ops)
                text.draw(c, cx + r * math.sin(way), cy + r * math.cos(way), s, ysize, pal.color(
                    self._yemph[s]) if s in self._yemph else rgb, s in self._yemph or pal.tick_bold, ha = 'center',
                          va = 'center', tabular = self._numbers['y'], halo = 0.25 * ysize,
                          halo_color = pal.color('paper'))
                marks.tag(c, n, name = 'y label ' + s)
        if self.ylabel:
            n = len(c.ops)
            text.draw(c, cx + name[0], cy + name[1], text.spaced(pal, self.ylabel), self._label_size['y'] or
                      pal.label_size, pal.color(pal.label_color or pal.ink), pal.label_bold, ha = 'left', va = 'center',
                      tracking = 0.9 if pal.caps else 0.0)
            marks.tag(c, n, name = 'y name')

    def _notes_above(self):
        """How far text placed at an axes fraction above the plot area (y above 1) reaches above it, in points; the
        title goes over it. The plot's height is the one the last pass placed (`_note_h`), and before the axes are
        placed most of the page's, so that every layout starts from the same guess."""
        pal, room = self.pal, 0.0
        h = 0.7 * self.figure.height if self._note_h is None else self._note_h
        for a in self.artists:
            if a['kind'] != 'text' or not a['frac'] or a['rotation'] or not a['y'] > 1.0 or a['va'] == 'top':
                continue
            size = a['size'] or pal.tick_size
            lines = str(a['s']).count('\n') + 1
            tall = (lines - 1) * a['linespacing'] * size + 1.2 * size
            room = max(room, (a['y'] - 1.0) * h + (tall / 2 if a['va'] == 'center' else tall))
        return room + (self._header(h)[1] + self._rows()[1] if self._pictured() else 0.0)

    def _beside(self, side):
        """The room that a ladder, bands, and the names of rows of lanes take on one side of a picture, in points."""
        pal, k, reach = self.pal, self.pal.spacing, 0.0
        for a in self.artists:
            size = a.get('size') or pal.tick_size
            if a['kind'] == 'rungs' and a['side'] == side:
                wide = max([text.width(s, size, pal.tick_bold) for s, _, _ in a['at']] + [
                    text.width(a['unit'], size, pal.tick_bold) if a['unit'] else 0.0], default = 0.0)
                reach = max(reach, (RUNG[2] + RUNG[3]) * k + wide)
            elif a['kind'] == 'lanes' and side == 'left':
                reach = max(reach, 6.0 * k + max(text.width(s, self._rows()[0], pal.tick_bold) for s, _ in a['rows']))
        return reach

    def _rows(self):
        """The type size of the rows of conditions over a picture's lanes, smaller than asked where a word would leave
        its lanes, and the room that all rows take, in points."""
        pal, k, found = self.pal, self.pal.spacing, [a for a in self.artists if a['kind'] == 'lanes']
        if not found:
            return pal.tick_size, 0.0
        size = min(a['size'] or pal.tick_size for a in found)
        # Of the width that the last pass placed, which every layout starts without
        each = self.rect[2] / abs(self.xlim[1] - self.xlim[0]) if self._note_h is not None else math.inf
        for a in found:
            pitch = _gap(a['x']) if len(a['x']) > 1 else self._pictured()['pic'].crop[2]
            for _, cells in a['rows']:
                for s, i, j in _merged(cells):
                    room = (abs(a['x'][j] - a['x'][i]) + pitch) * each - 2.0 * k
                    size = min(size, max(TICK_MIN, size * room / max(text.width(s, size, pal.tick_bold), 1e-6)))
        return size, 4.0 * k + 1.6 * size * sum(len(a['rows']) for a in found)

    def _header(self, h):
        """How high over the bottom of a picture `h` points tall a ladder's unit stands, and how far past its top it
        reaches, in points."""
        a = next((a for a in self.artists if a['kind'] == 'rungs' and a['unit'] and a['at']), None)
        if a is None:
            return 0.0, 0.0
        size, (hi, lo) = a['size'] or self.pal.tick_size, self.ylim
        tops = [(hi - (u + v) / 2) / (hi - lo) * h for _, u, v in a['at'] if min(lo, hi) <= (u + v) / 2 <= max(lo, hi)]
        base = max(tops, default = h) + 0.85 * size
        return base, max(0.0, base + text.CAP_HEIGHT * size - h)

    def _legend_scale(self):
        """Points per unit of a legend's layout, and the size of its names: the palette's own, or as large as asked with
        all else in proportion."""
        pal, size = self.pal, self._legend_asked.get('size')
        own = 7.4 * pal.spacing if pal.caps else pal.tick_size - 0.5 * pal.spacing
        return (pal.spacing, own) if size is None else (pal.spacing * size / own, size)

    def _legend_entries(self, items = None, room = None):
        """Each item's text size, tracking, shown text, width, glyph or None, and how much taller than a row it is, in
        legend order: of the items the legend shows, or of `items`. A text wider than `room` points, where one is given,
        wraps at its words."""
        pal = self.pal
        unit, size = self._legend_scale()
        track = 0.7 if pal.caps else 0.0
        out, (wide, measures) = [], self._legend_swatch()
        shown = [self._items()[i] for i in self._legend_keep] if items is None else items
        for s, rgb, kind, marker, area in shown:
            # Its rows are of one height, but where a glyph needs more
            name, shown = s, text.spaced(pal, s).replace('\n', ' ')
            header = kind == 'header'
            more = 0.0 if header or s not in measures else max(0.0, measures[s] + (2.0 - LEGEND_ROW) * unit)
            g = None if header or not self._legend_glyphs else text.glyph(self._legend_glyphs, s)
            if g is None:
                bold = pal.text_bold or header or name in self._legend_bold
                swatch = 0.0 if header else 18.0 * unit + wide
                if room is not None and text.width(shown, size, bold, track) + swatch > room:
                    shown = _wrap_words(shown, size, bold, room - swatch, track)
                out.append((shown, rgb, kind, marker, area, text.width(shown, size, bold, track) + swatch, None,
                            max(more, 1.25 * size * shown.count('\n'))))
                continue
            left, bottom, right, top = g.extent(size * text.GLYPH_SYMBOL, self._legend_cut() is not None or self._cut)
            out.append((shown, rgb, kind, marker, area, right - left + 18.0 * unit + wide, g,
                        max(more, top - bottom + 4.0 * unit - LEGEND_ROW * unit)))
        return size, track, out

    def _legend_swatch(self):
        """How much wider than usual a legend's swatches are, and how wide each point is that says what a size stands
        for, by its name: as large as in the plot, as it would otherwise stand for another number."""
        names = {name for ax in self._served for name in ax._measures}
        measures = {s: math.sqrt(area * self.pal.point_scale) for s, _, kind, _, area in self._items()
                    if kind == 'point' and area and s in names}
        return max([0.0, *(v - 12.0 * self._legend_scale()[0] for v in measures.values())]), measures

    def _items(self):
        """The legend's entries: the axes' own, or those of all axes it stands for, each once and after the one that it
        follows on its own axes, where a name in one color is the same series whatever its marks on other axes, or those
        asked for by `entries`, a name alone as the series of that label show it."""
        if len(self._served) == 1 and self._legend_given is None:
            return self.legend_items
        out = []
        for ax in self._served:
            at = 0
            for item in ax.legend_items:
                same = _same_series(item, [v for v in out if v == item or v not in ax.legend_items])
                if same is None:
                    out.insert(at, item)
                at = out.index(same or item) + 1
        if self._legend_given is None:
            return out
        return [v for given in self._legend_given for v in ([given] if given[1] or given[2] == 'header' else [
            item for item in out if item[0] == given[0] and item[2] != 'header'])]

    def _legend_span(self):
        """Left end and width of the plots a legend below or above serves, then of the room it has there, their cells;
        under a panel's heading it starts where the heading does."""
        out = []
        for box in ('rect', '_room'):
            boxes = [getattr(ax, box) for ax in self._served]
            lo = min(v[0] for v in boxes)
            out += [lo, max(v[0] + v[2] for v in boxes) - lo]
        head = self.figure._head_over(self._served) if self._legend_loc == 'above' else None
        if head is not None:
            pad = 3.0 * self.pal.spacing
            out = [head, out[0] + out[1] - head, head - pad, out[2] + out[3] - head + pad]
        return out

    def _legend_cut(self):
        """The color of the cut under a legend's glyphs: a sticker's white on a dark page, the page's own color as a
        halo over a plot, or None."""
        if self.pal.is_dark:
            return 1.0, 1.0, 1.0
        return self.pal.color('paper') if self._legend_over() else None

    def _legend_over(self):
        """Whether the legend lies over a plot: in a corner of its own, or placed on the page inside any."""
        if self._legend_loc is None or isinstance(self._legend_loc, str):
            return self._legend_loc not in LEGEND_SIDES
        x, y = self._legend_spot()[:2]
        return any(ax.rect[0] <= x <= ax.rect[0] + ax.rect[2] and ax.rect[1] <= y <= ax.rect[1] + ax.rect[3]
                   for ax in self.figure.axes)

    def _legend_spot(self):
        """Where a legend placed on the page lies, on the page or on the region of the composed panel that brought it:
        the place asked for, in page points, and how wide it may run from there to the page's margin."""
        (x, y), asked, margin = self._legend_loc, self._legend_asked, 3.0 * self.pal.spacing
        left, bottom, right, top = self.figure._sheet(self.figure._brought_by(self._legend_call))
        x, y = ((left + x * UNITS['mm'], top - y * UNITS['mm']) if asked['unit'] == 'mm' else
                (left + x * (right - left), bottom + y * (top - bottom)))
        return x, y, {None: right - x, 'left': right - x, 'right': x - left,
                      'center': 2 * min(x - left, right - x)}[asked['ha']] - margin

    def _legend_room(self):
        """How wide a legend's entry may be: as wide as asked, or once the axes are placed below or above the plot its
        axes' cell less the page's margin, inside it the plot's width, and on the page as far as its margin; None
        elsewhere, where entries keep one line."""
        loc, width = self._legend_loc, self._legend_asked.get('width')
        if width is not None:
            return width * (UNITS['mm'] if self._legend_asked['unit'] == 'mm' else self.figure.width)
        if self._room[2] <= 1.0 or loc == 'right':
            return None
        if not isinstance(loc, str):
            return max(self._legend_spot()[2], 1.0)
        return self._legend_span()[3] - 6.0 * self.pal.spacing if loc in LEGEND_ROWS else (
            self.rect[2] - 18.0 * self.pal.spacing)

    def _legend_natural(self):
        """Legend size before the axes are placed: one row or one column."""
        _, _, entries = self._legend_entries()
        widths, row, extra = [e[5] for e in entries], LEGEND_ROW * self._legend_scale()[0], [e[7] for e in entries]
        return ((max(widths), row * len(widths) + sum(extra)) if self._legend_loc == 'right' else
                (sum(widths), row + max(extra)))

    def _legend_grid(self):
        """Offsets of the legend's items from its top left to the middle of their rows, less half a row, wrapped to the
        axes, and the legend's total size."""
        _, _, w, h = self.rect
        loc, columns, k = self._legend_loc, self._legend_asked.get('columns'), self._legend_scale()[0]
        _, _, entries = self._legend_entries(room = self._legend_room())
        widths, extra = [e[5] for e in entries], [e[7] for e in entries]
        row = LEGEND_ROW * k
        if columns:
            # Row by row, each column as wide as its widest entry
            wide = [max(widths[i::columns]) for i in range(min(columns, len(widths)))]
            tall = [max(extra[i:i + columns]) for i in range(0, len(extra), columns)]
            spots = [(sum(wide[:i % columns]) + 14.0 * k * (i % columns), (n := i // columns) * row + sum(tall[:n]) +
                      tall[n] / 2) for i in range(len(widths))]
            return spots, (sum(wide) + 14.0 * k * (len(wide) - 1), row * len(tall) + sum(tall))
        placed = not isinstance(loc, str)
        if placed or loc in LEGEND_ROWS:
            if placed or self._legend_asked.get('width') is not None:
                w = self._legend_room()
            else:
                # An entry wider than the plot takes the width of the axes' cell, within which the legend then stays
                _, w, _, room = self._legend_span()
                w = max(w, min(max(widths, default = 0.0), room - 6.0 * self.pal.spacing))
            spots, lines, x, y, end = [], [0.0], 0.0, 0.0, 0.0
            for v, more in zip(widths, extra):
                if x and x + v > w:
                    x, y = 0.0, y + row
                    lines.append(0.0)
                lines[-1] = max(lines[-1], more)
                spots.append((x, y, len(lines) - 1))
                end = max(end, x + v)
                x += v + 14.0 * k
            # A line takes what its tallest glyph adds, and those above it push it down
            spots = [(x, y + sum(lines[:n]) + lines[n] / 2) for x, y, n in spots]
            return spots, (end if placed else w if y else sum(widths) + 14.0 * k * (len(widths) - 1),
                           y + row + sum(lines))
        per = max(1, int(h // row)) if loc == 'right' else len(widths)
        tall = any(extra) and loc == 'right'
        spots, offset, total_h, start = [], 0.0, 0.0, 0
        while start < len(widths):
            end = start + 1
            # A column holds as many rows as the axes' height does, fewer where glyphs make them taller
            while end < len(widths) and ((end + 1 - start) * row + sum(extra[start:end + 1]) <= h if tall else
                                         end - start < per):
                end += 1
            for i in range(start, end):
                spots.append((offset, (i - start) * row + sum(extra[start:i]) + extra[i] / 2))
            total_h = max(total_h, (end - start) * row + sum(extra[start:end]))
            offset += max(widths[start:end]) + 12.0 * k
            start = end
        return spots, (offset - 12.0 * k, total_h)

    def _fit_labels(self):
        """Turn tick labels that would collide, thin those that would still collide, wrap the legend, and move or make
        room for annotations that would leave the page. True if anything changed."""
        pal = self.pal
        changed = False
        # A title with other columns to its right fits its cell, which is known once the axes are placed
        grid = self.figure._grid
        if self.title_text and self._fixed is None and grid is not None and self._cell[1] + self._span[1] < grid[1]:
            edge = self._room[0] + self._room[2]
            changed = self._title_room is None or abs(edge - self._title_room) > 0.5
            self._title_room = edge
        # Beside other columns, and on a page that cannot grow across (held to a window, or axes placed by hand), a
        # title too long for it wraps at its words, as a note above the plot does
        if self._title_raw and self._title_glyph() is None and (
                self.figure._held or self._fixed is not None or self._title_room is not None):
            right = min(self.figure.width - 3.0 * pal.spacing, math.inf if self._title_room is None else
                        self._title_room)
            wrapped = _wrap_words(self._title_raw, self._title_size(), pal.title_bold, right - self.rect[0])
            if wrapped != self.title_text:
                self.title_text = wrapped
                changed = True
        sx, sy = self._tick_sizes()
        glyphs = {axis: bool(self._tick_opts[axis].get('glyphs')) for axis in 'xy'}
        if self._polar:
            changed = self._fit_rim() or changed
        for axis in (axis for axis in 'xy' if glyphs[axis] and not self._polar):
            changed = self._fit_glyphs(axis) or changed
        fits = self._tick_opts['x'].get('fit', True) and not glyphs['x'] and not self._polar
        if len(self.xticks) > 1 and self.xlabels and fits:
            gap = _gap(self._tx(self.xticks))
            widest = max(text.width(s, sx, pal.tick_bold, tabular = self._numbers['x']) for s in self.xlabels)
            # Numbers and dates that crowd take a coarser step, as a number reads best lying and turned dates would read
            # badly with their second lines; only the first date and those where the year or the day changes carry one,
            # so each pair of neighbors is measured
            free = self._xticks is None and not self._xrot and (self._dated('x') or not self._cats['x'])
            dates = free and self._dated('x')
            def crowded():
                px = [float(v) for v in self._tx(self.xticks)]
                half = [text.width(s, sx, pal.tick_bold, tabular = self._numbers['x']) / 2 for s in self.xlabels]
                order = sorted(range(len(px)), key = px.__getitem__)
                return any(half[a] + half[b] + 6.0 * pal.spacing > px[b] - px[a] for a, b in zip(order, order[1:]))
            n = len(self.xticks)
            while free and n > 2 and len(self.xticks) > 1 and crowded():
                n -= max(1, n // 8)
                self._coarser('x', n)
                changed = True
            if free:
                gap = _gap(self._tx(self.xticks)) if len(self.xticks) > 1 else math.inf
                widest = 0.0 if len(self.xticks) < 2 or not crowded() else max(
                    text.width(s, sx, pal.tick_bold, tabular = self._numbers['x']) for s in self.xlabels)
            # A date at an end of the axis whose label, wide with its second line, would run off the page or into the
            # y tick labels at the plot's corner, or a y name longer than the plot is tall, is left out, where limits
            # set by hand or a turned axis put one there
            _, _, xpad = self._tick_room('x')
            _, _, ypad = self._tick_room('y')
            x0, y0 = self.rect[:2]
            size = self._label_size['y'] or pal.label_size
            corner = not self._tick_opts['x'].get('top', False) and (
                bool(self.ylabels) and min(self._ty(self.yticks), default = math.inf) < y0 - xpad + 0.6 * sy or
                bool(self.ylabel) and self._axis_name_widths(size)[1] > self.rect[3] + 2 * xpad)
            while dates and len(self.xticks) > 2:
                px = [float(v) for v in self._tx(self.xticks)]
                half = [text.width(s, sx, pal.tick_bold) / 2 for s in self.xlabels]
                i, j = int(np.argmin(px)), int(np.argmax(px))
                edge = (x0 - ypad if corner and not self._yright else 3.0 * pal.spacing,
                        x0 + self.rect[2] + ypad if corner and self._yright else
                        self.figure.width - 3.0 * pal.spacing)
                out = i if px[i] - half[i] < edge[0] - 0.5 else j if px[j] + half[j] > edge[1] + 0.5 else None
                if out is None:
                    break
                self._coarser('x', self._tick_n['x'], [self.xticks[out]])
                changed = True
            # Two dates left that still run off the page, or any other lying label that does, or a turned one that
            # leans off it, take room on it, as annotations do, where it can grow
            lying = not self.xrot and widest + 6.0 * pal.spacing <= gap
            leaning = bool(self.xrot) and self._lean() > 0.0
            if (dates or lying or leaning) and self.xticks and not self.figure._held:
                # A turned label ends at its tick, below the axes, or starts there, above them
                left = (0.5 if not leaning else self._lean() * ((self.xrot > 0) != self._tick_opts['x'].get(
                    'top', False)))
                right = 0.5 if not leaning else self._lean() - left
                ends = [(float(v) - w * left, float(v) + w * right) for v, w in zip(
                    self._tx(self.xticks), (text.width(s, sx, pal.tick_bold, tabular = self._numbers['x'])
                                            for s in self.xlabels))]
                for side, past in enumerate((3.0 * pal.spacing - min(u for u, _ in ends),
                                             max(v for _, v in ends) - self.figure.width + 3.0 * pal.spacing)):
                    if past > (0.5 if dates else 3.0 * pal.spacing):
                        self._over[side] += past
                        changed = True
            if not self.xrot and widest + 6.0 * pal.spacing > gap:
                # Names that their caller broke into lines are meant to lie flat, and take a little smaller type for it
                if free or not any(map(_extra_lines, self.xlabels)) or not self._smaller('x', (
                        gap - 6.0 * pal.spacing) / widest):
                    self.xrot = 90.0
                changed = True
            # On a page that cannot grow, labels of words that would run past their room turned lie flat instead, in
            # lines broken at their words, at a smaller size down to TICK_MIN where a word is wider than its place
            if self.xrot == 90.0 and not self._xrot and self._xtick_height() > self._glyph_room('x'):
                room = gap - 6.0 * pal.spacing
                word = max(text.width(w, sx, pal.tick_bold) for s in self.xlabels for w in str(s).split())
                size = sx if word <= room else max(min(TICK_MIN, sx), sx * room / word)
                wrapped = [_wrap_words(s, size, pal.tick_bold, room) for s in self.xlabels]
                # A size scaled to the widest word gives back the room within rounding
                if max(text.width(s, size, pal.tick_bold) for s in wrapped) <= room + 1e-9:
                    self.xlabels, self.xrot = wrapped, 0.0
                    self._tick_shrink['x'] *= size / sx
                    changed = True
                else:
                    # Else they stay turned, broken at their words to the room the page leaves them, at the largest
                    # size down to TICK_MIN at which their lines stand side by side between the ticks
                    reach = self._glyph_room('x')
                    for size in np.linspace(sx, min(TICK_MIN, sx), 9):
                        wrapped = [_wrap_words(s, size, pal.tick_bold, reach - 0.4 * size) for s in self.xlabels]
                        if (max(text.width(s, size, pal.tick_bold) for s in wrapped) <= reach - 0.4 * size and
                                1.25 * size * max(_extra_lines(s) + 1 for s in wrapped) <= room):
                            self.xlabels = wrapped
                            self._tick_shrink['x'] *= size / sx
                            changed = True
                            break
            if self.xrot and gap < sx * 1.05 and not self.show_all[0]:
                k = int(math.ceil(sx * 1.05 / gap))
                self.xticks, self.xlabels = self.xticks[::k], self.xlabels[::k]
                changed = True
        if (len(self.yticks) > 1 and self.ylabels and not self.show_all[1] and self._tick_opts['y'].get('fit', True)
                and not glyphs['y']):
            # Numbers and dates that crowd take a coarser step, a date's label as tall as its lines
            n, tall = len(self.yticks), lambda: sy * (1.05 + 1.25 * max(map(_extra_lines, self.ylabels), default = 0))
            free = self._yticks is None and (self._dated('y') or not self._cats['y'])
            while free and n > 2 and len(self.yticks) > 1 and _gap(self._ty(self.yticks)) < tall():
                n -= max(1, n // 8)
                self._coarser('y', n)
                changed = True
            gap = _gap(self._ty(self.yticks))
            if gap < sy * 1.05:
                # Names take smaller type before any of them goes
                if free or not self._smaller('y', gap / (1.05 * sy)):
                    k = int(math.ceil(sy * 1.05 / gap))
                    self.yticks, self.ylabels = self.yticks[::k], self.ylabels[::k]
                changed = True
        if self._legend_keep and self._legend_loc:
            size = self._legend_grid()[1]
            # A legend on the right that would take more than two fifths of its cell's width goes below the plot, where
            # it wraps to the plot's width, rather than squeezing the plot to a sliver or running off the page
            if (self._legend_loc == 'right' and self._fixed is None and
                    size[0] + 18.0 * pal.spacing > LEGEND_RIGHT_SHARE * self._room[2]):
                self._legend_loc, self._legend_size = 'below', None
                size = self._legend_grid()[1]
            if self._legend_size is None or max(abs(u - v) for u, v in zip(size, self._legend_size)) > 0.5:
                self._legend_size = size
                changed = True
        # Labels at line ends take the room they reach past the plot's right
        room = max([float(self._tx(a['x'])) + a['dx'] + self._note_size(a)[0] - self.rect[0] - self.rect[2]
                    for a in self.artists if a.get('direct') == 'end'] + [0.0])
        # Where they would take more of the cell's width than a legend on the right may, as on a narrow window, the
        # legend names their series instead
        if room > LEGEND_RIGHT_SHARE * self._room[2] and self._fixed is None:
            self.artists = [a for a in self.artists if not a.get('direct')]
            self._legend_keep, self._legend_size = [] if self._merged else [
                i for i in range(len(self._items())) if i not in self._entitled], None
            self._legend_loc = self._legend_fallback
            room = 0.0
            changed = True
        if abs(room - self._direct_room) > 0.5:
            self._direct_room = room
            changed = True
        page = self.figure.width
        # A note at an axes fraction above the plot wraps at its words to the page's width, from its text as given
        for a in self.artists:
            if a['kind'] != 'text' or not a['frac'] or a['rotation'] or not a['y'] > 1.0:
                continue
            raw = a.setdefault('raw', a['s'])
            px = self.rect[0] + a['x'] * self.rect[2]
            room = {'left': page - 3.0 - px, 'right': px - 3.0}.get(a['ha'], 2.0 * min(px, page - px) - 6.0)
            wrapped = (_wrap_even if a.get('wide') else _wrap_words)(
                raw, a['size'] or pal.tick_size, pal.text_bold if a['bold'] is None else a['bold'],
                min(room, a.get('wide') or math.inf))
            if wrapped != a['s']:
                a['s'] = wrapped
                changed = True
        # Notes above the plot take their room from its height, which their room changes, so the layout goes on until
        # the height they were measured on holds
        if (self._notes_above() or self._pictured()) and (self._note_h is None or
                                                          abs(self.rect[3] - self._note_h) > 0.05):
            self._note_h = self.rect[3]
            changed = True
        over = [0.0, 0.0]
        # What the right side lacks for all but glycan labels, whose drawings replace them, for Figure._width_unlabeled
        self._over_plain = -math.inf
        if self.title_text:
            # Past the page, or past its cell and what that has grown by already
            end = self.rect[0] + self._title_extent()[0]
            over[1] = self._over_plain = end - (page - 3.0)
            if self._title_room is not None:
                over[1] = max(over[1], end - self._title_room - self._over[1])
        for a in self.artists:
            if (a['kind'] != 'text' or a['rotation'] or a['frac'] or a['ha'] == 'center' or not math.isfinite(a['x'])
                    or a['spread'] and a.get('glyph') or a.get('direct') or a.get('free')):
                continue
            tw = self._note_size(a)[0]
            px, gap = float(self._tx(a['x'])), abs(a['dx']) + 3.0
            natural_right = a['ha'] == 'left'
            # On its own side a label reaches as far as its offset takes it, which may point back across its point (a
            # part of a label laid out beside another, such as a loss written right of a drawing): measured from the
            # offset's size, such a label read as running past the page and was turned over onto what lies left of it
            over_right = px + (a['dx'] + 3.0 if natural_right else gap) + tw - (page - 3.0)
            over_left = tw + (3.0 - a['dx'] if not natural_right else gap) - (px - 3.0)
            # The label's own side if it fits, else the other side if that fits, else whichever side overflows less. A
            # glycan drawing always grows rightward from its label's anchor, so such a label stays and the page grows,
            # as does text placed with `text`, where its caller put it.
            if a['tag'] or a.get('placed') or a.get('pin') or (over_right if natural_right else over_left) <= 0:
                use_right = natural_right
            elif (over_left if natural_right else over_right) <= 0:
                use_right = not natural_right
            else:
                use_right = over_right <= over_left
            a['_ha'] = 'left' if use_right else 'right'
            a['_dx'] = a['dx'] if use_right == natural_right else (gap if use_right else -gap)
            over[1 if use_right else 0] = max(over[1 if use_right else 0], over_right if use_right else over_left)
            if use_right and not a['tag']:
                self._over_plain = max(self._over_plain, over_right)
        # A page held to a window's size has nowhere to grow
        for side in () if self.figure._held else (0, 1):
            if over[side] > 0.5:
                self._over[side] += over[side]
                changed = True
        return changed

    def _bracket_floors(self):
        """Per bracket, how high the data from its start to its end reaches above the plot's bottom, in points, as two
        arrays: the data's height on the page at the limits as they stand, and what a mark adds above it, such as a
        point's radius. Two more hold the same for what lies beside it under its text, where that is wider."""
        pal, rows = self.pal, []
        log = self._yscale == 'log'
        for a in self.artists:
            k = a['kind']
            if k == 'points' and not a.get('frac') and a.get('offset') is None:
                x = np.atleast_1d(a['x'])
                area = np.maximum(np.broadcast_to(np.asarray(a['s'], dtype = float), x.shape), 0)
                rows.append((x, x, np.atleast_1d(a['y']),
                             np.sqrt(area * pal.point_scale) / 2 + (a['edge'][1] / 2 if a['edge'] else 0.0)))
            elif k == 'line' and not a['frac'] and a['offset'] is None:
                rows.append((a['x'], a['x'], a['y'], (pal.line_width if a['lw'] is None else a['lw']) / 2))
            elif k == 'bars' and a['horizontal']:
                ends = np.r_[a['b'], a['b'] + a['h']].reshape(2, -1)
                for side in (-0.5, 0.5):
                    rows.append((ends.min(0), ends.max(0), a['x'] + side * a['w'], 0.0))
            elif k == 'bars':
                for v in (a['b'], a['b'] + a['h']):
                    rows.append((a['x'] - a['w'] / 2, a['x'] + a['w'] / 2, v, 0.0))
            elif k in ('box', 'violin'):
                for i, (x, w, stats, v) in enumerate(zip(a['x'], a['w'], a['stats'], a['values'])):
                    shape = a['shapes'][i] if k == 'violin' else None
                    if stats is None:
                        continue
                    shown = v if k == 'violin' or a['offsets'] is not None else stats[5] if a['fliers'] else []
                    ys = np.r_[stats[0], stats[4], shown, [] if shape is None else shape[0][[0, -1]]]
                    reach = math.sqrt(a['sizes'][i] * pal.point_scale) / 2
                    # Across the page, a group spans its values along x and its width up y
                    rows.append((ys.min(), ys.max(), np.array([x - w / 2, x + w / 2]), reach) if a['horizontal'] else
                                (np.full(len(ys), x - w / 2), np.full(len(ys), x + w / 2), ys, reach))
            elif k == 'interval' and not a['horizontal']:
                for name in ('est', 'lo', 'hi'):
                    rows.append((a['x'] - a['w'] / 2, a['x'] + a['w'] / 2, a[name], pal.line_width / 2))
            elif k == 'interval':
                for side in (-0.5, 0.5):
                    rows.append((np.fmin(a['est'], a['lo']), np.fmax(a['est'], a['hi']), a['x'] + side * a['w'], 0.0))
            elif k == 'numbers' and not a['horizontal'] and not a.get('within'):
                size, gap, _, over = self._over_groups(a)
                for x, w, s, (ys, extra, room) in zip(a['x'], a['w'], a['s'], over):
                    # As wide as its group or its number, whichever is wider
                    unit = abs(float(self._tx(x + 0.5) - self._tx(x - 0.5)))
                    half = max(w, (text.width(s, size, pal.text_bold) + 2 * gap) / unit) / 2
                    rows.append((np.full(len(ys), x - half), np.full(len(ys), x + half), ys, extra + room))
            elif k == 'errors' and a['across']:
                rows.append((a['lo'], a['hi'], a['x'], a['lw'] / 2))
            elif k in ('errors', 'vsegs', 'band', 'stems'):
                names = {'errors': ('lo', 'hi'), 'vsegs': ('y0', 'y1'), 'band': ('y1', 'y2'), 'stems': ('y', 'y')}[k]
                for name in names:
                    rows.append((a['x'], a['x'], a[name], a.get('lw', 0.0) / 2))
            elif k == 'shape':
                rows.append((a['x'], a['x'], a['y'], 0.0))
            elif k == 'field':
                # Its outline, whose points outside have rows of their own
                for xs, ys in a['bands'][0]:
                    rows.append((xs, xs, ys, 0.0))
            elif k == 'hsegs':
                rows.append((np.minimum(a['x0'], a['x1']), np.maximum(a['x0'], a['x1']), a['y'], a['lw'] / 2))
            elif k == 'hline':
                rows.append((-np.inf, np.inf, a['v'], a['lw'] / 2))
            elif k == 'rect' and not a['frac']:
                for v in (a['y'], a['y'] + a['h']):
                    rows.append((min(a['x'], a['x'] + a['w']), max(a['x'], a['x'] + a['w']), v, 0.0))
            elif k == 'arrow':
                for end in '01':
                    rows.append((a['x' + end], a['x' + end], a['y' + end], 0.0))
            elif k == 'text' and not (a['frac'] or a.get('yfrac') or a['spread'] or a.get('free') or a['rotation'] or
                                      a.get('direct')) and a['s'].strip() and self._in_x(a['x']):
                # Text over a group, such as its value, but for what stands over a bracket without a text of its own
                x, (wide, box), size = float(self._tx(a['x'])) + a['dx'], self._note_size(a), a['size'] or pal.tick_size
                if box is None:
                    left, more = {'left': 0.0, 'center': -wide / 2, 'right': -wide}[a['ha']], _extra_lines(a['s'])
                    # Of several lines, only what `va` lets rise counts past the first
                    up = {'top': 0.0, 'center': text.CAP_HEIGHT * size / 2, 'baseline': text.CAP_HEIGHT * size,
                          'bottom': (text.CAP_HEIGHT + 0.22) * size}[a['va']] + a['linespacing'] * size * more * {
                              'center': 0.5, 'bottom': 1.0}.get(a['va'], 0.0)
                else:
                    left, up = box[0], box[3]
                if any(b['kind'] == 'bracket' and not b['s'].strip() and abs(float(
                        self._tx(b['x0']) + self._tx(b['x1'])) / 2 - x - left - wide / 2) < 2.0 for b in self.artists):
                    continue
                ends = self.data(np.array([x + left, x + left + wide]), self.rect[1])[0]
                rows.append((ends.min(), ends.max(), a['y'], a['dy'] + up))
        rows = [[np.broadcast_to(np.asarray(v, dtype = float), np.shape(np.atleast_1d(r[2]))) for v in r] for r in rows]
        xl, xr, ys, extra = (np.concatenate([np.zeros(0)] + [r[i] for r in rows]) for i in range(4))
        known = np.isfinite(ys) & ~np.isnan(xl) & ~np.isnan(xr) & ((ys > 0) if log else True)
        xl, xr, extra = xl[known], xr[known], extra[known]
        height = self._ty(ys[known]) - self.rect[1]
        out = []
        left, right = np.sort([self._tx(xl), self._tx(xr)], axis = 0)
        for a in self.artists:
            if a['kind'] == 'bracket':
                within = (xr >= a['x0']) & (xl <= a['x1'])
                mid = float(self._tx(a['x0']) + self._tx(a['x1'])) / 2
                reach = text.width(a['s'], a['size'], a['bold']) / 2
                beside = ~within & (right > mid - reach) & (left < mid + reach)
                out.append((height[within], extra[within], height[beside], extra[beside]))
        return out

    def _bracket_plan(self, lift = 1.0, floors = None, every = False):
        """Where each bracket goes, as {id: (left, right, line, top)} in page points, with the data squeezed toward the
        plot's bottom by `lift`: each sits above the data from its start to its end, and above any placed bracket whose
        span or text it would meet, narrower brackets first. Like what else may leave the axes, a bracket shows while
        its ends are within the x limits, and, unless `every` asks for all of those, while it fits under the axes' top,
        which limits set by hand may not leave room for."""
        k = self.pal.spacing
        y0, h = self.rect[1], self.rect[3]
        brackets = [a for a in self.artists if a['kind'] == 'bracket']
        floors = self._bracket_floors() if floors is None else floors
        placed, out = [], {}
        spans = []
        for a, (height, extra, *beside) in zip(brackets, floors):
            if not self._in_x([a['x0'], a['x1']]):
                continue
            px0, px1 = sorted(float(v) for v in self._tx([a['x0'], a['x1']]))
            tw = text.width(a['s'], a['size'], a['bold'])
            mid = (px0 + px1) / 2
            spans.append((round(px1 - px0, 2), a['order'], a, px0, px1, min(px0, mid - tw / 2), max(px1, mid + tw / 2),
                          # Its text starts above its line, and so clears more than the line does
                          max(float(np.max(height / lift + extra, initial = 0.0)),
                              float(np.max(beside[0] / lift + beside[1], initial = 0.0)) - 5.0 * k - a['tip'], 0.0)))
        for _, _, a, px0, px1, left, right, floor in sorted(spans, key = lambda v: v[:2]):
            base = max([floor] + [top for l, r, top in placed if l < right + 3.0 * k and left < r + 3.0 * k])
            line = base + 5.0 * k + a['tip']
            lines = _extra_lines(a['s'])
            # The text's descenders sit just above the line, and its capitals, or its superscripts, reach this far
            rise = max([text.CAP_HEIGHT] + [r + s * text.CAP_HEIGHT for t, r, s in text.runs(a['s'])])
            top = line + (2.0 * k + (0.22 + rise + 1.25 * lines) * a['size'] if a['s'].strip() else a['lw'] / 2)
            if every or top <= h + 0.5:
                placed.append((left, right, top))
                out[id(a)] = (px0, px1, y0 + line, y0 + top)
        return out

    def _over_groups(self, a):
        """The size of the numbers over groups, the gap below them, or beside them across the page, the halo that keeps
        them apart from lines, and for each group the values its number clears, what their marks add past them in
        points, and the room its number takes past that. The size is that of the tick labels, or a smaller one down to
        TICK_MIN at which no two numbers side by side meet, below which a halo would only cover its neighbor."""
        pal = self.pal
        size, gap, across = pal.tick_size, 3.0 * pal.spacing, self._across(a)[0]
        shown = [s if math.isfinite(v) else '' for s, v in zip(a['s'], a['est'])]
        spots = np.unique(np.round(np.asarray(across(a['x']), dtype = float), 3))
        pitch = float(np.diff(spots).min()) if spots.size > 1 else math.inf
        widest = max([text.width(s, size, pal.text_bold) for s in shown], default = 0.0)
        needs = 1.2 * size if a['horizontal'] else widest + gap
        least = min(TICK_MIN, size)
        size, halo = max(size * min(1.0, pitch / needs), least), 2.5 * pal.spacing * (size * pitch / needs >= least)
        out = []
        for s, (lines, dots, area) in zip(shown, a['over']):
            # Capitals, or superscripts above them
            rise = max([text.CAP_HEIGHT] + [r + k * text.CAP_HEIGHT for _, r, k in text.runs(s)]) * size
            extra = [pal.line_width / 2] * len(lines) + [math.sqrt(area * pal.point_scale) / 2] * len(dots)
            takes = text.width(s, size, pal.text_bold) if a['horizontal'] else rise
            out.append((np.r_[lines, dots], np.array(extra), gap + takes if s else 0.0))
        return size, gap, halo, out

    def _number_spots(self, a):
        """Where each number over a group stands, as (group, text, x, y, size, halo) in page points: the middle of its
        foot, or across the page the middle of its left end. On a turned axis it stands at the other end of the marks,
        under them or to their left. Limits set by hand can leave no room past the data, and
        then it lies over them within the plot, while one whose estimate lies outside the limits is left out."""
        across, along, (plo, phi), (vlo, vhi) = self._across(a)
        if a.get('within'):
            # Centered in its segment, where that has room for it
            size, out = self.pal.tick_size, []
            for i, (s, x, w, b, u) in enumerate(zip(a['s'], a['x'], a['w'], a['within'][0], a['est'])):
                if plo <= x <= phi and np.isfinite((b, u)).all():
                    y0, y1 = (float(along(np.clip(v, vlo, vhi))) for v in (b, u))
                    x0, x1 = float(across(x - w / 2)), float(across(x + w / 2))
                    wide, tall = marks.turn(a['horizontal'], abs(x1 - x0), abs(y1 - y0))
                    if text.width(s, size, self.pal.text_bold) + 2.0 <= wide and 1.2 * size <= tall:
                        out.append((i, s, *marks.turn(a['horizontal'], (x0 + x1) / 2, (y0 + y1) / 2), size, 0.0))
            return out
        size, gap, halo, over = self._over_groups(a)
        axis, start, length = ('x', *self.rect[::2]) if a['horizontal'] else ('y', *self.rect[1::2])
        turned, out = self._hangs(axis), []
        for i, (s, x, est, (values, extra, room)) in enumerate(zip(a['s'], a['x'], a['est'], over)):
            low = 0.0 if (self._xscale if a['horizontal'] else self._yscale) == 'log' else -math.inf
            keep = np.isfinite(values) & (values > low)
            if room and vlo <= est <= vhi and plo <= x <= phi:
                # What the limits cut off lies past the plot's edge, as the number then does not
                spots = along(np.clip(values[keep], vlo, vhi))
                # Measured from the page's end that the values start at
                foot = float(np.max((2 * start + length - spots if turned else spots) + extra[keep])) + gap
                foot = min(foot, start + length + gap - room)
                if turned:
                    foot = 2 * start + length - foot - (text.width(s, size, self.pal.text_bold) if a['horizontal'] else
                                                        text.CAP_HEIGHT * size)
                out.append((i, s, *marks.turn(a['horizontal'], float(across(x)), foot), size, halo))
        return out

    def _hangs(self, axis):
        """Whether an axis is turned and holds no brackets, which would stand at the page's top or right on it too, so
        that numbers lie past its marks at the page's bottom or left."""
        group = self._share[axis]
        return any(getattr(ax, '_%sinv' % axis) for ax in group) and not (
            axis == 'y' and any(a['kind'] == 'bracket' for ax in group for a in ax.artists))

    def _fit_tops(self):
        """Stretch the y axis, and all that share it, until the brackets and the numbers over groups stack within the
        plot's height, and the x axis until the numbers beside groups across the page lie within its width. Each row of
        a protein track gets as much of its height above the backbone as it needs there. True if that changed the
        limits."""
        changed = False
        for track in [a['track'] for a in self.artists if a['kind'] == 'track']:
            k, plan, pitch = 1.0, self._track_rows(track, 1.0), abs(float(self._ty(1.0) - self._ty(0.0)))
            # Type that may shrink no further takes more of a small row than it does of a large one
            if self.pal.tick_size * pitch / (plan['up'] + plan['down']) < (self.figure._type_range()[1] or 0.0):
                while k > 0.12 and plan['up'] + plan['down'] > pitch:
                    k *= 0.96
                    plan = self._track_rows(track, k)
            share = plan['up'] / (plan['up'] + plan['down'])
            if abs(share - track['share']) > 1e-6:
                track['share'], changed = share, True
                for ax in self._share['y']:
                    ax._range()
                    ax._ticks('y')
        for axis in 'yx':
            group = self._share[axis]
            written = lambda ax: [a for a in ax.artists if a['kind'] == 'numbers' and not a.get('within') and
                                  a['horizontal'] == (axis == 'x')]
            held = [ax for ax in group if written(ax) or axis == 'y' and any(a['kind'] == 'bracket'
                                                                             for a in ax.artists)]
            turned = self._hangs(axis)
            inverted = any(getattr(ax, '_%sinv' % axis) for ax in group) and not turned
            fixed = [getattr(ax, '_%slim' % axis) for ax in group]
            if not held or any(v is not None and v[0 if inverted else 1] is not None for v in fixed):
                continue
            need = 1.0
            for ax in held:
                floors, h, pad = ax._bracket_floors(), ax.rect[3 if axis == 'y' else 2], 3.0 * ax.pal.spacing
                start, place = ax.rect[1 if axis == 'y' else 0], ax._ty if axis == 'y' else ax._tx
                over = []
                for ys, extra, room in (v for a in written(ax) for v in ax._over_groups(a)[3]):
                    known = np.isfinite(ys) & (ys > 0 if getattr(ax, '_%sscale' % axis) == 'log' else True)
                    over.append((h - place(ys[known]) + start if turned else place(ys[known]) - start,
                                 extra[known] + room))
                # How much more the axis stretches than it does now, from undoing the stretch to the most allowed
                top = lambda lift: max([v[3] - start for v in ax._bracket_plan(lift, floors, True).values()
                                        if axis == 'y'] + [float(np.max(v / lift + extra, initial = -math.inf))
                                                           for v, extra in over], default = -math.inf)
                fits = lambda lift: top(lift) + pad <= h
                lo, hi = 1.0 / ax._lift[axis], BRACKET_LIFT_MAX / ax._lift[axis]
                if fits(lo):
                    hi = lo
                elif fits(hi):
                    for _ in range(48):
                        mid = (lo + hi) / 2
                        lo, hi = (lo, mid) if fits(mid) else (mid, hi)
                need = max(need, hi * ax._lift[axis])
            if abs(need - self._lift[axis]) <= 1e-9 * need:
                continue
            for ax in group:
                ax._lift[axis] = need
            for ax in group:
                ax._range()
                ax._ticks(axis)
            changed = True
        return changed

    # --- drawing ---
    def _series(self):
        """The label of the legend entry that names each artist, by the artist's id."""
        return {id(s): self.legend_items[i][0] for i, found in self._members.items() for s in found or ()}

    def _own(self, a):
        """What each of an artist's elements is called, by which a highlight or a hover finds it: a point's name, a
        bar's category, or a box's or violin's group, or None where its elements have no names of their own."""
        k = a['kind']
        if k in ('points', 'vsegs', 'stems') and a.get('names') is not None:
            return [[] if v is None else [str(v)] for v in a['names']]
        if k == 'points' and a.get('of'):
            return [list(a['of'])] * len(a['x'])
        if k in ('line', 'density', 'field') and a.get('names'):
            return [list(a['names'])]
        if k in ('interval', 'numbers') or k == 'bars' and 'groups' in a:
            return [self._group_names(a, i) for i in range(len(a['groups']))]
        if k == 'bars':
            cats = {v: s for s, v in self._cats['y' if a['horizontal'] else 'x'].items()}
            return [[cats[x]] if x in cats else [] for x in a['x'].tolist()]
        if k in ('box', 'violin'):
            return [self._group_names(a, i) for i in range(len(a['groups']))]
        if k == 'nodes':
            return [[v] for v in a['net']['names']]
        if k in ('grounds', 'steps'):
            return [[q.name for q in p.line() if q.name] for p in a['flow'][{'steps': k}.get(k, 'groups')]]
        if k == 'arrows':
            return [[v['label']] * bool(v['label']) + [f"{v['of'][0].name} → {v['of'][1].name}"] for v in a['flow'][
                'links']]
        if k == 'track':
            t = a['track']
            own = [(i, ()) for i in range(len(t['names']))] + [(v[0], v[3:4]) for v in t['blocks']] + [
                (v[0], v[2:4]) for v in t['pins']] + [(v[0], v[3:4]) for v in t['spans']]
            return [[str(s) for s in (*said, t['names'][i]) if s] for i, said in own]
        if k == 'edges':
            net, way = a['net'], ' → ' if a['net']['directed'] else ' – '
            return [[*([s] if s else []), net['names'][u] + way + net['names'][v]] for (u, v), s in zip(net['pairs'],
                                                                                                    net['notes'])]
        if k == 'venn':
            own = [[n for n, h in zip(a['sets'], held) if h] for held in a['regions']]
            # A region goes by its sets in either order
            return [[*v, ' and '.join(v[::-1]), ' and '.join(v), _listed(v)] if len(v) > 1 else v for v in own]
        return None

    def _grips(self):
        """How far to the left and right of each named stick an interactive SVG's pointer finds it, by its x on the page
        and whether it stands up: half of GRIP, but no farther than halfway to the next named stick of any call that
        stands the same way, so that each is found where it is nearest."""
        found, zero = {True: [], False: []}, float(self._ty(self._base(0.0, self._yscale, self.ylim)))
        for a in self.artists:
            if a['kind'] in ('vsegs', 'stems') and a.get('names') is not None:
                base, tip = (self._ty(a['y0']), self._ty(a['y1'])) if a['kind'] == 'vsegs' else (zero, self._ty(a['y']))
                for x, up, own in zip(self._tx(a['x']).tolist(), (tip >= base).tolist(), self._own(a)):
                    if own and math.isfinite(x):
                        found[up].append(x)
        out = {}
        for up, xs in found.items():
            xs = sorted(set(xs))
            reach = np.minimum(np.diff(xs, prepend = -np.inf, append = np.inf), GRIP) / 2.0
            out.update(((x, up), v) for x, v in zip(xs, zip(reach[:-1].tolist(), reach[1:].tolist())))
        return out

    def _focused(self, a, n, own = False):
        """Which of an artist's `n` elements a highlight keeps in full shade: all where none is set or where it names
        the artist's series, else those it names by their own names, from `own` or else _own."""
        focus = a['focus'] if a.get('focus') is not None else self._focus
        if focus is None or self._series().get(id(a)) in focus:
            return np.ones(n, dtype = bool)
        own = self._own(a) if own is False else own
        if own is None:
            return np.zeros(n, dtype = bool)
        kept = np.array([any(k in focus for k in keys) for keys in own], dtype = bool)
        if a['kind'] == 'edges':
            # Those between two nodes in focus too
            held = [v in focus for v in a['net']['names']]
            kept |= np.array([held[u] and held[v] for u, v in a['net']['pairs']], dtype = bool)
        if a['kind'] in ('arrows', 'grounds'):
            # So do a schematic's arrows, and a ground stays whole under a step in focus
            held = lambda p, some = False: any(q.name in focus for q in (p.walk() if some else p.line()))
            kept |= np.array([held(v['of'][0]) and held(v['of'][1]) for v in a['flow']['links']] if a['kind'] ==
                             'arrows' else [held(p, True) for p in a['flow']['groups']], dtype = bool)
        return kept

    def _chosen(self, c, a, n, own = False):
        """Which of an artist's `n` elements this pass of drawing takes, and whether they recede: all where nothing is
        highlighted, else the context in the first pass and the focus over it in the second, as the canvas notes: its
        own, and not the axes', as a figure's shadow is drawn on a thread beside its page."""
        if c.passing is None:
            return np.ones(n, dtype = bool), False
        kept = self._focused(a, n, own)
        return (~kept, True) if c.passing == 'context' else (kept, False)

    def _standing(self):
        """Whether a highlight leaves anything of the axes as context, beside which a pale color in focus steps up to
        a stronger shade of its hue (Palette.stand); a highlight of everything leaves the figure as drawn without
        one."""
        if self._focus is None and not any(a.get('focus') is not None for a in self.artists):
            return False
        return any(not self._focused(a, len(self._own(a) or [None])).all() for a in self.artists
                   if a['kind'] in FOCUS_KINDS and a['kind'] != 'heat')

    def _paint(self, c, a, rgb, back):
        """A mark's color as this pass draws it: receded as context, stepped up where it stands in focus beside
        context, or as it is; colors from a scale are data and stay."""
        if back:
            return self.pal.recede(rgb)
        if getattr(c, 'standing', False) and c.passing == 'focus' and not a.get('mapped'):
            return self.pal.stand(rgb)
        return rgb

    def _veiled(self, i):
        """Whether a legend entry names only what a build-up has not revealed yet."""
        found = self._members.get(i)
        return bool(self._veil and found) and all(a['order'] in self._veil for a in found)

    def _receding(self, i):
        """Whether a legend entry names only what a highlight leaves as context."""
        label, _, kind, _, _ = self.legend_items[i]
        focus = [f for f in [self._focus] + [a.get('focus') for a in self.artists] if f is not None]
        if not focus or kind == 'header':
            return False
        # What it stands for recedes, unless it is a guide, which a highlight leaves as it is
        members = self._members.get(i)
        if members:
            return not any(a['kind'] not in FOCUS_KINDS or self._focused(
                a, len(np.atleast_1d(a['x'])) if 'x' in a else 1).any() for a in members)
        if any(label in f for f in focus):
            return False
        # A hue level's entry stays while any group in focus holds that level
        for a in self.artists:
            own = self._own(a) if a['kind'] in FOCUS_KINDS else None
            if own and any(label in names for names, kept in zip(own, self._focused(a, len(own), own)) if kept):
                return False
        return True

    def _number(self, v, places = 0):
        """A number as an interactive SVG's hover text gives it: four digits, or `places` decimals if those say more,
        and from 10,000 on every digit before the point."""
        said = '%.0f' % v if 1e4 <= abs(v) < 1e15 else '%.4g' % v
        if places and round(float(said), places) != round(float(v), places):
            said = '%.*f' % (places, v)
        return _minus(self.pal, [said])[0]

    def _places(self):
        """How many decimals tell the nearest two of the axes' sticks apart, and one more, up to four: a spectrum's
        peaks 0.003 apart take four, as m/z is read, and sticks at whole numbers none."""
        x = np.concatenate([np.zeros(0)] + [a['x'] for a in self.artists if a['kind'] in ('vsegs', 'stems')])
        x = np.unique(x[np.isfinite(x)])
        if x.size < 2 or np.array_equal(x, np.round(x)):
            return 0
        return int(np.clip(math.ceil(-math.log10(np.diff(x).min())) + 1, 0, 4))

    def _says(self, axis, v, places = 0):
        """A value along an axis as an interactive SVG's hover text gives it: its category, or the axis's name, or else
        its letter, and the number, to `places` decimals where four digits stop short of them. An axis whose labels
        read alike on either side of zero, as a mirrored spectrum's or a population pyramid's do, has no signs."""
        cats = {p: s for s, p in self._cats[axis].items()}
        if float(v) in cats:
            return cats[float(v)]
        if v < 0 and not self._dated(axis):
            # Ticks set by hand can lie past the limits, where the laid out ones have no say
            ticks, labels = (self._xticks, self._xtl) if axis == 'x' else (self._yticks, self._ytl)
            named = dict(zip(map(float, ticks), labels)) if labels else dict(zip(*self._full[axis]))
            below = [t for t in named if t < 0]
            v = -v if below and all(named.get(-t) == named[t] for t in below) else v
        name = next((getattr(ax, axis + 'label') for ax in self._share[axis] if getattr(ax, axis + 'label')), '')
        said = _date_text(v) if self._dated(axis) else self._number(v, places)
        return '%s %s' % (' '.join(''.join(t for t, _, _ in text.runs(name)).split()) or axis, said)

    def _describe(self, trees = False, focus = True):
        """What the axes show, in words, for alt text: the kinds of marks and how many, what each axis shows, from its
        first tick label to its last or by its categories, the series, reference lines, labels, and, with `focus`,
        highlights, as short sentences; empty for axes that draw nothing, such as a clustermap's corner, and for a
        clustermap's trees, which `trees` tells a heatmap it has."""
        # Of a build-up's step, only what it has revealed
        shown = [a for a in self.artists if a['order'] not in self._veil]
        # A plot of estimates says itself what its marks together show
        told = [a['told'] for a in shown if a.get('told')]
        drawn = [a for a in shown if a['kind'] in DESCRIBED or a['kind'] in ('heat', 'interval')]
        if not drawn or all(a['kind'] == 'dendro' for a in drawn):
            return ''
        counts, heat = {}, None
        for a in drawn:
            k = a['kind']
            if k == 'heat':
                heat = a
            if k == 'heat' or 'told' in a:
                continue
            k = 'strip' if k == 'box' and not a['box'] else k
            n = (len(np.atleast_1d(a['y' if k == 'hsegs' else 'x'])) if k in ('points', 'bars', 'stems', 'vsegs',
                                                                                'hsegs') else
                 len(a['groups']) if k in ('box', 'strip', 'violin') else len(a['curves']) if k == 'ridges' else 1)
            counts[k] = counts.get(k, 0) + n
        kinds = [(DESCRIBED[k][0] if n == 1 else DESCRIBED[k][1]).replace('%d', '{:,}'.format(n))
                 for k, n in counts.items()] + told
        if heat is not None:
            r, c = heat['m'].shape
            kinds.insert(0, 'a heatmap of {:,} rows by {:,} columns{}'.format(
                r, c, ', in the order of hierarchical clustering, with dendrograms' if trees else ''))
        said = [' and '.join(kinds)]
        said[0] = (_plain(self._title_raw) + ': ' if self._title_raw else '') + said[0][0].upper() + said[0][1:]
        if heat is not None:
            for what, found in (('Rows', heat['rows']), ('Columns', heat['columns'])):
                if _listed(found):
                    said.append('%s: %s' % (what, _listed(found)))
            if self._cbar and self._cbar['label']:
                said.append('Color: ' + _plain(self._cbar['label']))
            rows, columns = heat['rows'] or range(1, r + 1), heat['columns'] or range(1, c + 1)
            boxed = ['%s by %s' % (rows[i], columns[j]) for a in shown if a['kind'] == 'boxes' for i, j in a['cells']]
            if _listed(boxed):
                said.append('Outlined: ' + _listed(boxed))
        for axis in ('x', 'y') if heat is None and any(a['kind'] not in DIAGRAMS for a in drawn) else ():
            name = _plain(getattr(self, axis + 'label'))
            cats = list(self._cats[axis])
            # As a reader sees the axis: its first tick label to its last, or those of an axes that shares its
            # limits, or else these
            marked = next((v for v in ([_plain(s) for s in getattr(ax, axis + 'labels') if _plain(s)] for ax in (
                self, *self._share[axis])) if len(v) > 1), None)
            ends = marked[0::len(marked) - 1] if marked else self._ends(axis)
            if _listed(cats):
                said.append('%s: %s' % (name or axis, _listed(cats)))
            elif axis == 'x' or not counts.get('ridges') and any(a['kind'] != 'track' for a in drawn):
                said.append('%s%s: %sfrom %s to %s%s' % (
                    axis, (', around a circle' if axis == 'x' else ', outward') if self._polar else '',
                    name + ', ' if name else '', *ends,
                    ', on a log scale' if getattr(self, '_%sscale' % axis) == 'log' else ''))
        series = [label for i, (label, _, kind, _, _) in enumerate(self.legend_items) if kind != 'header'
                  and not self._veiled(i)]
        if _listed(series):
            said.append('Series: ' + _listed(series))
        for a in shown:
            if a['kind'] == 'picture' and self.xlabels:
                said.append('Lanes: ' + _listed(self.xlabels))
            elif a['kind'] == 'lanes':
                said += [f'{_plain(name)}: ' + ', '.join(map(_plain, cells)) for name, cells in a['rows']]
            elif a['kind'] == 'scalebar':
                with text.family(self.pal.font, *self.figure._type_range()):
                    said.append('Scale bar: ' + self._bar(a)[5])
            elif a['kind'] == 'rungs' and a['at']:
                said.append(('Sizes' if a['unit'] else 'Bands') + ': ' + _listed([s for s, _, _ in a['at']]) + (
                    f" {a['unit']}" if a['unit'] else ''))
        guides = [('x' if a['kind'] == 'vline' else 'y', a['v']) for a in shown if a['kind'] in ('hline', 'vline')]
        if guides:
            said.append('Reference lines at ' + ' and '.join(
                '%s = %s' % (axis, _listed(_date_text(v) if self._dated(axis) else self._number(v)
                                           for found, v in guides if found == axis))
                for axis in ('x', 'y') if any(found == axis for found, _ in guides)))
        notes = [a['s'] for a in shown if a['kind'] == 'text' and not a.get('direct') and not a['frac']]
        if _listed(notes):
            said.append('Labeled: ' + _listed(notes))
        lit = self._lit()
        if focus and _listed(lit):
            said.append('Highlighted: ' + _listed(sorted(lit, key = str)))
        return '. '.join(said) + '.'

    def _ends(self, axis):
        """An axis's limits as text, the lower one first."""
        return [_date_text(v) if self._dated(axis) else self._number(v) for v in sorted(getattr(self, axis + 'lim'))]

    def _lit(self):
        """Everything a highlight names in the axes."""
        return set().union(*[f for f in [self._focus] + [a.get('focus') for a in self.artists] if f is not None])

    def _group_names(self, a, i):
        """A box's, violin's, or strip's group by its category and hue level, without a level where it has none."""
        return [str(g) for g in a['groups'][i] if g is not None and g != '']

    def _estimate_hover(self, a, i):
        """An estimate's names and hover text: its group, the mean or median, its interval, and number of values, or the
        ends of an error bar on a bar of its own."""
        group = tuple(self._group_names(a, i))
        if a['words'] is None:
            ends = ('%s to %s' % (self._number(a['lo'][i]), self._number(a['hi'][i])), ) if 'lo' in a else ()
            return group, (' · '.join(group) or self._says('y' if a['horizontal'] else 'x', a['x'][i]),
                           self._number(a['est'][i]), *ends)
        estimator, interval = a['words']
        return group, (' · '.join(group) or self._says('y' if a['horizontal'] else 'x', a['x'][i]),
                       '%s %s' % (estimator, self._number(a['est'][i])), *(['%s %s to %s' % (
                           interval, self._number(a['lo'][i]), self._number(a['hi'][i]))] if interval and
                           math.isfinite(a['lo'][i]) else []), 'n %d' % a['n'][i])

    def _group_hover(self, a, i):
        """A box's or a violin's names and hover text: its group, median, quartiles, and number of values."""
        group = tuple(self._group_names(a, i))
        low, q1, median, q3, high = a['stats'][i][:5]
        return group, (' · '.join(group) or self._says('y' if a['horizontal'] else 'x', a['x'][i]),
                       *(['median ' + self._number(median), 'quartiles %s to %s' % (self._number(q1), self._number(
                           q3))] if math.isfinite(median) else []),
                       *([] if a.get('given') else ['n %d' % len(a['values'][i])]))

    def _inset_rect(self, margins):
        """An inset's plot area on the page, once the axes it lies on are placed: as given, or, with its labels, where
        it covers the fewest of their marks, and of such places the one nearest to the upper right."""
        (px, py, pw, ph), (x, y, w, h, _) = self._inset[0].rect, self._fixed
        (left, right, bottom, top), k, parent = margins, self.pal.spacing, self._inset[0]
        if self._inset[2:]:
            flow = next(a['flow'] for a in parent.artists if a['kind'] == 'steps' and self._inset[2] in a['flow'][
                'rooms'])
            x, y, w, h = parent._flow_plan(flow)['rooms'][self._inset[2]]
            self._ground = x, y, x + w, y + h
            x, y, w, h = x + left, y + bottom, max(w - left - right, 10.0), max(h - bottom - top, 10.0)
            wide, tall = self._proportioned(w, h) if self._pictured() else (w, h)
            return x + (w - wide) / 2, y + (h - tall) / 2, wide, tall
        if x is not None:
            x, y, w, h = px + x * pw, py + y * ph, w * pw, h * ph
            self._ground = x - left, y - bottom, x + w + right, y + h + top
            return x, y, w, h
        w, h = min(max(w * pw, left + right + 20.0), pw), min(max(h * ph, bottom + top + 20.0), ph)
        if self._pictured():
            w, h = self._proportioned(w, h)
        found = [parent.boxes()] + ([self._part()] if self._inset[1] else [])
        if parent._legend_keep and ' ' in (parent._legend_loc or ''):
            tw, th = parent._legend_grid()[1]
            left_at, top_at = parent._legend_corner(tw, th)
            found.append([[left_at, top_at - th, left_at + tw, top_at + 0.5 * LEGEND_ROW * k]])
        # An earlier inset there is worse to cover than any mark
        taken = [ax._ground for ax in self.figure.axes[:self.figure.axes.index(self)] if ax._inset and
                 ax._inset[0] is parent]
        ink = np.concatenate([*found, np.reshape(taken, (-1, 4))]) + [-1.0, -1.0, 1.0, 1.0]
        heft, best = np.where(np.arange(len(ink)) < len(ink) - len(taken), 1.0, 1e3), None
        if self._pictured():
            # Its outline keeps clear of the picture's edge
            pad = min(5.0 * k, 0.05 * min(pw, ph), (pw - w) / 2, (ph - h) / 2)
            px, py, pw, ph = px + pad, py + pad, pw - 2 * pad, ph - 2 * pad
        for i, j in sorted(itertools.product(range(13), range(9)), key = lambda v: (v[0] / 12.0 + v[1] / 8.0, v)):
            x, y = px + pw - w - i / 12.0 * (pw - w), py + ph - h - j / 8.0 * (ph - h)
            across = np.minimum(ink[:, 2], x + w) - np.maximum(ink[:, 0], x)
            up = np.minimum(ink[:, 3], y + h) - np.maximum(ink[:, 1], y)
            cost = float((np.maximum(across, 0.0) * np.maximum(up, 0.0) * heft).sum())
            if best is None or cost < best[0] - 1e-6:
                best = cost, x, y
        self._ground = best[1], best[2], best[1] + w, best[2] + h
        if self._pictured():
            return best[1], best[2], w, h
        return best[1] + left, best[2] + bottom, w - left - right, h - bottom - top - k

    def _proportioned(self, w, h):
        """The largest (width, height) within w and h at which a picture's pixels are square, or a plot has its
        aspect."""
        wide, tall = (abs(float(warp(np.float64(b)) - warp(np.float64(a)))) for (a, b), (warp, _) in (
            (self.xlim, self._xwarp), (self.ylim, self._ywarp)))
        tall *= self._shape()
        return (w, w * tall / wide) if w * tall <= h * wide else (h * wide / tall, h)

    def _part(self):
        """The part of its axes that an inset enlarges, as a box on the page (left, bottom, right, top), as it is
        placed."""
        parent = self._inset[0]
        x0, y0, w, h = parent.rect
        xs = sorted(min(max(float(v), x0), x0 + w) for v in parent._tx(np.array(self.xlim)))
        ys = sorted(min(max(float(v), y0), y0 + h) for v in parent._ty(np.array(self.ylim)))
        return np.array([[xs[0], ys[0], xs[1], ys[1]]])

    def _draw_beam(self, c):
        """The tint over the part that an inset enlarges and from there to the inset, under the marks of its axes."""
        if self._pictured():
            return
        a, b, u, v = self._part()[0].tolist()
        x, y, w, h = self._ground[0], self._ground[1], *np.subtract(self._ground[2:], self._ground[:2]).tolist()
        tint, n = self.pal.color('muted'), len(c.ops)
        marks.polygon(c, [a, u, u, a], [b, b, v, v], tint, INSET_TINT)
        if y >= v:
            marks.polygon(c, [a, u, x + w, x], [v, v, y, y], tint, INSET_TINT)
        elif y + h <= b:
            marks.polygon(c, [a, u, x + w, x], [b, b, y + h, y + h], tint, INSET_TINT)
        elif x >= u:
            marks.polygon(c, [u, u, x, x], [b, v, y + h, y], tint, INSET_TINT)
        elif x + w <= a:
            marks.polygon(c, [a, a, x + w, x + w], [b, v, y + h, y], tint, INSET_TINT)
        marks.tag(c, n, name = 'inset lead')

    def _draw_inset(self, c):
        """What lies under an inset's own marks: its ground, which covers the marks of its axes, under its tick labels
        too, its grid, and, where it enlarges, the marks of those axes, in the inset's place and limits."""
        (parent, zoom), n = self._inset[:2], len(c.ops)
        if self._inset[2:]:
            # A step of a schematic is the ground already
            return self._draw_axes(c, 'inset')
        x, y, w, h = self.rect
        if self._pictured() and zoom:
            # On a picture, where a tint would change its shades, a line around the part and its enlargement leads there
            part, pic = self._part()[0].tolist(), self._pictured()['pic']
            ink = self.pal.color(self.pal.on(parent._shade_under(part)[0]))
            marks.tag(c, n, name = 'inset lead')
            view = copy.copy(parent)
            view.rect, view.xlim, view.ylim = self.rect, self.xlim, self.ylim
            view.artists = [a for a in parent.artists if a['kind'] not in BESIDE_PICTURE]
            k, n = len(c.ops), len(c.ops)
            view._draw_marks(c)
            for op in c.ops[k:]:
                op.pop('call', None)
            for left, bottom, right, top in (part, (x, y, x + w, y + h)):
                marks.polyline(c, [left, right, right, left, left], [bottom, bottom, top, top, bottom], ink,
                               0.75 * self.pal.spacing, cap = 2, join = 0)
            marks.tag(c, n, name = 'inset')
            return
        # Within the plot of its axes, as what stands beside that, such as a line's name, is no mark to cover
        px, py, pw, ph = parent.rect
        ground = [min(max(v, lo), hi) for v, lo, hi in zip(self._ground, (px, py) * 2, (px + pw, py + ph) * 2)]
        for a in (a for a in parent.artists if a.get('direct') == 'end'):
            for left, bottom, _, top in parent._boxes({id(b) for b in parent.artists if b is not a}).tolist():
                # The name beside a line's end stays whole where it only starts within
                if ground[2] - 0.15 * pw < left < ground[2] and bottom < ground[3] and top > ground[1]:
                    ground[2] = left - 1.0
        for (left, bottom, right, top), rgb, alpha in (
                (ground, self.pal.color('paper'), 1.0),
                ((x, y, x + w, y + h), self.pal.color('muted'), INSET_TINT))[:1 + zoom]:
            marks.polygon(c, [left, right, right, left], [bottom, bottom, top, top], rgb, alpha)
        marks.tag(c, n, name = 'inset')
        self._draw_axes(c, 'inset')
        if zoom:
            n, view = len(c.ops), copy.copy(parent)
            view.rect, view.xlim, view.ylim, view.pal = self.rect, self.xlim, self.ylim, self.pal
            view._draw_marks(c)
            for op in c.ops[n:]:
                # The marks of the axes themselves answer for their calls, as when one is picked to be edited, and cast
                # the shadow
                op.pop('call', None)
                op.pop('mark', None)

    def _draw_marks(self, c):
        if self._inset and self._inset[2:] and self._focus is None:
            # A plot in a step that recedes does so too
            parent, _, name = self._inset[:3]
            if any(p.name == name and not kept for a in parent.artists if a['kind'] == 'steps' for p, kept in zip(
                    a['flow']['steps'], parent._focused(a, len(a['flow']['steps'])))):
                view = copy.copy(self)
                view._focus = set()
                return view._draw_marks(c)
        if self._inset:
            self._draw_inset(c)
        x0, y0, w, h = self.rect
        c.saveState()
        ordered = sorted(self.artists, key = lambda r: (r['z'], r['order']))
        # In PowerPoint, each artist's shapes take its legend entry's name, or its kind and its place among its kind,
        # and in an interactive SVG, its series links them to what else that label names
        names, series, kinds = {}, self._series() if getattr(c, 'shapes', False) else {}, {}
        if getattr(c, 'shapes', False):
            for a in ordered:
                if a['kind'] != 'text':
                    kinds[a['kind']] = kinds.get(a['kind'], -1) + 1
                    names[id(a)] = '%s %s' % (a['kind'], series.get(id(a), kinds[a['kind']]))
        # The line that points came with, which brings them along where it is drawn bit by bit
        lines = {a['order']: names[id(a)] for a in ordered if id(a) in names and a['kind'] == 'line'}
        # With a highlight, all that recedes draws first, and what it keeps in full shade over it
        focusing = self._focus is not None or any(a.get('focus') is not None for a in self.artists)
        # What never recedes, such as guides and error bars, keeps its order with the marks in focus: under all of them
        # in the first pass, else among them in the second, so that a highlight of everything draws what none does
        floor = min((a['z'] for a in ordered if a['kind'] in FOCUS_KINDS), default = math.inf)
        c.standing = focusing and self._standing()
        # What an interactive SVG's pointer finds of all sticks together, for each call of them
        c.sticks = (self._places(), self._grips()) if getattr(c, 'hover', False) else (0, {})
        for done in ('context', 'focus') if focusing else (None, ):
            c.passing = done
            for a in ordered:
                k = a['kind']
                # Color 'none' draws nothing but an edge, while a dendrogram's None means the palette's choice; and what
                # a build-up has not revealed yet draws nothing
                if a['order'] in self._veil or k == 'text' or (k != 'dendro' and a.get('rgb', k) is None
                                                               and not a.get('edge')):
                    continue
                if k not in FOCUS_KINDS and done is not None and (done == 'focus') != (a['z'] >= floor):
                    continue
                n = len(c.ops)
                # Around a circle, half a line lies outside the rim that it runs along
                pad = 9.0 if k in ('points', 'box', 'violin', 'boxes') else 0.0 if k in ('heat', 'picture') else (
                    4.0 if self._polar else 1.0)
                # A named element stays a bare path, for the code that looks for it in the SVG
                gid = a.get('gid')
                free = gid or k in ('image', *BESIDE_PICTURE) or not a.get('clip', True)
                # What a group's points may reach past the axes, its box or violin may not, any more than a bar
                c.state['clip'], c.trim = (None if free else [((x0 - u, y0 - u, w + 2 * u, h + 2 * u),
                                                               c.state['ctm'])] for u in (pad, min(pad, 1.0)))
                getattr(self, '_d_' + k if not self._polar or k in ('points', 'arrow') else '_d_bent')(c, a)
                for op in c.ops[n:]:
                    op['gid'] = gid
                    # What recedes casts no shadow, nor do a network's edges, which it would blur into each other, or
                    # an inset, whose ground would cut it off
                    if (not self._inset and k not in ('hline', 'vline', 'vspan', 'hspan', 'image', 'contour', 'aline',
                                                      'rect', 'bracket', 'numbers', 'edges', 'boxes', 'picture',
                                                      'grounds', 'arrows',
                                                      *BESIDE_PICTURE)
                            and not (done == 'context' and k in FOCUS_KINDS) and not op.get('grain')
                            and op['kind'] != 'text' and not op.get('drawing')):
                        op['mark'] = True
                        # What gives off light on a dark page, where the palette has marks that shine
                        if k in SHINING:
                            op['shines'] = True
                marks.tag(c, n, artist = names.get(id(a)), call = a.get('call'),
                          **({'series': series[id(a)]} if id(a) in series else {}),
                          **({'rides': lines[a['rides']]} if a.get('rides') in lines else {}))
        c.passing = None
        c.restoreState()

    def _in_x(self, v):
        """Whether x values lie within the x limits, as what may leave the axes must once zooming has left it behind; on
        polar axes, all do."""
        lo, hi = sorted(self.xlim)
        return self._polar is not None or bool(np.all((np.asarray(v) >= lo) & (np.asarray(v) <= hi)))

    def _d_bent(self, c, a):
        """A mark on polar axes: drawn by its own method on a strip along which x runs straight, about as long as the
        circle's outer part, and bent around the circle, so that it keeps the palette's manner."""
        (x0, y0, w, h), clip, sticks = self.rect, c.state['clip'], c.sticks
        strip, start = copy.copy(self), len(c.ops)
        straight = self._polar[3]
        strip._around = 'straight' if (bool(self._cats['x']) if straight is None else straight) else 'bent'
        strip.rect, strip.pal, strip._polar = (0.0, 0.0, 0.7 * math.pi * w, w / 2), replace(self.pal, lip = 0.0), None
        c.state['clip'], c.sticks = [(strip.rect, c.state['ctm'])], (sticks[0], strip._grips() if sticks[1] else {})
        getattr(strip, '_d_' + a['kind'])(c, a)
        marks.bend(c, start, (x0 + w / 2, y0 + h / 2), strip.rect[2], w / 2, 1 if self._polar[2] else -1)
        for op in c.ops[start:]:
            op['clip'] = clip
        c.state['clip'], c.sticks = clip, sticks
        # The slab lies down the page and to the right all around, as light falls on the page and not on the circle
        if self.pal.lip and a['kind'] in ('bars', 'line', 'stems', 'density'):
            marks.raise_ops(c, self.pal, start)

    def _round(self, x, y):
        """A line's points on the strip of polar axes, for _d_bent to bend."""
        return _bridged(_wound(x, self.rect[2]), y, self.rect[2], self._around == 'straight')

    def _d_line(self, c, a):
        pick, back = self._chosen(c, a, 1)
        if not pick[0]:
            return
        rgb = self._paint(c, a, a['rgb'], back)
        mask = np.isfinite(a['x']) & np.isfinite(a['y'])
        # A log axis has no place for zero or below, so those points break the line too
        if self._xscale == 'log':
            mask &= a['x'] > 0
        if self._yscale == 'log' and not a['frac']:
            mask &= a['y'] > 0
        if not mask.any() or (not a['clip'] and not self._in_x(a['x'][mask])):
            return
        _, y0, _, h = self.rect
        xs, ys = self._tx(a['x']), y0 + a['y'] * h if a['frac'] else self._ty(a['y'])
        if a['offset'] is not None:
            xs, ys = xs + a['offset'][:, 0], ys + a['offset'][:, 1]
        n, along = len(c.ops), a.get('c')
        for run in _runs(mask if along is None else mask & np.isfinite(along)):
            if run.stop - run.start > 1:
                # Around a circle, a stretch is traced in more points than it has, and its color along with them
                way = (xs[run], ys[run]) if not self._around else self._round(xs[run], ys[run])
                if along is None:
                    marks.line(c, self.pal, *way, rgb, a['lw'], a['alpha'], a['dash'])
                else:
                    at = along[run] if len(way[0]) == run.stop - run.start else np.interp(np.linspace(0.0, 1.0, len(
                        way[0])), np.linspace(0.0, 1.0, run.stop - run.start), along[run])
                    marks.graded(c, self.pal, *way, at, lambda t: self._paint(c, a, tuple(getattr(
                        self.pal, a['cmap'])(t).tolist()), back), a['lw'], a['alpha'])
        if a.get('names'):
            marks.tag(c, n, hover = (a['names'], ()))

    def _d_vsegs(self, c, a):
        pick, back = self._chosen(c, a, len(a['x']))
        by_color, sticks = {}, []
        for i, (x, lo, hi, rgb) in enumerate(zip(self._tx(a['x']), self._ty(a['y0']), self._ty(a['y1']), a['rgb'])):
            if pick[i] and rgb is not None and np.isfinite((x, lo, hi)).all():
                rgb = self._paint(c, a, rgb, back)
                by_color.setdefault(rgb, []).append(((x, x), (lo, hi)))
                sticks.append((i, x, lo, hi, rgb))
        n = len(c.ops)
        for rgb, lines in by_color.items():
            marks.polylines(c, lines, rgb, a['lw'], a['alpha'], cap = 0, dash = a['dash'])
        if getattr(c, 'hover', False) and sticks:
            # As for points drawn in groups, the sticks fade with their panel, and an unpainted line over each, which
            # the pointer finds, fills in while it is lit; the named ones and their grips lie over the others
            marks.tag(c, n, hover = ((), ()))
            names, (places, grips) = self._own(a) or [()] * len(a['x']), c.sticks
            sticks.sort(key = lambda s: len(names[s[0]]))
            for i, x, lo, hi, rgb in sticks:
                at, own = len(c.ops), tuple(names[i])
                if own:
                    _grip_stick(c, x, lo, hi, grips[float(x), bool(hi >= lo)])
                n = len(c.ops)
                marks.polyline(c, [x, x], [lo, hi], rgb, a['lw'], 0.0, cap = 0)
                marks.tag(c, n, hit = True)
                marks.tag(c, at, part = i, hover = (own, own + (self._says('x', a['x'][i], places),
                                                                self._says('y', a['y1'][i]))))

    def _d_vspan(self, c, a):
        _, y0, _, h = self.rect
        x0, x1 = float(self._tx(a['x0'])), float(self._tx(a['x1']))
        if math.isfinite(x0 + x1):
            marks.polygon(c, [x0, x1, x1, x0], [y0, y0, y0 + h, y0 + h], a['rgb'], a['alpha'])

    def _d_hspan(self, c, a):
        x0, _, w, _ = self.rect
        y0, y1 = float(self._ty(a['y0'])), float(self._ty(a['y1']))
        if math.isfinite(y0 + y1):
            marks.polygon(c, [x0, x0 + w, x0 + w, x0], [y0, y0, y1, y1], a['rgb'], a['alpha'])

    def _d_image(self, c, a):
        _, y0, _, h = self.rect
        lo, hi = sorted(self.ylim)
        if not self._in_x(a['x']) or (not a['frac'] and not lo <= a['y'] <= hi):
            return
        cy = y0 + a['y'] * h if a['frac'] else float(self._ty(a['y']))
        op = dict(c.state)
        op.update(kind = 'image', w = a['nx'], h = a['ny'], rgb = a['rgb'], alpha = a['alpha'],
                  ctm = (a['w'], 0.0, 0.0, a['h'], float(self._tx(a['x'])) + a['dx'] - a['w'] / 2,
                         cy + a['dy'] - a['h'] / 2))
        c.ops.append(op)

    def _held(self, box):
        """A box on the page, (left, bottom, right, top), in a picture's pixels, as (left, top, right, bottom)."""
        (x0, x1), (y0, y1) = (sorted(float(v) for v in u) for u in self.data(np.array(box[::2]), np.array(box[1::2])))
        return x0, y0, x1, y1

    def _whole(self, pic):
        """Whether the limits show all that a Picture holds."""
        return all(min(lim) <= start and max(lim) >= start + size for lim, start, size in zip(
            (self.xlim, self.ylim), pic.crop[:2], pic.crop[2:]))

    def _d_picture(self, c, a):
        pic, (left, top, wide, tall) = a['pic'], a['pic'].crop
        xs, ys = (np.clip(sorted(lim), start, start + size) for lim, start, size in ((self.xlim, left, wide),
                                                                                     (self.ylim, top, tall)))
        if c.shadow or xs[1] <= xs[0] or ys[1] <= ys[0]:
            return
        clip = c.state['clip']
        if self._whole(pic) and (pic.svg is None or tuple(pic.size) == (wide, tall)):
            c.state['clip'] = None
        if pic.svg is not None:
            self._draw_svg(c, pic)
        else:
            # Whole pixels, of which those at the edges of a part enlarged are cut by the clip
            i, j = int(xs[0] - left), int(ys[0] - top)
            u, v = math.ceil(xs[1] - left), math.ceil(ys[1] - top)
            (x0, x1), (y1, y0) = self._tx([left + i, left + u]), self._ty([top + j, top + v])
            nx, ny, (rgb, alpha) = u - i, v - j, pic.part(i, j, u, v)
            ctm = float(x1 - x0), 0.0, 0.0, float(y1 - y0), float(x0), float(y0)
            op = dict(c.state)
            op.update(kind = 'image', w = nx, h = ny, rgb = rgb, alpha = alpha, ctm = ctm,
                      picture = pic.file or 'picture')
            c.ops.append(op)
        if a['edge']:
            c.state['clip'] = None
            (x0, x1), (y1, y0) = self._tx(xs), self._ty(ys)
            marks.polyline(c, [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], *a['edge'], cap = 2, join = 0)

    def _draw_svg(self, c, pic):
        """A drawing in its place, its shapes as shapes and its text in the palette's font. On a dark page it is a
        sticker, as a drawing in a label is."""
        from . import pictures
        ops, fonts = pictures.drawing(pic.svg, *text.fonts()[:2])
        (x0, x1), (y1, y0) = self._tx([0.0, pic.size[0]]), self._ty([0.0, pic.size[1]])
        m = float(x1 - x0) / pic.size[0], 0.0, 0.0, float(y1 - y0) / pic.size[1], float(x0), float(y0)
        own = c.state['clip'] or []
        for op in pictures.sticker(ops, pic.size, PICTURE_CUT * self.pal.spacing / m[0]) if self.pal.is_dark else ops:
            clip = [(box, text._mul(ctm, m)) for box, ctm in op.get('clip') or ()] + own
            c.ops.append(dict(op, ctm = text._mul(op['ctm'], m), clip = clip or None, drawing = True,
                              picture = pic.file or 'drawing'))
        for name, (font, gids) in fonts.items():
            c.used[name] = font
            c.glyphs.setdefault(name, set()).update(gids)

    def _bar(self, a):
        """A scale bar's box on the page, its length there, and its label: as long as asked, or where that is longer
        than what the limits show, or nothing was asked, the round length nearest below a fourth of it."""
        pal, k, pic = self.pal, self.pal.spacing, self._pictured()['pic']
        each, unit = pic.pixel_size
        x0, y0, w, h = self.rect
        shown, length = abs(self.xlim[1] - self.xlim[0]), a['length']
        if length is None or length[0] * METERS[length[1]] / METERS[unit] / each > shown:
            most = shown * each * METERS[unit] / 4.0
            unit_of = next((u for u in ('m', 'mm', 'µm', 'nm') if most >= METERS[u]), unit)
            most /= METERS[unit_of]
            ten = 10.0 ** math.floor(math.log10(most))
            length = next(v * ten for v in (5.0, 2.0, 1.0) if v * ten <= most * (1 + 1e-9)), unit_of
        long = length[0] * METERS[length[1]] / METERS[unit] / each / shown * w
        said = f'{length[0]:g} {length[1]}' if a['label'] is None else str(a['label'] or '')
        size, lw = a['size'] or 8.6 * k, 2.5 * k if a['lw'] is None else a['lw']
        tall = lw + (text.CAP_HEIGHT * size + 4.0 * k if said else 0.0)
        wide = max(long, text.width(said, size, pal.text_bold) if said else 0.0)
        pad = min(7.0 * k, 0.08 * min(w, h))
        left = x0 + (pad if 'left' in a['loc'] else w - pad - wide)
        base = y0 + (pad if 'lower' in a['loc'] else h - pad - tall)
        return (left, base, left + wide, base + tall), long, said, size, lw, f'{length[0]:g} {length[1]}'

    def _d_scalebar(self, c, a):
        (left, base, right, top), long, said, size, lw, _ = self._bar(a)
        pal, mid = self.pal, (left + right) / 2
        under, lost = self._shade_under((left, base, right, top))
        rgb = a['color'] or pal.color(pal.on(under))
        halo, around = 2.0 * pal.spacing * lost(rgb), pal.color(pal.on(rgb))
        # Its label stands over the bar, and under one at the top, on the side of the picture's middle
        y = base if 'lower' in a['loc'] or not said else top - lw
        for out, shade in ((halo / 2, around), (0.0, rgb))[not halo:]:
            x0, x1 = mid - long / 2 - out, mid + long / 2 + out
            marks.polygon(c, [x0, x1, x1, x0], [y - out, y - out, y + lw + out, y + lw + out], shade)
        if said:
            text.draw(c, mid, top if 'lower' in a['loc'] else base + text.CAP_HEIGHT * size, said, size, rgb,
                      pal.text_bold, ha = 'center', va = 'top', halo = halo, halo_color = around)

    def _over_picture(self):
        """Where the rows of conditions over a picture's lanes start, above the names of its lanes and a ladder's
        unit."""
        x0, y0, w, h = self.rect
        rise = self._tick_opts['x'].get('pad', 5.0 * self.pal.spacing) + self._xtick_height() if self.xlabels else 0.0
        return y0 + h + rise + self._header(h)[1]

    def _d_lanes(self, c, a):
        pal, k, size = self.pal, self.pal.spacing, self._rows()[0]
        ink = pal.color(pal.tick_color or pal.muted)
        found = [b for b in self.artists if b['kind'] == 'lanes']
        # From the top, in the order given
        below = sum(len(b['rows']) for b in found[found.index(a) + 1:])
        px, x0 = self._tx(a['x']), self.rect[0]
        pitch = abs(_gap(px)) if len(px) > 1 else self.rect[2]
        for i, (name, cells) in enumerate(a['rows']):
            y = self._over_picture() + 4.0 * k + 1.6 * size * (below + len(a['rows']) - 1 - i)
            groups, n = _merged(cells), len(c.ops)
            text.draw(c, x0 - 6.0 * k, y + 0.42 * size, name, size, ink, pal.tick_bold, ha = 'right')
            lined = any(j > u for _, u, j in groups)
            for s, u, j in groups:
                s = '−' if s in ('-', '–') else s
                text.draw(c, float(px[u] + px[j]) / 2, y + 0.42 * size, s, size, ink, pal.tick_bold, ha = 'center')
                if lined and s.strip():
                    ends = sorted((float(px[u]), float(px[j])))
                    marks.polyline(c, [ends[0] - 0.38 * pitch, ends[1] + 0.38 * pitch], [y + 0.14 * size] * 2, ink,
                                   0.75 * k, cap = 0)
            marks.tag(c, n, name = 'lanes ' + name)

    def _d_rungs(self, c, a):
        pal, k, (x0, y0, w, h) = self.pal, self.pal.spacing, self.rect
        size, lo, hi = a['size'] or pal.tick_size, *sorted(self.ylim)
        rgb = legible(a['rgb'], pal.color('paper'), LC_TEXT) if self.figure.legible else a['rgb']
        # All that stand on one side move apart together
        mates = [b for b in self.artists if b['kind'] == 'rungs' and b['side'] == a['side']]
        found = sorted(((float(self._ty((u + v) / 2)), s, u, v, b is a) for b in mates for s, u, v in b['at'] if
                        lo <= (u + v) / 2 <= hi), key = lambda f: f[0])
        ys = [f[0] for f in found]
        spots = layouts.in_row(ys, [1.15 * size * i for i in range(len(ys))]) if ys else []
        moved = any(abs(u - v) > 0.5 for u, v in zip(spots, ys))
        edge, way = (x0, -1.0) if a['side'] == 'left' else (x0 + w, 1.0)
        reach = edge + way * (RUNG[2] if moved else RUNG[1]) * k
        for (y, s, u, v, own), at in zip(found, spots):
            if not own:
                continue
            n = len(c.ops)
            if v > u:
                ends = [float(self._ty(min(max(e, lo), hi))) for e in (u, v)]
                marks.polyline(c, [edge + way * 3.5 * k] * 2, ends, rgb, 1.5 * k, cap = 0)
                marks.polyline(c, [edge + way * 3.5 * k, edge + way * RUNG[1] * k], [y, y], rgb, 0.75 * k, cap = 0)
            else:
                marks.polyline(c, [edge + way * RUNG[0] * k, edge + way * RUNG[1] * k], [y, y], rgb, 0.75 * k, cap = 0)
            if moved:
                marks.polyline(c, [edge + way * RUNG[1] * k, reach], [y, at], rgb, 0.75 * k, cap = 0)
            text.draw(c, reach + way * RUNG[3] * k, at, s, size, rgb, pal.tick_bold,
                      ha = 'right' if way < 0 else 'left', va = 'center', tabular = bool(a['unit']))
            marks.tag(c, n, name = 'band ' + s)
        if a['unit'] and found:
            base = max(y0 + self._header(h)[0], spots[-1] + 0.85 * size)
            text.draw(c, reach + way * RUNG[3] * k, base, a['unit'], size, rgb, pal.tick_bold,
                      ha = 'right' if way < 0 else 'left')

    def _shade_under(self, box):
        """The mean color of what a picture shows under a box of the page, or paper under a drawing, and a function that
        tells whether a color is lost against a part of it, as white text is that runs from a dark field onto a cell."""
        pic = self._pictured()['pic']
        if pic.svg is not None:
            return self.pal.color('paper'), lambda rgb: False
        found = pic.under(self._held(box))
        light = found @ (0.2126, 0.7152, 0.0722)
        return tuple(map(float, found.mean(axis = (0, 1)))), lambda rgb: bool(
            np.mean(np.abs(light - np.dot(rgb, (0.2126, 0.7152, 0.0722))) < 0.35) > 0.06)

    def _suited(self):
        """The text and arrows that lie on a picture, each with the color in which it shows against what lies under it,
        and for text the color and width of a halo, where the picture is light under one part and dark under another."""
        pal, paper, out = self.pal, self.pal.color('paper'), []
        x0, y0, w, h = self.rect
        for a in self.artists:
            if a['kind'] not in ('text', 'arrow') or a.get('glyph') or a['rgb'] is None:
                continue
            if a['kind'] == 'text':
                found = self._boxes({id(b) for b in self.artists if b is not a})
                box = None if not len(found) else (*found[:, :2].min(axis = 0), *found[:, 2:].max(axis = 0))
            else:
                ends = [tuple(map(float, self._onto(a['x' + k], a['y' + k]))) for k in '01']
                (left, right), (base, top) = (sorted(v) for v in zip(*ends))
                box = left - 2.0, base - 2.0, right + 2.0, top + 2.0
            if box is None or not all(map(math.isfinite, box)):
                continue
            inside = x0 <= (box[0] + box[2]) / 2 <= x0 + w and y0 <= (box[1] + box[3]) / 2 <= y0 + h
            under, lost = self._shade_under(box) if inside else (paper, lambda rgb: False)
            # Its plain color is whichever of white and the ink shows there, and any other keeps its hue
            rgb = pal.color(pal.on(under)) if a.get('plain') else a['rgb']
            rgb = legible(rgb, under, LC_TEXT if a['kind'] == 'text' else 2 * LC_MARK)
            found = {'rgb': rgb}
            if a['kind'] == 'text' and inside:
                found.update(halo = a['halo'] or 2.0 * pal.spacing * lost(rgb), halo_rgb = pal.color(pal.on(rgb)))
            out.append((a, found))
        return out

    def _visible(self, b):
        """Which of a scatter artist's points are drawn: a point beyond the limits is not, while one at the edge is
        drawn whole, which the clip's margin allows."""
        mask = np.isfinite(b['x']) & np.isfinite(b['y'])
        if not b.get('clip', True):
            # A line that may leave the axes shows while its x lies within the limits, and its markers with it
            return mask & self._in_x(b['x'][mask])
        for v, (lo, hi) in ((b['x'], sorted(self.xlim)), (b['y'], sorted(self.ylim)))[
                1 if self._polar else 0:1 if b.get('frac') else 2]:
            slack = 1e-9 * (hi - lo)
            mask &= (v >= lo - slack) & (v <= hi + slack)
        return mask

    def _spots(self, b, mask):
        """Where an artist's points in `mask` lie on the page: in data, or as a line's markers lie, with its share of
        the axes' height and its offset."""
        x, y = np.atleast_1d(b['x'])[mask], np.atleast_1d(b['y'])[mask]
        px, py = self._onto(x, y, b.get('frac'))
        by = b.get('offset')
        return (px, py) if by is None else (px + by[mask, 0], py + by[mask, 1])

    def hidden(self, a):
        """Which of a scatter artist's points a density field hides on the page as laid out, as a boolean array over
        its points, for whatever answers the mouse, such as slate's dot map: a hidden point is part of the field, not a
        dot of its own. Kept for the page as laid out."""
        crowd = a.get('crowd') if a['kind'] == 'points' else None
        empty = np.zeros(len(np.atleast_1d(a.get('x', ()))), dtype = bool)
        if crowd is None:
            return empty
        key = (self.rect, tuple(self.xlim), tuple(self.ylim), crowd)
        if self._hidden_points[0] != key:
            # The field as the call's first artist lays it, on the clip that the marks are drawn in
            call = [b for b in self.artists if b['kind'] == 'points' and b.get('crowd') == crowd
                    and (b['rgb'] is not None or b['edge'])]
            masks = [self._visible(b) for b in call]
            parts = [(*self._onto(b['x'][m], b['y'][m]), np.sqrt(np.maximum(np.asarray(
                b['s'] if np.ndim(b['s']) == 0 else np.asarray(b['s'])[m], dtype = float), 0.0) * self.pal.point_scale)
                      / 2.0, b['rgb'] if b['rgb'] is not None else b['edge'][0]) for b, m in zip(call, masks)]
            x0, y0, w, h = self.rect
            found = {}
            for b, m, (_, keep, _) in zip(call, masks, marks.crowd(self.pal, parts, (x0 - 9.0, y0 - 9.0, w + 18.0,
                                                                                  h + 18.0))):
                out = np.zeros(len(b['x']), dtype = bool)
                out[np.flatnonzero(m)[~np.asarray(keep, dtype = bool)]] = True
                found[id(b)] = out
            self._hidden_points = (key, found)
        return self._hidden_points[1].get(id(a), empty)

    def _d_points(self, c, a):
        # A rasterized scatter is one image in vector output, which its first artist draws for all of them, of those a
        # build-up has revealed
        spec = a.get('raster') if not getattr(c, 'stamp_dpi', None) else None
        group = [b for b in self.artists if b['kind'] == 'points' and b.get('raster') == spec
                 and b['order'] not in self._veil] if spec else [a]
        if group[0] is not a:
            return
        # Where a call's points pile up, its first artist lays a field for each color under all of them, once, under
        # the context and the focus alike where a highlight draws them in turn
        crowd = a.get('crowd')
        call = ([b for b in self.artists if b['kind'] == 'points' and b.get('crowd') == crowd
                 and b['order'] not in self._veil] if crowd is not None else [])
        lays = call and call[0] is a and c.passing != 'focus'
        drawn, kept = [], {}
        for b in call if lays else group:
            mask = self._visible(b)
            drawn.append((*self._spots(b, mask),
                          b['s'] if np.ndim(b['s']) == 0 else np.asarray(b['s'])[mask], b, mask))
        layer, clip = c, c.state['clip'][0][0] if c.state['clip'] else (0.0, 0.0, c.width, c.height)
        if spec:
            found = self._layer(drawn, spec[0], clip)
            if found is None:
                return
            layer, drawn, place = found
        if lays:
            # Hollow rings pile up in their edge's color, and what a highlight leaves as context recedes
            colored = [(d, d[3]['rgb'] if d[3]['rgb'] is not None else d[3]['edge'][0]) for d in drawn
                       if d[3]['rgb'] is not None or d[3]['edge']]
            colored = [(d, rgb, c.passing == 'context' and not self._focused(d[3], len(d[3]['x'])).all())
                       for d, rgb in colored]
            parts = [(px, py, np.sqrt(np.maximum(np.asarray(s, dtype = float), 0.0) * self.pal.point_scale) / 2.0,
                      self.pal.recede(rgb) if back else rgb) for (px, py, s, _, _), rgb, back in colored]
            fields = marks.crowd(self.pal, parts, layer.state['clip'][0][0] if spec else clip)
            # The points a field holds lie under it, where its paler bands let them show through, drawn as pixels: on
            # the page in raster output, else as one image of their own. Flat in their field's color, they build up to
            # a solid ground where they are many, which costs nothing to store, and to a grain where they thin out
            # Under the veil they cast no shadow, and a window leaves them out while a gesture runs
            under = [] if getattr(c, 'shadow', False) or getattr(self.figure, '_draft', False) else [
                (px[veiled], py[veiled], s if np.ndim(s) == 0 else np.asarray(s)[veiled], b, rgb)
                for ((px, py, s, b, _), _, _), (_, _, _, rgb), (_, _, veiled) in zip(colored, parts, fields)
                if veiled.any()]
            # On a medium's page, the grain prints at the resolution the medium takes
            found = self.figure._medium
            grain = max(marks.CROWD_DPI, found.dpi * self.figure._zoom) if found else marks.CROWD_DPI
            beneath = (self._layer(under, grain, clip) if under and not spec
                       and not getattr(c, 'stamp_dpi', None) else (layer, under, None))
            flat = self.pal
            n = len(c.ops)
            for px, py, s, b, rgb in beneath[1] if beneath else []:
                marks.points(beneath[0], flat, px, py, s, rgb, b['alpha'], b['marker'])
            if beneath and beneath[2] is not None:
                self._image(c, *beneath[::2])
            for op in c.ops[n:]:
                op['grain'] = True
            for (bands, keep, _), ((_, _, _, b, _), _, _) in zip(fields, colored):
                kept[id(b)] = keep
                if bands is not None:
                    marks.crowd_op(layer, self.pal, bands)
            c.crowd = getattr(c, 'crowd', {})
            c.crowd.update(kept)
            drawn = [d for d in drawn if d[3] is a or spec]
        elif call:
            kept = getattr(c, 'crowd', {})
        for px, py, s, b, mask in drawn:
            keep = kept.get(id(b))
            # With a highlight, the context recedes and the focus draws over it
            pick, back = self._chosen(c, b, len(b['x']))
            # Points a highlight names one by one draw over the field, which recedes under them, as they may lie in it
            single = c.passing == 'focus' and not self._focused(b, len(b['x'])).all()
            keep = pick[mask] if keep is None or single else keep & pick[mask]
            # Each point's own name or place in the call's data, which PowerPoint names its shape by, and in an
            # interactive SVG, its name, series, and place, which its hover text gives
            ids = hovers = None
            if getattr(c, 'shapes', False):
                ids = np.flatnonzero(mask) if b.get('names') is None else b['names'][mask]
            if getattr(c, 'hover', False):
                series = self._series().get(id(b))
                # Axes switched off carry no meaning in their positions, as in a network
                where = 'ticks' not in self._hidden
                own = self._own(b) or [()] * len(mask)
                hovers = [(tuple(own[i]), tuple(v for v in (*own[i], series) if v) + (
                    (self._says('x', u), *(() if b.get('frac') else (self._says('y', w), ))) if where else ()))
                    for i, u, w in zip(np.flatnonzero(mask).tolist(), b['x'][mask], b['y'][mask])]
            if not keep.all():
                px, py, s = px[keep], py[keep], s if np.ndim(s) == 0 else s[keep]
                ids = None if ids is None else ids[keep]
                hovers = None if hovers is None else [h for h, k in zip(hovers, keep) if k]
            rgb, edge = b['rgb'], b['edge']
            rgb = None if rgb is None else self._paint(c, b, rgb, back)
            edge = None if edge is None else (self._paint(c, b, edge[0], back), edge[1])
            marks.points(layer, self.pal, px, py, s, rgb, b['alpha'], b['marker'], edge, ids, hovers)
        if spec:
            self._image(c, layer, place)

    def _layer(self, drawn, dpi, clip):
        """A canvas of its own for points that become one image, on a grid of `dpi` over the pixels that they can reach
        within the clip, as (canvas, `drawn` with each (x, y, area, ...) moved onto it, its place), or None where they
        reach no pixel."""
        xs, ys = np.concatenate([d[0] for d in drawn]), np.concatenate([d[1] for d in drawn])
        if not len(xs):
            return None
        bx, by, bw, bh = clip
        sc = dpi / 72.0
        reach = 1.4 * math.sqrt(max(float(np.max(d[2], initial = 0.0)) for d in drawn) * self.pal.point_scale) / 2 + 9.0
        px0, py0 = math.floor(max(bx, xs.min() - reach) * sc), math.floor(max(by, ys.min() - reach) * sc)
        nx = math.ceil(min(bx + bw, xs.max() + reach) * sc) - px0
        ny = math.ceil(min(by + bh, ys.max() + reach) * sc) - py0
        if nx <= 0 or ny <= 0:
            return None
        ox, oy = px0 / sc, py0 / sc
        layer = pdfwrite.Canvas(BytesIO(), pagesize = (nx / sc, ny / sc))
        layer.stamp_dpi = dpi
        layer.state['clip'] = [((bx - ox, by - oy, bw, bh), layer.state['ctm'])]
        return layer, [(px - ox, py - oy) + tuple(rest) for px, py, *rest in drawn], (nx, ny, sc, ox, oy)

    def _image(self, c, layer, place):
        """What a canvas from _layer drew, as one image op on the page."""
        nx, ny, sc, ox, oy = place
        if len(layer.ops) == 1 and layer.ops[0]['kind'] == 'image':
            # Stamped, it is an image already
            op = layer.ops[0]
            w, h, rgb, alpha, (cw, _, _, ch, cx, cy) = op['w'], op['h'], op['rgb'], op['alpha'], op['ctm']
        elif layer.ops:
            px = raster.render(layer.ops, nx / sc, ny / sc, sc, sc, None)
            w, h, rgb, alpha = nx, ny, px[..., :3].tobytes(), px[..., 3].tobytes()
            cw, ch, cx, cy = nx / sc, ny / sc, 0.0, 0.0
        else:
            return
        op = dict(c.state)
        op.update(kind = 'image', w = w, h = h, rgb = rgb, alpha = alpha, fill_alpha = 1.0,
                  ctm = (cw, 0.0, 0.0, ch, cx + ox, cy + oy))
        c.ops.append(op)

    def _d_band(self, c, a):
        pick, back = self._chosen(c, a, 1)
        if not pick[0]:
            return
        # Steps lie over each other, so that the band is strongest where the line most likely runs
        within = a.get('within') or ()
        alpha = a['alpha'] * (STEP_ALPHA if len(within) else 1.0)
        for low, high in ((a['y1'], a['y2']), *within):
            for run in _runs(np.isfinite(a['x']) & np.isfinite(low) & np.isfinite(high)):
                x, y1, y2 = self._tx(a['x'][run]), self._ty(low[run]), self._ty(high[run])
                if len(x) > 1:
                    (u, y1), (v, y2) = (self._round(x, y) if self._around else (x, y) for y in (y1, y2))
                    marks.polygon(c, np.r_[u, v[::-1]], np.r_[y1, y2[::-1]], self._paint(c, a, a['rgb'], back), alpha)

    def _d_shape(self, c, a):
        pick, back = self._chosen(c, a, 1)
        loops = [(self._tx(a['x'][run]), self._ty(a['y'][run])) for run in _runs(np.isfinite(a['x']) & np.isfinite(
            a['y'])) if run.stop - run.start > 2]
        if self._around:
            # An outline once around the circle ends where it starts, and closes through the center, not back around
            _, base, w, _ = self.rect
            loops, found = [], [(_wound(x, w), y) for x, y in loops]
            for x, y in found:
                end = x[0] + w * round((x[-1] - x[0]) / w)
                if abs(x[-1] - end) > 1e-6 * w or abs(y[-1] - y[0]) > 1e-6 * w:
                    x, y = np.r_[x, end], np.r_[y, y[0]]
                x, y = self._round(x, y)
                loops.append((np.r_[x, x[-1], x[0]], np.r_[y, base, base]) if end != x[0] else (x, y))
        if pick[0] and loops:
            marks.outlined(c, loops, self._paint(c, a, a['rgb'], back), a['alpha'])

    def _d_density(self, c, a):
        pick, back = self._chosen(c, a, 1)
        if not pick[0]:
            return
        rgb, n = self._paint(c, a, a['rgb'], back), len(c.ops)
        across, along, _, _ = self._across(a)
        marks.density(c, self.pal, across(a['x']), along(a['y']), float(along(np.float64(0.0))), rgb, a['alpha'],
                      a['horizontal'])
        if getattr(c, 'hover', False):
            marks.tag(c, n, hover = (a['names'], (*a['names'], 'n %d' % a['n'], 'peak at ' + self._says(
                'y' if a['horizontal'] else 'x', a['x'][int(np.argmax(a['y']))]))))

    def _d_rug(self, c, a):
        pick, back = self._chosen(c, a, 1)
        if pick[0]:
            across, along, _, _ = self._across(a)
            base = float(along(np.float64(0.0)))
            sticks = [marks.turn(a['horizontal'], (v, v), (base, base + 6.0 * self.pal.spacing))
                      for v in across(a['x']).tolist()]
            marks.polylines(c, sticks, self._paint(c, a, a['rgb'], back), 0.7, cap = 0)

    def _d_field(self, c, a):
        pick, back = self._chosen(c, a, 1)
        if not pick[0]:
            return
        n = len(c.ops)
        marks.crowd_op(c, self.pal, marks.field(self.pal, self._paint(c, a, a['rgb'], back), [
            [marks.thinned(self._tx(xs), self._ty(ys)) for xs, ys in loops] for loops in a['bands']]))
        if getattr(c, 'hover', False):
            marks.tag(c, n, hover = (a['names'], (*a['names'], 'n %d' % a['n'])))

    def _venn_plan(self, a):
        """A Venn diagram on the page as laid out: its circles, and its labels as (text, x, y, size, ha, color or None
        for the one that reads on its region, bold, where a hairline from it ends, or None, and its region or set). It
        takes the largest scale at which all of that fits the axes, kept for the page as laid out."""
        key = (self.rect, id(self.pal))
        if a.get('_plan', (None, ))[0] == key:
            return a['_plan'][1]
        pal, (x0, y0, w, h) = self.pal, self.rect
        size, small, gap = pal.label_size, pal.tick_size, 5.0 * pal.spacing
        shades = [pal.color(v) for v in a['shades']]
        hearts = {k: layouts.heart(a['circles'], k) for k in a['regions']}
        totals = [(a['write'] or _tally)(sum(n for k, n in a['counts'].items() if k[i])) for i in range(len(a['sets']))]
        said = {k: _minus(pal, [str(a['write'](n))])[0] if a['write'] else '' for k, n in a['counts'].items()}
        def plan(scale, ways, names):
            circles = [(x * scale, y * scale, r * scale) for x, y, r in a['circles']]
            clear = lambda px, py: min([math.hypot(px - x, py - y) - r for x, y, r in circles if r > 0])
            labels, boxes = [], [(x - r, y - r, x + r, y + r) for x, y, r in circles]
            for i, (lines, way) in enumerate(zip(names, ways)):
                x, y, r = circles[i]
                dx, dy = math.cos(math.radians(way)), math.sin(math.radians(way))
                # Out from the circle's edge until clear of all circles
                out = r + gap
                while clear(x + out * dx, y + out * dy) < 0.8 * gap:
                    out += gap / 2
                px, py = x + out * dx, y + out * dy
                ha = 'center' if way in (90, 270) else 'right' if way > 90 else 'left'
                width = max(*(text.width(v, size, pal.title_bold) for v in lines), text.width(
                    totals[i], small, pal.text_bold))
                left = px - {'left': 0.0, 'center': width / 2, 'right': width}[ha]
                # The last line's foot, over the count, with the name's own top at the place where it hangs below
                deep = 1.2 * size * (len(lines) - 1)
                base = py + 1.25 * small if way != 270 else py - text.CAP_HEIGHT * size - deep
                hook = (x + r * dx, y + r * dy) if out > r + 1.5 * gap else None
                end = base - 1.25 * small - 0.3 * gap if way != 270 else py + 0.3 * gap
                labels += [(v, px, base + deep - 1.2 * size * j, size, ha, shades[i], True, None, i)
                           for j, v in enumerate(lines)]
                labels.append((totals[i], px, base - 1.25 * small, small, ha, pal.color('muted'), False,
                               hook and (*hook, px, end), i))
                boxes.append((left, base - 1.25 * small, left + width, base + deep + text.CAP_HEIGHT * size))
            for k, (x, y, r) in hearts.items():
                if not said.get(k):
                    continue
                x, y, r = x * scale, y * scale, r * scale
                tw, th = text.width(said[k], size, pal.text_bold), text.CAP_HEIGHT * size
                if math.hypot(tw, th) / 2 + 1.5 <= r:
                    labels.append((said[k], x, y - th / 2, size, 'center', None, False, None, k))
                    continue
                # Beside the diagram, at the nearest place clear of the circles and of the labels so far
                best = None
                for way in range(0, 360, 10):
                    dx, dy, out = math.cos(math.radians(way)), math.sin(math.radians(way)), 0.0
                    while clear(x + out * dx, y + out * dy) < 1.6 * gap:
                        out += gap / 2
                    px, py = x + out * dx, y + out * dy
                    left = px - tw * (0.5 - 0.5 * dx) if abs(dx) > 0.35 else px - tw / 2
                    box = (left, py - th / 2 + dy * th / 2, left + tw, py + th / 2 + dy * th / 2)
                    hits = any(box[0] < b[2] + gap and b[0] < box[2] + gap and box[1] < b[3] + gap and b[1] < box[3] +
                               gap for b in boxes[len(circles):])
                    if best is None or (hits, out) < best[0]:
                        best = ((hits, out), box, (px - 0.6 * gap * dx, py - 0.6 * gap * dy))
                _, box, end = best
                labels.append((said[k], box[0], box[1], size, 'left', pal.color('ink'), False, (x, y, *end), k))
                boxes.append(box)
            named = boxes[len(circles):][:len(circles)]
            left, bottom, right, top = (f(v) for f, v in zip((min, min, max, max), zip(*boxes)))
            clear = right - left <= w + 0.5 and all(
                b[2] + gap <= d[0] or d[2] + gap <= b[0] or b[3] <= d[1] or d[3] <= b[1]
                for b, d in itertools.combinations(named, 2))
            return circles, labels, (left, bottom, right, top), clear
        best, apart, tried = None, False, []
        # Names stand over their circles, unless they meet there, and break at a word where the circles need the room
        for share, ways in itertools.product((1.0, 0.45, 0.3, 0.2), ((90, 90, 270), (120, 60, 270))):
            names = [_wrap_words(v, size, pal.title_bold, share * w).split('\n') for v in a['sets']]
            widest = max(r for _, _, r in a['circles'])
            if (names, ways) in tried or share < 1.0 and apart and best[0] * widest > 0.2 * min(w, h):
                continue
            tried.append((names, ways))
            hi = 4.0 * max(w, h) / max(widest, 1e-9)
            # A name too long for the page is cut, rather than that the circles vanish beside it
            lo = 0.04 * min(w, h) / max(w, h) * hi
            for _ in range(24):
                mid = (lo + hi) / 2
                _, _, (left, bottom, right, top), _ = plan(mid, ways, names)
                lo, hi = (mid, hi) if right - left <= w and top - bottom <= h else (lo, mid)
            clear = plan(lo, ways, names)[-1]
            if best is None or (clear, lo) > (apart, best[0] * (1.0 if names == best[2] else 1.1)):
                best, apart = (lo, ways, names), clear
        circles, labels, (left, bottom, right, top), _ = plan(*best)
        if right - left > w + 0.5:
            left, right = min(x - r for x, _, r in circles), max(x + r for x, _, r in circles)
        dx, dy = x0 + w / 2 - (left + right) / 2, y0 + h / 2 - (bottom + top) / 2
        move = lambda line: line and (line[0] + dx, line[1] + dy, line[2] + dx, line[3] + dy)
        found = ([(x + dx, y + dy, r) for x, y, r in circles],
                 [(s, x + dx, y + dy, *rest, move(line), k) for s, x, y, *rest, line, k in labels])
        a['_plan'] = (key, found)
        return found

    def _d_venn(self, c, a):
        pal = self.pal
        pick, back = self._chosen(c, a, len(a['regions']))
        circles, labels = self._venn_plan(a)
        shades, shared, tints = [pal.color(v) for v in a['shades']], pal.overlaps(a['shades']), {}
        for i, (held, loops) in enumerate(a['regions'].items()):
            own = [v for v, h in zip(shades, held) if h]
            tints[held] = own[0] if len(own) == 1 else shared[len(own) > 2]
            if not pick[i]:
                continue
            n, rgb = len(c.ops), self._paint(c, a, tints[held], back)
            marks.region(c, pal, circles, loops, rgb)
            named = self._own(a)[i]
            marks.tag(c, n, part = i)
            if getattr(c, 'hover', False):
                marks.tag(c, n, hover = (tuple(named), (named[-1] + ' alone' * (len(own) == 1), '%s of %s' % (
                    self._number(a['counts'].get(held, 0)), self._number(sum(a['counts'].values()))))))
        marks.seams(c, pal, circles, {k: v for (k, v), p in zip(a['regions'].items(), pick) if p or not back})
        order = list(a['regions'])
        for s, x, y, size, ha, rgb, bold, line, k in labels:
            # A set's name stays with whichever of its regions stands in focus
            if not (pick[order.index(k)] if isinstance(k, tuple) else
                    any(p and held[k] for p, held in zip(pick, order))):
                continue
            if line:
                marks.polyline(c, line[::2], line[1::2], pal.color('muted'), 0.6, cap = 0)
                marks.polyline(c, line[:1] * 2, line[1:2] * 2, pal.color('muted'), 2.4)
            if rgb is None:
                # What reads on the shade that lies under the number
                under = marks.region_shades(pal, self._paint(c, a, tints[k], back))
                at = (y - min(v - r for _, v, r in circles)) / (max(v + r for _, v, r in circles) -
                                                                min(v - r for _, v, r in circles)) * (len(under) - 1)
                i = min(int(at), max(len(under) - 2, 0))
                rgb = pal.color(pal.text_on(mix(under[i], 1 - at + i, under[min(i + 1, len(under) - 1)])))
            text.draw(c, x, y, s, size, rgb, pal.title_bold if bold else pal.text_bold, ha = ha)

    def _track_plan(self, track):
        """A protein track on the page as laid out, as large as its rows allow, as _track_rows gives it at that scale.
        Kept for the page as laid out."""
        key = (self.rect, tuple(self.xlim), tuple(self.ylim), id(self.pal))
        if track.get('_plan', (None, ))[0] != key:
            pitch = abs(float(self._ty(1.0) - self._ty(0.0)))
            k = 1.75 if track['glyphs'] else 1.3
            while True:
                plan = self._track_rows(track, k)
                over = plan['up'] > pitch * track['share'] + 0.01 or plan['down'] > pitch * (1 - track['share']) + 0.01
                if k < 0.12 or plan['fits'] and not over:
                    break
                k *= 0.96
            track['_plan'] = (key, plan)
        return track['_plan'][1]

    def _reach(self, first, last):
        """Where on the page a stretch of residues starts and ends from left to right, within the plot."""
        x0, _, w, _ = self.rect
        return tuple(sorted(min(max(float(self._tx(v)), x0), x0 + w) for v in (first - 0.5, last + 0.5)))

    def _track_rows(self, track, k):
        """Where everything of a protein track goes at a scale of `k`, along the page and up from its row's backbone:
        `pins` as (x, foot, x and height of its head, radius, drawing, scale, words, their place, rotation, the
        drawing's box) or None for a residue outside the limits, `names` of domains as (domain, name, x, y, where a
        hairline to it starts or None), `spans` as (span, left, right, y, label, its x, its side), `up` and `down` as
        how far all of that reaches from the backbone, half the height of a domain and of the backbone, and whether the
        pins stand clear of each other."""
        pal, (x0, _, w, _) = self.pal, self.rect
        em, gap = pal.tick_size * k, 3.0 * pal.spacing * k
        # Drawings shrink on a small page, while blocks stay as tall as the smallest type that the page allows
        size = max(em, self.figure._type_range()[1] or 0.0)
        at = lambda r: float(self._tx(r))
        half, slim = 0.95 * size, 0.26 * size
        wide = functools.cache(lambda s: text.width(s, size, pal.text_bold))
        cap = text.CAP_HEIGHT * size
        pins, names, spans = [None] * len(track['pins']), [], []
        up, down, fits = half, half, True
        covered = lambda i, r: any(j == i and a <= r <= b for j, a, b, *_ in track['blocks'])
        lowest, highest = sorted(self.xlim)
        for i in range(len(track['names'])):
            held = sorted((j for j, v in enumerate(track['pins']) if v[0] == i and lowest <= v[1] <= highest),
                          key = lambda j: at(track['pins'][j][1]))
            things = []
            for j in held:
                _, r, label, named, _, area = track['pins'][j]
                g = text.glyph(track['glyphs'], label, True) if track['glyphs'] and label else None
                said = named if g else ' '.join(v for v in (named, label) if v)
                box = g.extent(em * text.GLYPH_SYMBOL, pal.is_dark) if g else None
                radius = 0.0 if g else math.sqrt(area * pal.point_scale) / 2 * k
                things.append((at(r), g, box, radius, said))
            wants = [v[0] for v in things]
            for turned in (False, True):
                # How far each reaches to either side of its stem, which a drawing stands on by its root: as wide as the
                # drawing or dot, or as its words over the middle of that, which stand upright where they are too wide
                sides = []
                for _, _, box, radius, said in things:
                    left, _, right, _ = box or (-radius, 0.0, radius, 0.0)
                    mid, words = (left + right) / 2, (cap if turned else wide(said) + 0.5 * size) / 2 if said else 0.0
                    sides.append((max(-left, words - mid), max(right, words + mid)))
                shifts = np.cumsum([0.0] + [u[1] + v[0] + gap for u, v in zip(sides, sides[1:])]).tolist()
                low, high = (x0 + sides[0][0], x0 + w - sides[-1][1]) if sides else (x0, x0 + w)
                places = layouts.in_row(wants, shifts, None, low, high) if things else []
                moved = max((abs(p - q) for p, q in zip(places, wants)), default = 0.0)
                room = not things or shifts[-1] <= high - low + 0.01
                if room and moved <= 2.5 * size:
                    break
            fits &= room
            # Stems lean where drawings stand apart from their residues, the less steeply the farther
            stem = (1.2 * em if things else 0.0) + min(0.6 * moved, 3.0 * em)
            for j, x, (want, g, box, radius, said) in zip(held, places, things):
                foot = half if covered(i, track['pins'][j][1]) else slim
                tall = 2 * radius if box is None else box[3] - box[1]
                # Texts stand level over drawings of one height, else each over its own
                edge, mid = half + stem + tall + gap, (box[0] + box[2]) / 2 if box else 0.0
                reach = (wide(said) if turned else cap) if said else -gap
                pins[j] = (want, foot, x, half + stem, radius, g, em * text.GLYPH_SYMBOL, said,
                           (x + mid + cap / 2 * turned, edge), 90.0 * turned, box)
                up = max(up, edge + reach)
            # Under the backbone, what is too long for its block and each span, in lanes where nothing meets
            under = []
            for q, (row, a, b, name, _) in enumerate(track['blocks']):
                left, right = self._reach(a, b)
                if left >= right:
                    continue
                if row == i and name and wide(name) + 0.6 * size <= right - left:
                    names.append((q, name, (left + right) / 2, -cap / 2, None))
                elif row == i and name:
                    mid, reach = (left + right) / 2, wide(name) / 2
                    mid = min(max(mid, x0 + reach), x0 + w - reach)
                    under.append((mid - reach, mid + reach, q, None))
            for q, (row, a, b, label) in enumerate(track['spans']):
                left, right = self._reach(a, b)
                if row == i and left < right:
                    reach = gap + wide(label) if label else 0.0
                    # Its label at its left where the plot ends
                    before = right + reach > x0 + w and left - reach >= x0
                    under.append((left - reach * before, right + reach * (not before), q, (left, right, label, before)))
            lanes = []
            for left, right, q, span in sorted(under, key = lambda v: v[:3]):
                lane = next((j for j, end in enumerate(lanes) if left > end + 2 * gap), len(lanes))
                lanes[lane:lane + 1] = [right]
                y = -half - gap - (lane + 0.5) * 1.5 * size
                if span is None:
                    names.append((q, track['blocks'][q][3], (left + right) / 2, y - cap / 2, -half if lane else None))
                else:
                    first, last, label, before = span
                    beside = (first - gap, 'right') if before else (last + gap, 'left')
                    spans.append((q, first, last, y, label, *beside))
            if lanes:
                down = max(down, half + gap + len(lanes) * 1.5 * size)
        return dict(pins = pins, names = names, spans = spans, up = up + gap, down = down + gap, half = half,
                    slim = slim, size = size, cap = cap, fits = fits)

    def _d_track(self, c, a):
        pal, track = self.pal, a['track']
        plan, own = self._track_plan(track), self._own(a)
        pick, back = self._chosen(c, a, len(own))
        half, slim, size, cap = (plan[k] for k in ('half', 'slim', 'size', 'cap'))
        at, level = lambda r: float(self._tx(r)), [float(v) for v in self._ty(a['y'])]
        count, before = len(track['names']), len(track['names']) + len(track['blocks'])
        ink, paper, shown = pal.color('ink'), pal.color('paper'), getattr(c, 'hover', False)
        def said(n, k, *more):
            marks.tag(c, n, part = own[k][0] if own[k] else k)
            if shown:
                marks.tag(c, n, hover = (tuple(own[k]), more))
        # Stems lie under the backbone and its domains
        for j, pin in enumerate(plan['pins']):
            if pin and pick[before + j]:
                n, rgb, y = len(c.ops), self._paint(c, a, track['pins'][j][4], back), level[track['pins'][j][0]]
                x, foot, head, top, radius = pin[:5]
                low, tip = y + foot, y + top + radius
                bend = y + half + 0.3 * size, y + top - 0.3 * size
                mid = sum(bend) / 2
                steps = [(x, low - 1.0), (x, tip)] if abs(head - x) < 0.3 else [
                    (x, low - 1.0), (x, bend[0]), (x, mid, head, mid, head, bend[1]), (head, tip)]
                marks.route(c, steps, rgb, max(min(0.5 * pal.line_width, 0.13 * size), 0.6))
                said(n, before + j)
        for i, (name, length) in enumerate(zip(track['names'], track['lengths'])):
            if pick[i]:
                n, (left, right) = len(c.ops), self._reach(1, length)
                marks.block(c, pal, left, level[i] - slim, right - left, 2 * slim, self._paint(c, a, a['rgb'], back),
                            slim)
                said(n, i, *([name] if name else []), f'{length:,} residues')
        for q, (i, first, last, name, shade) in enumerate(track['blocks']):
            n, (left, right) = len(c.ops), self._reach(first, last)
            if pick[count + q] and left < right:
                marks.block(c, pal, left, level[i] - half, right - left, 2 * half, self._paint(c, a, shade, back),
                            0.32 * half)
                said(n, count + q, name or 'Domain', f'{first}–{last}')
        # A motif's marks cross the backbone, or stand in a domain's lower part, clear of its name
        lowest, highest = sorted(self.xlim)
        for i, k, found in track['marked']:
            mark = track['kinds'][k]
            found = [r for r in found if lowest <= r <= highest]
            if pick[i] and found:
                n, inside = len(c.ops), [next((v[4] for v in track['blocks'] if v[0] == i and v[1] <= r <= v[2]), None)
                                         for r in found]
                for shade in dict.fromkeys(inside):
                    ends = [level[i] - 1.8 * slim, level[i] + 1.8 * slim] if shade is None else [
                        level[i] - half, level[i] - 0.55 * half]
                    rgb = self._paint(c, a, ink if shade is None else pal.color(pal.on(shade)), back)
                    xs = [at(r) for r, held in zip(found, inside) if held == shade]
                    if mark is None:
                        marks.polylines(c, [([x] * 2, ends) for x in xs], rgb, 1.3 * pal.spacing, cap = 0)
                    else:
                        y = level[i] if shade is None else ends[1] - 0.18 * half
                        marks.points(c, pal, xs, [y] * len(xs), (0.46 * half) ** 2 / pal.point_scale, rgb,
                                     marker = mark)
                said(n, i, *([track['names'][i]] if track['names'][i] else []))
        for q, name, x, y, line in plan['names']:
            i, _, _, _, shade = track['blocks'][q]
            if pick[count + q]:
                n, shade = len(c.ops), self._paint(c, a, shade, back)
                inside = y > -half
                if line is not None:
                    marks.polyline(c, [x, x], [level[i] + line, level[i] + y + 1.3 * cap], shade, 0.6, cap = 0)
                text.draw(c, x, level[i] + y, name, size, pal.color(pal.text_on(shade)) if inside else legible(
                    shade, paper, LC_TEXT), pal.text_bold, ha = 'center')
                said(n, count + q, name)
        shift = before + len(plan['pins'])
        for q, left, right, y, label, x, ha in plan['spans']:
            i = track['spans'][q][0]
            if pick[shift + q]:
                n, rgb = len(c.ops), self._paint(c, a, pal.color('muted'), back)
                marks.rounded(c, left, level[i] + y - 0.5 * slim, right - left, slim, 0.5 * slim, rgb)
                text.draw(c, x, level[i] + y - cap / 2, label, size, legible(rgb, paper, LC_TEXT), pal.text_bold,
                          ha = ha)
                said(n, shift + q, label or 'Span', '%d–%d' % track['spans'][q][1:3])
        for j, pin in enumerate(plan['pins']):
            if not pin or not pick[before + j]:
                continue
            i, _, label, named, shade, _ = track['pins'][j]
            _, _, x, top, radius, g, scale, words, (tx, ty), turn, box = pin
            n, rgb = len(c.ops), self._paint(c, a, shade, back)
            if g:
                _draw_drawing(c, g, x, level[i] + top - box[1], scale, (1.0, 1.0, 1.0) if
                              pal.is_dark else paper, pal if back else None)
            elif radius:
                marks.points(c, pal, [x], [level[i] + top + radius], (2 * radius) ** 2 / pal.point_scale, rgb)
            text.draw(c, tx, level[i] + ty, words, size, self._paint(c, a, ink, back), pal.text_bold,
                      ha = 'left' if turn else 'center', rotation = turn)
            said(n, before + j, *[v for v in (named, label) if v])

    def _flow_sizes(self, flow, wrap, larger):
        """What each step and each group's name of a schematic take, in sizes of the type, with names broken at `wrap`:
        their width, their height, where below its top an arrow meets a step, whether it is a block, and the height of a
        plot in it, and their lines of text as (text, size, bold) from the top. Glycans are `larger` by that factor."""
        pal, em, out = self.pal, self.pal.tick_size, {}
        cap, small = text.CAP_HEIGHT, 0.84
        for p in flow['steps'] + flow['groups']:
            group, drawn, room = p.kind == 'group', flow['glyphs'].get(p.name), p.name in flow['rooms']
            size = 1.1 if group else 1.0
            lines = [(p.name, size, pal.text_bold or group or room)] + [(v, small, pal.text_bold) for v in (
                flow['notes'].get(p.name), ) if v]
            # A word such as LC-MS/MS breaks only where it is a long one
            word = max(text.width(v, size * em, lines[0][2]) for v in p.name.split()) / em
            lines = [(_wrap_even(v, k * em, bold, (30.0 if group else max(wrap, word * (word <= 12.0)) if j == 0 else
                                                   1.25 * wrap) * em), k, bold) for j, (v, k, bold) in enumerate(lines)]
            # From the first line's caps to the last one's foot, with half a line more between a name and its note
            tall = cap * size + sum(1.2 * k * v.count('\n') for v, k, _ in lines) + (1.45 * small if lines[1:] else 0.0)
            wide = max(text.width(v, k * em, bold) for v, k, bold in lines) / em
            if group:
                out[p] = (wide, tall + 0.85, 0.0, False, 0.0, lines)
            elif drawn:
                scale = [self._flow_scale(v, larger) for v in drawn]
                boxes = [text.glyph(*v).extent(u, pal.is_dark) for v, u in zip(drawn, scale)]
                w = sum(b[2] - b[0] for b in boxes) / em + 1.1 * (len(boxes) - 1)
                h = max(b[3] - b[1] for b in boxes) / em
                # An arrow meets one glycan level with its reducing end
                level = boxes[0][3] / em if len(boxes) == 1 and drawn[0][0] == 'glycan' else h / 2
                out[p] = (max(w, wide) + 2 * CLEAR, h + 0.75 + tall + 2 * CLEAR, level + CLEAR, False, 0.0, lines)
            elif room:
                w, h = flow['rooms'][p.name] or (10.0, 5.6)
                fixed = flow['rooms'][p.name] is not None
                out[p] = (max(w, wide) + 2 * CLEAR, h + 0.75 + tall + 2 * CLEAR, tall + 0.75 + h / 2 + CLEAR, False,
                          0.0 if fixed else h, lines)
            else:
                h = tall + 2 * 0.72
                out[p] = (wide + 2 * 0.9 + 1.75 * flow['number'], h, h / 2, True, 0.0, lines)
        return out

    def _flow_scale(self, drawn, larger):
        """How large a drawing stands in a schematic, in points per symbol: a glycan somewhat larger than on an axis,
        and any other drawing in a box of one size."""
        kind, label = drawn
        if kind == 'glycan':
            return 1.25 * self.pal.tick_size * text.GLYPH_SYMBOL * larger
        left, bottom, right, top = text.glyph(kind, label).box
        return self.pal.tick_size * min(3.6 / (top - bottom), 7.0 / (right - left))

    def _flow_scaled(self):
        """How large the schematic on these axes is drawn on the page as it is now, where 1 is the type's own size."""
        self.figure._layout()
        with text.family(self.pal.font, *self.figure._type_range()):
            plan = self._flow_plan(next(a['flow'] for a in self.artists if a['kind'] == 'steps'))
        return round(float(plan['em'] / self.pal.tick_size), 3)

    def _flow_plan(self, flow):
        """A schematic on the page as laid out: what each step draws and where, each group's ground and name, each
        arrow's way, head, and label, each plot's room, and how wide and tall axes would show it at the type's own size.
        Kept for the page as laid out."""
        key = (self.rect, self.pal, self.pal.is_dark, self._free, self.figure._type_range())
        # Laying out writes to the parts, which threads share
        with _LAYING:
            if flow.get('_plan', (None, ))[0] != key:
                flow['_plan'] = (key, self._flow_laid(flow))
            return flow['_plan'][1]

    def _flow_laid(self, flow):
        pal, em, root, links = self.pal, self.pal.tick_size, flow['root'], flow['links']
        x0, y0, width, height = self.rect
        trimmed = all(self._free)
        room = tuple(None if free else v / em for v, free in zip((width, height), (
            self._free[0] and not trimmed, self._free[1])))
        small = 0.84
        least = (self.figure._type_range()[1] or 0.0) / (small * em)
        said = lambda v, wide: _wrap_even(v, small * em, pal.text_bold, wide * em)
        tall = lambda v: small * (text.CAP_HEIGHT + 1.2 * v.count('\n'))
        wide = lambda v: text.width(v, small * em, pal.text_bold) / em
        notes, lanes = {}, {}
        for v in links:
            beside = v['held'].kind == 'branches'
            if v['lane'] is None and (v['label'] or beside):
                label = said(v['label'], 9.0)
                was = notes.get(v['joint'], (layouts.ARROW, layouts.ARROW) if beside else (0.0, 0.0))
                if not label:
                    notes[v['joint']] = was
                    continue
                several = beside or len(v['joint'][0].ends(True)) + len(v['joint'][1].ends(False)) > 2
                notes[v['joint']] = (max(was[0], wide(label) + 1.9 + several), max(was[1], tall(label) + 1.6 +
                                                                                   1.4 * several))
                if beside:
                    continue
                # Of several arrows, each has its label beside the part that it has to itself
                for e in v['of'] if several else ():
                    notes[e] = max(notes.get(e, 0.0), wide(label) + 0.7)
        def laned(room):
            """Give each chain the lanes of the arrows around it, with labels below it `room` wide at most."""
            for p in root.walk():
                p.lanes = []
            for v in links:
                if v['lane'] is not None:
                    below, beside = said(v['label'], room(v['held'])), said(v['label'], 8.0)
                    lanes[id(v)] = below if v['held'].across else beside
                    v['held'].lanes.append((v, layouts.LANE + (tall(below) + 0.5) * bool(below),
                                            layouts.LANE + (wide(beside) + 0.5) * bool(beside)))
        laned(lambda held: 30.0)
        # The smallest type of the glycans in it, in points at their usual size
        glycans = [text.smallest(text.glyph(*u)) * self._flow_scale(u, 1.0) for v in flow['glyphs'].values() for u in v
                   if u[0] == 'glycan'] if least else []
        # A second round has the labels below a chain as wide as the first one left it, keeps room at the sides for the
        # arrows that pass there, and draws glycans as large as a medium needs to take their linkages
        aside, larger = (0.0, 0.0), 1.0
        for last in (False, True):
            best, inside = None, (room[0] and room[0] - sum(aside), room[1])
            for wrap in (13.0, 9.5, 7.0):
                sizes = self._flow_sizes(flow, wrap, larger)
                k = layouts.flow(root, sizes, notes, flow['ways'], inside, trimmed, least)[0]
                if best is None or k > best[0] + 0.03:
                    best = k, wrap
                if k >= 0.999:
                    break
            sizes = self._flow_sizes(flow, best[1], larger)
            k, need = layouts.flow(root, sizes, notes, flow['ways'], inside, trimmed, least)
            ways = layouts.ways(links, root, {u: (wide(s), tall(s)) for u, s in lanes.items()})
            if last or not lanes and not glycans:
                break
            larger = max([1.0] + [1.1 * least * small * em / (v * k) for v in glycans])
            laned(lambda held: held.box[2] - 2.0 * layouts.PAD)
            found = [p[0] for _, way, _ in ways for p in way]
            aside = tuple(max(v, 0.0) * k for v in (0.1 - min(found), max(found) + 0.1 - root.box[2]))
        em *= k
        x0 += aside[0] * em / k
        need = need[0] + sum(aside) / k, need[1]
        at = lambda x, y: (x0 + x * em, y0 + height - y * em)
        boxed = lambda b: (*at(b[0], b[1] + b[3]), b[2] * em, b[3] * em)
        def written(lines, x, y, ha):
            """Lines of text from `y` down, each placed by its first baseline."""
            out = []
            for v, size, bold in lines:
                y += text.CAP_HEIGHT * size if not out else 1.45 * size
                out.append((v, *at(x, y), size * em, bold, ha))
                y += 1.2 * size * v.count('\n')
            return out
        steps, rooms = [], {}
        for i, p in enumerate(flow['steps']):
            (x, y, w, h), (_, full, _, block, _, lines) = p.box, sizes[p]
            mid, spot = x + w / 2, dict(box = boxed(p.box), block = block, drawings = [], number = None)
            if block:
                size = full - 2 * 0.72
                left = x + 0.9 + 1.75 if flow['number'] else mid
                spot['lines'] = written(lines, left, y + (h - size) / 2, 'left' if flow['number'] else 'center')
                if flow['number']:
                    spot['number'] = (*at(x + 0.6 + 0.72, y + h / 2), 0.72 * em, str(i + 1))
            elif p.name in flow['glyphs']:
                drawn = [(text.glyph(*v), self._flow_scale(v, larger) * k) for v in flow['glyphs'][p.name]]
                boxes = [g.extent(u, pal.is_dark) for g, u in drawn]
                right = at(mid, 0)[0] - (sum(b[2] - b[0] for b in boxes) + 1.1 * em * (len(boxes) - 1)) / 2
                tallest = max(b[3] - b[1] for b in boxes)
                middle = at(0, y + CLEAR)[1] - tallest / 2
                for (g, u), b in zip(drawn, boxes):
                    spot['drawings'].append((g, right - b[0], middle - (b[1] + b[3]) / 2, u))
                    right += b[2] - b[0] + 1.1 * em
                spot['lines'] = written(lines, mid, y + CLEAR + tallest / em + 0.75, 'center')
            else:
                top = full - (flow['rooms'][p.name] or (0.0, 5.6))[1] - CLEAR
                spot['lines'] = written(lines, mid, y + CLEAR, 'center')
                rooms[p.name] = boxed((x + CLEAR, y + top, w - 2 * CLEAR, h - top - CLEAR))
            steps.append(spot)
        grounds = [dict(box = boxed(p.box), depth = sum(q.kind == 'group' for q in p.line()) - 1, lines = written(
            sizes[p][5], p.box[0] + p.box[2] / 2, p.box[1] + layouts.PAD, 'center')) for p in flow['groups']]
        arrows = []
        for v, way, spot in ways:
            steps_of = [tuple(c for q in zip(s[::2], s[1::2]) for c in at(*q)) for s in layouts.rounded(way)]
            label = None
            (x, y), ha, va, crossed = spot
            if v['label']:
                shown = said(v['label'], 9.0) if v['lane'] is None else lanes[id(v)]
                lines = shown.count('\n')
                y += small * (text.CAP_HEIGHT * {'top': 1.0, 'center': 0.5, 'bottom': 0.0}[va] - 1.2 * lines * {
                    'top': 0.0, 'center': 0.5, 'bottom': 1.0}[va])
                label = shown, *at(x, y), small * em, ha
            arrows.append(dict(steps = steps_of, back = v['back'], label = label, crossed = crossed and bool(label)))
        return dict(steps = steps, grounds = grounds, ways = arrows, rooms = rooms, em = em,
                    need = tuple(v * em for v in need))

    def _d_grounds(self, c, a):
        pal, flow = self.pal, a['flow']
        plan = self._flow_plan(flow)
        own = self._own(a)
        # All lie under the steps that recede, and so in the first pass, whether they recede or not
        kept = np.ones(len(own), dtype = bool) if c.passing is None else self._focused(a, len(own))
        for i, ground in enumerate(plan['grounds'] if c.passing != 'focus' else ()):
            n, rgb = len(c.ops), self._paint(c, a, a['rgb'][i], not kept[i])
            x, y, w, h = ground['box']
            # A ground within a ground is the page's own color again, and one in that is tinted
            tint = pal.color('paper') if ground['depth'] % 2 else mix(rgb, 0.1, pal.color('paper'))
            marks.rounded(c, x, y, w, h, (0.5 + pal.corner) * plan['em'] * (pal.corner > 0), tint)
            ink = legible(pal.shades(rgb)[0], tint, LC_TEXT)
            for v, u, t, size, bold, ha in ground['lines']:
                text.draw(c, u, t, v, size, ink, bold, ha = ha, linespacing = 1.2)
            marks.tag(c, n, part = own[i][0])
            for op in c.ops[n:]:
                op['ground'] = True
            if getattr(c, 'hover', False):
                marks.tag(c, n, hover = (tuple(own[i]), tuple(own[i])))

    def _d_arrows(self, c, a):
        pal, flow = self.pal, a['flow']
        plan, own = self._flow_plan(flow), self._own(a)
        pick, back = self._chosen(c, a, len(own))
        rgb = self._paint(c, a, a['rgb'], back)
        em, lw = plan['em'], max(0.5 * pal.line_width * plan['em'] / 10.0, 0.5)
        head = max(0.62 * em, 3.4 * lw)
        def write(v, x, y, size, ha, halo = 0.0):
            paper = pal.color('paper')
            text.draw(c, x, y, v, size, legible(rgb, paper, LC_TEXT), pal.text_bold, ha = ha, linespacing = 1.2,
                      halo = halo, halo_color = paper)
        for i, way in enumerate(plan['ways']):
            if not pick[i]:
                continue
            n, steps = len(c.ops), list(way['steps'])
            # The line ends where its head begins
            (x0, y0), (x1, y1) = steps[-2][-2:], steps[-1][-2:]
            far = math.hypot(x1 - x0, y1 - y0)
            ux, uy = (x1 - x0) / far, (y1 - y0) / far
            tip = x1 - ux * 0.12 * em, y1 - uy * 0.12 * em
            steps[-1] = tip[0] - ux * 0.9 * head, tip[1] - uy * 0.9 * head
            marks.route(c, steps, rgb, lw, dash = (2.6 * lw, 2.0 * lw) if way['back'] else None)
            marks.tip(c, *tip, ux, uy, head, rgb)
            if way['label'] and not way['crossed']:
                write(*way['label'])
            marks.tag(c, n, part = own[i][-1])
            if getattr(c, 'hover', False):
                # A thin line is hard to find, so an unpainted one along it widens its grip
                m = len(c.ops)
                marks.route(c, steps, rgb, max(lw, GRIP), 0.0)
                marks.tag(c, m, grip = True)
                marks.tag(c, n, hover = (tuple(own[i]), (own[i][-1], *own[i][:-1])), series = tuple(
                    p.name for p in flow['links'][i]['of']))
        # A label that had no room between the arrows lies over those that run through it, each with a gap around it
        for i, way in enumerate(plan['ways']):
            if pick[i] and way['crossed']:
                n = len(c.ops)
                write(*way['label'], halo = 0.5 * way['label'][3])
                marks.tag(c, n, part = own[i][-1])

    def _d_steps(self, c, a):
        pal, flow = self.pal, a['flow']
        plan, own = self._flow_plan(flow), self._own(a)
        pick, back = self._chosen(c, a, len(own))
        for i, step in enumerate(plan['steps']):
            if not pick[i]:
                continue
            n, ink = len(c.ops), self._paint(c, a, pal.color('ink'), back)
            x, y, w, h = step['box']
            if step['block']:
                rgb = self._paint(c, a, a['rgb'][i], back)
                marks.block(c, pal, x, y, w, h, rgb, min(pal.corner * plan['em'], h / 2), 0.55)
                ink = pal.color(pal.text_on(rgb))
                # A block behind what is in focus keeps its text, more quietly
                ink = legible(mix(ink, 0.55, rgb), rgb, LC_TEXT) if back else ink
                if step['number']:
                    u, v, r, s = step['number']
                    marks.shapes(c, *np.array([[u], [v], [r]]), ink)
                    size = 1.0 * r
                    text.draw(c, u, v - text.CAP_HEIGHT * size / 2, s, size, rgb, True, ha = 'center')
            for g, u, v, scale in step['drawings']:
                _draw_drawing(c, g, u, v, scale, (1.0, 1.0, 1.0) if pal.is_dark else None, pal if back else None)
            for j, (v, u, t, size, bold, ha) in enumerate(step['lines']):
                text.draw(c, u, t, v, size, ink if step['block'] or not j else self._paint(c, a, pal.color('muted'),
                                                                                         back), bold, ha = ha,
                          linespacing = 1.2)
            marks.tag(c, n, part = own[i][0])
            if getattr(c, 'hover', False):
                marks.tag(c, n, hover = (tuple(own[i]), tuple(own[i])))

    def _net_glyph(self, net, i, edge = False):
        """The drawing of a node's label or of an edge's, or None where it is text."""
        maker, said = (net['edge_glyphs'], net['notes'][i]) if edge else (net['glyphs'], net['labels'][i])
        return text.glyph(maker, said) if maker and said else None

    def _net_plan(self, net):
        """A network on the page as laid out, at the largest scale up to its type's at which it fits the axes: each
        node's (x, y, radius), its label as (drawing or None, x, y, scale or size, ha), and the box of both, each edge's
        steps for marks.route, with the (x, y, dx, dy) of its heads and its width, the place and size of its label, and
        how wide and tall axes would show all of that at the type's own size. Kept for the page as laid out."""
        key = (self.rect, id(self.pal))
        if net.get('_plan', (None, ))[0] != key:
            net['_plan'] = (key, self._net_layers(net) if net['spots'] is None else self._net_spots(net))
        return net['_plan'][1]

    def _net_sizes(self, net):
        """Each node's radius, and its label's width, height, and drawing with its box, at the type's own size."""
        pal, n = self.pal, len(net['names'])
        area = np.full(n, 70.0) if net['area'] is None else net['area']
        radius = np.sqrt(np.maximum(area, 0.0) * pal.point_scale) / 2 if net['dots'] else np.zeros(n)
        glyphs = [self._net_glyph(net, i) for i in range(n)]
        boxes = [g.extent(pal.tick_size * text.GLYPH_SYMBOL, pal.is_dark) if g else
                 (0.0, 0.0, text.width(s, pal.tick_size, pal.text_bold), text.CAP_HEIGHT * pal.tick_size if s else 0.0)
                 for g, s in zip(glyphs, net['labels'])]
        return radius, glyphs, boxes

    def _net_note(self, net, j, k):
        """An edge's label in a network drawn at a scale of `k`: its drawing or None, its scale or size, and its box."""
        g, size = self._net_glyph(net, j, True), 0.85 * self.pal.tick_size * k
        return (g, size * text.GLYPH_SYMBOL, g.extent(size * text.GLYPH_SYMBOL, self.pal.is_dark)) if g else (
            None, size, (0.0, 0.0, text.width(net['notes'][j], size, self.pal.text_bold), text.CAP_HEIGHT * size))

    def _net_aside(self, net, above, edge, top, mid):
        """How far each node's edges back to itself, with their labels, reach past the right side and the top of all
        that it holds, at the type's own size. Their loop stands at the right of the dot, or `above` it, whose own
        right side, top, and middle lie so far within what the node holds."""
        out, sp = np.zeros((2, len(net['names']))), self.pal.spacing
        for j, (a, b) in enumerate(net['pairs']):
            if a == b:
                box = self._net_note(net, j, 1.0)[2]
                said, tall = (4.0 * sp + box[2] - box[0]) * bool(net['notes'][j]), 1.5 + 13.5 * sp
                reach = (6.0 * sp + said - mid[a], tall - top[a]) if above[a] else (tall + said - edge[a], 0.0)
                out[:, a] = np.maximum(out[:, a], reach)
        return out

    def _net_into(self, radius, glyphs, boxes):
        """How far from the left of each node's dot or drawing the middle of a loop above it stands, over the highest
        symbol of a drawing."""
        pts = self.pal.tick_size * text.GLYPH_SYMBOL
        return np.array([r or (max(g.symbols, key = lambda s: (round(s[1] + s[2], 2), -abs(s[0])))[0] * pts - b[0] if
                               g and g.symbols else (b[2] - b[0]) / 2) for r, g, b in zip(radius, glyphs, boxes)])

    def _net_layers(self, net):
        """_net_plan for a layered network: a node's dot leads its label along the flow, both centered across it."""
        pal, (x0, y0, w, h) = self.pal, self.rect
        radius, glyphs, boxes = self._net_sizes(net)
        n, gap, size = len(radius), 3.5 * pal.spacing, pal.tick_size
        wide, tall = [b[2] - b[0] for b in boxes], [b[3] - b[1] for b in boxes]
        noted = [self._net_glyph(net, i, True) for i in range(len(net['pairs']))]
        into = self._net_into(radius, glyphs, boxes)
        def stand(right):
            """The layout along one direction, at the type's own size, and the scale at which it fits the axes."""
            across, along = (tall, wide) if right else (wide, tall)
            span = [max(2 * r, v) for r, v in zip(radius, across)]
            deep = [2 * r + v + gap * (r > 0 and v > 0) for r, v in zip(radius, along)]
            # An edge back to its node loops to the right of it, or above it where the flow leaves to the right
            inner = np.where(radius > 0, np.array(span) / 2 - radius, 0.0)
            aside, up = self._net_aside(net, [right] * n, inner, inner, np.array(deep) - into)
            room, long = (np.array(span) + 2 * (up if right else aside)).tolist(), (
                np.array(deep) + aside * right).tolist()
            rank, place, routes = layouts.layered(room, net['pairs'], 1.6 * size, 1.1 * size)
            bands = [max((d for d, k in zip(long, rank) if k == r), default = 0.0) for r in range(max(rank) + 1)]
            # How far everything reaches to either side, the edges that pass a layer included
            sides = np.array([(p, v / 2) for p, v in zip(place, room)] + [(p, 0.3 * size) for passed, _ in routes
                                                                         for p in passed])
            low = float((sides[:, 0] - sides[:, 1]).min())
            whole = float((sides[:, 0] + sides[:, 1]).max()) - low
            # Room between layers for the curves, and more for labels that stand on them
            between = (4.2 if any(net['notes']) else 2.8) * size + (max(
                [text.width(s, size, pal.text_bold) if g is None else 2.0 * size for s, g in zip(net['notes'], noted)],
                default = 0.0) if right and any(net['notes']) else 0.0)
            length = sum(bands) + between * (len(bands) - 1)
            fit = min((h if right else w) / max(whole, 1e-9), (w if right else h) / max(length, 1e-9))
            return fit, right, span, deep, long, sides, rank, place, routes, bands, low, whole, between, length
        most = 1.75 if net['glyphs'] else 1.0
        found = [stand(right) for right in ((False, True) if net['direction'] is None else (net['direction'] ==
                                                                                          'right', ))]
        # Down, unless that would draw the nodes smaller
        plan = found[0] if found[0][0] >= most or len(found) == 1 else max(found, key = lambda v: v[0])
        fit, right, span, deep, long, sides, rank, place, routes, bands, low, whole, between, length = plan
        k = min(fit, most)
        room, reach = (h, w) if right else (w, h)
        # What room is left goes between the nodes, up to a point: as far as all stay within the axes
        reached = lambda u: float((sides[:, 0] * u + sides[:, 1]).max() - (sides[:, 0] * u - sides[:, 1]).min()) * k
        spread, most = (2.0, 2.0) if reached(2.0) <= room else (1.0, 2.0)
        for _ in range(24 if spread < most else 0):
            mid = (spread + most) / 2
            spread, most = (mid, most) if reached(mid) <= room else (spread, mid)
        between = min(2.2 * between * k, (reach - sum(bands) * k) / max(len(bands) - 1, 1)) if len(bands) > 1 else 0.0
        mids, ends = [(p - low - whole / 2) * k * spread for p in place], (sides[:, 0] - low - whole / 2) * k * spread
        shift = float((ends + sides[:, 1] * k).max() + (ends - sides[:, 1] * k).min()) / 2
        used = sum(bands) * k + between * (len(bands) - 1)
        starts = [(reach - used) / 2 + sum(bands[:r]) * k + between * r for r in range(len(bands))]
        # From places across the flow and along it to the page
        at = (lambda u, v: (x0 + v, y0 + h / 2 - u)) if right else (lambda u, v: (x0 + w / 2 + u, y0 + h - v))
        nodes, labels, borders = [], [], []
        for i in range(n):
            u, first = mids[i] - shift, starts[rank[i]] + (bands[rank[i]] - long[i]) * k / 2
            r = radius[i] * k
            nodes.append((*at(u, first + r), r))
            lead = first + 2 * r + (gap * k if r and (wide[i] or tall[i]) else 0.0)
            ex, ey = at(u, lead)
            left, bottom, _, top = (v * k for v in boxes[i])
            labels.append((glyphs[i], ex - left if right else ex - left - wide[i] * k / 2,
                           ey - bottom - tall[i] * k / 2 if right else ey - top, size * k * (
                               text.GLYPH_SYMBOL if glyphs[i] else 1.0), 'left'))
            corners = [at(u - span[i] * k / 2, first), at(u + span[i] * k / 2, first + deep[i] * k)]
            borders.append((min(c[0] for c in corners), min(c[1] for c in corners), max(c[0] for c in corners),
                            max(c[1] for c in corners), u, first, first + deep[i] * k))
        def ports(i):
            """Where edges reach a node and leave it, as places across and along the flow: a drawing's symbols nearest
            its middle there, as its box may be empty."""
            u, first, last = borders[i][4:]
            g, x, y, pts, _ = labels[i]
            if g is None or not g.symbols:
                return (u, first), (u, last)
            if right:
                inward = min(g.symbols, key = lambda s: (round(s[0] - s[2], 2), abs(s[1])))
                level = (lambda v: y0 + h / 2 - y - v * pts)
                return (u, first) if nodes[i][2] else (level(inward[1]), x + (inward[0] - inward[2]) * pts - x0), (
                    level(0.0), last)
            column = min(g.symbols, key = lambda s: (round(abs(x + s[0] * pts - x0 - w / 2 - u), 2), s[1]))[0]
            held = [s for s in g.symbols if abs(s[0] - column) < 0.5]
            place = x + column * pts - x0 - w / 2
            return (u, first) if nodes[i][2] else (place, y0 + h - y - max(s[1] + s[2] for s in held) * pts), (
                place, y0 + h - y - min(s[1] - s[2] for s in held) * pts)
        edges, spots = [], []
        inlets, outlets = zip(*[ports(i) for i in range(n)])
        # Edges between the same two nodes run beside each other
        beside = {}
        for j, (a, b) in enumerate(net['pairs']):
            beside.setdefault((min(a, b), max(a, b)), []).append(j)
        for j, ((a, b), (passed, back), thick) in enumerate(zip(net['pairs'], routes, net['thick'])):
            if a == b:
                loop, places = self._net_loop(net, j, k, nodes[a], labels[a], borders[a], right)
                edges.append(loop)
                spots.append(places)
                continue
            a, b = (b, a) if back else (a, b)
            twins = beside[min(a, b), max(a, b)]
            aside = (twins.index(j) - (len(twins) - 1) / 2) * 1.1 * size * k
            lw, size_of_head = self._net_line(net, thick, k)
            begin = outlets[a][1] + 1.5 * k + size_of_head * back
            end = inlets[b][1] - 1.5 * k - size_of_head * (not back)
            stops = [outlets[a][0] + aside, *((p - low - whole / 2) * k * spread - shift for p in passed),
                     inlets[b][0] + aside]
            steps, middles = [at(stops[0], begin)], []
            for j, (u, v) in enumerate(zip(stops, stops[1:])):
                r = rank[a] + j
                top, foot = max(begin, starts[r] + bands[r] * k), min(end, starts[r + 1])
                if j or top > begin:
                    steps.append(at(u, top))
                mid = (top + foot) / 2
                steps.append((*at(u, mid), *at(v, mid), *at(v, foot)))
                # Along the curve, where a label may stand
                middles += [at(u + (v - u) * t * t * (3 - 2 * t), top + (foot - top) * t * (1.5 - 1.5 * t + t * t))
                            for t in (0.5, 0.35, 0.65, 0.2, 0.8, 0.9)]
            if end > min(end, starts[rank[b]]):
                steps.append(at(stops[-1], end))
            tips = []
            if net['directed']:
                (tx, ty), (bx, by) = (at(stops[0], begin - size_of_head), at(stops[0], begin)) if back else (
                    at(stops[-1], end + size_of_head), at(stops[-1], end))
                tips = [(tx, ty, tx - bx, ty - by)]
            edges.append((steps, tips, lw))
            spots.append(middles)
        borders = [v[:4] for v in borders]
        need = (length, whole) if right else (whole, length)
        return nodes, labels, borders, edges, self._net_notes(net, spots, borders, edges, k), need

    def _net_spots(self, net):
        """_net_plan for a network whose nodes have places: each node's dot stands over its label or under it, or its
        drawing alone in its place, and nodes that would meet push each other apart."""
        pal, (x0, y0, w, h) = self.pal, self.rect
        radius, glyphs, boxes = self._net_sizes(net)
        n, gap, size = len(radius), 2.5 * pal.spacing, pal.tick_size
        wide, tall = np.array([(b[2] - b[0], b[3] - b[1]) for b in boxes]).T
        deep = 2 * radius + tall + gap * ((radius > 0) & (tall > 0))
        spots, middle, span = net['spots'], np.array([w, h]) / 2, np.maximum(2 * radius, wide)
        # A name stands under its dot, or over it where edges would run through it there and not above, unless the node
        # has a loop, which stands right of the dot, or over it where an edge leaves to the right
        met = [[] for _ in range(n)]
        for a, b in net['pairs']:
            for u, v in ((a, b), (b, a)) if a != b else ():
                met[u].append(math.atan2(*(spots[v] - spots[u])[::-1]))
        clear = lambda i, way: min((abs(math.remainder(v - way, math.tau)) for v in met[i]), default = math.pi)
        below, right, above = ([clear(i, way) for i in range(n)] for way in (-math.pi / 2, 0.0, math.pi / 2))
        own = {a for a, b in net['pairs'] if a == b}
        over = [bool(r and t and b < 0.9 and a > b + 0.3) and i not in own for i, (r, t, a, b) in enumerate(
            zip(radius, tall, above, below))]
        looped = [r < 0.9 and a > r for a, r in zip(above, right)]
        aside = self._net_aside(net, looped, np.where(radius > 0, span / 2 - radius, 0.0), np.zeros(n), np.where(
            radius > 0, span / 2, wide - self._net_into(radius, glyphs, boxes))).T / 2
        # What a loop takes at one side puts the middle of all that a node holds off its own
        half = np.column_stack([span, deep]) / 2 + pal.spacing + aside
        gaps = [np.subtract.outer(v, v) for v in spots.T]
        def settled(k):
            """The nodes' middles at a scale, pushed apart within the axes, and whether none meet."""
            own, off = half * k, aside * k
            low, high = own - middle - off, middle - own - off
            # As wide and as tall as lets every two nodes stand within the axes
            fits = [float(np.min(np.where(v > 1e-9, np.subtract.outer(top, foot) / np.maximum(v, 1e-9), math.inf)))
                    for v, foot, top in zip(gaps, low.T, high.T)]
            # Wider or taller than given, to fill the page, by a little
            each = [0.0 if not math.isfinite(v) else max(min(v, 1.4 * min(fits)), 0.0) for v in fits]
            at = spots * each
            at += ((low - at).max(0) + (high - at).min(0)) / 2
            for turn in range(120):
                # Only nodes as near along the page as the widest two are wide can meet
                held = at + off
                order = np.argsort(held[:, 0], kind = 'stable')
                x = held[order, 0]
                ahead = np.searchsorted(x, x + 2 * own[:, 0].max(), 'right') - np.arange(n) - 1
                i = np.repeat(np.arange(n), ahead)
                j = i + 1 + np.arange(len(i)) - np.repeat(np.cumsum(ahead) - ahead, ahead)
                i, j = order[i], order[j]
                away = held[i] - held[j]
                over = own[i] + own[j] - np.abs(away)
                meet = (over > 0.01).all(1)
                if not meet.any():
                    return at, True
                # The shorter way out, each its half, and of two in one place the later one to the right or down
                i, j, away, over = i[meet], j[meet], away[meet], over[meet]
                side = np.where(away != 0, np.sign(away), np.sign(i - j)[:, None])
                push = np.where((over[:, :1] <= over[:, 1:]) == [True, False], over, 0.0) * side
                at = np.clip(at + 0.55 * np.column_stack([np.bincount(i, v, n) - np.bincount(j, v, n)
                                                          for v in push.T]), low, high)
            return at, False
        k, least = 1.75 if net['glyphs'] else 1.0, 1.0 if net['glyphs'] else TICK_MIN
        # Text stays large enough to read, though it then lies over what it meets; nodes that would cover more than the
        # page cannot stand apart
        while k * size > least and 4 * (half * k).prod(1).sum() > w * h:
            k *= 0.92
        at, done = settled(k)
        while not done and k * size > least:
            k *= 0.92
            at, done = settled(k)
        nodes, labels, borders, cores = [], [], [], []
        for i in range(n):
            x, y = x0 + w / 2 + at[i, 0], y0 + h / 2 + at[i, 1]
            r, top, foot = radius[i] * k, y + deep[i] * k / 2, y - deep[i] * k / 2
            nodes.append((x, foot + r if over[i] else top - r, r))
            left, _, _, rise = (v * k for v in boxes[i])
            labels.append((glyphs[i], x - left - wide[i] * k / 2, (top if over[i] else foot + tall[i] * k) - rise,
                           size * k * (text.GLYPH_SYMBOL if glyphs[i] else 1.0), 'left'))
            borders.append((x - wide[i] * k / 2, foot, x + wide[i] * k / 2, top))
            cores.append((x - r, nodes[i][1] - r, x + r, nodes[i][1] + r) if r else borders[-1])
        core, edges, spots = np.array(cores), [], []
        mids, reaches = (core[:, :2] + core[:, 2:]) / 2, np.hypot(*(core[:, 2:] - core[:, :2]).T) / 2
        # Edges between the same two nodes, those from the first of them in front
        beside, page = {}, (np.array([x0, y0]), np.array([x0 + w, y0 + h]))
        for j, (a, b) in sorted(enumerate(net['pairs']), key = lambda v: v[1][0] > v[1][1]):
            beside.setdefault((min(a, b), max(a, b)), []).append(j)
        for j, ((a, b), thick) in enumerate(zip(net['pairs'], net['thick'])):
            lw, head = self._net_line(net, thick, k)
            if a == b:
                loop, places = self._net_loop(net, j, k, nodes[a], labels[a], borders[a], looped[a])
                edges.append(loop)
                spots.append(places)
                continue
            p, q = ((core[i, :2] + core[i, 2:]) / 2 for i in (a, b))
            if not np.hypot(*(q - p)):
                edges.append(([tuple(p.tolist()), tuple(q.tolist())], [], lw))
                spots.append([])
                continue
            # Straight, or bent just far enough to go around the nodes between, each of several between the same two
            # with a bend of its own
            twins = beside[min(a, b), max(a, b)]
            lean = ((len(twins) - 1) / 2 - twins.index(j)) * 0.24 * (1 if a < b else -1)
            bends = [0.0, 0.12, -0.12, 0.24, -0.24, 0.36, -0.36, 0.5, -0.5] if not lean else [
                lean + math.copysign(v, lean) for v in (0.0, 0.12, 0.24, 0.36)]
            t, along = np.linspace(0.0, 1.0, 65)[:, None], q - p
            # How far from the straight line each other node lies, as a bend reaches no farther out than its share of it
            far = mids - p
            off = np.hypot(*(far - np.clip(far @ along / (along @ along), 0.0, 1.0)[:, None] * along).T) - reaches
            off[[a, b]] = math.inf
            for bend in bends:
                c = (p + q) / 2 + 2 * bend * np.array([p[1] - q[1], q[0] - p[0]])
                line = (1 - t) ** 2 * p + 2 * t * (1 - t) * c + t * t * q
                near = core[off <= abs(bend) * np.hypot(*along) + 3.0]
                if ((line[:, None] <= near[None, :, :2] - 1.5) | (line[:, None] >= near[None, :, 2:] + 1.5)).any(
                        2).all() and (not bend or ((line >= page[0]) & (line <= page[1])).all()):
                    break
            else:
                c, line = (p + q) / 2, p + t * (q - p)
            ends = []
            for i, along, room in ((a, line, 1.5 * k), (b, line[::-1], 1.5 * k + head)):
                # Where the line has left the node, and its name too
                within = ((along >= core[i, :2] - room) & (along <= core[i, 2:] + room)).all(1)
                if radius[i]:
                    within = np.hypot(*(along - along[0]).T) < radius[i] * k + room
                    if tall[i]:
                        # The corners of the name, which an edge beside it may come near
                        u, foot, v, top = np.add(borders[i], (-0.3 * room, -room, 0.3 * room, room))
                        foot, top = (core[i, 3], top) if over[i] else (foot, core[i, 1])
                        within |= ((along >= (u, foot)) & (along <= (v, top))).all(1)
                        # A head that comes from the side needs its whole length outside the name, whose corner it
                        # may cut between two of the line's points
                        l, foot, r, top = np.add(borders[i], np.multiply(1.5 * k, (-0.3, -1.0, 0.3, 1.0)))
                        foot, top = (core[i, 3], top) if over[i] else (foot, core[i, 1])
                        fine = np.column_stack([np.interp(np.linspace(0, 64, 1025), np.arange(65), v) for v in along.T])
                        named = fine[((fine >= (l, foot)) & (fine <= (r, top))).all(1)]
                        if len(named):
                            gone = math.hypot(*(named[-1] - along[0])) + room - 1.5 * k
                            within |= np.hypot(*(along - along[0]).T) < gone
                last = int(np.flatnonzero(within)[-1]) + 1 if within.any() else 0
                ends.append(t[last, 0] if last < len(t) / 2 else 0.5)
            t0, t1 = ends[0], 1.0 - ends[1]
            if t1 <= t0:
                edges.append(([tuple(p.tolist()), tuple(p.tolist())], [], lw))
                spots.append([])
                continue
            on = lambda u, v: (1 - u) * (1 - v) * p + (u + v - 2 * u * v) * c + u * v * q
            start, turn, end = on(t0, t0), on(t0, t1), on(t1, t1)
            steps = [tuple(start.tolist()), tuple(np.r_[start + 2 / 3 * (turn - start), end + 2 / 3 * (turn - end),
                                                        end].tolist()) if bend else tuple(end.tolist())]
            ux, uy = (end - turn) / max(np.hypot(*(end - turn)), 1e-9)
            tips = [(end[0] + ux * head, end[1] + uy * head, ux * head, uy * head)] if head else []
            edges.append((steps, tips, lw))
            spots.append([tuple(on(v, v).tolist()) for v in (t0 + (t1 - t0) * u for u in (
                0.5, 0.35, 0.65, 0.2, 0.8, 0.9))])
        return nodes, labels, borders, edges, self._net_notes(net, spots, borders, edges, k), (w / k, h / k)

    def _net_line(self, net, thick, k):
        """An edge's width and the length of its head, or zero without one, in a network drawn at a scale of `k`."""
        lw = thick * self.pal.line_width / 2 * min(1.0, k) ** 0.7
        return lw, max(5.5 * k ** 0.5, 1.9 * lw + 2.2) * net['directed']

    def _net_loop(self, net, j, k, node, label, border, above = False):
        """An edge from a node back to itself, as a loop at the right of its dot or of its drawing's last symbol there,
        or `above` it, and where its label may stand, right of the loop."""
        (x, y, radius), (g, gx, gy, pts, _), r = node, label, 9.0 * self.pal.spacing * k
        lw, head = self._net_line(net, net['thick'][j], k)
        if not radius and g is not None and g.symbols:
            x, y, radius = max(g.symbols, key = lambda s: (round(s[above] + s[2], 2), -abs(s[not above])))
            x, y, radius = gx + x * pts, gy + y * pts, radius * pts
        elif not radius:
            x, y = (border[0] + border[2]) / 2, (border[1] + border[3]) / 2
            radius = (border[3] - border[1] if above else border[2] - border[0]) / 2
        elif not above:
            # Clear of the name under the dot
            y += max(0.65 * r + lw / 2 - radius, 0.0) * (border[1] < y - radius - 0.01)
        # From how far along the loop and out from the node to the page
        first = radius + 1.5 * k
        at = (lambda u, v: (x - u, y + first + v)) if above else (lambda u, v: (x + first + v, y + u))
        steps = [at(0.3 * r, 0.0), (*at(1.6 * r, 2 * r), *at(-1.6 * r, 2 * r), *at(-0.3 * r, head))]
        tips = [(*at(-0.3 * r, 0.0), *((0.0, -head) if above else (-head, 0.0)))] if head else []
        left, bottom, right, top = self._net_note(net, j, k)[2]
        u, v = at(0.0, 0.75 * r) if above else at(0.0, 1.5 * r)
        u += (right - left) / 2 + (10.0 if above else 4.0) * self.pal.spacing * k
        # Labels of further loops stand over and under the first one's in turn
        turn = net['pairs'][:j].count(net['pairs'][j])
        return (steps, tips, lw), [(u, v + (turn + 1) // 2 * (1 if turn % 2 else -1) * 1.5 * (top - bottom))]

    def _net_notes(self, net, spots, borders, edges, k):
        """Where each edge's label goes, as (drawing or None, x, y, scale or size), or None for one without: on its edge
        where that lies over the fewest nodes, other labels, and edges labeled otherwise, which it could be read as
        naming, nearest to its middle."""
        out, last = [], len(borders)
        # What lies there already, nodes first, with a row for each label to come
        held = np.concatenate([[b[:4] for b in borders], np.zeros((len(spots), 4))])
        # Points along every edge, and the edge each belongs to
        traced = [marks.traced(steps) for steps, _, _ in edges] if any(net['notes']) else [np.zeros((0, 2))]
        owner, traced = np.repeat(np.arange(len(traced)), [len(v) for v in traced]), np.concatenate(traced)
        said = np.unique(net['notes'], return_inverse = True)[1] if net['notes'] else []
        for j, (s, places) in enumerate(zip(net['notes'], spots)):
            if not s or not places:
                out.append(None)
                continue
            g, size, (left, bottom, right, top) = self._net_note(net, j, k)
            best, area = None, (right - left) * (top - bottom)
            lo, hi = np.min(places, axis = 0), np.max(places, axis = 0)
            reach = np.array([right - left, top - bottom]) / 2
            near = ((traced > lo - reach) & (traced < hi + reach)).all(1)
            near[near] = said[owner[near]] != said[j]
            others, theirs = traced[near], owner[near]
            for rank, (x, y) in enumerate(places):
                over = 0.12 * area * len(set(theirs[(np.abs(others - (x, y)) < reach).all(1)].tolist()))
                x, y = x - (left + right) / 2, y - (bottom + top) / 2
                box = (x + left, y + bottom, x + right, y + top)
                l, b, r, t = held[:last].T
                over += float((np.maximum(np.minimum(box[2], r) - np.maximum(box[0], l) + 2.0, 0.0) *
                               np.maximum(np.minimum(box[3], t) - np.maximum(box[1], b) + 2.0, 0.0)).sum())
                if best is None or (over, rank) < best[0]:
                    best = (over, rank), (g, x, y, size), box
            out.append(best[1])
            held[last], last = best[2], last + 1
        return out

    def _d_edges(self, c, a):
        pal, net = self.pal, a['net']
        _, _, _, edges, notes, _ = self._net_plan(net)
        own = self._own(a)
        pick, back = self._chosen(c, a, len(edges))
        cut = (1.0, 1.0, 1.0) if pal.is_dark else pal.color('paper')
        for i, (steps, tips, lw) in enumerate(edges):
            if not pick[i]:
                continue
            n, rgb = len(c.ops), self._paint(c, a, a['rgb'][i], back)
            marks.route(c, steps, rgb, lw)
            for x, y, dx, dy in tips:
                far = math.hypot(dx, dy)
                marks.tip(c, x, y, dx / far, dy / far, far, rgb)
            marks.tag(c, n, part = own[i][-1])
            if getattr(c, 'hover', False):
                # A thin line is hard to find, so an unpainted one along it widens its grip
                m = len(c.ops)
                marks.route(c, steps, rgb, max(lw, GRIP), 0.0)
                marks.tag(c, m, grip = True)
                u, v = net['pairs'][i]
                marks.tag(c, n, hover = (tuple(own[i]), (own[i][-1], *own[i][:-1])), series = (net['names'][u],
                                                                                               net['names'][v]))
        # Edges break off for their labels, as a thick one that runs along its label would show between the letters
        gaps = np.array([(x - 1.6, y - 0.24 * size, x + text.width(net['notes'][i], size, pal.text_bold) + 1.6,
                          y + (text.CAP_HEIGHT + 0.14) * size) for i, note in enumerate(notes) if note is not None and
                         pick[i] and not note[0] for _, x, y, size in [note]]).reshape(-1, 4)
        for x0, y0, x1, y1 in gaps:
            # Up to a label that starts right after, as the scrap of an edge between the two reads as a comma
            after = gaps[(gaps[:, 0] > x1) & (gaps[:, 0] < x1 + 6.0) & (gaps[:, 1] < y1) & (gaps[:, 3] > y0), 0]
            marks.rounded(c, x0, y0, after.min(initial = x1 + 6.0) - x0 if after.size else x1 - x0, y1 - y0, 0.0,
                          pal.color('paper'))
        for i, note in enumerate(notes):
            if note is None or not pick[i]:
                continue
            n, (g, x, y, size) = len(c.ops), note
            if g:
                _draw_drawing(c, g, x, y, size, cut, pal if back else None)
            else:
                rgb = legible(self._paint(c, a, a['rgb'][i], back), pal.color('paper'), LC_TEXT)
                text.draw(c, x, y, net['notes'][i], size, rgb, pal.text_bold, halo = 2.6 * pal.spacing,
                          halo_color = pal.color('paper'))
            marks.tag(c, n, hover = (tuple(own[i]), (own[i][-1], *own[i][:-1])))

    def _d_nodes(self, c, a):
        pal, net = self.pal, a['net']
        nodes, labels, borders, *_ = self._net_plan(net)
        pick, back = self._chosen(c, a, len(nodes))
        said = [((s, ), (s, )) for s in net['names']]
        for shade in dict.fromkeys(a['rgb']):
            on = [i for i, (rgb, keep) in enumerate(zip(a['rgb'], pick)) if rgb == shade and keep and nodes[i][2]]
            if on:
                xs, ys, rs = np.array([nodes[i] for i in on]).T
                marks.points(c, pal, xs, ys, (2 * rs) ** 2 / pal.point_scale, self._paint(c, a, shade, back),
                             ids = [net['names'][i] for i in on], hovers = [said[i] for i in on])
        ink = pal.color('ink')
        for i, (g, x, y, size, ha) in enumerate(labels):
            if not pick[i] or not net['labels'][i]:
                continue
            n = len(c.ops)
            if getattr(c, 'hover', False):
                _grip_box(c, 0.0, 0.0, borders[i])
            if g:
                _draw_drawing(c, g, x, y, size, (1.0, 1.0, 1.0) if pal.is_dark else pal.color('paper'),
                              pal if back else None)
            else:
                text.draw(c, x, y, net['labels'][i], size, self._paint(c, a, ink, back), pal.text_bold, ha = ha,
                          halo = 2.6 * pal.spacing, halo_color = pal.color('paper'))
            marks.tag(c, n, hover = said[i])

    def _base(self, v, scale, limits):
        """Where a bar or a stem starts: a log axis has no place for zero or below, so the start of the axis."""
        return v if scale != 'log' or v > 0 else min(limits)

    def _d_bars(self, c, a):
        room = np.full(a['x'].shape, np.inf)
        if self.pal.bar == 'needle' and a['x'].size > 1:
            # A needle's wide top stays clear of the bars beside it, as those of a histogram touch, and takes a quarter
            # of the gap at most, as two tops that met in its middle would read as one line across the plot
            order = np.argsort(a['x'])
            free = (np.diff(a['x'][order]) - (a['w'][order][:-1] + a['w'][order][1:]) / 2) / 4
            room[order[:-1]] = np.maximum(free, 0.0)
            room[order[1:]] = np.fmin(room[order[1:]], np.maximum(free, 0.0))
        if self.pal.bar == 'needle':
            # And of those another call drew beside them, as groups of bars side by side, but not of one it lies on
            for b in self.artists:
                if b is a or b['kind'] != 'bars' or b['horizontal'] != a['horizontal'] or not b['x'].size:
                    continue
                order = np.argsort(b['x'])
                x, w = b['x'][order], b['w'][order]
                for side in (-1, 1):
                    at = np.searchsorted(x, a['x'] + side * a['w'] / 2, 'left' if side < 0 else 'right') - (side < 0)
                    held = (at >= 0) & (at < len(x))
                    free = (np.abs(x[at[held]] - a['x'][held]) - (w[at[held]] + a['w'][held]) / 2) / 4
                    room[held] = np.fmin(room[held], np.maximum(free, 0.0))
        pick, back = self._chosen(c, a, len(a['x']))
        hover = getattr(c, 'hover', False)
        own, series = (self._own(a), self._series().get(id(a))) if hover else (None, None)
        across, along = ('y', 'x') if a['horizontal'] else ('x', 'y')
        rows = list(enumerate(zip(a['x'], a['b'], a['h'], a['w'], a['rgb'], room)))
        if self.pal.lip:
            # A slab reaches right and down, so of bars that touch, the one there draws over it
            rows.sort(key = lambda row: -self._ty(row[1][0]) if a['horizontal'] else self._tx(row[1][0]))
        for i, (x, b, v, w, rgb, free) in rows:
            # A base and height each finite can still add up past the largest float, which Python floats reach quietly
            if rgb is None or not pick[i] or not np.isfinite((x, b, v, w, float(b) + float(v))).all():
                continue
            rgb = self._paint(c, a, rgb, back)
            n = len(c.ops)
            if a['horizontal']:
                x1, x2 = self._tx(self._base(b, self._xscale, self.xlim)), self._tx(b + v)
                y1, y2 = self._ty(x - w / 2), self._ty(x + w / 2)
            else:
                x1, x2 = self._tx(x - w / 2), self._tx(x + w / 2)
                y1, y2 = self._ty(self._base(b, self._yscale, self.ylim)), self._ty(b + v)
            lx, ly, bw, bh = float(min(x1, x2)), float(min(y1, y2)), float(abs(x2 - x1)), float(abs(y2 - y1))
            # Its base lies at the far end if it runs down or left on the page
            flip = bool(x2 < x1 if a['horizontal'] else y2 < y1)
            if a['stacked']:
                marks.segment(c, self.pal, lx, ly, bw, bh, rgb, 0.0 if b == 0 else max(self.pal.heat_gap, 0.8),
                              a['alpha'], a['horizontal'], flip)
            else:
                marks.bar(c, self.pal, lx, ly, bw, bh, rgb, a['horizontal'], a['alpha'], flip,
                          min(0.7, free / w) if w else 0.0)
            marks.tag(c, n, part = i)
            if hover and 'est' in a:
                marks.tag(c, n, hover = self._estimate_hover(a, i))
            elif hover:
                marks.tag(c, n, hover = (tuple(own[i]), tuple(t for t in (
                    ' · '.join(own[i]) or self._says(across, x), series, self._says(along, v)) if t is not None)))

    def _d_errors(self, c, a):
        at, along = (self._ty, self._tx) if a['across'] else (self._tx, self._ty)
        for x, lo, hi in zip(at(a['x']), along(a['lo']), along(a['hi'])):
            if np.isfinite((x, lo, hi)).all():
                for xs, ys in (([x, x], [lo, hi]), *(([x - a['cap'], x + a['cap']], [v, v]) for v in (lo, hi))):
                    marks.polyline(c, *((ys, xs) if a['across'] else (xs, ys)), a['rgb'], a['lw'], cap = 0)

    def _d_contour(self, c, a):
        if a['lines']:
            marks.polylines(c, [(self._tx(xs), self._ty(ys)) for xs, ys in a['lines']], a['rgb'], a['lw'], a['alpha'],
                            dash = a['dash'])

    def _paired(self, rgb):
        """A group's mark in a paler shade under points in its own color, or, where its color is the palest already, in
        that color under points a shade darker."""
        dark, _, light = self.pal.shades(rgb)
        return (light, rgb) if light != rgb else (rgb, dark)

    def _across(self, a):
        """For a box, strip, or violin plot, the maps to the page across its groups and along its values, and the limits
        across and along, which a plot across the page swaps."""
        if a['horizontal']:
            return self._ty, self._tx, sorted(self.ylim), sorted(self.xlim)
        return self._tx, self._ty, sorted(self.xlim), sorted(self.ylim)

    def _spread(self, a):
        """The offsets of a box, strip, or violin plot's points from their group's place, in data units, and their
        sizes: as spread when plotted, or packed as a swarm, for the page as it stands. A swarm places the values in
        order, each as near its group's middle as it can lie without meeting a point placed before it. Where a row would
        spread past the group's width, as many equal values do, the points within a diameter of it squeeze into the
        width, and the rest of the group keeps its places."""
        if not a['swarm']:
            return a['offsets'], a['sizes']
        key = (self.rect, tuple(self.xlim), tuple(self.ylim))
        if a.get('_swarm', (None, ))[0] == key:
            return a['_swarm'][1], a['sizes']
        across, along, _, _ = self._across(a)
        out = []
        for x, v, w, size in zip(a['x'], a['values'], a['w'], a['sizes']):
            d = math.sqrt(size * self.pal.point_scale) + 0.5 * self.pal.spacing
            order = np.argsort(along(v), kind = 'stable')
            ys, xs, start = np.asarray(along(v), dtype = float)[order], np.zeros(len(v)), 0
            for i in range(len(ys)):
                # Only points less than a diameter lower can meet this one
                while ys[i] - ys[start] >= d:
                    start += 1
                dy, near = ys[i] - ys[start:i], xs[start:i]
                if not len(near):
                    continue
                reach = np.sqrt(d * d - dy * dy)
                spots = np.r_[0.0, near - reach, near + reach]
                spots = spots[np.argsort(np.abs(spots), kind = 'stable')]
                # Only the few points less than a diameter across from a spot can meet it, as no two placed ones are
                # closer, which keeps many equal values from costing the cube of their number
                k = np.argsort(near)
                nx, ny = near[k], dy[k]
                lo, hi = np.searchsorted(nx, spots - d, 'right'), np.searchsorted(nx, spots + d, 'left')
                seen = np.minimum(lo[:, None] + np.arange(max(int((hi - lo).max()), 1)), len(nx) - 1)
                meets = (seen < hi[:, None]) & ((spots[:, None] - nx[seen]) ** 2 + ny[seen] ** 2 < d * d * (1 - 1e-9))
                # The farthest spot out is always free
                xs[i] = spots[np.argmax(~meets.any(axis = 1))]
            unit = abs(float(across(x + 0.5) - across(x - 0.5)))
            reach = np.abs(xs)
            lo, hi = np.searchsorted(ys, ys - d, 'right'), np.searchsorted(ys, ys + d, 'left')
            widest = np.array([reach[a:b].max() for a, b in zip(lo, hi)])
            xs *= np.minimum(1.0, w / 2 * unit / np.maximum(widest, 1e-12))
            u = np.empty(len(v))
            u[order] = xs / unit
            out.append(u)
        a['_swarm'] = (key, out)
        return out, a['sizes']

    def _group_points(self, c, a, i, offsets, size, rgb):
        """A group's values as points at their spread places, leaving out those beyond the limits."""
        across, along, (plo, phi), (vlo, vhi) = self._across(a)
        v, px = a['values'][i], a['x'][i] + offsets
        keep = (v >= vlo) & (v <= vhi) & (px >= plo) & (px <= phi)
        # Named in PowerPoint by their group and their own names or places in it, and found by a highlight or a hover
        # by their own names and their group's
        named = a['names'] is not None and a['names'][i] is not None
        names = a['names'][i] if named else range(len(v))
        group = self._group_names(a, i)
        pick, back = self._chosen(c, a, len(v), [[str(t)] + group for t in names] if named else [group] * len(v))
        keep &= pick
        ids = ['%s %s' % (' '.join(group), t) for t, k in zip(names, keep) if k]
        hovers = None
        if getattr(c, 'hover', False):
            axis, title = 'x' if a['horizontal'] else 'y', ' · '.join(group)
            hovers = [((str(t), ) if named else (), (str(t), title, self._says(axis, u)) if named else
                       (title, self._says(axis, u))) for t, u, k in zip(names, v, keep) if k]
        n = len(c.ops)
        marks.points(c, self.pal, *marks.turn(a['horizontal'], across(px[keep]), along(v[keep])), size,
                     self._paint(c, a, rgb, back), a['alpha'], ids = ids, hovers = hovers)
        # In an interactive SVG, they light up with their group, which they belong to as a series
        marks.tag(c, n, series = tuple(group))

    def _d_box(self, c, a):
        dots = a['offsets'] is not None
        offsets, sizes = self._spread(a)
        across, along, _, (least, most) = self._across(a)
        pick, back = self._chosen(c, a, len(a['x']))
        pairs = a.get('pairs')
        rows = [(i, *row, step) for step in ((True, False) if pairs else (None, ))
                for i, row in enumerate(zip(a['x'], a['w'], a['stats'], a['rgb']))]
        for i, x, w, stats, rgb, boxes in rows:
            if pairs and boxes is False:
                # The lines that join each sample lie over all boxes and under all points
                plain, faint = self.pal.color(self.pal.muted), max(0.3 * self.pal.line_width, 0.5)
                for j, k, at, to in pairs:
                    names = None if a['names'] is None else a['names'][j]
                    both = [g for g in self._group_names(a, j) if g in self._group_names(a, k)]
                    own = [both + ([] if names is None else [str(names[q])]) for q in at]
                    drawn, receded = self._chosen(c, a, len(at), own)
                    lines = [marks.turn(a['horizontal'], across(np.array([a['x'][j] + offsets[j][q], a['x'][k] +
                                                                          offsets[k][r]])),
                                        along(np.array([a['values'][j][q], a['values'][k][r]])))
                             for q, r in zip(at, to)]
                    keep = [q for q, line in enumerate(lines) if drawn[q] and np.isfinite(line).all()]
                    # In an interactive SVG a line of its own per named sample, which lights up with its points
                    alone = getattr(c, 'hover', False) and names is not None
                    for held in [[q] for q in keep] if alone else [keep] if keep else []:
                        n = len(c.ops)
                        marks.polylines(c, [lines[q] for q in held], self._paint(c, a, plain, receded), faint,
                                        a['alpha'], cap = 0)
                        if alone:
                            marks.tag(c, n, hover = ((str(names[at[held[0]]]), ), ()))
                pairs = None
            if stats is None:
                continue
            n = len(c.ops)
            x0, x1 = float(across(x - w / 2)), float(across(x + w / 2))
            fill, ink = self._paired(rgb) if dots and a['box'] else (rgb, rgb)
            if a['box'] and pick[i] and boxes is not False:
                # In order up or across the page, which a turned axis reverses
                wide = c.state['clip']
                c.state['clip'] = c.trim if min(stats[:5]) < least or max(stats[:5]) > most else wide
                marks.box(c, self.pal, min(x0, x1), abs(x1 - x0), sorted(float(along(v)) for v in stats[:5]),
                          self._paint(c, a, fill, back), a['alpha'], a['horizontal'])
                c.state['clip'] = wide
            if dots and boxes is not True:
                self._group_points(c, a, i, offsets[i], sizes[i], ink)
            elif not dots and a['fliers'] and len(stats[5]) and pick[i]:
                marks.points(c, self.pal, *marks.turn(a['horizontal'], np.full(len(stats[5]), (x0 + x1) / 2),
                                                      along(stats[5])), 12.0, self._paint(c, a, rgb, back),
                             a['alpha'])
            marks.tag(c, n, part = ' '.join(self._group_names(a, i)))
            if getattr(c, 'hover', False):
                marks.tag(c, n, hover = self._group_hover(a, i))

    def _d_interval(self, c, a):
        pal = self.pal
        across, along, (plo, phi), limits = self._across(a)
        scale = self._xscale if a['horizontal'] else self._yscale
        pick, back = self._chosen(c, a, len(a['x']))
        # As a box's whiskers and median are drawn
        lw = max(pal.line_width * 0.5, 0.9)
        for i, (x, w, est, lo, hi, rgb) in enumerate(zip(a['x'], a['w'], a['est'], a['lo'], a['hi'], a['rgb'])):
            if not pick[i] or not math.isfinite(est) or scale == 'log' and est <= 0:
                continue
            n, rgb = len(c.ops), self._paint(c, a, rgb, back)
            mid, half = float(across(x)), abs(float(across(x + w / 2) - across(x - w / 2))) / 2
            if math.isfinite(lo) and math.isfinite(hi):
                # On a log axis, an interval that reaches zero or below runs to the axis's start, without an end there
                y0, y1 = (float(along(v)) for v in (self._base(lo, scale, limits), hi))
                cap = min(4.0 * pal.spacing, half / 2)
                lines = [([mid, mid], [y0, y1])] + [([mid - cap, mid + cap], [y, y]) for v, y in ((lo, y0), (hi, y1))
                                                    if scale != 'log' or v > 0]
                marks.polylines(c, [marks.turn(a['horizontal'], *v) for v in lines], rgb, lw, a['alpha'], cap = 0)
                under = None if back or not a['over'] else self._paint(c, a, a['over'][i], back)
                if under and apca(rgb, under) < LC_OVER:
                    # What lies over a bar too dark for it takes the color that reads there, as a box's median does
                    end, start = float(along(est)), float(along(self._base(0.0, scale, limits)))
                    inner = [([u, v], np.clip([y, w], min(start, end), max(start, end))) for (u, v), (y, w) in lines]
                    inner = [marks.turn(a['horizontal'], u, y) for (u, y), (_, was) in zip(inner, lines) if
                             y[0] != y[1] or was[0] == was[1] == y[0]]
                    if inner:
                        marks.polylines(c, inner, pal.color(pal.on(under)), lw, a['alpha'], cap = 0)
            y = float(along(est))
            if a['mark'] == 'dash':
                marks.polyline(c, *marks.turn(a['horizontal'], [mid - half, mid + half], [y, y]), rgb, 2.0 * lw,
                               a['alpha'], cap = 0)
            elif a['mark'] == 'dot' and limits[0] <= est <= limits[1] and plo <= x <= phi:
                marks.points(c, pal, *marks.turn(a['horizontal'], [mid], [y]), 60.0, rgb, a['alpha'])
            marks.tag(c, n, part = ' '.join(self._group_names(a, i)))
            if getattr(c, 'hover', False):
                marks.tag(c, n, hover = self._estimate_hover(a, i))

    def _d_numbers(self, c, a):
        pick, back = self._chosen(c, a, len(a['x']))
        rgb = self._paint(c, a, a['rgb'], back)
        for i, s, x, y, size, halo in self._number_spots(a):
            if pick[i]:
                n = len(c.ops)
                within = a.get('within')
                on = self.pal.color(self.pal.on(self._paint(c, a, within[1][i], back))) if within else rgb
                # A halo keeps it apart from grid lines and the lines of paired samples that cross it
                text.draw(c, x, y, s, size, on, self.pal.text_bold,
                          ha = 'left' if a['horizontal'] and not within else 'center',
                          va = 'center' if a['horizontal'] or within else 'baseline', halo = halo,
                          halo_color = self.pal.color('paper'))
                marks.tag(c, n, part = ' '.join(self._group_names(a, i)))
                if getattr(c, 'hover', False):
                    marks.tag(c, n, hover = self._estimate_hover(a, i))

    def _d_violin(self, c, a):
        pal = self.pal
        offsets, sizes = self._spread(a)
        across, along, _, (least, most) = self._across(a)
        pick, back = self._chosen(c, a, len(a['x']))
        for i, (x, w, stats, shape, rgb) in enumerate(zip(a['x'], a['w'], a['stats'], a['shapes'], a['rgb'])):
            if stats is None:
                continue
            dots = a['inner'] in ('points', 'swarm')
            fill, ink = self._paired(rgb) if dots else (rgb, rgb)
            cx = float(across(x))
            n, wide = len(c.ops), c.state['clip']
            trim = wide
            if shape is not None and pick[i]:
                grid, half = shape
                low, scale = min(self.xlim if a['horizontal'] else self.ylim), (
                    self._xscale if a['horizontal'] else self._yscale)
                if scale == 'log' and grid[0] < low < grid[-1]:
                    # Cut at the axis, as a kernel's end at zero or below has no place on it
                    grid, half = np.r_[low, grid[grid > low]], np.r_[np.interp(low, grid, half), half[grid > low]]
                ys = along(grid)
                trim = c.trim if grid[0] < least or grid[-1] > most else wide
                c.state['clip'] = trim
                left, right = across(x - half), across(x + half)
                marks.violin(c, pal, np.r_[left, right[::-1]], np.r_[ys, ys[::-1]], cx,
                             float(np.max(np.abs(right - left))) / 2, self._paint(c, a, fill, back), a['alpha'],
                             a['horizontal'])
            c.state['clip'] = wide if dots or shape is None else trim
            if dots or shape is None:
                self._group_points(c, a, i, offsets[i], sizes[i], ink)
            elif a['inner'] == 'box' and pick[i]:
                low, q1, median, q3, high = sorted(float(along(v)) for v in stats[:5])
                span = abs(float(across(x + w / 2) - across(x - w / 2)))
                marks.inner_box(c, pal, cx, min(max(span * 0.08, 2.5), 7.0), (low, q1, median, q3, high),
                                self._paint(c, a, rgb, back), a['alpha'], a['horizontal'])
            c.state['clip'] = wide
            marks.tag(c, n, part = ' '.join(self._group_names(a, i)))
            if getattr(c, 'hover', False):
                marks.tag(c, n, hover = self._group_hover(a, i))

    def _d_stems(self, c, a):
        pal = self.pal
        pick, back = self._chosen(c, a, len(a['x']))
        rgb = self._paint(c, a, a['rgb'], back)
        keep = np.flatnonzero(np.isfinite(a['x']) & np.isfinite(a['y']) & pick)
        if not len(keep):
            return
        xs, ys = self._tx(a['x'][keep]), self._ty(a['y'][keep])
        zero = float(self._ty(self._base(0.0, self._yscale, self.ylim)))
        scale = {'needle': 0.35, 'flat': 1.3 if pal.lip else 1.6, 'fire': 1.4}.get(pal.bar, 1.0)
        names, (places, grips) = self._own(a) if getattr(c, 'hover', False) else None, c.sticks
        for i, x, y, u, v in zip(keep.tolist(), xs, ys, a['x'][keep], a['y'][keep]):
            n = len(c.ops)
            if names is not None and names[i]:
                _grip_stick(c, x, zero, y, grips[float(x), bool(y >= zero)])
            # As a line's: the slab keeps within the stem's own width of it, and on its side of zero; one drawn as a
            # bar has a bar's
            d = min(0.6 * pal.lip, 0.42 * a['lw'] * min(scale, 1.0)) if pal.bar != 'fire' else 0.0
            tip = y - d if y < zero else max(y - d, zero)
            if d and tip != zero:
                marks.polyline(c, [x + d, x + d], [zero, tip], marks.slab(pal, rgb), a['lw'] * scale, cap = 0)
            if pal.bar == 'fire':
                # A slender bar, with its scale across the plot and its corners
                hw = a['lw'] * scale / 2.0
                marks.bar(c, pal, x - hw, min(zero, y), 2 * hw, abs(y - zero), rgb, flip = y < zero)
            elif pal.bar in ('deep', 'soft'):
                dark, base, light = pal.shades(rgb)
                hw = a['lw'] / 2.0
                grad = ((x, zero, x, y), (dark, light) if pal.bar == 'deep' else (light, base))
                marks.polygon(c, [x - hw, x + hw, x + hw, x - hw], [zero, zero, y, y], None, 1.0, grad)
            elif pal.bar == 'sear':
                dark, base, light = pal.shades(rgb)
                hw = a['lw'] / 2.0
                # As a bar: one scale across the plot, on either side of zero, so that a tall stem browns at its tip
                (_, by, _, bh), _ = c.state['clip'][0] if c.state['clip'] else ((0.0, min(zero, y), 0.0, abs(y - zero)),
                                                                                None)
                grad = ((x, zero, x, by if y < zero else by + bh), (light, base, dark))
                marks.polygon(c, [x - hw, x + hw, x + hw, x - hw], [zero, zero, y, y], None, 1.0, grad)
            else:
                marks.polyline(c, [x, x], [zero, y], rgb, a['lw'] * scale, cap = 0)
            marks.tag(c, n, part = i)
            if getattr(c, 'hover', False):
                own = () if names is None else tuple(names[i])
                marks.tag(c, n, hover = (own, own + (self._says('x', u, places), self._says('y', v))))
        if a['cap']:
            marks.points(c, pal, xs, ys, 26.0, rgb)

    def _d_hsegs(self, c, a):
        for y, x0, x1 in zip(self._ty(a['y']), self._tx(a['x0']), self._tx(a['x1'])):
            if np.isfinite((y, x0, x1)).all():
                marks.line(c, self.pal, [x0, x1], [y, y], a['rgb'], a['lw'], a['alpha'], a['dash'])

    def _d_arrow(self, c, a):
        (x0, y0), (x1, y1) = (map(float, self._onto(a['x' + k], a['y' + k])) for k in '01')
        n = math.hypot(x1 - x0, y1 - y0)
        if not math.isfinite(x0 + y0 + x1 + y1) or n <= sum(a['shrink']):
            return
        (s0, s1), ux, uy = a['shrink'], (x1 - x0) / n, (y1 - y0) / n
        at = len(c.ops)
        marks.arrow(c, self.pal, x0 + ux * s0, y0 + uy * s0, x1 - ux * s1, y1 - uy * s1, a['rgb'], a['lw'], a['alpha'],
                    a['head'], a['bend'], a['both'])
        if getattr(c, 'hover', False) and a.get('name') is not None:
            # A thin arrow is hard to find, so an unpainted line along it, part of the same element, widens its grip
            if not a['bend']:
                n = len(c.ops)
                marks.polyline(c, [x0 + ux * s0, x1 - ux * s1], [y0 + uy * s0, y1 - uy * s1], a['rgb'],
                               max(a['lw'], GRIP), 0.0, cap = 0)
                marks.tag(c, n, grip = True)
            marks.tag(c, at, hover = ((str(a['name']), ), (str(a['name']), )))

    def _slant(self, a):
        """The ends of an axline on the page, as [x, x] and [y, y], far enough each way to cross the whole axes, or None
        where its points give no line."""
        px0, py0 = float(self._tx(a['x0'])), float(self._ty(a['y0']))
        dx, dy = float(self._tx(a['x1'])) - px0, float(self._ty(a['y1'])) - py0
        if not math.isfinite(px0 + py0 + dx + dy) or not (dx or dy):
            return None
        # Its point can lie far outside the axes
        x0, y0, w, h = self.rect
        wide, away = math.hypot(w, h), math.hypot(px0 - x0 - w / 2, py0 - y0 - h / 2)
        reach = max(2.0 * wide, away + wide) / math.hypot(dx, dy)
        return [px0 - reach * dx, px0 + reach * dx], [py0 - reach * dy, py0 + reach * dy]

    def _d_aline(self, c, a):
        if (found := self._slant(a)) is not None:
            # The clip trims it to the axes
            marks.polyline(c, *found, a['rgb'], a['lw'], cap = 0, dash = a['dash'])

    def _d_rect(self, c, a):
        x0, y0, w, h = self.rect
        if a['frac']:
            xs, ys = [x0 + a['x'] * w, x0 + (a['x'] + a['w']) * w], [y0 + a['y'] * h, y0 + (a['y'] + a['h']) * h]
        else:
            xs = [float(self._tx(a['x'])), float(self._tx(a['x'] + a['w']))]
            ys = [float(self._ty(a['y'])), float(self._ty(a['y'] + a['h']))]
        if not math.isfinite(sum(xs) + sum(ys)):
            return
        (lx, hx), (ly, hy) = sorted(xs), sorted(ys)
        r = max(0.0, min(a['radius'], (hx - lx) / 2, (hy - ly) / 2))
        q = r * (1 - marks.KAPPA)
        p = c.beginPath()
        p.moveTo(lx + r, ly)
        # Each side, then the quarter circle into the next one
        for start, c1, c2, end in (((hx - r, ly), (hx - q, ly), (hx, ly + q), (hx, ly + r)),
                                   ((hx, hy - r), (hx, hy - q), (hx - q, hy), (hx - r, hy)),
                                   ((lx + r, hy), (lx + q, hy), (lx, hy - q), (lx, hy - r)),
                                   ((lx, ly + r), (lx, ly + q), (lx + q, ly), (lx + r, ly))):
            p.lineTo(*start)
            if r:
                p.curveTo(*c1, *c2, *end)
        p.close()
        edge = a['edge'] or (None, None)
        c.saveState()
        marks._style(c, a['rgb'], a['alpha'], edge[0], edge[1], a['alpha'], join = 1)
        c.drawPath(p, fill = a['rgb'] is not None, stroke = a['edge'] is not None)
        c.restoreState()

    def _d_bracket(self, c, a):
        placed = self._bracket_plan().get(id(a))
        if placed is None:
            return
        px0, px1, line, _ = placed
        k = self.pal.spacing
        marks.polyline(c, [px0, px0, px1, px1], [line - a['tip'], line, line, line - a['tip']], a['rgb'], a['lw'],
                       cap = 1 if self.pal.spine_round else 0, join = 1 if self.pal.spine_round else 0)
        text.draw(c, (px0 + px1) / 2, line + 2.0 * k, a['s'], a['size'], a['rgb'], a['bold'], ha = 'center',
                  va = 'bottom')

    def _d_hline(self, c, a):
        x0, _, w, _ = self.rect
        y = float(self._ty(a['v']))
        if math.isfinite(y):
            marks.polyline(c, [x0, x0 + w], [y, y], a['rgb'], a['lw'], cap = 0, dash = a['dash'])

    def _d_vline(self, c, a):
        _, y0, _, h = self.rect
        x = float(self._tx(a['v']))
        if math.isfinite(x):
            marks.polyline(c, [x, x], [y0, y0 + h], a['rgb'], a['lw'], cap = 0, dash = a['dash'])

    def _kept_cells(self, a):
        """Which cells of a heatmap are in a row or a column that a highlight names, or None where there is none."""
        focus = a['focus'] if a.get('focus') is not None else self._focus
        if focus is None:
            return None
        rows, columns = (np.isin(np.array([str(v) for v in (given or range(n))]), list(focus)) for given, n in zip(
            (a['rows'], a['columns']), a['m'].shape))
        return rows[:, None] | columns[None, :]

    def _d_heat(self, c, a):
        ny, nx = a['m'].shape
        # Through the limits, as they decide which way up the cells are and which of them show
        xs, ys = self._tx(np.arange(nx + 1)), self._ty(ny - np.arange(ny + 1))
        # The rows and columns a highlight names keep their shades, and the other cells recede
        rgb, kept = a['rgb'], self._kept_cells(a)
        # The slab each cell stands on in a palette with a lip: its color darkened, as a scale's has no darker shade
        under = 0.68 * rgb
        if kept is not None:
            rgb, under = (np.where(kept[..., None], v, self.pal.recede(v)) for v in (rgb, under))
        elif c.passing is not None:
            kept = np.ones((ny, nx), dtype = bool)
        if nx * ny > HEAT_IMAGE_CELLS:
            # One image holds the context and the focus alike
            if c.passing == 'focus':
                return
            op = dict(c.state)
            px = (rgb * 255.0 + 0.5).astype(np.uint8)
            seen = (np.isfinite(a['m']) * 255).astype(np.uint8)
            rows, columns = -1 if ys[-1] > ys[0] else 1, -1 if xs[-1] < xs[0] else 1
            op.update(kind = 'image', w = nx, h = ny, rgb = px[::rows, ::columns].tobytes(),
                      ctm = (float(abs(xs[-1] - xs[0])), 0.0, 0.0, float(abs(ys[-1] - ys[0])),
                             float(min(xs[0], xs[-1])), float(min(ys[0], ys[-1]))),
                      alpha = seen[::rows, ::columns].tobytes())
            c.ops.append(op)
            return
        cw, ch = float(abs(xs[1] - xs[0])), float(abs(ys[1] - ys[0]))
        # Each cell named in PowerPoint by its row and column, so that reordered rows carry their cells along
        rows, columns = a['rows'] or range(ny), a['columns'] or range(nx)
        hover = getattr(c, 'hover', False)
        scale = self._cbar['label'] if self._cbar and self._cbar['label'] else 'value'
        for r in range(ny):
            for j in range(nx):
                if np.isfinite(a['m'][r, j]) and (kept is None or kept[r, j] == (c.passing == 'focus')):
                    n = len(c.ops)
                    marks.heat_cell(c, self.pal, float(min(xs[j], xs[j + 1])), float(min(ys[r], ys[r + 1])), cw, ch,
                                    tuple(rgb[r, j]), tuple(under[r, j]))
                    marks.tag(c, n, part = '%s | %s' % (rows[r], columns[j]))
                    if hover:
                        named = tuple(str(v[i]) for v, i in ((a['rows'], r), (a['columns'], j)) if v)
                        marks.tag(c, n, hover = (named, (str(rows[r]), str(columns[j]), '%s %s' % (
                            scale, self._number(a['m'][r, j])))))

    def _d_boxes(self, c, a):
        """Outlines of cells, over a wider line of the page's color, so that they show on dark cells too."""
        lw = max(1.6 * self.pal.spacing, 0.45 * self.pal.line_width)
        for r, j in a['cells'].tolist():
            xs, ys = self._tx(np.array([j, j + 1])), self._ty(np.array([a['rows'] - r - 1, a['rows'] - r]))
            w, h = float(abs(xs[1] - xs[0])), float(abs(ys[1] - ys[0]))
            # As round as the cell, whose gap to its neighbors the line runs along
            turn = self.pal.heat_round and self.pal.heat_round * min(w, h) + self.pal.heat_gap / 2
            for rgb, wide in ((self.pal.color('paper'), 2.2 * lw), (a['rgb'], lw)):
                marks.rounded(c, float(min(xs)), float(min(ys)), w, h, turn, rgb, lw = wide)

    def _d_ridges(self, c, a):
        pal = self.pal
        x = a['x']
        n = len(a['curves'])
        tx = self._tx(x)
        for i, y in enumerate(a['curves']):
            # A curve without points has nothing to draw, its name still standing at its place
            if not len(y):
                continue
            base = n - 1 - i
            t = 0.12 + 0.88 * i / max(n - 1, 1)
            rgb = tuple(pal.sequential(t))
            ys = self._ty(base + y * a['overlap'])
            top = tuple(pal.sequential(max(0.0, t - 0.3)))
            if pal.ridge == 'tint':
                top = mix(pal.color('a2'), 0.14 + 0.62 * i / max(n - 1, 1), pal.color('paper'))
                rgb = pal.color('a0')
            peak = float(self._ty(base + np.nanmax(y) * a['overlap']) - self._ty(base))
            marks.ridge(c, pal, tx, float(self._ty(base)), ys, rgb, top, peak)

    def _d_dendro(self, c, a):
        pal = self.pal
        lw = {'deep': 1.2, 'needle': 0.45, 'flat': 2.6, 'soft': 1.5, 'sear': 1.3, 'fire': 1.3}[pal.bar]
        rgb = {'deep': pal.color('a1'), 'needle': pal.color('ink'), 'flat': pal.color('a0'), 'soft': pal.color('a2'),
               'sear': pal.color('a1'), 'fire': pal.color('a1')}[pal.bar]
        lines = {}
        for k, (ic, dc) in enumerate(zip(a['ic'], a['dc'])):
            pos, dep = np.asarray(ic) / 10.0, np.asarray(dc, dtype = float)
            lines.setdefault(rgb if a['rgb'] is None else a['rgb'][k], []).append(
                (self._tx(dep), self._ty(pos)) if a['orient'] == 'left' else (self._tx(pos), self._ty(dep)))
        for color, group in lines.items():
            marks.polylines(c, group, color, lw)

    def _draw_axes(self, c, grid):
        """The grid, which lies under the marks, or the axis lines and their ticks, which lie over them, as a bar
        or a point at the base would otherwise cover half of an axis line."""
        pal = self.pal
        if grid is True and self._inset:
            if self._inset[2:]:
                # A step of a schematic is the ground already
                return
            # Its grid lies on its own ground, over the marks of its axes, and the grid of those ends at its labels
            (x, y, w, h), (left, right, bottom, top) = self.rect, self._margins()
            marks.polygon(c, [x - left, x + w + right, x + w + right, x - left],
                          [y - bottom, y - bottom, y + h + top, y + h + top], pal.color('paper'))
            if self._inset[1]:
                self._draw_beam(c)
            return
        x0, y0, w, h = self.rect
        ink = pal.color(pal.spine_color or pal.ink)
        if self._polar:
            R, (off, tl, _) = w / 2, self._tick_room('x')
            ring = lambda r: (x0 + R + r * np.sin(np.linspace(0.0, math.tau, 181)),
                              y0 + R + r * np.cos(np.linspace(0.0, math.tau, 181)))
            n, ways = len(c.ops), self._ways()
            if grid and self.grid_on and 'grid' not in self._hidden:
                radii = [r for r in (float(self._ty(v) - y0) / 2 for v in self.yticks) if 0.5 < r < R - 0.5] + [R]
                marks.polylines(c, [ring(r) for r in radii] + [([x0 + R, x0 + R + R * ux], [y0 + R, y0 + R + R * uy])
                                                               for ux, uy in ways], pal.color(pal.faint), 1.1, cap = 0)
                marks.tag(c, n, name = 'grid')
            elif not grid and 'bottom' in self._spines():
                # The x axis line, bent into the rim, with its ticks outward
                marks.polylines(c, [ring(R + off)] + [([x0 + R + (R + off + u) * ux for u in (0.0, tl)],
                                                       [y0 + R + (R + off + u) * uy for u in (0.0, tl)])
                                                      for ux, uy in ways if tl], ink, pal.spine_width, cap = 0)
                marks.tag(c, n, name = 'spine bottom')
            return
        if grid:
            for j, v in enumerate(self.yticks if self.grid_on and 'grid' not in self._hidden else ()):
                y = float(self._ty(v))
                n = len(c.ops)
                marks.polyline(c, [x0, x0 + w], [y, y], pal.color(pal.faint), 1.1, cap = 0)
                marks.tag(c, n, name = 'grid %s' % (self.ylabels[j] if j < len(self.ylabels) else j))
            return
        off = pal.spine_offset
        cap = 1 if pal.spine_round else 0
        spines = self._spines()
        xt, yt = [float(self._tx(v)) for v in self.xticks], [float(self._ty(v)) for v in self.yticks]
        if 'left' in spines:
            tl = self._tick_room('y')[1]
            lo, hi = (min(yt), max(yt)) if off and yt else (y0, y0 + h)
            n = len(c.ops)
            marks.polyline(c, [x0 - off, x0 - off], [lo, hi], ink, pal.spine_width, cap = cap)
            marks.tag(c, n, name = 'spine left')
            for j, y in enumerate(yt if tl else ()):
                n = len(c.ops)
                marks.polyline(c, [x0 - off - tl, x0 - off], [y, y], ink, pal.spine_width, cap = 0)
                marks.tag(c, n, name = 'tick y %s' % (self.ylabels[j] if j < len(self.ylabels) else j))
        if 'bottom' in spines:
            tl = self._tick_room('x')[1]
            lo, hi = (min(xt), max(xt)) if off and xt else (x0, x0 + w)
            n = len(c.ops)
            marks.polyline(c, [lo, hi], [y0 - off, y0 - off], ink, pal.spine_width, cap = cap)
            marks.tag(c, n, name = 'spine bottom')
            for j, x in enumerate(xt if tl else ()):
                n = len(c.ops)
                marks.polyline(c, [x, x], [y0 - off - tl, y0 - off], ink, pal.spine_width, cap = 0)
                marks.tag(c, n, name = 'tick x %s' % (self.xlabels[j] if j < len(self.xlabels) else j))

    def _draw_text(self, c):
        pal = self.pal
        x0, y0, w, h = self.rect
        tick_rgb = pal.color(pal.tick_color or pal.muted)
        off, xtl, pad = self._tick_room('x')
        _, ytl, ypad = self._tick_room('y')
        size = pal.tick_size
        heat = 'heat' in {a['kind'] for a in self.artists}
        small, ytext = self._tick_sizes()
        ink = pal.color(pal.ink)
        above = self._tick_opts['x'].get('top', False)
        rise = y0 + h + self._tick_opts['x'].get('pad', 5.0 * pal.spacing)
        # Glyphs are cut out as stickers on a dark page, whose SNFG ink would vanish into it
        sticker = (1.0, 1.0, 1.0) if pal.is_dark else None
        if self._polar:
            self._draw_rim(c)
        for v, s in zip(self.xticks, () if self._polar else self.xlabels):
            x = float(self._tx(v))
            n = len(c.ops)
            g = self._tick_glyph('x', s)
            if g is not None:
                left, bottom, right, top = self._glyph_extent('x', g)
                pts = small * text.GLYPH_SYMBOL * self._gscale['x']
                # Its root at the tick once it runs up the page, else centered on it, and its edge facing the axis
                text.draw_glyph(c, g, x if self.xrot else x - (left + right) / 2,
                                rise - bottom if above else y0 - pad - top, pts, sticker)
                marks.tag(c, n, name = 'x label ' + s)
            else:
                rgb, bold = ((pal.color(self._xemph[s]), True) if s in self._xemph else
                             (ink if heat and self.xrot else tick_rgb, pal.tick_bold))
                figures = self._numbers['x']
                # The lines of a turned label stand side by side, centered on its tick
                across = 0.625 * small * _extra_lines(s) * math.sin(math.radians(self.xrot))
                if self.xrot and above:
                    # The label starts at its tick and runs up and away from the axes
                    text.draw(c, x - small * 0.36 * math.sin(math.radians(self.xrot)) - across, rise, s, small, rgb,
                              bold, ha = 'left' if self.xrot > 0 else 'right', rotation = self.xrot, va = 'baseline',
                              tabular = figures)
                elif self.xrot:
                    # The label's end sits at its tick, and it hangs below the axis either way, its capitals too
                    text.draw(c, x + small * 0.36 * math.sin(math.radians(self.xrot)) - across,
                              y0 - pad - text.CAP_HEIGHT * small * self._lean(), s, small, rgb, bold,
                              ha = 'right' if self.xrot > 0 else 'left', rotation = self.xrot, va = 'baseline',
                              tabular = figures)
                else:
                    text.draw(c, x, rise if above else y0 - pad, s, small, rgb, bold, ha = 'center',
                              va = 'bottom' if above else 'top', tabular = figures)
                marks.tag(c, n, name = 'x label ' + s)
            # In an interactive SVG, a category's label, or its glyph, lights up what it names
            if getattr(c, 'hover', False) and s and not self._numbers['x']:
                marks.tag(c, n, hover = ((s, ), ()), tick = True)
        yw, offsets = self._ytick_columns(ytext)
        # Numbers line up on their decimal points, the column's widest fraction in from its edge away from the plot
        split = self._decimals(self.ylabels, ytext)
        point = (yw - max(b for _, b in split) if self._yright else max(b for _, b in split)) if split else 0.0
        split = split or [None] * len(self.ylabels)
        for v, s, o, part in zip(self.yticks, () if self._polar else self.ylabels, offsets, split):
            y = float(self._ty(v))
            n = len(c.ops)
            # Where the label's column starts, from the axes outward
            start = x0 + w + ypad - 2.0 * pal.spacing + o if self._yright else x0 - ypad - o
            if o:
                # A staggered label's row runs out to it as a hairline
                way = 1.0 if self._yright else -1.0
                marks.polyline(c, [start - way * (o - pal.spacing), start - way * 1.5 * pal.spacing], [y, y], tick_rgb,
                               0.4 * pal.spacing, 0.7, cap = 0)
            g = self._tick_glyph('y', s)
            if g is not None:
                left, _, right, _ = self._glyph_extent('y', g)
                pts = ytext * text.GLYPH_SYMBOL * self._gscale['y']
                # Its edge facing the axes, and its root level with the tick
                text.draw_glyph(c, g, start - left if self._yright else start - right, y, pts, sticker)
                marks.tag(c, n, name = 'y label ' + s)
            else:
                rgb, bold = ((pal.color(self._yemph[s]), True) if s in self._yemph else
                             (ink if heat else tick_rgb, pal.tick_bold))
                if part is not None:
                    text.draw(c, (start + point if self._yright else start - point) - part[0], y, s, ytext, rgb, bold,
                              ha = 'left', va = 'center', tabular = True)
                elif self._yright:
                    text.draw(c, start, y, s, ytext, rgb, bold, ha = 'left', va = 'center',
                              tabular = self._numbers['y'])
                else:
                    text.draw(c, start, y, s, ytext, rgb, bold, ha = 'right', va = 'center',
                              tabular = self._numbers['y'])
                marks.tag(c, n, name = 'y label ' + s)
            if getattr(c, 'hover', False) and s and not self._numbers['y']:
                marks.tag(c, n, hover = ((s, ), ()), tick = True)
        label_rgb = pal.color(pal.label_color or pal.ink)
        track = 0.9 if pal.caps else 0.0
        # Long axis names shrink to stay within their cell, centered on the axes
        rx, ry, rw, rh = self._room
        fits = (2 * min(x0 + w / 2 - rx, rx + rw - x0 - w / 2), 2 * min(y0 + h / 2 - ry, ry + rh - y0 - h / 2))
        base = [self._label_size[axis] or pal.label_size for axis in 'xy']
        size_x, size_y = [max(min(LABEL_MIN, given), min(given, given * room / wide)) if wide else given
                          for room, wide, given in zip(fits, [self._axis_name_widths(v)[i] for i, v in enumerate(base)],
                                                       base)]
        if self.xlabel:
            drop = self._rim()[2][2] if self._polar else (pad + self._xtick_height() if self.xlabels and not above else
                                                          off + xtl if len(self.xticks) else off)
            gap = base[0] * 0.55 if self._label_pad['x'] is None else self._label_pad['x']
            n = len(c.ops)
            text.draw(c, x0 + w / 2, y0 - drop - gap, text.spaced(pal, self.xlabel), size_x,
                      label_rgb, pal.label_bold, ha = 'center', va = 'top', tracking = track)
            marks.tag(c, n, name = 'x name')
        if self.ylabel and not self._polar:
            beside = ypad + yw if self.ylabels else off + ytl if len(self.yticks) else off
            # Further lines run away from the axes on the right, and towards them on the left
            ylx = (x0 + w + beside + base[1] * 1.3 if self._yright else
                   x0 - beside - self._ridge_width() - self._ylabel_room() + base[1])
            n = len(c.ops)
            text.draw(c, ylx, y0 + h / 2, text.spaced(pal, self.ylabel), size_y, label_rgb, pal.label_bold,
                      ha = 'center', va = 'baseline', rotation = 90.0, tracking = track)
            marks.tag(c, n, name = 'y name')
        if self.title_text:
            lift = self._rim()[2][3] if self._polar else rise - y0 - h + self._xtick_height() if (
                above and self.xlabels and len(self.xticks)) else 0.0
            pad = 8.0 * pal.spacing if self._title_pad is None else self._title_pad
            n = len(c.ops)
            title_y, size, g = y0 + h + lift + self._notes_above() + pad, self._title_size(), self._title_glyph()
            if g is None:
                title_y += 1.25 * size * _extra_lines(self.title_text)
                inks = self._title_inks()
                text.draw(c, x0, title_y, self.title_text, size, _around(pal, pal.color(
                    pal.title_color or pal.ink), self.title_text, inks), pal.title_bold, ha = 'left', named = inks)
            else:
                text.draw_glyph(c, g, x0 - g.extent(size, self._cut)[0], title_y + self._title_drop(), size, sticker)
            marks.tag(c, n, name = 'title')
        for a in self.artists:
            if a['kind'] == 'ridges' and a['labels'] is not None:
                n = len(a['curves'])
                lo, hi = sorted(self.ylim)
                for i, s in enumerate(self._ridge_labels):
                    # A ridge that a zoom or a log axis leaves behind keeps its label off the page
                    if not lo <= n - 1 - i <= hi:
                        continue
                    t = text.spaced(pal, s)
                    tsize = 7.8 * pal.spacing if pal.caps else size + pal.spacing
                    text.draw(c, x0 - 8.0 * pal.spacing, float(self._ty(n - 1 - i)) + pal.spacing, t, tsize, ink,
                              pal.text_bold, ha = 'right', tracking = track)
        lo, hi = sorted(self.ylim)
        # A label held to a share of the height shows while its x is within the limits, as an image so held does
        texts = [a for a in sorted((r for r in self.artists if r['kind'] == 'text'), key = lambda r: r['order'])
                 if math.isfinite(a['x'] + a['y'])
                 and not ((a['clip'] or a.get('yfrac')) and not (self._in_x(a['x']) and (a.get('yfrac')
                                                                                          or lo <= a['y'] <= hi)))]
        placed, groups, spans, spots, named_at = {}, [], [], self._place_glyphs(), self._place_names()
        # Only labels whose spans across the page overlap can collide, on either side of their points, so each run of
        # those moves on its own; glyphs find their own places around their points
        for a in (a for a in texts if a['spread'] and id(a) not in spots and not self._polar):
            start = float(self._tx(a['x'])) + a['_dx']
            tw = self._note_size(a)[0]
            spans.append((start, start + tw, a) if a['_ha'] == 'left' else (start - tw, start, a))
        for start, end, a in sorted(spans, key = lambda v: v[0]):
            if groups and start < groups[-1][0]:
                groups[-1][0] = max(groups[-1][0], end)
                groups[-1][1].append(a)
            else:
                groups.append([end, [a]])
        for _, group in groups:
            want = np.array([float(self._ty(a['y'])) + a['dy'] for a in group])
            gap = max((1.25 + a['linespacing'] * _extra_lines(a['s'])) * (a['size'] or size) for a in group)
            order = np.argsort(want, kind = 'stable')
            # Closest to where they belong under a least gap: shifted down by their rank's gaps, the positions only have
            # to rise, which pooling adjacent violators solves exactly, and then the axes' height bounds all alike
            blocks = []
            for v in want[order] - gap * np.arange(len(group)):
                blocks.append([v, 1])
                while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
                    total, count = blocks.pop()
                    blocks[-1][0] += total
                    blocks[-1][1] += count
            fit = np.concatenate([np.full(count, total / count) for total, count in blocks])
            floor = y0 + gap / 2
            fit = np.clip(fit, floor, max(floor, y0 + h - gap / 2 - gap * (len(group) - 1)))
            placed.update((id(group[i]), (y, gap)) for i, y in zip(order, fit + gap * np.arange(len(group))))
        # An annotation follows the point it sits on: where a highlight leaves that point as context, and names neither
        # the annotation nor another point there, it recedes with it, while notes placed away from the points stay
        focus = [f for f in [self._focus] + [r.get('focus') for r in self.artists] if f is not None]
        held, left = set(), set()
        for r in self.artists if focus else ():
            if r['kind'] in ('points', 'vsegs', 'stems'):
                # A stick's label sits on its tip
                tips = r['y1' if r['kind'] == 'vsegs' else 'y']
                xs, ys = np.atleast_1d(r['x']).tolist(), np.atleast_1d(tips).tolist()
                for xy, kept in zip(zip(xs, ys), self._focused(r, len(xs)).tolist()):
                    (held if kept else left).add(xy)
        keys = set().union(*focus)
        back = lambda a: (not a.get('direct') and not a['frac'] and not a.get('yfrac')
                          and keys.isdisjoint(a.get('names') or (a['s'], )) and (a['x'], a['y']) in left
                          and (a['x'], a['y']) not in held)
        # In an interactive SVG, an annotation lights up what it names or shares its text with, such as its point, and
        # one that names something here answers the pointer in its whole box, not only on its letters
        named = [r['names'] for r in self.artists if r['kind'] in ('points', 'vsegs', 'stems') and
                 r.get('names') is not None] if getattr(c, 'hover', False) else []
        known = {str(v) for names in named for v in names if v is not None}
        called = lambda a: a.get('names') or (a['s'], )
        def gripped(a, x, y, box, turn = 0.0):
            if getattr(c, 'hover', False) and (a.get('names') or a['s'] in known):
                _grip_box(c, x, y, box, turn)
        faded, shades = next(((self._kept_cells(r), r['rgb']) for r in self.artists if r['kind'] == 'heat'), (None, 0))
        for a in texts:
            # What a build-up has not revealed yet keeps its place among the others and draws nothing
            if a['order'] in self._veil or (a.get('direct') and self._veiled(a['order'] - 10 ** 9)):
                continue
            bold = pal.text_bold if a['bold'] is None else a['bold']
            px, py = self._anchor(a)
            n = len(c.ops)
            if id(a) in spots:
                gx, gy, leader, pts = spots[id(a)]
                if leader:
                    marks.polyline(c, leader[::2], leader[1::2], a['rgb'], 0.5 * pal.spacing, 0.6, cap = 0)
                gripped(a, gx, gy, self._note(a)[0].extent(pts, self._note(a)[2]))
                text.draw_glyph(c, self._note(a)[0], gx, gy, pts, (1.0, 1.0, 1.0) if pal.is_dark else
                                pal.color('paper') if a['halo'] > 0 else None)
                if focus and back(a):
                    _fade(c, n, pal)
                # A drawing also says what it stands for
                marks.tag(c, n, hover = (called(a), called(a)), call = a.get('call'))
                continue
            if a.get('direct') in ('cloud', 'peak'):
                px, py = self._place_direct()[id(a)]
            if a.get('free'):
                px, py, leader, _ = named_at[id(a)]
                if leader:
                    marks.polyline(c, leader[::2], leader[1::2], a['rgb'], 0.5 * pal.spacing, 0.6, cap = 0)
            ty, gap = placed.get(id(a), (py + a['dy'], 0.0))
            # A label that names a series directly goes as far from its place as it was moved by hand
            nx, ny = self._nudge.get(self.legend_items[a['order'] - 10 ** 9][0], (0.0, 0.0)) if a.get('direct') else (
                0.0, 0.0)
            ty += ny
            k, way = pal.spacing, 1.0 if a['_ha'] == 'left' else -1.0
            # Only a spread label that had to move gets a leader
            if id(a) in placed and abs(ty - py - a['dy']) > 0.3 * gap:
                marks.polyline(c, [px + way * 2.0 * k, px + a['_dx'] + nx - way * 1.5 * k], [py, ty], a['rgb'],
                               0.5 * k, 0.6, cap = 0)
            g, pts, cut = self._note(a)
            if g is not None:
                left, bottom, right, top = g.extent(pts, cut)
                gx = px + a['_dx'] - {'left': left, 'center': (left + right) / 2, 'right': right}[a['_ha']]
                # Its root level with the point, or its edge at it
                gy = ty - {'top': top, 'bottom': bottom, 'baseline': bottom}.get(a['va'], 0.0)
                if a.get('pin'):
                    # A pinned drawing that stands apart is joined to its point toward its root, up to its box
                    ux, uy = gx - px, gy - py
                    enter = max(0.0, *((lo - p0) / u if u > 0 else (hi - p0) / u if u < 0 else -math.inf for u, p0, lo,
                                       hi in ((ux, px, gx + left, gx + right), (uy, py, gy + bottom, gy + top))))
                    reach = enter * math.hypot(ux, uy)
                    if reach > PIN_LEADER * k:
                        marks.polyline(c, [px + 2.0 * k * ux / math.hypot(ux, uy), px + enter * ux],
                                       [py + 2.0 * k * uy / math.hypot(ux, uy), py + enter * uy], a['rgb'], 0.5 * k,
                                       0.6, cap = 0)
                gripped(a, gx, gy, (left, bottom, right, top))
                text.draw_glyph(c, g, gx, gy, pts, (1.0, 1.0, 1.0) if pal.is_dark else pal.color('paper') if
                                a['halo'] > 0 else None)
                if focus and back(a):
                    _fade(c, n, pal)
                marks.tag(c, n, hover = (called(a), called(a)), call = a.get('call'))
                continue
            ex, ey = px + a['_dx'] + nx - way * 1.5 * k, ty
            if a.get('pin') and math.hypot(ex - px, ey - py) > PIN_LEADER * k:
                # A pinned label that stands apart is joined to its point, up to its near side
                far = math.hypot(ex - px, ey - py)
                marks.polyline(c, [px + 2.0 * k * (ex - px) / far, ex], [py + 2.0 * k * (ey - py) / far, ey], a['rgb'],
                               0.5 * k, 0.6, cap = 0)
            # A label that names a series takes its color, receded with it, and one on a receded point recedes too, as
            # dark or light as text must be to read
            rgb, receding = a['rgb'], focus and back(a)
            if faded is not None and a.get('cell') and not faded[a['cell']]:
                # A value in a cell that recedes, as light or dark as that leaves it
                rgb = pal.color(pal.text_on(pal.recede(shades[a['cell']])))
            if (a.get('direct') and self._receding(a['order'] - 10 ** 9)) or receding:
                rgb = pal.recede(rgb)
            if (a.get('direct') or receding) and self.figure.legible:
                rgb = legible(rgb, pal.color('paper'), LC_TEXT)
            if receding:
                # Its leader, drawn before it, recedes with it
                for op in c.ops[n:]:
                    if op.get('stroke_rgb') is not None:
                        op['stroke_rgb'] = pal.recede(op['stroke_rgb'])
            n = len(c.ops)
            if not a.get('direct') and not a['tag'] and not a['frac'] and not a.get('placed'):
                gripped(a, px + a['_dx'] + nx, ty, _text_box(a, a['size'] or size, bold), a['rotation'])
            text.draw(c, px + a['_dx'] + nx, ty, a['s'], a['size'] or size, rgb, bold, ha = a['_ha'],
                      va = a['va'], rotation = a['rotation'], halo = a['halo'],
                      halo_color = a.get('halo_rgb') or pal.color('paper'),
                      linespacing = a['linespacing'], tracking = a.get('tracking', 0.0))
            # SNFG symbols in it keep their colors, so they recede as a glyph's do, all alike
            for op in c.ops[n:] if receding else ():
                if op.get('snfg'):
                    op['fill_rgb'] = tuple(float(v) for v in pal.recede(np.array([[op['fill_rgb']]], float))[0, 0])
            # In an interactive SVG, it lights up what it names, and needs no hover text of its own
            if a.get('direct'):
                marks.tag(c, n, series = self.legend_items[a['order'] - 10 ** 9][0], hover = ((), ()))
            elif not a['frac'] and not a.get('placed'):
                # Text says nothing it does not show
                marks.tag(c, n, hover = (called(a), tuple(v for v in called(a) if v not in a['s'])))
            marks.tag(c, n, call = a.get('call'))
            if a['tag']:
                for op in c.ops[n:]:
                    op['label'] = (a['order'], id(self), a['s'])
        # Right of the axes, in order: tick labels, the axis name, the legend, and the color bar
        right = 0.0
        if self._yright:
            right = (yw + ypad if self.ylabels else off + ytl if len(self.yticks) else 0.0) + self._ylabel_room()
        right = self._rim()[2][1] if self._polar else right
        self._draw_legend(c, right)
        if self._cbar:
            self._draw_colorbar(c, right)

    def _draw_colorbar(self, c, right):
        pal = self.pal
        k, bar = pal.spacing, COLORBAR_WIDTH * pal.spacing
        x0, y0, w, h = self.rect
        scale = self._cbar['source']._scale
        lo, hi = scale['lo'], scale['hi']
        # One value makes a scale of no length, whose only tick sits at its start
        span = hi - lo or 1.0
        stops = [tuple(v) for v in getattr(pal, scale['cmap'])(np.linspace(0.0, 1.0, 9))]
        ticks = [t for t in (date_ticks if scale['dated'] else nice_ticks)(lo, hi, 5) if lo <= t <= hi and (
            t == int(t) or not self._cbar['integer'])]
        ink, label = pal.color(pal.ink), self._cbar['label']
        if self._cbar['loc'] == 'fill':
            bh = min(9.0 * k, h * 0.3)
            bw, by = w * 0.8, y0 + h * 0.34
            n = len(c.ops)
            marks.polygon(c, [x0, x0 + bw, x0 + bw, x0], [by, by, by + bh, by + bh], None, 1.0,
                          ((x0, by, x0 + bw, by), stops))
            marks.tag(c, n, name = 'color bar')
            # Every n-th tick, keeping zero where it shows, where labels side by side would run together
            for n in range(1, max(len(ticks), 1) + 1):
                first = next((i % n for i, t in enumerate(ticks) if t == 0), 0)
                kept = ticks[first::n]
                labels = self._scale_labels(kept, True)
                at = [x0 + (t - lo) / span * bw for t in kept]
                half = [text.width(s, 7.4 * k, tabular = True) / 2 for s in labels]
                if all(at[i + 1] - at[i] >= half[i] + half[i + 1] + 3.0 * k for i in range(len(kept) - 1)):
                    break
            for tx, s in zip(at, labels):
                n = len(c.ops)
                text.draw(c, tx, by - 3.0 * k, s, 7.4 * k, ink, ha = 'center', va = 'top', tabular = True)
                marks.tag(c, n, name = 'color bar ' + s.replace('\n', ' '))
            if label:
                n = len(c.ops)
                text.draw(c, x0, by + bh + 4.0 * k, text.spaced(pal, label), (7.8 if pal.caps else 8.6) * k, ink,
                          ha = 'left')
                marks.tag(c, n, name = 'color bar name')
            return
        right += self._legend_grid()[1][0] + 18.0 * k if self._legend_keep and self._legend_loc == 'right' else 0.0
        bx = x0 + w + right + 12.0 * k
        bh = min(h * 0.6, 170.0 * k)
        by = y0 + h - bh
        # Every step-th tick, keeping zero where it shows, where labels one above the other would run together (a short
        # bar's tenths)
        for step in range(1, max(len(ticks), 1) + 1):
            first = next((i % step for i, t in enumerate(ticks) if t == 0), 0)
            if len(ticks[first::step]) < 2 or (ticks[first + step] - ticks[first]) / span * bh >= 8.4 * k:
                break
        ticks = ticks[first::step]
        n = len(c.ops)
        marks.polygon(c, [bx, bx + bar, bx + bar, bx], [by, by, by + bh, by + bh], None, 1.0,
                      ((bx, by, bx, by + bh), stops))
        labels = self._scale_labels(ticks)
        # Numbers line up on their decimal points
        split = self._decimals(labels, 8.4 * k, not scale['dated'])
        point = max(a for a, _ in split) if split else 0.0
        widest = point + max(b for _, b in split) if split else 0.0
        marks.tag(c, n, name = 'color bar')
        for i, (t, s) in enumerate(zip(ticks, labels)):
            n = len(c.ops)
            text.draw(c, bx + bar + 5.0 * k + (point - split[i][0] if split else 0.0), by + (t - lo) / span * bh, s,
                      8.4 * k, ink, va = 'center', tabular = True)
            marks.tag(c, n, name = 'color bar ' + s)
            widest = max(widest, text.width(s, 8.4 * k, tabular = True))
        if label:
            # A name longer than the bar starts at its top and runs on down beside the plot, and one longer than the
            # axes' cell takes smaller type, as an axis name does, since past the top it would leave the page
            long = text.width(text.spaced(pal, label), pal.label_size, pal.label_bold)
            size = max(min(LABEL_MIN, pal.label_size), pal.label_size * min(1.0, (y0 + h - self._room[1]) / long))
            n = len(c.ops)
            text.draw(c, bx + bar + 5.0 * k + widest + pal.label_size * 1.3,
                      min(by + bh / 2, y0 + h - long * size / pal.label_size / 2), text.spaced(pal, label), size,
                      pal.color(pal.label_color or pal.ink), pal.label_bold, ha = 'center', va = 'baseline',
                      rotation = 90.0)
            marks.tag(c, n, name = 'color bar name')

    def _legend_corner(self, tw, th):
        """Where a legend of that size inside the axes starts: its left end and the middle of its first row."""
        (x0, y0, w, h), u, loc = self.rect, self.pal.spacing, self._legend_loc
        return (x0 + w - tw - 8.0 * u if 'right' in loc else x0 + 10.0 * u,
                y0 + h - 12.0 * u if 'upper' in loc else y0 + 12.0 * u + th - LEGEND_ROW * self._legend_scale()[0])

    def _draw_legend(self, c, right):
        pal = self.pal
        if not self._legend_keep or self._legend_loc is None:
            return
        k, u, loc, ha = pal.spacing, self._legend_scale()[0], self._legend_loc, self._legend_asked.get('ha')
        row = LEGEND_ROW * u
        x0, y0, w, h = self.rect
        size, track, entries = self._legend_entries(room = self._legend_room())
        items = self._items()
        (spots, (tw, th)), (wide, measures) = self._legend_grid(), self._legend_swatch()
        # Swatches in focus step up with their marks
        standing, over = any(ax._standing() for ax in self._served), self._legend_over()
        if loc == 'right':
            left, top = x0 + w + right + 16.0 * k, y0 + h - 8.0 * u
        elif loc in LEGEND_ROWS:
            x0, w, rx, rw = self._legend_span()
            # Below, a legend narrower than the plots stands under their middle, and above over their left end, where a
            # title starts
            start = {'left': 0.0, 'center': (w - tw) / 2, 'right': w - tw}[ha or ('center' if loc == 'below' else
                                                                                  'left')]
            left = max(rx + 3.0 * k, min(x0 if tw >= w else x0 + start, rx + rw - 3.0 * k - tw))
            if loc == 'below':
                top = (y0 - 40.0 * k if self._legend_y is None else self._legend_y) + (th - row)
            else:
                # Under the heading over its plots, or right over those placed by hand
                drop = self.figure._drops.get(id(self))
                top = (max(ax.rect[1] + ax.rect[3] + ax._margins()[3] for ax in self._served) + 6.0 * k + th
                       if drop is None else max(ax._room[1] + ax._room[3] for ax in self._served if ax._cell) - drop
                       ) - row / 2
        elif isinstance(loc, str):
            left, top = self._legend_corner(tw, th)
        else:
            # The first row's names have their tops at the place asked for, level with a letter or a heading there
            x, y, _ = self._legend_spot()
            left, top = x - {None: 0.0, 'left': 0.0, 'center': tw / 2, 'right': tw}[ha], (
                y - text.CAP_HEIGHT * size / 2)
            # Larger type on another medium's page can take it past the bottom, which it stays above
            top = max(top, min(th + 3.0 * k, self.figure.height) - row / 2)
        # Where each entry comes from, on one axes or on several that share the legend, nowhere for one given by hand
        origins = [[(self, i)] if items is self.legend_items else [
            (ax, ax.legend_items.index(v)) for ax in self._served if (v := _same_series(items[i], ax.legend_items))]
            for i in self._legend_keep]
        # Lines whose markers differ show them, as those tell them apart too
        dots = [next((a for ax, j in found for a in ax._members.get(j) or () if a['kind'] == 'points'), None) if
                items[i][2] == 'line' else None for i, found in zip(self._legend_keep, origins)]
        dots = dots if len({a['marker'] for a in dots if a}) > 1 else [None] * len(dots)
        # Its left end and its names' top, as (x, y) on the page says them, where a drag starts from
        self._legend_drawn = left + {'center': tw / 2, 'right': tw}.get(ha, 0.0), top + text.CAP_HEIGHT * size / 2
        for (dx, dy), (s, rgb, kind, marker, area, _, g, _), i, found, dot in zip(spots, entries, self._legend_keep,
                                                                                  origins, dots):
            # The middle of its swatch has room for the widest
            x, y = left + dx + (0.0 if kind == 'header' else wide / 2), top - dy
            # In PowerPoint, an entry's swatch and name are named after it, so that they stay its own in the next figure
            n = len(c.ops)
            if kind == 'header':
                text.draw(c, x, y, s, size, pal.color(pal.ink), True, va = 'center', tracking = track)
                marks.tag(c, n, name = 'legend ' + s)
                continue
            if found and all(ax._veiled(j) for ax, j in found):
                continue
            # An entry for what a highlight leaves as context recedes with it
            back = bool(found) and all(ax._receding(j) for ax, j in found)
            rgb = pal.recede(rgb) if back else pal.stand(rgb) if standing else rgb
            if kind == 'line':
                marks.polyline(c, [x, x + 12.0 * u], [y, y], rgb, max(pal.line_width, 1.2 * u), cap = 0, dash = marker)
            if kind == 'point' or dot:
                # As large as in the plot, up to what a legend row can hold, or what leaves its line in view, or what
                # goes with names of a size asked for, unless its size is what it says
                shape, area = (marker, area) if not dot else (dot['marker'], float(np.max(dot['s'])))
                area = (LEGEND_POINT * size) ** 2 / pal.point_scale if area is None else area
                most = 8.0 * u if dot else 14.0 * u if self._legend_asked.get('size') is None else LEGEND_POINT * size
                area = area if items[i][0] in measures else min(area, most * most / pal.point_scale)
                marks.points(c, pal, [x + 6.0 * u], [y], area, rgb, marker = shape)
            elif kind != 'line':
                lo, hi = y - 4.5 * u, y + 4.5 * u
                marks.polygon(c, [x, x + 12.0 * u, x + 12.0 * u, x], [lo, lo, hi, hi], rgb)
            if g is not None:
                cut = self._legend_cut()
                gl, gb, _, gt = g.extent(size * text.GLYPH_SYMBOL, cut is not None or self._cut)
                text.draw_glyph(c, g, x + 17.0 * u + wide / 2 - gl, y - (gb + gt) / 2, size * text.GLYPH_SYMBOL, cut)
            else:
                name, ink = items[i][0], pal.color(pal.muted if back else pal.ink)
                if name in self._legend_bold and not back:
                    ink = self._legend_bold[name] or rgb
                    ink = legible(ink, pal.color('paper'), LC_TEXT) if self.figure.legible else ink
                text.draw(c, x + 17.0 * u + wide / 2, y, s, size, ink, pal.text_bold or name in self._legend_bold,
                          va = 'center', tracking = track, halo = 2.6 * u if over else 0.0,
                          halo_color = pal.color('paper'))
            # In an interactive SVG, it lights up what it names, and needs no hover text of its own
            marks.tag(c, n, name = 'legend ' + s, series = items[i][0], hover = ((), ()))


def stars(p, levels = (0.05, 0.01, 0.001), ns = ''):
    """P-values as the stars that papers write: one below the first of `levels`, one more below each next, `ns` above
    them all, and nothing for a missing value. One value gives a string and a table an array of them, which bracket and
    heatmap's annot write."""
    values = _floats(p).reshape(np.shape(p))
    found = sum((values < v).astype(int) for v in levels)
    said = np.array([ns] + ['*' * (i + 1) for i in range(len(levels))])
    out = np.where(np.isnan(values), '', said[found])
    return out if out.ndim else str(out)


def _merged(cells):
    """The groups of a row of lanes, as (text, first lane, last lane): neighbors that carry the same word are one, while
    a sign or a number stands over its own lane."""
    out = []
    for i, s in enumerate(cells):
        if out and out[-1][0] == s and len(s) > 1 and any(ch.isalpha() for ch in s):
            out[-1] = s, out[-1][1], i
        else:
            out.append((s, i, i))
    return out


def _names(name):
    """What a label or a line belongs to, one name or several, as a tuple, or None."""
    several = not isinstance(name, str) and np.iterable(name)
    return None if name is None else tuple(str(v) for v in name) if several else (str(name), )


def _grip_stick(c, x, base, tip, reach):
    """An unpainted line over a stick, as wide as its grip and a little past its tip."""
    n, (left, right) = len(c.ops), reach
    tip += math.copysign(GRIP / 2.0, tip - base)
    marks.polyline(c, [x + (right - left) / 2.0] * 2, [base, tip], (0.0, 0.0, 0.0), left + right, 0.0, cap = 0)
    marks.tag(c, n, grip = True)


def _fade(c, n, pal):
    """A drawing's ops from the canvas's `n`th on, receded all alike, its cut's included, as a heatmap's cells are,
    since the colors of SNFG are fixed."""
    for op in c.ops[n:]:
        for paint in ('fill_rgb', 'stroke_rgb'):
            if op.get(paint) is not None:
                op[paint] = tuple(float(v) for v in pal.recede(np.array([[op[paint]]], dtype = float))[0, 0])


def _draw_drawing(c, g, x, y, scale, cut, faded):
    """A drawing among the marks, which casts no shadow, as one in a label casts none, receded in the palette `faded` if
    given."""
    n = len(c.ops)
    text.draw_glyph(c, g, x, y, scale, cut)
    if faded:
        _fade(c, n, faded)
    for op in c.ops[n:]:
        op['drawing'] = True


def _grip_box(c, x, y, box, turn = 0.0):
    """An unpainted box, (left, bottom, right, top) around (x, y) and turned about it, behind a label."""
    n, (left, bottom, right, top) = len(c.ops), box
    s, t = math.sin(math.radians(turn)), math.cos(math.radians(turn))
    corners = [(x + u * t - v * s, y + u * s + v * t) for u, v in ((left, bottom), (right, bottom), (right, top),
                                                                 (left, top))]
    marks.polygon(c, [u for u, _ in corners], [v for _, v in corners], (0.0, 0.0, 0.0), 0.0)
    marks.tag(c, n, grip = True)


def _text_box(a, size, bold):
    """The (left, bottom, right, top) of a text artist's lines around its place, before it is turned."""
    lines, step = a['s'].count('\n'), size * a['linespacing']
    w = text.width(a['s'], size, bold, a.get('tracking', 0.0))
    left = {'left': 0.0, 'center': -w / 2.0, 'right': -w}[a['_ha']]
    foot = {'baseline': 0.0, 'center': -text.CAP_HEIGHT * size / 2.0, 'top': -text.CAP_HEIGHT * size,
            'bottom': 0.22 * size}[a['va']]
    above = {'center': 0.5, 'bottom': 1.0}.get(a['va'], 0.0) * lines * step
    return left, foot + above - lines * step - 0.22 * size, left + w, foot + above + text.CAP_HEIGHT * size


def _unknown(self, name):
    """The __getattr__ of Axes and Figure, which Python asks only for what they lack: it stays missing, so that hasattr
    says so, while the error names what viscose has for matplotlib's name."""
    kind = type(self).__name__
    hint = METHODS.get(kind, {}).get(name)
    raise AttributeError(f'{kind!r} object has no attribute {name!r}' + (f'; viscose has {hint}' if hint else ''),
                         name = name, obj = self)


def _dashed(dash):
    """A line's dash as (on, off, ...) in points, None for a solid line, from one, from matplotlib's names, such as '--'
    or 'dotted', or from matplotlib's (offset, (on, off, ...))."""
    if dash is None:
        return None
    if isinstance(dash, str) and DASH_NAMES.get(dash, dash) in DASHES:
        return DASHES[DASH_NAMES.get(dash, dash)]
    if not isinstance(dash, str) and np.iterable(dash):
        dash = tuple(dash)
        dash = tuple(dash[1]) if len(dash) == 2 and np.iterable(dash[1]) else dash
        if dash and all(isinstance(v, numbers.Real) and v >= 0 for v in dash) and sum(dash) > 0:
            return dash
    raise ValueError(f"A dash is (on, off) in points, or one of {', '.join(map(repr, [*DASHES, *DASH_NAMES]))}, got "
                     f'{dash!r}')


def _kept(v):
    """An argument as it stands at the call, which draws the figure now and whenever its calls run again: a copy of what
    the caller may go on to change, such as a buffer or a growing list, and what can be read only once as a list. A
    masked array's masked values are missing ones."""
    if isinstance(v, np.ndarray) and v.dtype == object and v.size and isinstance(v.flat[0], Axes):
        return list(v.flat)
    if isinstance(v, np.ndarray):
        return v.astype(float).filled(np.nan) if hasattr(v, 'filled') and v.dtype.kind in 'biuf' else v.copy()
    if hasattr(v, 'is_directed'):
        # A networkx graph as plain values, with the attributes that are such
        plain = lambda own: {str(k): u for k, u in own.items() if u is None or isinstance(u, (str, numbers.Real))}
        # The key of each of several edges between two nodes tells them apart
        edges = ([(s, t, {'key': k, **own}) for s, t, k, own in v.edges(keys = True, data = True)] if
                 v.is_multigraph() else v.edges(data = True))
        return {'nodes': {k: plain(own) for k, own in v.nodes(data = True)},
                'edges': [(s, t, plain(own)) for s, t, own in edges], 'directed': v.is_directed()}
    if isinstance(v, dict):
        return {k: _kept(u) for k, u in v.items()}
    if type(v) in (list, tuple):
        return type(v)([u if type(u) in (float, int, str) else _kept(u) for u in v])
    if isinstance(v, set):
        return v.copy()
    if isinstance(v, (Iterator, MappingView)):
        return _kept(list(v))
    return v.copy() if hasattr(v, 'to_numpy') and hasattr(v, 'copy') else v


def _named_last(names, args, kwargs):
    """The arguments of a method that takes a table first, whose x and y a call gives before `data`, as scatter takes
    them, as in ('x', 'y', data = table), or right after the table where the method has other arguments there, as in
    boxplot(table, 'x', 'y')."""
    if names[:1] == ['data'] and {'x', 'y'} <= {*names} and not {'x', 'y'} & {*kwargs}:
        if 'data' in kwargs and 0 < len(args) <= 2:
            return (), {**dict(zip(('x', 'y'), args)), **kwargs}
        if names[1] != 'x' and 1 < len(args) <= 3 and all(isinstance(v, str) for v in args[1:]):
            return args[:1], {**dict(zip(('x', 'y'), args[1:])), **kwargs}
    return args, kwargs


def _recorded(method):
    """Notes a call on its figure for Figure.in_palette, as colors, widths, and the like are settled from the palette
    when a plot method runs. Only the outermost call: what it calls in turn would run again by itself in a replay."""
    # A method that draws from a table takes it first too, as those that draw nothing else do
    named = list(inspect.signature(method).parameters)
    tabled = 'data' in named[2:]
    @functools.wraps(method)
    def call(self, *args, **kwargs):
        fig = self.figure
        before = None
        args, kwargs = _named_last(named[1:], args, kwargs)
        # Noted by name, so that an edit of the call finds each argument at its own place
        if tabled and args and (hasattr(args[0], 'columns') or isinstance(args[0], dict)):
            args, kwargs = args[1:], dict(data = args[0], **kwargs)
        if tabled and 'x' in named and 'data' in kwargs:
            data, given = _worded(kwargs['data'], {**dict(zip([k for k in named[1:] if k != 'data'], args)), **kwargs})
            if data is not kwargs['data']:
                args, kwargs = (), {**given, 'data': data}
        if not fig._inside:
            args, kwargs = tuple(_kept(v) for v in args), {k: _kept(v) for k, v in kwargs.items()}
            # Labels that name series directly, made by the last layout, make way, as the next one makes them anew and
            # an artist's order counts those before it
            if self.artists and self.artists[-1].get('direct'):
                self.artists = [a for a in self.artists if not a.get('direct')]
            before = {k: v.copy() if type(v) in (dict, set) else v for k, v in vars(self).items()}
            sizes = [(v, len(v)) for v in (self.artists, self.legend_items, *self._cats.values())]
        fig._inside += 1
        n = len(self.artists)
        try:
            result = method(self, *args, **kwargs)
        except Exception as err:
            if before is not None:
                # What a call that fails had begun to draw or set goes again, so that it can be made once more
                vars(self).update(before)
                for v, size in sizes:
                    for k in list(v)[size:] if isinstance(v, dict) else ():
                        del v[k]
                    if isinstance(v, list):
                        del v[size:]
            # An argument by matplotlib's name, which this method takes by another
            for k in kwargs if isinstance(err, TypeError) else ():
                if (k in ARGUMENTS and f'unexpected keyword argument {k!r}' in str(err) and
                        ARGUMENTS[k].split()[0] in inspect.signature(method).parameters):
                    raise TypeError(f'{err}; viscose calls it {ARGUMENTS[k]}') from None
            raise
        finally:
            fig._inside -= 1
        if not fig._inside:
            # What each call drew, so that a build-up can reveal a figure call by call
            for a in self.artists[n:]:
                a['call'] = len(fig._calls)
            # A picture is logged as it was read
            args, kwargs = fig._noted or (args, kwargs)
            fig._noted = None
            fig._calls.append((self, method.__name__, args, kwargs))
        return result
    return call


Axes.__getattr__ = _unknown
# All that only asks or converts is left out; a method that fails records nothing, as it changed nothing to replay
for _name, _method in list(vars(Axes).items()):
    if callable(_method) and _name[0] != '_' and _name not in ('get_xlim', 'get_ylim', 'page', 'data', 'boxes',
                                                               'hidden', 'inset'):
        setattr(Axes, _name, _recorded(_method))
