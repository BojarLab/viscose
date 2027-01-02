"""Figure: lays out axes, draws through glycorender's display list and writes PNG, PDF, SVG, EPS, or TIFF."""
import ast
import base64
import builtins
import copy
import datetime
import decimal
import difflib
import functools
import importlib
import inspect
import itertools
import keyword
import json
import math
import numbers
import os
import re
import struct
import subprocess
import sys
import tempfile
import textwrap
import warnings
import zlib
from io import BytesIO
from pathlib import Path
from dataclasses import dataclass, fields, replace
from typing import NamedTuple
import numpy as np
from glycorender import pdfwrite, raster
from glycorender.ttf import TTF, subset_web
from . import marks, text
from .axes import (Axes, DASHES, DIAGRAMS, LABEL_MIN, MONTHS, PLOT_SHARE_MARGINS, UNITS, _around, _check_length,
                   _check_place, _check_type, _column, _dashed, _date, _date_text, _days, _extra_lines, _floats, _kde,
                   _keyset, _levels, _listed, _numeric, _overlaps, _plain, _renamed, _tally, _unit, _unknown, _worded,
                   _wrap_even, _wrap_words)
from .palettes import (AURA, COUTURE, CVD_MIN, EMBER, LC_LARGE, LC_MARK, LC_TEXT, LUMEN, POSTER, RELIEF, Palette,
                       _darks, _from_oklch, _hex, _light, _named, _oklab, _oklch, _selector, _srgb, apart, apca, cielab,
                       delta_e, get_palette, legible, press as _press, seen)


# Shadow offset and blur in points; a blur cannot stay vector, so the PDF and SVG carry it as an image at this
# resolution
SHADOW_DX, SHADOW_DY, SHADOW_BLUR, SHADOW_DPI = 1.2, 5.0, 4.7, 100.0
# The light that points, lines, and sticks give off on a dark page, as (reach in points, share), from a bright rim to a
# faint haze
LIGHT = ((2.0, 0.5), (6.0, 0.35), (16.0, 0.3))
# A byte's value in [0, 1], as glycorender reads image bytes
BYTES = (np.arange(256) / 255.0).astype(np.float32)
# Coding agents and CI can hold a real console, so a terminal alone does not mean someone wants a window per figure
NO_VIEWER = ('CLAUDECODE', 'CI', 'PYTEST_CURRENT_TEST', 'VISCOSE_NO_VIEWER')
# What clustermap clusters by, as scipy names them
LINKAGES = ('single', 'complete', 'average', 'weighted', 'centroid', 'median', 'ward')
METRICS = ('euclidean', 'sqeuclidean', 'cityblock', 'chebyshev', 'cosine', 'correlation', 'braycurtis', 'canberra',
           'jensenshannon')
# Elements per block of a min-plus product, which keeps each block in the processor's cache
MINPLUS_BLOCK = 1 << 16


@dataclass(frozen = True)
class Medium:
    """Where a figure is seen, such as a journal's column, a slide, a poster, or a phone: how wide the figure is there
    in millimeters, the size in points its tick labels take there, which sets the size of everything else as the
    palette proportions it, and what the place asks of it, which Figure.check reads: the tallest it may be in
    millimeters, the smallest and largest type and the thinnest line in points (0 where the place states none), the
    resolution of its images, and whether it prints in CMYK."""
    name: str
    width: float
    type: float
    height: float = 0.0
    min_type: float = 0.0
    max_type: float = 0.0
    min_line: float = 0.0
    dpi: float = 300.0
    cmyk: bool = False
    description: str = ''


# Where figures are seen, by name: journals' columns as their own guides give them, and slides, posters, and phones
media = {}


def register_medium(medium):
    """Make a Medium available by its name, as a house style or a journal's own column, for for_medium, save, open,
    compose, and check."""
    if not isinstance(medium, Medium):
        raise TypeError(f'register_medium takes a Medium, got {type(medium).__name__}')
    media[medium.name] = medium
    return medium


def _as_medium(medium):
    """A Medium, from itself or its name."""
    if isinstance(medium, Medium):
        return medium
    if medium not in media:
        raise ValueError(f'Unknown medium {medium!r}; vc.media has {", ".join(media)}, or pass a Medium')
    return media[medium]


# Journals' columns as their own artwork guides state them (read 2026-12-01), with tick labels one point above the
# smallest type each takes, or at the size it asks for, where it names one: Nature's 89, 120 to 136, and 183 mm, 170 mm
# tall with the legend, type 5 to 7 pt, lines 0.25 pt; Nature Communications' 88 and 180 mm, lines at least 1 pt; Cell
# Press's 85, 114, and 174 mm, at most 200 mm tall, type 6 to 8 pt, lines 0.5 pt; Science's 57, 121, and 184 mm, type
# about 7 pt and at least 5, lines 0.5 pt; PLOS's widest figure, 190.5 mm by 222.3 mm, type 8 to 12 pt; eLife's 100 and
# 200 mm figures; ACS's 84.7 and 177.8 mm, 232.8 mm tall with the caption, type at least 4.5 pt, lines 0.5 pt; and
# Elsevier's 90, 140, and 190 mm, type 7 pt and at least 6, lines at least 0.1 pt. All take RGB at 300 dpi for images.
# Slides, posters, and phones state no rules, so their type is what reads there: on a 16:9 slide's body, 12 by 6
# inches, from the back of a room; across a column of an A0 poster from two meters; and on a phone's 360 pixels of
# width, at the 72 to the inch an SVG of viscose shows at
for _name, _width, _type, _rest in (
        ('nature-1', 89, 6, dict(height = 170, min_type = 5, max_type = 7, min_line = 0.25)),
        ('nature-1.5', 120, 6, dict(height = 170, min_type = 5, max_type = 7, min_line = 0.25)),
        ('nature-2', 183, 6, dict(height = 170, min_type = 5, max_type = 7, min_line = 0.25)),
        ('ncomms-1', 88, 6, dict(min_type = 5, max_type = 7, min_line = 1.0)),
        ('ncomms-2', 180, 6, dict(min_type = 5, max_type = 7, min_line = 1.0)),
        ('cell-1', 85, 7, dict(height = 200, min_type = 6, max_type = 8, min_line = 0.5)),
        ('cell-1.5', 114, 7, dict(height = 200, min_type = 6, max_type = 8, min_line = 0.5)),
        ('cell-2', 174, 7, dict(height = 200, min_type = 6, max_type = 8, min_line = 0.5)),
        ('science-1', 57, 7, dict(min_type = 5, min_line = 0.5)),
        ('science-2', 121, 7, dict(min_type = 5, min_line = 0.5)),
        ('science-3', 184, 7, dict(min_type = 5, min_line = 0.5)),
        ('plos', 190.5, 9, dict(height = 222.3, min_type = 8, max_type = 12)),
        ('elife', 100, 7, {}),
        ('elife-2', 200, 7, {}),
        ('acs-1', 84.7, 6, dict(height = 232.8, min_type = 4.5, min_line = 0.5)),
        ('acs-2', 177.8, 6, dict(height = 232.8, min_type = 4.5, min_line = 0.5)),
        ('elsevier-1', 90, 7, dict(min_type = 6, min_line = 0.1)),
        ('elsevier-1.5', 140, 7, dict(min_type = 6, min_line = 0.1)),
        ('elsevier-2', 190, 7, dict(min_type = 6, min_line = 0.1)),
        ('slide', 304.8, 16, dict(height = 152.4, min_type = 14, dpi = 150)),
        ('poster', 260, 24, dict(min_type = 18, dpi = 200)),
        ('phone', 127, 11, dict(min_type = 9, dpi = 144))):
    register_medium(Medium(_name, _width, _type, **_rest))


# Marks whose colors carry data, which APCA's floor for what must be discernible applies to; guides, such as grid lines,
# spans, and reference lines, recede on purpose, and translucent marks are pale on purpose
LEVELS = ('points', 'line', 'stems', 'vsegs', 'hsegs', 'bars', 'box', 'violin', 'interval', 'nodes',
          'edges')
# Palettes made legible by Figure._legible, by id of the palette, each kept with it so that the id stays its own
_legibles = {}
# The palettes a file or a script names, which any viscose that opens it has
SHIPPED = {p.name: p for p in (LUMEN, COUTURE, POSTER, AURA, RELIEF, EMBER)}
# A figure's source, the calls and data that drew it, travels in its own file as JSON in this format, under this name
# and type: in a PDF as an attachment, in an SVG as base64 in a <metadata>, in a PNG as a chunk of this type, and on a
# slide as its figure's data. Arrays up to SOURCE_JSON values are JSON numbers, which deflate as tightly as bytes on
# real data; larger ones follow the JSON as bytes, since JSON takes a second per 200,000 floats. A source past
# SOURCE_FLOOR bytes, deflated, that is larger than the rest of its file, or than its slide, stays out unless asked for
SOURCE_FORMAT, SOURCE_NAME, SOURCE_MIME, SOURCE_CHUNK = 1, 'figure-source.json', 'application/vnd.viscose+json', b'vcSc'
SOURCE_JSON, SOURCE_FLOOR = 10000, 1 << 16
# In a TIFF, the source is a private tag, in the range TIFF leaves to private use, and in an EPS comment lines with this
# start, which PostScript passes over
SOURCE_TAG, SOURCE_EPS = 65024, '%viscose-source '
SOURCE_ABOUT = 'The calls and data that drew this figure, which viscose.open brings back as a figure'
# Code that Figure.to_code writes: lines up to this width, data longer than this written as a variable at the top, and
# names the script itself takes
CODE_WIDTH, CODE_INLINE = 120, 60
# pandas' kinds of plot that its viscose backend draws, and what shows the same for those it does not
PANDAS_KINDS = ('line', 'bar', 'barh', 'area', 'hist', 'box', 'kde', 'scatter')
PANDAS_INSTEAD = {'pie': 'viscose draws no pie charts; df.plot.bar() shows the same shares, side by side to compare',
                  'hexbin': 'viscose draws no hexagon tilings; df.plot.scatter() shows where points crowd as bands of '
                            'their density'}
# The arguments that only some kinds draw, which would otherwise go unseen on the others
PANDAS_OWN = {'linewidth': ('line', 'area', 'kde'), 'lw': ('line', 'area', 'kde'), 'linestyle': ('line', 'area', 'kde'),
              'ls': ('line', 'area', 'kde'), 'style': ('line', 'area', 'kde'), 'marker': ('line', 'scatter'),
              'markersize': ('line', ), 'ms': ('line', ), 'width': ('bar', 'barh', 'box'), 'colormap': ('scatter', ),
              'bins': ('hist', ), 'density': ('hist', ), 'bw_method': ('kde', ), 'ind': ('kde', ),
              'stacked': ('line', 'bar', 'barh', 'area', 'hist'), 'yerr': ('line', 'bar'), 's': ('scatter', ),
              'c': ('scatter', )}
# The figures that the pandas backend drew in the running Jupyter cell, which show once it ends, and the shells that
# show them so
_PENDING, _HOOKED = [], []
CODE_RESERVED = ('fig', 'ax', 'axes', 'np', 'pd', 'vc', 'Path', 'arrays', 'range', 'set', 'frozenset', 'datetime')
# What Figure.drag moves, how far from a line or a small mark a click still finds it, in page points, and the parameter
# that sets a mark's size, by the first its plot method takes
DRAGGABLE, FIND_REACH, SIZES = ('note', 'label', 'legend', 'text'), 3.0, ('s', 'lw', 'width')
# An SVG in both themes: what of an op's state is its paint, the classes of what only one theme draws, and what the
# drawing's id, which scopes its rules, and its own gradients' ids start with until its text is known
THEME_PAINT = ('fill_rgb', 'fill_alpha', 'fill_grad', 'stroke_rgb', 'stroke_alpha')
THEME_LIGHT, THEME_DARK, THEME_PREFIX = 'vl', 'vd', '\x01'
# How glycorender has a browser draw an image, by its single pixels
SVG_PIXELATED = ' style="image-rendering:pixelated"'
# What an op notes about what drew it, for PowerPoint and an interactive SVG, which is the same in either theme
TAGS = ('scope', 'artist', 'part', 'name', 'line', 'glyph', 'hover', 'series', 'hit', 'grip', 'tick', 'call', 'page',
        'rides')
# How far everything else in a panel fades while an interactive SVG lights up what the pointer names
HOVER_FADE = 0.2
# The share of a held page's height, subtitle included, to which a title too long for one line shrinks, and the share
# past which it and its subtitle end in an ellipsis
TITLE_SHARE = 0.35, 0.5
# An interactive SVG's script, which needs no library. It runs where the SVG does as a document or inline in a page,
# though not as an <img>, and only on the pointer: hover text for the element under it, in a box in the page's colors,
# and every element of the same names lit up in every panel, and in every other such figure on the page, while the rest
# of each panel that holds one fades, with the soft shadow. __TABLE__ is [texts, rows], each row holding, for an
# element, its own names, its hover text, the series it belongs to, as places in texts, which holds each text once, its
# axes, and whether it stands for that series, as a line or a legend entry does; data-h on an element or on the group of
# its layers gives its row
HOVER_SCRIPT = '''<script><![CDATA[(function () {
var NS = 'http://www.w3.org/2000/svg', me = document.currentScript, svg = me && me.parentNode;
if (!svg || !svg.querySelectorAll || !window.CustomEvent) return;
var T = __TABLE__, word = function (k) { return T[0][k]; };
var H = T[1].map(function (h) {
  return [h[0].map(word), h[1].map(word), h[2] === null ? null : h[2].map(word), h[3], h[4]];
});
// Maps without a prototype, as a sample may be called 'constructor'
var names = Object.create(null), panels = Object.create(null), own = Object.create(null);
var lit = [], tip = null, at = null, quiet = false;
var chosen = null, mine = null, drag = null, lasso = null, free = false;
function add(map, k, e) { (map[k] = map[k] || []).push(e); }
Array.prototype.forEach.call(svg.querySelectorAll('[data-h]'), function (e) {
  var i = +e.getAttribute('data-h'), h = H[i];
  add(own, i, e);
  if (h[3] !== null) add(panels, h[3], e);
  h[0].forEach(function (k) { add(names, k, e); });
  (h[2] || []).forEach(function (k) { add(names, k, e); });
});
function light(keys, mine) {
  lit.forEach(function (e) { e.classList.remove('vc-on', 'vc-off'); });
  lit = [];
  var on = new Set(mine || []), held = new Set();
  (keys || []).forEach(function (k) { (names[k] || []).forEach(function (e) { on.add(e); }); });
  svg.classList.toggle('vc-lit', on.size > 0);
  on.forEach(function (e) { var p = H[+e.getAttribute('data-h')][3]; if (p !== null) held.add(p); });
  held.forEach(function (p) {
    panels[p].forEach(function (e) { e.classList.add(on.has(e) ? 'vc-on' : 'vc-off'); lit.push(e); });
  });
}
// A figure that has left its page, such as a notebook's cell run again, stops listening
function listen(kind, answer) {
  document.addEventListener(kind, function on(ev) {
    if (svg.isConnected) answer(ev);
    else document.removeEventListener(kind, on);
  });
}
listen('viscose-focus', function (ev) { if (!quiet) light(ev.detail); });
function focus(keys, mine) {
  light(keys, mine);
  quiet = true;
  document.dispatchEvent(new CustomEvent('viscose-focus', {detail: keys}));
  quiet = false;
}
function place(ev) {
  var m = svg.getScreenCTM();
  if (!tip || !m) return;
  var p = svg.createSVGPoint();
  p.x = ev.clientX;
  p.y = ev.clientY;
  p = p.matrixTransform(m.inverse());
  var b = tip.getBBox(), gap = 14 / Math.abs(m.a || 1), v = svg.viewBox.baseVal, x = p.x + gap, y = p.y + gap;
  if (x + b.width > v.x + v.width) x = p.x - gap - b.width;
  if (y + b.height > v.y + v.height) y = p.y - gap - b.height;
  tip.setAttribute('transform', 'translate(' + (Math.max(v.x, x) - b.x) + ' ' + (Math.max(v.y, y) - b.y) + ')');
}
function show(said, ev) {
  if (tip) tip.remove();
  tip = null;
  if (!said.length) return;
  var m = svg.getScreenCTM(), k = 1 / Math.abs(m && m.a || 1), box = document.createElementNS(NS, 'rect');
  var t = document.createElementNS(NS, 'text');
  tip = document.createElementNS(NS, 'g');
  tip.setAttribute('class', 'vc-tip');
  tip.setAttribute('pointer-events', 'none');
  t.setAttribute('font-size', 12 * k);
  said.forEach(function (s, n) {
    var span = document.createElementNS(NS, 'tspan');
    span.setAttribute('x', 0);
    if (n) span.setAttribute('dy', 15 * k);
    else span.setAttribute('class', 'vc-head');
    span.textContent = s;
    t.appendChild(span);
  });
  tip.appendChild(box);
  tip.appendChild(t);
  svg.appendChild(tip);
  var b = t.getBBox(), pad = 6 * k;
  [['x', b.x - pad], ['y', b.y - pad], ['width', b.width + 2 * pad], ['height', b.height + 2 * pad], ['rx', 3 * k],
   ['stroke-width', 0.75 * k]].forEach(function (a) { box.setAttribute(a[0], a[1]); });
  place(ev);
}
function leave() {
  if (at === null) return;
  at = null;
  show([]);
  focus(chosen, mine);
}
function choose(keys, els) {
  chosen = keys;
  mine = els;
  focus(keys, els);
  svg.dispatchEvent(new CustomEvent('viscose-select', {detail: keys || [], bubbles: true}));
}
svg.addEventListener('pointerover', function (ev) {
  var e = ev.target.closest && ev.target.closest('[data-h]');
  if (!e || !svg.contains(e)) return leave();
  var i = +e.getAttribute('data-h'), h = H[i];
  if (i === at) return;
  at = i;
  focus(h[0].length ? h[0] : h[4] ? h[2] || [] : [], own[i]);
  show(h[1], ev);
});
svg.addEventListener('pointermove', function (ev) { if (at !== null) place(ev); });
svg.addEventListener('pointerleave', function () { if (!lasso) leave(); });
function inside(path, x, y) {
  for (var i = 0, j = path.length - 1, odd = false; i < path.length; j = i++) {
    var a = path[i], b = path[j];
    if ((a[1] > y) !== (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) odd = !odd;
  }
  return odd;
}
svg.addEventListener('pointerdown', function (ev) {
  if (ev.button !== 0 || !svg.getScreenCTM()) return;
  drag = [[ev.clientX, ev.clientY]];
  free = ev.shiftKey;
});
svg.addEventListener('pointermove', function (ev) {
  if (!drag) return;
  // A drag selects a box, and with Shift held a lasso, which follows the pointer
  if (free || drag.length < 2) drag.push([ev.clientX, ev.clientY]);
  else drag = [drag[0], [ev.clientX, drag[0][1]], [ev.clientX, ev.clientY], [drag[0][0], ev.clientY]];
  if (!lasso && Math.hypot(ev.clientX - drag[0][0], ev.clientY - drag[0][1]) > 6) {
    lasso = document.createElementNS(NS, 'polygon');
    lasso.setAttribute('class', 'vc-lasso');
    lasso.setAttribute('pointer-events', 'none');
    svg.appendChild(lasso);
    if (svg.setPointerCapture) svg.setPointerCapture(ev.pointerId);
    at = null;
    show([]);
  }
  if (!lasso) return;
  var m = svg.getScreenCTM().inverse(), p = svg.createSVGPoint();
  lasso.setAttribute('points', drag.map(function (q) {
    p.x = q[0];
    p.y = q[1];
    var r = p.matrixTransform(m);
    return r.x + ',' + r.y;
  }).join(' '));
  ev.preventDefault();
});
svg.addEventListener('pointerup', function () {
  var path = drag;
  drag = null;
  if (!path) return;
  if (!lasso) {
    if (chosen && at === null) choose(null, null);
    return;
  }
  lasso.remove();
  lasso = null;
  // What the lasso holds, in any panel: each element whose middle lies inside it, and not a line, a legend entry, a
  // label, or a tick label, which stand for a whole series or category
  var keys = [], els = [];
  Array.prototype.forEach.call(svg.querySelectorAll('[data-h]'), function (e) {
    var h = H[+e.getAttribute('data-h')], r = e.getBoundingClientRect();
    if (h[3] === null || h[4] || !(r.width || r.height)) return;
    if (!inside(path, r.left + r.width / 2, r.top + r.height / 2)) return;
    els.push(e);
    h[0].forEach(function (k) { if (keys.indexOf(k) < 0) keys.push(k); });
  });
  choose(els.length ? keys : null, els.length ? els : null);
});
listen('keydown', function (ev) { if (ev.key === 'Escape' && chosen) choose(null, null); });
})();]]></script>
'''

# fig.widget()'s side in the browser (anywidget's ES module): the interactive SVG, re-created each time Python draws it
# anew, as scripts set through innerHTML never run; what a box or lasso selects goes to Python as `selected`, and the
# wheel over an axes scales its view around the pointer, in the axis's own scale (log, sqrt, or linear), which Python
# draws in draft while the wheel turns and in full once it rests, as a window does; a double click goes back
WIDGET_ESM = '''
function show(el, svg) {
  el.innerHTML = svg;
  el.querySelectorAll('script').forEach(function (old) {
    var s = document.createElementNS('http://www.w3.org/2000/svg', 'script');
    s.textContent = old.textContent;
    old.replaceWith(s);
  });
}
export default {
  render({ model, el }) {
    var timer = null, view = null;
    show(el, model.get('svg'));
    model.on('change:svg', function () { show(el, model.get('svg')); });
    el.addEventListener('viscose-select', function (ev) {
      model.set('selected', ev.detail);
      model.save_changes();
    });
    function send(v) {
      model.set('view', v);
      model.save_changes();
    }
    function spot(ev) {
      var svg = el.querySelector('svg'), m = svg && svg.getScreenCTM();
      if (!m) return null;
      var p = svg.createSVGPoint();
      p.x = ev.clientX;
      p.y = ev.clientY;
      p = p.matrixTransform(m.inverse());
      var x = p.x, y = model.get('height') - p.y, found = null;
      model.get('axes').forEach(function (a, i) {
        var r = a.rect;
        if (r.length && x >= r[0] && x <= r[0] + r[2] && y >= r[1] && y <= r[1] + r[3]) found = [i, a, x, y];
      });
      return found;
    }
    el.addEventListener('wheel', function (ev) {
      var at = spot(ev);
      if (!at) return;
      ev.preventDefault();
      var a = at[1], r = a.rect, k = Math.exp(Math.max(-1, Math.min(1, ev.deltaY * 0.002)));
      var cur = view && view.i === at[0] ? view : {x: a.x, y: a.y};
      var px = cur.x[0] + (at[2] - r[0]) / r[2] * (cur.x[1] - cur.x[0]);
      var py = cur.y[0] + (at[3] - r[1]) / r[3] * (cur.y[1] - cur.y[0]);
      view = {i: at[0], x: [px + (cur.x[0] - px) * k, px + (cur.x[1] - px) * k],
              y: [py + (cur.y[0] - py) * k, py + (cur.y[1] - py) * k]};
      send(Object.assign({draft: true}, view));
      clearTimeout(timer);
      timer = setTimeout(function () { send(Object.assign({draft: false}, view)); }, 250);
    }, {passive: false});
    el.addEventListener('dblclick', function () {
      view = null;
      send({reset: true, n: Date.now()});
    });
  }
};
'''


def show_png(png, viewer = True):
    """Show PNG bytes: inline in Jupyter or slate, in the system's image viewer from a person's terminal, and nowhere
    otherwise, so that test runs, pipelines, and coding agents stay silent. Setting the environment variable
    VISCOSE_NO_VIEWER or passing viewer = False turns the viewer off. `png` can be a function giving the bytes, which
    then costs nothing where there is nowhere to show them."""
    display = getattr(builtins, 'display', None) or getattr(sys.modules.get('__main__'), 'display', None)
    # IPython in a terminal has display() too, but can only print an image's name there
    ipython = sys.modules.get('IPython')
    terminal = ipython is not None and type(ipython.get_ipython()).__name__ == 'TerminalInteractiveShell'
    if display is not None and not terminal:
        data = png() if callable(png) else png
        # slate knows this for a figure by its type's module, viscose.figure
        display(type('Png', (), {'_repr_png_': lambda self: data})())
        return
    if not (viewer and sys.stdin is not None and sys.stdin.isatty()) or any(os.environ.get(n) for n in NO_VIEWER):
        return
    with tempfile.NamedTemporaryFile(suffix = '.png', prefix = 'viscose_', delete = False) as f:
        f.write(png() if callable(png) else png)
    if sys.platform == 'win32':
        os.startfile(f.name)
    elif sys.platform == 'darwin' or os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'):
        subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', f.name], stdout = subprocess.DEVNULL,
                         stderr = subprocess.DEVNULL)


def _shadow_layer(ops, width, height, dpi, strength, light = 0.0):
    """The marks, blurred and moved, as a straight-alpha RGBA array whose color over white multiplies like the
    marks', and which over a dark page shows as a glow. With `light`, points, lines, and sticks (`shines`) give off
    light of their own instead, which spreads evenly around them and adds up where they crowd."""
    lit, sc = [op for op in ops if op.get('shines')] if light else [], dpi / 72.0
    if lit:
        # Their own colors, blurred over each reach of LIGHT and added up, a channel per thread
        img = raster.render(lit, width, height, sc, sc, None)
        alpha = BYTES[img[..., 3]]
        def shine(i):
            own = BYTES[img[..., i]] * alpha
            return sum(light * share * raster.box_blur(own, max(1, int(round(reach * sc)))) for reach, share in LIGHT)
        with raster.workers(3) as pool:
            planes = list(pool.map(shine, range(3)))
        a = np.maximum(np.maximum(planes[0], planes[1]), planes[2])
        shone = np.dstack([np.clip(p / np.maximum(a, 1e-4), 0, 1) for p in planes] + [np.clip(a, 0, 1)])
        rest = [op for op in ops if not op.get('shines')] if strength else []
        if not rest:
            return shone
        under = _shadow_layer(rest, width, height, dpi, strength)
        # The light over the shadow, each in straight alpha
        left = under[..., 3:] * (1.0 - shone[..., 3:])
        a = shone[..., 3:] + left
        return np.dstack([(shone[..., :3] * shone[..., 3:] + under[..., :3] * left) / np.maximum(a, 1e-4), a])
    img = raster.render(ops, width, height, sc, sc, None)
    alpha = BYTES[img[..., 3]]
    radius = max(1, int(round(SHADOW_BLUR * sc)))
    dx, dy = int(round(SHADOW_DX * sc)), int(round(SHADOW_DY * sc))
    # How far the marks darken white in each channel, blurred, moved, with whatever leaves the page gone rather than
    # back in at the opposite edge, and at the given strength: a soft shadow is this darkening. A channel per thread,
    # each a plane of its own, whose loops run along rows
    def dark(i):
        found = raster.box_blur((1.0 - BYTES[img[..., i]]) * alpha, radius)
        moved = np.zeros_like(found)
        moved[dy:, dx:] = found[:found.shape[0] - dy, :found.shape[1] - dx]
        return moved * strength
    with raster.workers(3) as pool:
        planes = list(pool.map(dark, range(3)))
    out_a = np.maximum(np.maximum(planes[0], planes[1]), planes[2])
    seen = out_a > 1e-4
    safe = np.where(seen, out_a, 1.0)
    return np.dstack([np.clip(np.where(seen, 1.0 - d / safe, 1.0), 0, 1) for d in planes] + [np.clip(out_a, 0, 1)])


def _lay_shadow(ops, op):
    """A display list with the page's soft shadow, if any, laid under everything but the grounds of a schematic's
    groups, on which the shadows of the blocks fall."""
    at = sum(1 for o in ops if o.get('ground'))
    return ops if op is None else [*ops[:at], op, *ops[at:]]


def _path_data(segments):
    return ''.join('Z' if s[0] == 'h' else {'m': 'M', 'l': 'L', 'c': 'C'}[s[0]]
                   + ' '.join('%.2f' % v for v in s[1:]) for s in segments)


def _css(rgb):
    return '#%02X%02X%02X' % tuple(max(0, min(255, int(round(v * 255)))) for v in rgb)


def _label_groups(c, ops, height):
    """Labels as matplotlib writes text: a comment naming them, then one group whose transform starts at their position
    in page coordinates. glycowork's annotate_figure swaps such groups for glycan drawings, and data-right tells it how
    far on the page those it leaves as text reach."""
    groups = {}
    for op in ops:
        groups.setdefault(op['label'], []).append(op)
    out = []
    for key, members in groups.items():
        a, b, cc, d, e, f = members[0]['ctm']
        paths, right = [], 0.0
        for op in members:
            # The class that turns it dark, in an SVG of both themes
            cls = ' class="%s"' % op['theme'] if op.get('theme') else ''
            if op['kind'] == 'path':
                segments = op['path']
                paths.append('<path d="%s" fill="none" stroke="%s" stroke-width="%.2f" stroke-linecap="round" '
                             'stroke-linejoin="round"%s />'
                             % (_path_data(segments), _css(op['stroke_rgb']), op['line_width'], cls))
            else:
                segments = text.outline(c, op['ttf'], op['text'], op['x'], op['y'], op['size']).ops
                paths.append('<path d="%s" fill="%s"%s />' % (_path_data(segments), _css(op['fill_rgb']), cls))
            right = max([right] + [x for s in segments for x in s[1::2]])
        comment = '<!-- %s -->\n' % key[2] if '--' not in key[2] else ''
        out.append('%s<g transform="translate(%.2f %.2f) matrix(%.6g %.6g %.6g %.6g 0 0)" data-right="%.2f">%s</g>'
                   % (comment, e, height - f, a, -b, cc, -d, e + a * right, ''.join(paths)))
    return '\n'.join(out)


def _smoothed(ops, dpi):
    """A display list for an output of pixels at `dpi`, with each picture that viscose did not draw on those pixels,
    every one the mean of what it covers (see pictures.settled)."""
    if not any(op.get('picture') for op in ops):
        return ops
    settled = importlib.import_module('.pictures', __package__).settled
    return [settled(op, dpi) if op.get('picture') and op['kind'] == 'image' else op for op in ops]


def _with_ids(svg, ops):
    """Wrap each element's run of output in a group with its `gid`. The emitted body has one line per drawn op."""
    named = [o.get('gid') for o in _drawn(ops)]
    start = svg.index('\n', svg.index('<g transform="matrix(')) + 1
    end = svg.rindex('\n</g>\n</svg>')
    lines = svg[start:end].split('\n')
    if len(lines) != len(named) or not any(named):
        return svg
    out, current = [], None
    for line, gid in zip(lines, named):
        if gid != current:
            if current:
                out.append('</g>')
            if gid:
                out.append('<g id="%s">' % gid)
            current = gid
        out.append(line)
    if current:
        out.append('</g>')
    return svg[:start] + '\n'.join(out) + svg[end:]


def _drawn(ops):
    """The ops that svgout.emit writes a line for, in order: it skips paths without paint and text without ink."""
    return [o for o in ops if (o['fill'] or o['stroke'] if o['kind'] == 'path' else o['kind'] == 'image' or
                               o['text'].strip())]


def _hovered(svg, ops):
    """Each drawn op's line of svgout.emit's output marked with its element in an interactive SVG, by its row in the
    table that HOVER_SCRIPT reads, and that table: per element its own names, hover text, series, axes, and whether it
    stands for its series. An element of several ops, such as a point drawn in layers, is one group, so that it fades
    as one."""
    start = svg.index('\n', svg.index('<g transform="matrix(')) + 1
    end = svg.rindex('\n</g>\n</svg>')
    drawn = _drawn(ops)
    # Axes with nothing on them, and none of their own, draw nothing
    lines = svg[start:end].split('\n') if drawn else []
    if len(lines) != len(drawn):
        raise RuntimeError(f'An interactive SVG needs a line per drawn op, got {len(lines)} for {len(drawn)}')
    found, table, rows = {}, [], []
    for n, op in enumerate(drawn):
        # The soft shadow fades while anything is lit, as faded marks over their full shadows would read as smudges,
        # and an unpainted disc over a point drawn in a group fills in while it is lit
        if op.get('shadow') or op.get('hit'):
            cls, at = 'vc-shadow' if op.get('shadow') else 'vc-hit', lines[n].find(' class="')
            lines[n] = (lines[n][:at] + ' class="%s ' % cls + lines[n][at + 8:] if at >= 0 else
                        re.sub(r'^<(\w+)', r'<\1 class="%s"' % cls, lines[n], count = 1))
        hover, series = op.get('hover'), op.get('series')
        if hover is None and series is None:
            rows.append(None)
            continue
        scope = op.get('scope')
        key = (scope, op.get('artist'), op.get('part'), op.get('name'), hover, series)
        if key not in found:
            found[key] = len(table)
            # A series is a label, or the labels of a group, such as a category and a hue level
            series = None if series is None else [str(k) for k in (series if isinstance(series, tuple) else (series, ))]
            names, said = hover if hover is not None else ((), (' · '.join(series), ))
            # A line, or a legend entry or label that names a series, stands for all of it; a tick label lights up
            # what it names, and keeps to no panel, as it never fades
            # The box says math and SNFG symbols as they read, while names stay as given, which other figures match
            table.append([[str(k) for k in names], [text.reading(s) for s in said], series,
                          None if scope is None or op.get('tick') else int(scope[0][1:]),
                          int(hover is None or hover == ((), ()))])
        rows.append(found[key])
    out = []
    for n, (line, i) in enumerate(zip(lines, rows)):
        if i is not None:
            first, last = n == 0 or rows[n - 1] != i, n == len(rows) - 1 or rows[n + 1] != i
            line = (re.sub(r'^<(\w+)', r'<\1 data-h="%d"' % i, line, count = 1) if first and last else
                    ('<g data-h="%d">' % i if first else '') + line + ('</g>' if last else ''))
        out.append(line)
    return svg[:start] + '\n'.join(out) + svg[end:], table


def _night(rules, dark_when = None):
    """CSS of `rules`, a function of the drawing's scope, in force on a dark page: where the reader's system is dark,
    or, for a page with a light and dark theme of its own, within the elements that the CSS selector `dark_when`
    names, such as Quarto's body.quarto-dark, whatever the system says."""
    if dark_when is None:
        return '@media (prefers-color-scheme:dark){%s}' % rules('#' + THEME_PREFIX)
    return rules(':is(%s) #%s' % (dark_when, THEME_PREFIX))


def _hover_style(pal, dark = None, dark_when = None, said = ()):
    """An interactive SVG's rules, scoped to the drawing's id: how the rest of a panel fades, with the soft shadow, and
    the hover box in the page's colors, those of `dark` in a dark theme (see _night), and nothing of either in
    print. In the house font, the box is set in Century Gothic where the reader has it, else in Pyranova, carried as a
    WOFF font of only the characters it says (`said`, a list per element, whose first line is bold), so it reads
    alike on every machine."""
    scope, faces = '#' + THEME_PREFIX, ''
    root = os.path.join(os.path.dirname(pdfwrite.__file__), 'fonts')
    regular, bold = ''.join(s for r in said for s in r[1:]), ''.join(r[0] for r in said if r)
    subsets = [(weight, local, subset_web(TTF(os.path.join(root, 'Pyranova-%s.ttf' % style)), chars))
               for weight, style, local, chars in (
                   ('normal', 'Regular', "local('Century Gothic'),local('CenturyGothic')", regular),
                   ('bold', 'Bold', "local('Century Gothic Bold'),local('CenturyGothic-Bold')", bold))
               if chars.strip() and not pal.font]
    # Named after both subsets, as an @font-face holds for the whole page, where figures of other names may meet
    house = ['vc%08x' % zlib.crc32(b''.join(font for _, _, font in subsets))] if subsets else []
    for weight, local, font in subsets:
        faces += ("@font-face{font-family:%s;font-weight:%s;src:%s,url(data:font/woff;base64,%s) "
                  "format('woff')}" % (house[0], weight, local, base64.b64encode(font).decode('ascii')))
    family = ', '.join("'%s'" % f for f in dict.fromkeys(([pal.font[0]] if pal.font else []) + house + [
        'Century Gothic', 'CenturyGothic', 'Pyranova'])) + ', sans-serif'
    box = lambda p, s = scope: ('{0} .vc-tip rect{{fill:{1};stroke:{2}}}{0} .vc-tip text{{fill:{3}}}'
                                '{0} .vc-tip .vc-head{{fill:{4}}}{0} .vc-lasso{{fill:{4};stroke:{3}}}'
                                .format(s, p.css('paper'), p.css('faint'), p.css('muted'), p.css('ink')))
    # A lit disc or line over marks drawn in groups, whose class sits on the element, or within it where a theme's class
    # was there first
    hit = '{0} .vc-hit.vc-on,{0} .vc-hit.vc-on *,{0} .vc-on .vc-hit'.format(scope)
    rules = ('{0} [data-h],{0} .vc-shadow{{transition:opacity .15s}}{0} .vc-off,{0}.vc-lit .vc-shadow{{opacity:{1}}}'
             '{3}{{fill-opacity:1;stroke-opacity:1}}{0} .vc-tip text{{font-family:{2}}}'
             '{0} .vc-tip .vc-head{{font-weight:bold}}{0}{{user-select:none}}'
             '{0} .vc-lasso{{fill-opacity:.06;stroke-width:1.2;stroke-dasharray:4 3;vector-effect:non-scaling-stroke}}'
             .format(scope, HOVER_FADE, family, hit))
    night = _night(lambda s: box(dark, s), dark_when) if dark else ''
    paper = ('@media print{{{0} .vc-off,{0}.vc-lit .vc-shadow{{opacity:1}}{1}{{fill-opacity:0;stroke-opacity:0}}'
             '{0} .vc-tip,{0} .vc-lasso{{display:none}}}}'.format(scope, hit))
    return '<style>%s%s%s%s%s</style>\n' % (faces, rules, box(pal), night, paper)


def _frozen(v):
    return tuple(_frozen(u) for u in v) if isinstance(v, (list, tuple)) else v


def _shape_key(op):
    """What an op draws, apart from its paint, which is all that differs between a figure and its twin in another
    palette as long as they draw the same shapes; an image's pixels are its shape, and a gradient's stops its paint."""
    key = tuple((k, _frozen(v)) for k, v in sorted(op.items())
                if k not in THEME_PAINT + TAGS + ('ttf', 'label', 'mark', 'tier', 'shines'))
    return key + (op['fill_grad'][:2] if op.get('fill_grad') else None, )


def _paints(op):
    """An op's fill and stroke as svgout.emit writes them, with their opacities: a color, or a gradient's key."""
    fill = op['kind'] == 'text' or op['kind'] == 'path' and op['fill']
    stroke = op['kind'] == 'path' and op['stroke']
    return ((op['fill_grad'] or _css(op['fill_rgb']), op['fill_alpha']) if fill else None,
            (_css(op['stroke_rgb']), op['stroke_alpha']) if stroke else None)


def _gradient_def(key, name):
    """A gradient as svgout.emit writes one, under its own name."""
    kind, geo, stops = key
    inner = ''.join('<stop offset="%s" stop-color="%s" stop-opacity="%s" />' % (pdfwrite.fmt(o), _css(c[:3]),
                                                                                 pdfwrite.fmt(c[3])) for o, c in stops)
    tag, axes = ('radialGradient', ('cx', 'cy', 'r')) if kind == 'radial' else ('linearGradient', ('x1', 'y1', 'x2',
                                                                                                   'y2'))
    return '<%s id="%s" gradientUnits="userSpaceOnUse" %s>%s</%s>' % (
        tag, name, ' '.join('%s="%s"' % (a, pdfwrite.fmt(v)) for a, v in zip(axes, geo)), inner, tag)


class _Themes:
    """How a page in its light palette turns into its dark version: each op of one paired with the op of the other
    that draws the same shape, a class for each pair whose paint differs, naming the dark paint as CSS custom
    properties, and the ops only one of them draws, shown only in its theme."""
    def __init__(self, light, dark):
        ids, own = {}, lambda ops: [ids.setdefault(_shape_key(o), len(ids)) for o in ops]
        a, b = own(light), own(dark)
        self.ops, self.colors, self.rules, self.grads = [], {}, {}, {}
        if a == b:
            blocks = [('equal', 0, len(a), 0, len(b))]
        else:
            blocks = difflib.SequenceMatcher(None, a, b, autojunk = False).get_opcodes()
        for tag, i0, i1, j0, j1 in blocks:
            if tag == 'equal':
                self.ops += [dict(o, theme = self.pair(o, p)) for o, p in zip(light[i0:i1], dark[j0:j1])]
                continue
            # A shape of one theme alone, such as a sticker's cut on the dark page or a shadow, which glows there
            self.ops += [dict(o, theme = THEME_LIGHT) for o in light[i0:i1]]
            self.ops += [dict(o, theme = THEME_DARK) for o in dark[j0:j1]]

    def pair(self, light, dark):
        """The class that turns `light`'s paint into `dark`'s, or None where they are the same."""
        was, now = _paints(light), _paints(dark)
        if was == now:
            return None
        rule = []
        for prop, old, new in zip(('fill', 'stroke'), was, now):
            if new is None or old == new:
                continue
            if isinstance(new[0], tuple):
                grad = self.grads.setdefault(new[0], '%sg%d' % (THEME_PREFIX, len(self.grads)))
                rule.append('%s:url(#%s)' % (prop, grad))
            else:
                rule.append('%s:var(%s)' % (prop, self.colors.setdefault(new[0], '--c%d' % len(self.colors))))
            if new[1] != old[1]:
                rule.append('%s-opacity:%s' % (prop, pdfwrite.fmt(new[1])))
        return self.rules.setdefault(';'.join(rule), 'k%d' % len(self.rules)) if rule else None

    def style(self, dark_when = None):
        """The rules, scoped to the drawing's own id, as a page may hold several drawings inline, in force on a dark
        page (see _night)."""
        props = ';'.join('%s:%s' % (name, color) for color, name in self.colors.items())
        rules = lambda s: '%s{%s}%s%s .%s{display:none}%s .%s{display:inline}' % (
            s, props, ''.join('%s .%s{%s}' % (s, cls, rule) for rule, cls in self.rules.items()), s, THEME_LIGHT, s,
            THEME_DARK)
        return '<style>%s</style>\n' % _night(rules, dark_when)

    def defs(self):
        return ''.join(_gradient_def(key, name) for key, name in self.grads.items())


def _classed(svg, ops):
    """Each drawn op's line of svgout.emit's output with its theme's class, and an op of the dark theme alone hidden
    unless the dark rule shows it, so that a reader without CSS sees the light page whole."""
    start = svg.index('\n', svg.index('<g transform="matrix(')) + 1
    end = svg.rindex('\n</g>\n</svg>')
    drawn = _drawn(ops)
    lines = svg[start:end].split('\n') if drawn else []
    if len(lines) != len(drawn):
        raise RuntimeError(f'An SVG in both themes needs a line per drawn op, got {len(lines)} for {len(drawn)}')
    out = []
    for line, op in zip(lines, drawn):
        cls = op.get('theme')
        if cls:
            at = line.index(' />')
            line = line[:at] + ' class="%s"%s' % (cls, ' display="none"' if cls == THEME_DARK else '') + line[at:]
        out.append(line)
    return svg[:start] + '\n'.join(out) + svg[end:]


def _in_font(method):
    """Layout and drawing measure and set text in the family of the figure's palette."""
    @functools.wraps(method)
    def call(self, *args, **kwargs):
        with text.family(self.pal.font, *self._type_range()):
            return method(self, *args, **kwargs)
    return call


def _pandas(v):
    """What pandas table or column v is, by the pandas class it is or derives from, such as glycowork's DataFrame of
    glycans, else None."""
    return next((c.__name__ for c in type(v).__mro__ if c.__module__.startswith('pandas') and c.__name__ in (
        'Series', 'DataFrame', 'Index', 'RangeIndex', 'Categorical')), None)


def _pandas_array(v):
    """A pandas array other than a Categorical, such as the StringArray of a str column under pandas 3 or a nullable
    integer column, as the numpy array it reads as, its missing values as the array's own (NaN among numbers, and
    pandas' NA where the array holds that, which reads as <NA>); None for anything else."""
    if _pandas(v) or not any(c.__name__ == 'ExtensionArray' and c.__module__.startswith('pandas')
                             for c in type(v).__mro__):
        return None
    # Dates and spans of time without a time zone as numpy's datetime64 and timedelta64, NaT where one is missing
    if type(v).__name__ in ('NumpyExtensionArray', 'PandasArray') or v.dtype.kind in 'mM' and getattr(
            v.dtype, 'tz', None) is None:
        return v.to_numpy()
    missing = bool(v.isna().any())
    if v.dtype.kind in 'iuf':
        return v.to_numpy(dtype = float, na_value = np.nan) if missing else v.to_numpy(dtype = v.dtype.numpy_dtype)
    if v.dtype.kind == 'b' and not missing:
        return v.to_numpy(dtype = bool)
    return v.to_numpy(dtype = object, na_value = getattr(v.dtype, 'na_value', None))


def _separations(page, ink):
    """A page's pixels through a press: the CMYK of each distinct color, and each pixel's place among those, as a page
    holds few colors beside its many pixels. The colors that fill most of it are exact, as they are in a PDF, where so
    many at once go through a grid."""
    flat = page[..., :3].reshape(-1, 3).astype(np.int32)
    found, back, counts = np.unique(flat[:, 0] << 16 | flat[:, 1] << 8 | flat[:, 2], return_inverse = True,
                                    return_counts = True)
    rgb = np.stack([found >> 16, found >> 8 & 255, found & 255], 1) / 255.0
    cmyk, most = ink.separate(rgb), np.argsort(-counts, kind = 'stable')[:256]
    cmyk[most] = ink.separate(rgb[most])
    return cmyk, back.ravel()


def _binned(v):
    """Whether v is one of pandas' intervals or periods, such as a bin of pd.cut or a quarter, which a plot takes by its
    text, as any category."""
    return type(v).__name__ in ('Interval', 'Period') and type(v).__module__.startswith('pandas')


def _nullable(v):
    """The dtype of a pandas Series whose missing values are pandas' NA, such as 'string', 'Int64', or 'boolean', by
    name, which a Series made again from its values would not take (under pandas 3, text with NA becomes str, whose
    missing values are NaN); None for any other."""
    return str(v.dtype) if type(getattr(v.dtype, 'na_value', None)).__name__ == 'NAType' else None


def _encode(v, ctx):
    """An argument of a plot call as JSON: numbers, text, lists, and dicts with text keys as they are, everything else
    as a dict tagged by a key that starts with '$'. Arrays of numbers go into ctx's table once each, by content. Raises
    TypeError for what has no such form."""
    enc = lambda u: _encode(u, ctx)
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    # A span of time, before numbers, as numpy counts its own among them
    if isinstance(v, (datetime.timedelta, np.timedelta64)):
        v = np.timedelta64(v, 'us') if isinstance(v, datetime.timedelta) else v
        return {'$span': int(v.astype(np.int64)), 'unit': v.dtype.str}
    if isinstance(v, numbers.Integral):
        return int(v)
    if isinstance(v, (numbers.Real, decimal.Decimal)):
        return float(v) if math.isfinite(v) else {'$f': repr(float(v))}
    if _binned(v):
        return str(v)
    if isinstance(v, Axes):
        return {'$ax': ctx['axes'][id(v)]}
    if type(v).__name__ == 'NAType':
        return {'$na': True}
    # A date or time by its ISO text, a pandas one with its time zone's name, which its offset alone would not give
    if isinstance(v, np.datetime64):
        # With its unit, which a missing one (NaT) would not say
        return {'$time': str(np.datetime_as_string(v)), 'type': 'datetime64', 'unit': np.datetime_data(v.dtype)[0]}
    if isinstance(v, datetime.date):
        zone = getattr(v, 'tz', None)
        return {'$time': v.isoformat(), 'type': type(v).__name__,
                'tz': getattr(zone, 'zone', None) or getattr(zone, 'key', None)}
    if isinstance(v, tuple):
        return {'$t': [enc(u) for u in v]}
    if isinstance(v, list):
        return [enc(u) for u in v]
    if isinstance(v, range):
        return {'$range': [v.start, v.stop, v.step]}
    # A set, such as what a highlight names, in an order that stays from one process to the next, as its own does not
    if isinstance(v, (set, frozenset)):
        return {'$set': [enc(u) for u in sorted(v, key = repr)]}
    if isinstance(v, dict):
        if all(isinstance(k, str) and k[:1] != '$' for k in v):
            return {k: enc(u) for k, u in v.items()}
        return {'$d': [[enc(k), enc(u)] for k, u in v.items()]}
    if isinstance(v, Palette):
        return {'$pal': v.name}
    if (array := _pandas_array(v)) is not None:
        return enc(array)
    kind = _pandas(v) or type(v).__name__
    if _pandas(v):
        # A default index, 0 to n - 1, goes without saying
        plain = lambda index: (type(index).__name__ == 'RangeIndex' and index.start == 0 and index.step == 1)
        if kind == 'DataFrame':
            # Columns by their place, as two can share a name
            out = {'$frame': [[enc(c), enc(v.iloc[:, j].reset_index(drop = True))] for j, c in enumerate(v.columns)]}
            return out if plain(v.index) else {**out, 'index': enc(v.index)}
        if type(v).__name__ == 'MultiIndex':
            return {'$index': [enc(u) for u in v.tolist()], 'names': enc(list(v.names))}
        if kind in ('Index', 'RangeIndex'):
            return {'$index': enc(np.asarray(v)), 'name': enc(v.name)}
        cat = v if kind == 'Categorical' else v.cat if str(v.dtype) == 'category' else None
        out = {'$series' if kind == 'Series' else '$categorical': enc(np.asarray(v, dtype = object) if cat is not None
                                                                     else _pandas_array(v.array))}
        if cat is not None:
            out.update(categories = enc(list(cat.categories)), ordered = bool(cat.ordered))
        if kind == 'Series':
            out['name'] = enc(v.name)
            if _nullable(v):
                out['dtype'] = _nullable(v)
            if not plain(v.index):
                out['index'] = enc(v.index)
        return out
    if isinstance(v, np.ndarray):
        if v.dtype.kind in 'OUS':
            return {'$o': [enc(u) for u in v.ravel().tolist()], 'dtype': v.dtype.str, 'shape': list(v.shape)}
        if v.dtype.kind in 'mM':
            return {'$dt': enc(v.view(np.int64)), 'dtype': v.dtype.str}
        if v.dtype.kind not in 'biuf':
            raise TypeError(f'it holds an array of {v.dtype}')
        key = (v.dtype.str, v.shape, v.tobytes())
        if key not in ctx['seen']:
            ctx['seen'][key] = len(ctx['arrays'])
            entry = {'dtype': v.dtype.str, 'shape': list(v.shape)}
            if v.size <= SOURCE_JSON:
                values = v.ravel().tolist()
                if v.dtype.kind == 'f' and not np.isfinite(v).all():
                    values = [None if u != u else repr(u) if u in (math.inf, -math.inf) else u for u in values]
                entry['values'] = values
            else:
                # The smallest type that holds every value exactly, its bytes grouped by significance, which deflates
                # floats far better than bytes in their order
                store = v.dtype
                if v.dtype.kind == 'b':
                    store = np.dtype('u1')
                elif v.dtype.kind in 'iu' and v.dtype.itemsize > 1:
                    lo, hi = int(v.min()), int(v.max())
                    store = next((np.dtype(t) for t in ('i1', 'i2', 'i4', 'i8') if np.iinfo(t).min <= lo and
                                  hi <= np.iinfo(t).max), v.dtype)
                elif v.dtype.itemsize == 8:
                    with np.errstate(over = 'ignore'):
                        store = np.dtype('f4') if np.array_equal(v.astype('f4'), v, equal_nan = True) else v.dtype
                store = store.newbyteorder('<')
                raw = np.frombuffer(v.astype(store).tobytes(), np.uint8).reshape(-1, store.itemsize).T.tobytes()
                entry.update(store = store.str, offset = sum(map(len, ctx['tail'])), length = len(raw))
                ctx['tail'].append(raw)
            ctx['arrays'].append(entry)
        return {'$a': ctx['seen'][key]}
    if _is_picture(v):
        said = {f.name: enc(getattr(v, f.name)) for f in fields(v) if f.name not in ('pixels', 'svg')}
        if v.svg is not None:
            return {'$pic': said, 'svg': v.svg}
        if v.key in ctx['held']:
            return {'$pic': said, 'shown': v.key, 'channels': 1 if v.pixels.ndim == 2 else v.pixels.shape[2]}
        return {'$pic': said, 'pixels': enc(v.pixels)}
    if callable(v):
        return {'$fn': f"{getattr(v, '__module__', None)}.{getattr(v, '__qualname__', kind)}"}
    raise TypeError(f'it cannot write a {type(v).__module__}.{kind}')


def _is_picture(v):
    """Whether an argument is a pictures.Picture, without loading what reads them."""
    return type(v).__name__ == 'Picture' and type(v).__module__ == __package__ + '.pictures'


def _decode(v, arrays, axes, functions, images = None):
    """What _encode wrote, back as it was: arrays as their table holds them, a picture's pixels from the file's own
    `images` where it only names them, and a function by its name in `functions`, as a file names a function but never
    holds its code."""
    dec = lambda u: _decode(u, arrays, axes, functions, images)
    if isinstance(v, list):
        return [dec(u) for u in v]
    if not isinstance(v, dict):
        return v
    if '$a' in v:
        return arrays[v['$a']]
    if '$dt' in v:
        return np.asarray(dec(v['$dt'])).astype(np.int64).view(v['dtype'])
    if '$span' in v:
        return np.array([v['$span']], dtype = np.int64).view(v['unit'])[0]
    if '$na' in v:
        return importlib.import_module('pandas').NA
    if '$time' in v:
        said, kind = v['$time'], v['type']
        if kind == 'datetime64':
            return np.datetime64(said, v['unit']) if 'unit' in v else np.datetime64(said)
        if kind in ('date', 'datetime'):
            return getattr(datetime, kind).fromisoformat(said)
        pd = importlib.import_module('pandas')
        if kind == 'NaTType':
            return pd.NaT
        return pd.Timestamp(said) if v.get('tz') is None else pd.Timestamp(said).tz_convert(v['tz'])
    if '$t' in v:
        return tuple(dec(u) for u in v['$t'])
    if '$d' in v:
        # A key that was a tuple comes back as one, as JSON has only lists
        return {dec(k): dec(u) for k, u in v['$d']}
    if '$f' in v:
        return float(v['$f'])
    if '$range' in v:
        return range(*v['$range'])
    if '$set' in v:
        return {dec(u) for u in v['$set']}
    if '$ax' in v:
        return axes[v['$ax']]
    if '$pal' in v:
        return v['$pal']
    if '$o' in v:
        values = [dec(u) for u in v['$o']]
        if np.dtype(v['dtype']).kind != 'O':
            return np.array(values, dtype = v['dtype']).reshape(v['shape'])
        # Element by element, as np.array would turn a list of lists into more dimensions
        out = np.empty(len(values), dtype = object)
        out[:] = values
        return out.reshape(v['shape'])
    if '$fn' in v:
        name = v['$fn']
        for key in (name, name.split('.')[-1]):
            if key in (functions or {}):
                return functions[key]
        raise ValueError(f'The figure was drawn with the function {name}, which a file holds only by name; pass it '
                         f"as open(..., functions = {{'{name.split('.')[-1]}': ...}})")
    if '$pic' in v:
        said = {k: dec(u) for k, u in v['$pic'].items()}
        picture = importlib.import_module('.pictures', __package__).Picture
        if 'svg' in v:
            return picture(svg = v['svg'], **said)
        if 'pixels' in v:
            return picture(dec(v['pixels']), **said)
        if v['shown'] not in images:
            raise ValueError(f"The pixels of {said['file'] or 'a picture'} are no longer in this file as viscose wrote "
                             'them, as another program saved it again: open the file that viscose saved')
        rgb, alpha = images[v['shown']]
        w, h = said['crop'][2:]
        px = np.frombuffer(rgb, np.uint8).reshape(h, w, 3)
        if v['channels'] == 4:
            px = np.dstack([px, np.full((h, w), 255, np.uint8) if alpha is None else np.frombuffer(
                alpha, np.uint8).reshape(h, w)])
        return picture(px[:, :, 0].copy() if v['channels'] == 1 else px, **said)
    if any(k in v for k in ('$series', '$frame', '$index', '$categorical')):
        pd = importlib.import_module('pandas')
        index = dec(v['index']) if 'index' in v else None
        if '$frame' in v:
            frame = pd.DataFrame({j: dec(s) for j, (_, s) in enumerate(v['$frame'])})
            frame = frame.set_axis([dec(c) for c, _ in v['$frame']], axis = 1)
            return frame if index is None else frame.set_axis(index)
        if 'names' in v:
            return pd.MultiIndex.from_tuples([dec(u) for u in v['$index']], names = dec(v['names']))
        if '$index' in v:
            return pd.Index(dec(v['$index']), name = dec(v['name']))
        values = dec(v.get('$series', v.get('$categorical')))
        if 'categories' in v:
            values = pd.Categorical(values, categories = dec(v['categories']), ordered = v['ordered'])
        return values if '$categorical' in v else pd.Series(values, index = index, name = dec(v['name']),
                                                            dtype = v.get('dtype'))
    return {k: dec(u) for k, u in v.items()}


def _carried(made, force, size, beside = 'the file'):
    """The source a file takes, as (JSON with its tail, that deflated), from the future `made`, and why it stays out
    if it does: it cannot be written, or, unless `force`, it is past SOURCE_FLOOR and larger than what it goes with, the
    file without it or its slide, whose size `size` gives when asked."""
    if made is None:
        return None, None
    try:
        raw, packed = made.result()
    except TypeError as e:
        if force:
            raise
        return None, f"the figure's source stays out of the file, as {e}"
    if not force and len(packed) > SOURCE_FLOOR and len(packed) > size():
        return None, (f"the figure's source ({len(packed) / 1024:.0f} kB) is larger than {beside} and stays out of it; "
                      'source = True keeps it')
    return (raw, packed), None


def _first_lines(s, size, bold, room, lines, tracking = 0.0):
    """Text broken at its words to `room` points, ending in an ellipsis where it would take more than `lines` lines."""
    wrapped = _wrap_words(s, size, bold, room, tracking)
    if wrapped.count('\n') + 1 <= lines:
        return wrapped
    room -= text.width('…', size, bold, tracking)
    return '\n'.join(_wrap_words(s, size, bold, room, tracking).split('\n')[:int(lines)]).rstrip(' ,;:') + '…'


def _calls_back(v):
    """Whether an argument is or holds a function."""
    if isinstance(v, (list, tuple, dict)):
        return any(map(_calls_back, v.values() if isinstance(v, dict) else v))
    return callable(v)


def _asked(pal):
    """The palette as asked for, of one that Figure._legible gave fixed text colors."""
    return next((was for was, made, _ in _legibles.values() if made is pal), pal)


def _named_columns(name, args, kwargs):
    """The table that a call of the plot method `name` draws from, or None, and the columns of it that the call names,
    or none where it draws each of them."""
    sig = inspect.signature(getattr(Axes, name))
    if 'data' not in sig.parameters:
        return None, []
    given = sig.bind_partial(None, *args, **kwargs).arguments
    data, x, y = (given.get(k) for k in ('data', 'x', 'y'))
    if not hasattr(data, 'columns'):
        return None, []
    # Without a column of values the call draws them all, such as a box for each, and a line of x alone all others,
    # where a word such as highlight's may be a column's name and still choose none
    if not any(isinstance(v, str) or np.ndim(v) == 1 for v in ((y, ) if name == 'plot' else (x, y))):
        return data, []
    said = [u for k, v in given.items() if k != 'data' for u in (
        v if np.ndim(v) == 1 and not isinstance(v, dict) else [v]) if isinstance(u, str)]
    return data, [k for k in dict.fromkeys(said) if k in data.columns]


def _rebind(calls, i, **params):
    """Call `i` of a figure's log with `params` given; one given its default is left out, as the call written by hand
    would leave it. What the call gave by position stays there, as do the arguments it cannot do without, while the
    rest go by name, those it had in their order and new ones after them."""
    ax, name, args, kwargs = calls[i]
    sig = inspect.signature(getattr(Axes, name))
    bound = sig.bind_partial(ax, *args, **kwargs).arguments
    for k, v in params.items():
        default = sig.parameters[k].default
        try:
            same = v is default or (type(v) is type(default) and bool(v == default))
        except (TypeError, ValueError):
            same = False
        if same:
            bound.pop(k, None)
        else:
            bound[k] = v
    names = [k for k, p in sig.parameters.items() if p.kind == p.POSITIONAL_OR_KEYWORD][1:]
    # What has no default goes by position, and so does the one argument of a method that takes only one
    lead = max(len(args), sum(sig.parameters[k].default is sig.parameters[k].empty for k in names), len(names) == 1)
    ahead = []
    for k in names[:lead]:
        if k not in bound:
            break
        ahead.append(k)
    rest = {k: bound[k] for k in [*kwargs, *bound] if k in bound and k not in ahead and k != 'self'}
    extra = [k for k, p in sig.parameters.items() if p.kind == p.VAR_KEYWORD and k in rest]
    rest = {**{k: v for k, v in rest.items() if k not in extra}, **{u: v for k in extra for u, v in rest[k].items()}}
    calls[i] = (ax, name, tuple(bound[k] for k in ahead), rest)


def _stretched(calls, sx, sy):
    """The places in a figure's log of the legends that lie at millimeters on its page or are so many wide, after
    moving them along with a page `sx` and `sy` times its size."""
    found = []
    for i, (ax, name, args, kwargs) in enumerate(calls):
        if name == 'legend':
            given = inspect.signature(Axes.legend).bind_partial(ax, *args, **kwargs).arguments
            loc, width = given.get('loc', 'direct'), given.get('width')
            if given.get('unit', 'mm') == 'mm' and (width or not isinstance(loc, str)):
                _rebind(calls, i, **({} if isinstance(loc, str) else {'loc': (float(loc[0]) * sx, float(loc[1]) * sy)}),
                        **({'width': width * sx} if width else {}))
                found.append(i)
    return found


def _remade(made):
    """A copy of what a clustermap or compose kept of its call (`Figure._made`), its panels' too, for an edit to
    change."""
    if not made or made[0] == 'clustermap':
        return made and (made[0], dict(made[1]), *made[2:])
    return (*made[:3], [{**p, 'texts': [dict(t) for t in p['texts']], 'made': _remade(p['made'])} for p in made[3]],
            *made[4:])


def _without(made, i):
    """What compose kept of its call once call `i` of the figure's log is gone: one call less there, and in the panel
    that brought it, which can be composed itself."""
    if not made or made[0] != 'compose' or i >= made[2]:
        return made
    for panel in made[3]:
        if i < panel['calls']:
            panel['calls'], panel['made'] = panel['calls'] - 1, _without(panel['made'], i)
            if panel.get('maker') and i < panel['maker'][2]:
                panel['maker'] = (*panel['maker'][:2], panel['maker'][2] - 1)
            break
        i -= panel['calls']
    return (*made[:2], made[2] - 1, *made[3:])


def _brought(made, texts, key):
    """Where a composed figure keeps page text `key` that a panel brought, from which to_code writes it: the panel's
    place, what compose kept of it, and the text's place among its own, then the same within a panel that is composed
    itself; nothing for any other text, such as a letter compose set."""
    if not made or made[0] != 'compose' or key >= made[6] or texts[key].get('lead'):
        return
    # Compose adds every text a panel brings that is no letter, in order, and its letters and headings among them
    before = sum(not t.get('lead') for t in texts[:key])
    for k, p in enumerate(made[3]):
        own = [j for j, t in enumerate(p['texts']) if not t.get('lead')]
        if before < len(own):
            yield k, p, own[before]
            yield from _brought(p['made'], p['texts'], own[before])
            return
        before -= len(own)


def _clustered(made, start = 0):
    """The calls clustermaps made themselves in a figure's log, those of a composed figure's panels too: the first,
    the one after the last, and the arguments of the clustermap, as which to_code writes them again."""
    if made and made[0] == 'clustermap':
        yield start, start + made[2], made[1]
    elif made:
        for p in made[3]:
            yield from _clustered(p['made'], start)
            start += p['calls']


def _setting(calls, ax, method, key = None, base = None, where = None, locked = (), **params):
    """A setting of `ax` changed in a figure's log: the last call of `method` that `where` accepts takes `params`, or
    a set() call holding it as `key`, where only its value changes, else a call of its own takes over, in its place
    where set() held nothing else; with neither, a call of `method` with `base` and `params` is added. The calls
    `locked` are a clustermap's own, which its arguments write, so a change to one comes after as a copy of it, which
    keeps what else it set, such as a heatmap's labels with their rotation."""
    names = list(inspect.signature(getattr(Axes, method)).parameters)[1:]
    spell = (lambda v: dict(zip(('lo', 'hi'), v))) if key in ('xlim', 'ylim') else lambda v: {names[0]: v}
    for j in reversed(range(len(calls))):
        a, name, args, kwargs = calls[j]
        if a is not ax or j in locked:
            continue
        if name == method and (where is None or where(args, kwargs)):
            _rebind(calls, j, **params)
            return
        if key is not None and name == 'set' and key in kwargs:
            own = {**spell(kwargs[key]), **params}
            if set(params) <= set(spell(kwargs[key])):
                calls[j] = (a, 'set', args, {**kwargs, key: (own['lo'], own['hi']) if 'lo' in own else
                                             own[names[0]]})
                return
            rest = {k: v for k, v in kwargs.items() if k != key}
            if rest:
                calls[j] = (a, 'set', args, rest)
                calls.append((ax, method, (), {}))
            else:
                calls[j] = (ax, method, (), {})
            _rebind(calls, len(calls) - 1 if rest else j, **own)
            return
    own = next((calls[j] for j in sorted(locked, reverse = True) if calls[j][0] is ax and calls[j][1] == method and
                (where is None or where(*calls[j][2:]))), None)
    calls.append(own or (ax, method, (), {}))
    _rebind(calls, len(calls) - 1, **{**({} if own else base or {}), **params})


class Element(NamedTuple):
    """Something on a page that Figure.edit changes, as Figure.find and Figure.elements give it: `kind` is 'figure',
    'axes' (a plot area, its limits and scales), 'marks' (what one plot call drew, or one group of it in a shade of its
    own, by its label in `key`), 'step' (a step or a group of a schematic, by its name in `key`), 'note' (an annotation
    or text), 'label' (a label naming a series directly), 'legend'
    (an entry, by its series in `key`, or the legend's header), 'xname', 'yname', 'title', 'xticks', 'yticks' (an axis's
    tick labels), 'xtick', 'ytick' (one of them, its label in `key`), 'colorbar', 'suptitle', 'subtitle', or 'text' (the
    page's own, its place among them in `key`); `axes` is its axes' place in fig.axes, `call` the place in the figure's
    log of the call that drew it, `box` its (left, bottom, right, top) in page points from the lower left, and `name`
    how an editor names it. Figure.find gives `part`, the names that a highlight knows the mark under the pointer by,
    such as a point's name or a bar's category."""
    kind: str
    axes: object = None
    call: object = None
    key: object = None
    box: tuple = None
    name: str = ''
    part: tuple = None


class Figure:
    __getattr__ = _unknown

    def __init__(self, width = 8.0, height = 8.0, palette = None, unit = 'in'):
        """A figure of the given size, in inches or with unit = 'mm' in millimeters, as a journal gives its columns
        (89 and 183 mm for one and two in Nature's). Its palette decides the type, axes, and special effects."""
        self.pal = get_palette(palette)
        k = UNITS[_unit(unit, ('in', 'mm'))]
        self.width, self.height = width * k, height * k
        if not (0 < self.width < math.inf and 0 < self.height < math.inf):
            raise ValueError(f'A figure needs a width and a height above zero, got {width} by {height} {unit}')
        self._base = (self.width, self.height)
        self.axes = []
        self._calls, self._inside = [], 0
        self._title, self._subtitle = '', ''
        self._grid, self._held = None, False
        # Set by a window while a zoom, pan, or resize runs, so that spread glyphs move with their points rather than
        # being placed again at every step (see Axes._place_glyphs); files never draw in draft
        self._draft = False
        # Alt text set by hand, or None for what the figure says of itself (see alt_text)
        self._alt = None
        # The page's size before for_medium, whose proportions it keeps for another medium, and for a schematic on a
        # page as large as it needs, which of its two sides are
        self._shaped = self._flowed = None
        self._texts = []
        # How far below its region's top each composed panel's letter sits, under its holder's, its heading's lines
        # (see _leads), and whether the page is composed of panels, which line up and show a legend repeated among
        # them once
        self._drops, self._heads, self._panels = {}, {}, False
        # How much larger the page prints than it is laid out, for a medium (see for_medium), and that medium's name
        self._zoom, self._medium = 1.0, None
        # Every text and mark meets APCA's contrast and every color of a plot stays apart for every reader, by shades
        # adjusted where they fail, which `adjusted` lists as (was, is, why), and `_recolored` holds what each move
        # replaced, which every layout puts back first, so that it starts from the colors as drawn
        self.legible, self.adjusted, self._recolored = True, [], []
        # Glyphs take the room of a dark page's sticker cut on a light page too, as in an SVG of both themes
        self._stickers = False
        # The figure-level call that made the figure, clustermap or compose, with what to_code needs to write it again
        # as that call: its arguments as given and how many of the figure's calls it made (see to_code)
        self._made = None
        # What edit and drag changed by hand, in order, for the figure drawn again from other data to take over, and the
        # facet, upset, or network that drew the figure, as its name, its arguments but the data, and how many of the
        # calls it made (see with_data)
        self._edits, self._maker = [], None
        # The arguments that a plot call is logged with in place of its own, as of a picture read from a file
        self._noted = None

    def suptitle(self, title, subtitle = ''):
        """The figure's title in the palette's manner, with an optional line under it."""
        self._title, self._subtitle = ('' if v is None else str(v) for v in (title, subtitle))
        return self

    def in_palette(self, palette):
        """A new figure in another palette, as if drawn in that one from the start: the plot calls that made this one
        run again. Shades, `ink`, and `muted` follow the palette, and colors given as hex or by CSS name stay. A figure
        for a medium is laid out for it again where the palette's type has another size."""
        fig = Figure(palette = palette)
        fig._base, fig.width, fig.height = self._base, *self._base
        fig._title, fig._subtitle, fig._grid, fig._held = self._title, self._subtitle, self._grid, self._held
        fig.legible, fig._panels, fig._zoom, fig._medium = self.legible, self._panels, self._zoom, self._medium
        fig._alt, fig._made, fig._edits, fig._maker = self._alt, self._made, list(self._edits), self._maker
        fig._shaped, fig._flowed = self._shaped, self._flowed
        twins, shade = self._replay(fig)
        # A composed panel's texts go with its axes
        fig._texts = [{k: [twins[id(a)] for a in v] if k == 'panel' else shade(v) if k == 'color' else v
                       for k, v in t.items()} for t in self._texts]
        if hasattr(self, 'row_order'):
            fig.row_order, fig.col_order = self.row_order, self.col_order
        if self._medium and fig.pal.tick_size != self.pal.tick_size:
            return fig.for_medium(self._medium)
        if self._flowed and any(getattr(fig.pal, k) != getattr(self.pal, k) for k in ('font', 'tick_size', 'spacing')):
            # A page as large as its schematic needs is so in the other palette's type
            fig._base = fig.width, fig.height = [720.0 if free else v for free, v in zip(self._flowed, self._base)]
            fig._base = fig.width, fig.height = [u if free else v for free, u, v in zip(self._flowed, fig._flow_page(
                *self._flowed), self._base)]
            fig._rescale(*(u / v for u, v in zip(fig._base, self._base)))
        return fig if fig.pal.name == self.pal.name else fig._restepped()

    def _rescale(self, sx, sy):
        """What is placed in millimeters, axes, legends, and the page's texts, moved along as its page changes size,
        across and down, as what is placed in fractions moves by itself."""
        if max(abs(sx - 1.0), abs(sy - 1.0)) < 1e-9:
            return
        for ax in self.axes:
            if ax._fixed is not None and ax._fixed[4] == 'mm':
                x, y, w, h, unit = ax._fixed
                ax._fixed = (x * sx, y * sy, w * sx, h * sy, unit)
        self._texts = [{**t, 'x': t['x'] * sx, 'y': t['y'] * sy, **({'width': t['width'] * sx} if t.get('width') else
                                                                     {})} if t['unit'] == 'mm' else t
                       for t in self._texts]
        for i in _stretched(self._calls, sx, sy):
            # The axes take what the log now says of their legend
            ax, _, args, kwargs = self._calls[i]
            if ax._legend_call == i:
                given = inspect.signature(Axes.legend).bind_partial(ax, *args, **kwargs).arguments
                ax._legend_opts, ax._legend_asked = given.get('loc', 'direct'), {**ax._legend_asked,
                                                                                'width': given.get('width')}
        if self._made and self._made[0] == 'compose':
            # A panel's own page keeps its size, which its legends go back to when it is drawn by itself
            self._made = (*self._made[:3], [{**p, 'scale': [u * v for u, v in zip(p.get('scale', (1.0, 1.0)), (
                sx, sy))]} for p in self._made[3]], *self._made[4:])

    def _type_range(self):
        """The largest and smallest type the page sets, in its own points, where a medium names them, else None."""
        found = self._medium
        return tuple(v / self._zoom if found and v else None for v in ((found.max_type, found.min_type) if found else
                                                                       (0.0, 0.0)))

    def for_medium(self, medium, height = None, unit = 'mm'):
        """The figure for where it is seen: a journal's column, a slide, a poster, or a phone, by name (see vc.media) or
        as a Medium. It is laid out anew at the width where its tick labels, printed at the medium's width, take the
        medium's type size, and printed at that width, so everything keeps the palette's proportions and every label
        fits as it does at that width: turned, thinned, wrapped, or with the page grown, as the layout decides. Its
        height keeps the figure's proportions, up to the tallest the medium takes, or is `height` in `unit` ('mm' or
        'in'). Its page holds that width, growing only taller, as far as the medium allows, for labels that need the
        room. Type the figure sets itself stays within the medium's range: a larger line, such as an axis name, is set
        at the largest the medium takes, and a smaller one, such as a color bar's tick or a subscript, at the smallest;
        lines drawn thinner than the medium takes are drawn at its thinnest, and the texture under density bands takes
        the medium's resolution. Drawings in labels, such as SNFG glycans, keep their own proportions. Every format
        prints the figure at the medium's size, and check() tells whether it meets the medium."""
        found = _as_medium(medium)
        # In the palette it was drawn in, also while dark mode is on
        with _light():
            fig = self.in_palette(_asked(self.pal))
        zoom = found.type / fig.pal.tick_size
        w = found.width * UNITS['mm'] / zoom
        # Its proportions are those it had before any medium, or that a height gave it, so that a slide tried first
        # leaves a journal's column as tall as it would be
        shape = self._shaped or self._base
        if height is None and found == self._medium and abs(w - self._base[0]) < 1e-6:
            w, h = self._base
        elif height is None:
            h = self._base[1] * w / self._base[0] if found == self._medium else shape[1] * w / shape[0]
            # A figure already for this medium keeps the height it was given, whatever that is
            h = min(h, found.height * UNITS['mm'] / zoom) if found.height and found != self._medium else h
        else:
            h = height * UNITS[_unit(unit, ('in', 'mm'))] / zoom
            shape = w, h
        fig.width, fig.height, fig._held, fig._zoom, fig._medium = w, h, 'width', zoom, found
        fig._base, fig._shaped, fig._flowed = (w, h), shape, None
        if height is None and found != self._medium and fig._cramped():
            # A schematic alone on its page makes it as tall as its type needs
            h = fig._flow_page(False, True)[1]
            h = min(h, found.height * UNITS['mm'] / zoom) if found.height else h
            fig.height, fig._base = h, (w, h)
        elif height is None and found != self._medium:
            # An axis of numbers needs a second one to be read, for which the page grows by up to half
            most = min(1.5 * h, found.height * UNITS['mm'] / zoom if found.height else math.inf)
            for tall in (h, 1.25 * h, most):
                fig.height, fig._base = tall, (w, tall)
                if tall > most or not fig._single():
                    break
            tall = h if tall > most or fig._single() else tall
            h, fig.height, fig._base = tall, tall, (w, tall)
        fig._rescale(w / self._base[0], h / self._base[1])
        return fig._restepped()

    def _single(self):
        """Whether an axis of y on the page has room for no more than one of its numbers."""
        self._layout()
        return any(len(ax.yticks) == 1 and ax._yticks is None and ax.ylabels and ax._numbers['y'] and
                   ax.ylim[0] != ax.ylim[1] for ax in self.axes if ax._cell)

    def _cramped(self):
        """Whether this is a schematic alone on a page that holds it only with type below what its medium takes."""
        drawn = next((ax for ax in self.axes if any(a['kind'] == 'steps' for a in ax.artists)), None)
        return bool(drawn and self._grid and self._grid[:2] == (1, 1) and (
            drawn._flow_scaled() * 0.84 * self.pal.tick_size * self._zoom < self._medium.min_type))

    def _restepped(self):
        """This figure, or where schematics are drawn larger or smaller on it than the plots in their steps were made
        for, the same figure with those plots as large as its schematics are."""
        plots = [ax for ax in self.axes if ax._inset and ax._inset[2:] and not ax._inset[4]]
        scales = [ax._inset[0]._flow_scaled() for ax in plots]
        if scales == [ax._inset[3] for ax in plots]:
            return self
        for ax, k in zip(plots, scales):
            ax._inset = (*ax._inset[:3], k, False)
        with _light():
            return self.in_palette(_asked(self.pal))

    def _flow_page(self, *free):
        """The (width, height) in points that a page with a schematic alone on it takes, where `free` says which of the
        two is open, and the page's own is the widest it may get where both are."""
        ax = self.axes[0]
        ax._free = free
        self._layout()
        with text.family(self.pal.font, *self._type_range()):
            need = ax._flow_plan(next(a['flow'] for a in ax.artists if a['kind'] == 'steps'))['need']
        ax._free = (False, False)
        return [min(float(v + whole - room + 1.0), whole if i == 0 else math.inf) for i, (v, whole, room) in enumerate(
            zip(need, (self.width, self.height), ax.rect[2:]))]

    def build(self, how = 'series'):
        """The figure revealed in steps, as figures of one page each: vc.deck(fig.build()) makes a slide of each, which
        Morph carries into the next, vc.animate plays them, and save('talk.svg', build = ...) steps through them at a
        click or an arrow key. how = 'series' starts from the axes alone and adds a series at a time, in the order the
        legends name them, each with its legend entry and its direct label, all panels' series of one name at once,
        while what no legend names, such as a threshold line or an annotation, is there from the start; 'calls' adds
        what the plot calls drew, in their order, a run of calls of one kind on one axes at a time, such as a volcano's
        annotations; and a list steps through highlights, each keys as Axes.highlight takes them, or None for the whole
        figure, as ['Tumor', ['C3', 'T3'], None]. Every step lays out the whole figure, so that axes, ticks, and
        legends hold still while the data come in."""
        pal = _asked(self.pal)
        if not isinstance(how, str):
            states = []
            for keys in how:
                with _light():
                    fig = self.in_palette(pal)
                for ax in fig.axes:
                    # A plot in a schematic's step follows its step
                    if not (ax._inset and ax._inset[2:]):
                        ax.highlight(keys)
                states.append(fig)
            return states
        if how not in ('series', 'calls'):
            raise ValueError(f"how is 'series', 'calls', or a list of highlights, got {how!r}")
        # Each artist's step, by its axes and order
        steps = {}
        if how == 'series':
            labels = {}
            for i, ax in enumerate(self.axes):
                for e, found in sorted(ax._members.items()):
                    for a in found or ():
                        steps[i, a['order']] = labels.setdefault(ax.legend_items[e][0], len(labels))
        else:
            drew = {a['call'] for ax in self.axes for a in ax.artists if 'call' in a}
            runs, last = {}, None
            for k, (ax, method, _, _) in enumerate(self._calls):
                if k in drew:
                    runs[k] = runs[last] if last is not None and self._calls[last][:2] == (ax, method) else (
                        max(runs.values(), default = -1) + 1)
                    last = k
            for i, ax in enumerate(self.axes):
                for a in ax.artists:
                    if a.get('call') in runs:
                        steps[i, a['order']] = runs[a['call']]
        order = sorted(set(steps.values()))
        states = []
        for k in range(len(order) + 1):
            with _light():
                fig = self.in_palette(pal)
            for i, ax in enumerate(fig.axes):
                ax._veil = frozenset(o for (j, o), s in steps.items() if j == i and s not in order[:k])
            states.append(fig)
        return states

    @property
    def alt_text(self):
        """What the figure shows, in words, for readers who cannot see it, as publishers ask for: by default it says it
        of itself, from what it draws, panel by panel: the kinds of marks and how many, what each axis shows over which
        range or categories, a heatmap's rows and columns, the series, reference lines, labels, and highlights. Set
        `fig.alt_text = '...'` for words of your own, which the figure's source keeps, or None to go back. Every file
        carries it: a PDF as a tagged PDF whose figure has it as its /Alt, an SVG as its desc, which screen readers
        announce, a PNG as its Description, a TIFF as its ImageDescription, and a slide as the figure's alt text."""
        if not self._alt:
            self._layout()
        return self._told()

    def _told(self):
        """The alt text, from the page as laid out now."""
        if self._alt:
            return text.clean(self._alt)
        # A composed page's panels by their letters, each named once, before its first axes
        letters = {id(a): t['s'] for t in self._texts if t.get('panel') and t.get('s') for a in t['panel']}
        heads = {t['s']: ', '.join(filter(None, (_plain(t['title']), _plain(t.get('subtitle', ''))))).rstrip('.')
                 for t in self._texts if t.get('under')}
        # What a composed panel's own figure had been told to say, by its first axes, and None for its others
        own, at = {}, 0
        for panel in self._made[3] if self._made and self._made[0] == 'compose' else ():
            axes, at = self.axes[at:at + panel['axes']], at + panel['axes']
            if panel['alt']:
                own.update({id(ax): (panel['alt'], axes) if ax is axes[0] else None for ax in axes})
        said = [_plain(v) for v in (self._title, self._subtitle) if v]
        said = [', '.join(said)] if said else []
        named = set()
        # A clustermap's trees belong to its heatmap, and a highlight every panel shares is said once, at the end
        trees = any(a['kind'] == 'dendro' for ax in self.axes for a in ax.artists)
        lit = {frozenset(ax._lit()) for ax in self.axes if ax._describe(trees, False)}
        shared = len(lit) == 1 and next(iter(lit))
        # An inset is told right after the axes it lies on
        for ax in [b for a in self.axes if not a._inset for b in (a, *(v for v in self.axes if v._inset and
                                                                       v._inset[0] is a))]:
            if id(ax) in own:
                if own[id(ax)]:
                    found, axes = own[id(ax)]
                    chars = list(dict.fromkeys(letters[id(a)] for a in axes if id(a) in letters))
                    said.append((('Panel %s. ' if len(chars) == 1 else 'Panels %s. ') % _listed(chars) if chars else '')
                                + found)
                continue
            found = ax._describe(trees, not shared)
            if ax._inset and ax._inset[1]:
                found = 'An inset enlarges ' + ' and '.join('%s from %s to %s' % (u, *ax._ends(u)) for u in 'xy' if
                                                            u == 'x' or ax._ylim) + ('. ' + found if found else '')
            if not found:
                continue
            if ax._inset and not ax._inset[1]:
                found = f'{_plain(ax._inset[2]) if ax._inset[2:] else "Inset"}: {found}'
            letter = letters.get(id(ax))
            if letter and letter not in named:
                named.add(letter)
                found = 'Panel %s. %s' % (', '.join(filter(None, (letter, heads.get(letter)))), found)
            said.append(found)
        if _listed(shared):
            said.append('Highlighted: ' + _listed(sorted(shared, key = str)))
        return text.clean(' '.join(v if v.endswith('.') else v + '.' for v in said)) or 'Figure.'

    @alt_text.setter
    def alt_text(self, value):
        self._alt = value or None

    @property
    def pictures(self):
        """The pictures that the figure shows and viscose did not draw, panel by panel, each with the name and the
        checksum of its file, its whole size, the crop shown, and the levels its shades were drawn between: what a
        journal asks about a blot or a micrograph, which vc.open(file).pictures reads back from a saved figure."""
        return [a['pic'] for ax in self.axes for a in ax.artists if a['kind'] == 'picture']

    def widget(self):
        """The figure as a Jupyter widget (pip install 'viscose[widget]', which brings anywidget): its interactive SVG
        (see to_svg), where a drag selects a box of points, cells, bars, or boxes, and with Shift held a lasso, and the
        names of what it selects are the widget's `selected`, a list that Python can read or observe, as a volcano's
        selected glycans for motif enrichment: w = fig.widget(); w.observe(lambda c: print(c['new']), 'selected'). The
        wheel over an axes zooms it around the pointer, which Python draws anew, in draft while the wheel turns and in
        full once it rests, and a double click goes back. The widget draws its own copy of the figure, which zooming
        changes and which is `w.figure`, as a file saved from it shows the view as zoomed."""
        try:
            import anywidget
            import traitlets
        except ImportError:
            raise ImportError("fig.widget() needs anywidget: pip install 'viscose[widget]'") from None
        with _light():
            fig = self.in_palette(_asked(self.pal))
        base, home = len(fig._calls), [(tuple(ax.get_xlim()), tuple(ax.get_ylim())) for ax in fig.axes]
        class Widget(anywidget.AnyWidget):
            _esm = WIDGET_ESM
            svg = traitlets.Unicode().tag(sync = True)
            height = traitlets.Float().tag(sync = True)
            axes = traitlets.List().tag(sync = True)
            view = traitlets.Dict().tag(sync = True)
            selected = traitlets.List().tag(sync = True)
        w = Widget()
        w.figure = fig
        def draw(draft = False):
            fig._draft = draft
            try:
                svg = fig.to_svg(interactive = True)
            finally:
                fig._draft = False
            # Each axes' plot area in page points and its limits in its own scale, which the wheel zooms in; polar axes
            # have none to zoom, as they show a whole turn
            w.axes = [dict(rect = [] if ax._polar else [float(v) for v in ax.rect],
                           x = [float(v) for v in ax._xwarp[0](np.asarray(ax.xlim, float))],
                           y = [float(v) for v in ax._ywarp[0](np.asarray(ax.ylim, float))]) for ax in fig.axes]
            w.height, w.svg = fig.height, svg
        def zoom(change):
            v = change['new']
            # One view at a time in the figure's calls, so that a file saved from it records only the last
            del fig._calls[base:]
            for ax, (x, y) in zip(fig.axes, home):
                if v.get('reset') or ax is not fig.axes[v['i']]:
                    ax.set_xlim(*x)
                    ax.set_ylim(*y)
            if not v.get('reset'):
                ax = fig.axes[v['i']]
                ax.set_xlim(*(float(u) for u in ax._xwarp[1](np.asarray(v['x'], float))))
                ax.set_ylim(*(float(u) for u in ax._ywarp[1](np.asarray(v['y'], float))))
            draw(v.get('draft', False))
        w.observe(zoom, 'view')
        draw()
        return w

    def check(self, medium = None):
        """Whether the figure meets where it is seen, as a journal's production checks it: its type against the
        smallest and largest the medium takes (panel letters apart, as journals set them larger), its lines against
        the thinnest, its images against the medium's resolution, its plots against the room that their labels leave
        them, its height against the tallest it may be, and for a medium in CMYK, the colors its press cannot print as
        they are. A figure made for a medium (see for_medium) is checked as it is, and any other as it would be laid out
        for `medium`. Gives what falls short, one sentence per kind of thing, smallest first; an empty list means the
        figure meets the medium."""
        if medium is None and self._medium is None:
            raise ValueError("check needs a medium, such as 'nature-1' (see vc.media), or a figure from for_medium")
        found = self._medium if medium is None else _as_medium(medium)
        fig = self if medium is None or found == self._medium else self.for_medium(found)
        ops, z, page = fig._shapes(), fig._zoom, fig.pal.color('paper')
        scale = lambda m: math.sqrt(abs(m[0] * m[3] - m[1] * m[2])) * z
        # What a text or a line belongs to, by the name its shape takes in PowerPoint
        roles = (('x label', 'x tick labels'), ('y label', 'y tick labels'), ('legend', 'the legend'),
                 ('color bar', 'the color bar'), ('x name', 'the x axis name'), ('y name', 'the y axis name'),
                 ('title', 'titles'), ('subtitle', 'subtitles'), ('panel', 'panel letters'), ('spine', 'axis lines'),
                 ('tick', 'ticks'), ('grid', 'grid lines'))
        role = lambda op, other: ('drawings in labels' if op.get('glyph') else next(
            (said for key, said in roles if (op.get('name') or '').startswith(key)), other))
        small, big, thin, coarse, short_of = {}, {}, {}, {}, {}
        for op in ops:
            if op['kind'] == 'text':
                size = op['size'] * scale(op['ctm'])
                said = op['line'][3] if op.get('line') else op['text']
                key = f"text in {op['picture']}" if op.get('picture') else role(op, 'text in the plots')
                if size < found.min_type - 1e-6 and size < small.get(key, (math.inf, ))[0]:
                    small[key] = (size, op.get('glyph') or said)
                # Panel letters stand apart from the type limit, as journals set them larger
                if (found.max_type and size > found.max_type + 1e-6 and key != 'panel letters' and
                        size > big.get(key, (0.0, ))[0]):
                    big[key] = (size, said)
            elif op['kind'] == 'path' and op['stroke'] and op['stroke_alpha'] > 0 and (
                    tuple(op['stroke_rgb']) != page):
                width = op['line_width'] * scale(op['ctm'])
                key = f"lines in {op['picture']}" if op.get('picture') else role(
                    op, 'leaders and hairlines' if op.get('scope', ('', ''))[1] == 'text' else 'lines of marks')
                if width < found.min_line - 1e-6 and width < thin.get(key, (math.inf, ))[0]:
                    thin[key] = (width, op.get('glyph'))
            elif op['kind'] == 'image' and (op.get('grain') or op.get('raster') or op.get('picture')):
                dpi = op['w'] / (math.hypot(op['ctm'][0], op['ctm'][1]) * z / 72.0)
                key = op.get('picture') or ('the texture under density bands' if op.get('grain') else
                                            'points drawn as an image')
                if dpi < found.dpi - 0.5 and op.get('picture'):
                    # A picture has the pixels it has, so what it can do is print smaller. The part that an inset
                    # enlarges has fewer than the picture around it
                    short_of[f"{op['w']} x {op['h']} pixels of {key}"] = (dpi, op['w'] / found.dpi * 25.4)
                elif dpi < found.dpi - 0.5:
                    coarse[key] = min(dpi, coarse.get(key, math.inf))
        short = [(size, f'Type under {found.min_type:g} pt: {key} at {size:.1f} pt, such as {said!r}')
                 for key, (size, said) in small.items()]
        short += [(-size, f'Type over {found.max_type:g} pt: {key} at {size:.1f} pt, such as {said!r}')
                  for key, (size, said) in big.items()]
        short += [(width, f'Lines under {found.min_line:g} pt: {key} at {width:.2f} pt' + (
            f', such as {said!r}' if said else '')) for key, (width, said) in thin.items()]
        short += [(dpi, f'Images under {found.dpi:g} dpi: {key} at {dpi:.0f} dpi') for key, dpi in coarse.items()]
        short += [(dpi, f'Pictures under {found.dpi:g} dpi: {key} at {dpi:.0f} dpi, enough for a width of '
                        f'{width:.0f} mm') for key, (dpi, width) in short_of.items()]
        for i, ax in enumerate(fig.axes):
            # What its labels, titles, and keys leave of its cell
            w, h = ax.rect[2:]
            if not ax._inset and min(w, h) <= 10.0 and not any(a['kind'] == 'dendro' for a in ax.artists):
                where = importlib.import_module('.revision', __package__)._where(fig, i)[:-2]
                short.append((0.0, f'No room for the plot{where and " in " + where}: its labels leave '
                                   f'{w * z / UNITS["mm"]:.0f} x {h * z / UNITS["mm"]:.0f} mm'))
        tall = fig.height * z / UNITS['mm']
        if found.height and tall > found.height + 0.05:
            short.append((0.0, f'Height {tall:.0f} mm, over the {found.height:g} mm that {found.name} takes'))
        if found.cmyk:
            # Each color the page shows once, as printed on the default press against the screen
            shown = {tuple(op[k]) for op in ops for k, on in (('fill_rgb', 'fill'), ('stroke_rgb', 'stroke'))
                     if op.get(on) and op.get(k) is not None and not op.get('glyph')}
            shown = np.array(sorted(shown))
            far = delta_e(cielab(shown), cielab(_press(True).printed(shown))) if len(shown) else np.zeros(0)
            off = [(d, _css(c)) for d, c in sorted(zip(far, shown), key = lambda p: -p[0]) if d > 2.0]
            if off:
                short.append((0.0, f'Colors that print over 2 CIEDE2000 from the screen in CMYK: {len(off)}, the '
                                   f'farthest {off[0][1]} at {off[0][0]:.1f}'))
        return [said for _, said in sorted(short, key = lambda p: p[0])]

    def _replay(self, fig, place = None):
        """This figure's axes made again on `fig`, in its palette, by running the plot calls that made them, each in
        the grid cell and span that `place` gives for the axes it copies (by default the same); gives the new axes by
        the id of those they copy, and the function that turns a color taken from this palette into the other's."""
        twins, cats = {id(ax): Axes(fig, fig.pal) for ax in self.axes}, {}
        for ax in self.axes:
            twin = twins[id(ax)]
            twin._cell, twin._span = place(ax) if place and ax._cell else (ax._cell, ax._span)
            twin._fixed, twin._outer, twin._veil = ax._fixed, dict(ax._outer), ax._veil
            twin._share = {axis: [twins[id(other)] for other in group] for axis, group in ax._share.items()}
            # Categories shared as the axes share them, to fill again as the calls run
            twin._cats = {axis: cats.setdefault(id(found), {}) for axis, found in ax._cats.items()}
            twin._align = {axis: twins[id(other)] for axis, other in ax._align.items()}
            if ax._inset:
                twin._set_in(twins[id(ax._inset[0])], *ax._inset[1:])
            fig.axes.append(twin)
        swap = lambda v: (twins[id(v)] if isinstance(v, Axes) else [swap(u) for u in v] if type(v) is list and v and
                          isinstance(v[0], Axes) else v)
        # A color the caller took from this palette, such as fig.pal.groups(3, 2), is that shade of the other one, as
        # it would have been had the figure been drawn there; the page's color stays, as white text means white
        was = _asked(self.pal)
        own = {was.color(n): n for n in ('ink', 'muted', 'faint', *(h + str(i) for h in 'ba' for i in range(4)))}
        def shade(v):
            if not (isinstance(v, str) and v.startswith('#') or isinstance(v, tuple) and len(v) in (3, 4)):
                return v
            try:
                return own.get(was.color(v), v)
            except (ValueError, TypeError):
                return v
        def tinted(k, v):
            if k == 'edge' and isinstance(v, tuple) and len(v) == 2:
                return shade(v[0]), v[1]
            if k in ('color', 'colors'):
                return ({u: shade(w) for u, w in v.items()} if isinstance(v, dict) else [shade(w) for w in v]
                        if isinstance(v, list) else shade(v))
            if k in ('emphasis', 'entries') and isinstance(v, dict):
                # A legend's entry can be a color with its marker or dash
                return {u: (shade(w[0]), w[1]) if isinstance(w, (tuple, list)) and len(w) == 2 else shade(w)
                        for u, w in v.items()}
            return swap(v)
        # Arguments given by position go by their names too, as a color can
        params = {name: list(inspect.signature(getattr(Axes, name)).parameters)[1:] for name in
                  {name for _, name, args, _ in self._calls if args}}
        for ax, name, args, kwargs in self._calls:
            getattr(twins[id(ax)], name)(*(tinted(k, v) for k, v in itertools.zip_longest(params[name][:len(args)],
                                                                                          args)) if args else (),
                                         **{k: tinted(k, v) for k, v in kwargs.items()})
        return twins, shade

    def _source(self, held = ()):
        """The calls and data that drew the figure, as JSON followed by the bytes of large arrays, and all of that
        deflated: what in_palette copies, with each Axes as its place in `axes` and the palette by name where it is a
        shipped one or its dark version, else by its settings. A picture whose key is among `held` is in the file
        already, and only named. Raises TypeError for an argument it cannot write."""
        ctx = {'axes': {id(ax): i for i, ax in enumerate(self.axes)}, 'arrays': [], 'seen': {}, 'tail': [],
               'held': held}
        enc = lambda v: _encode(v, ctx)
        calls = []
        for ax, name, args, kwargs in self._calls:
            # A table in long form keeps only the columns the call names, as a DataFrame may hold many more
            data, named = _named_columns(name, args, kwargs)
            if named:
                data = data[named]
                args, kwargs = (args, {**kwargs, 'data': data}) if 'data' in kwargs else ((data, *args[1:]), kwargs)
            calls.append([ctx['axes'][id(ax)], name, enc(list(args)), enc(kwargs)])
        # The palette as asked for, before Figure._legible fixed its text colors, which it does again on reopening
        pal = _asked(self.pal)
        base = SHIPPED.get(pal.name[:-5]) if pal.name.endswith('-dark') else None
        # A dark version on its own page, whose other shades follow from that page's exact color, or on one given
        paper = next((p for p in (None, pal.paper) if base and base.dark(p) == pal), False)
        palette = (pal.name if SHIPPED.get(pal.name) == pal else {'dark': base.name, 'paper': paper} if paper is not
                   False else {'settings': {f.name: enc(getattr(pal, f.name)) for f in fields(Palette) if f.init}})
        axes = [{'cell': enc(ax._cell), 'span': enc(ax._span), 'fixed': enc(ax._fixed), 'outer': enc(ax._outer),
                 'share': {k: [ctx['axes'][id(other)] for other in group] for k, group in ax._share.items()},
                 'cats': {k: next(i for i, other in enumerate(self.axes) if other._cats.get(k) is found)
                          for k, found in ax._cats.items()},
                 'align': {k: ctx['axes'][id(other)] for k, other in ax._align.items()},
                 # What a build-up's step has yet to reveal
                 **({'veil': sorted(ax._veil)} if ax._veil else {}),
                 **({'inset': [ctx['axes'][id(ax._inset[0])], *ax._inset[1:]]} if ax._inset else {})} for ax in
                self.axes]
        head = {'viscose': getattr(sys.modules.get('viscose'), '__version__', None), 'format': SOURCE_FORMAT,
                'about': SOURCE_ABOUT, 'palette': palette,
                'figure': {'size': enc(self._base), 'title': self._title, 'subtitle': self._subtitle,
                           'grid': enc(self._grid), 'held': self._held, 'texts': enc(self._texts),
                           'legible': bool(self.legible)},
                'axes': axes, 'calls': calls}
        if self._panels:
            head['figure']['panels'] = True
        if self._alt:
            head['figure']['alt'] = self._alt
        if self._made:
            # A maker that took a function stays out, as a file holds functions only by name and has to open without one
            made = self._made if self._made[0] != 'compose' else (*self._made[:3], [
                {k: v for k, v in p.items() if k != 'maker' or not _calls_back(v)} for p in self._made[3]],
                *self._made[4:])
            head['figure']['made'] = enc(made)
        if self._maker and not _calls_back(self._maker):
            head['figure']['maker'] = enc(self._maker)
        if self._edits:
            head['figure']['edits'] = enc(self._edits)
        if self._medium:
            head['figure']['medium'] = [{f.name: getattr(self._medium, f.name) for f in fields(Medium)}, self._zoom]
        head['figure'].update({k: enc(v) for k, v in (('shaped', self._shaped), ('flowed', self._flowed)) if v})
        if hasattr(self, 'row_order'):
            head['figure']['order'] = enc([list(map(int, self.row_order)), list(map(int, self.col_order))])
        head['arrays'] = ctx['arrays']
        # JSON escapes every line break inside it, so the first one ends it
        raw = json.dumps(head, ensure_ascii = False, allow_nan = False, separators = (',', ':')).encode()
        raw += b'\n' + b''.join(ctx['tail']) if ctx['tail'] else b''
        # Level 1 packs a megabyte of floats 1% less tightly in half the time, and level 9 gains nothing over 6
        return raw, zlib.compress(raw, 6 if len(raw) < 1 << 20 else 1)

    def to_code(self, path = None):
        """The Python that draws this figure again: its data first, then the calls that made it, so that running the
        script gives the same figure, byte for byte in every format, which ends in `fig`. Any figure gives it, one that
        vc.open brings back from a file too, so a figure that glycowork or another library drew, or any file viscose
        saved, becomes a script of one's own to change. Colors stay the palette's shade names, such as 'a3', so that the
        script draws in any palette, a clustermap comes back as vc.clustermap of its data, and a composed figure as
        vc.compose of its panels, each drawn by a function of its own. With `path`, the script is also written there,
        and arrays of more than 10,000 numbers go into an .npz of the same name beside it, which the script loads;
        without, every array is written into the script. A function a call took is imported from its module, or
        written out where it is a lambda or a function of its own. Returns the script."""
        if any(ax._veil for ax in self.axes):
            raise ValueError('to_code writes a whole figure, and this is a step of a build-up: write the figure it '
                             'reveals, whose build() gives the steps')
        path = None if path is None else Path(path)
        used, hoisted, data, stored, defs, imports, functions = set(CODE_RESERVED), {}, [], {}, [], [], {}
        # Of each table only the columns that the calls name, but all where one of them draws each
        tables, named = {}, {}
        for _, name, args, kwargs in self._calls:
            table, own = _named_columns(name, args, kwargs)
            if table is not None:
                named.setdefault(id(table), (table, []))[1].append(own)
        for key, (table, sets) in named.items():
            if all(sets) and table.columns.is_unique:
                tables[key] = table[[k for k in table.columns if any(k in own for own in sets)]]
        names, panels, taken = {}, [], set()
        def fresh(hint):
            base = re.sub(r'\W+', '_', str(hint)).strip('_').lower() or 'v'
            base = 'v_' + base if base[0].isdigit() or keyword.iskeyword(base) else base
            name, k = base, 1
            while name in used:
                k += 1
                name = f'{base}_{k}'
            used.add(name)
            return name
        def pack(head, items, close, col):
            # On one line where it fits, else items filled into lines up to CODE_WIDTH under the first, and an item of
            # several lines on lines of its own
            one = head + ', '.join(items) + close
            if '\n' not in one and col + len(one) <= CODE_WIDTH:
                return one
            pad, lines, alone = ' ' * (col + len(head)), [head], False
            for k, item in enumerate(items):
                item += ',' if k + 1 < len(items) else close
                start = col if len(lines) == 1 else 0
                empty = lines[-1] in (head, pad)
                if not empty and (alone or '\n' in item or start + len(lines[-1]) + 1 + len(item) > CODE_WIDTH):
                    lines.append(pad)
                    empty = True
                lines[-1] += item if empty else ' ' + item
                alone = '\n' in item
                if alone:
                    lines[-1:] = lines[-1].split('\n')
            return '\n'.join(lines)
        def exact(target, forward, guess):
            # The shortest number near guess that forward takes to target exactly, as the call computes it
            near = [guess]
            for way in (np.inf, -np.inf):
                x = guess
                for _ in range(4):
                    x = float(np.nextafter(x, way))
                    near.append(x)
            for x in [round(guess, d) for d in range(16)] + near:
                if forward(x) == target:
                    return repr(int(x)) if float(x).is_integer() and abs(x) < 1e15 else repr(float(x))
            return repr(float(guess))
        def size(base, units):
            # Each size as written, its unit, and the page in points that the call computes from it, which can miss
            # base by a bit where no number in the unit reaches it exactly
            found = []
            for unit in units:
                k = UNITS[unit]
                said = [exact(v, lambda x: x * k, v / k) for v in base]
                found.append((f'({said[0]}, {said[1]})', unit, (float(said[0]) * k, float(said[1]) * k)))
            return min(found, key = lambda v: (v[2] != tuple(base), len(v[0])))
        def function(f):
            if id(f) in functions:
                return functions[id(f)]
            module = getattr(f, '__module__', None)
            qual = getattr(f, '__qualname__', getattr(f, '__name__', ''))
            found = qual if module == 'builtins' and getattr(builtins, qual, None) is f else None
            if found is None and module and module != '__main__' and '<' not in qual:
                try:
                    obj = importlib.import_module(module)
                    for part in qual.split('.'):
                        obj = getattr(obj, part)
                except (ImportError, AttributeError):
                    obj = None
                if obj is f:
                    top = qual.split('.')[0]
                    alias = fresh(top)
                    imports.append(f'from {module} import {top}' + ('' if alias == top else f' as {alias}'))
                    found = alias + qual[len(top):]
            code = getattr(f, '__code__', None)
            if found is None and code is not None and not code.co_freevars:
                # Found in the syntax of its file: a lambda as the innermost one around the columns its code was
                # compiled from, as a line can hold several, and a function by its name and line
                try:
                    source = ''.join(inspect.findsource(f)[0])
                    tree = ast.parse(source)
                except (OSError, TypeError, SyntaxError):
                    tree = None
                # What the code's instructions were compiled from, leaving out the empty span its start takes
                spots = [(a, c, b, d) for a, b, c, d in code.co_positions() if None not in (a, b, c, d) and
                         (a, c) < (b, d)]
                if tree is not None and f.__name__ == '<lambda>' and spots:
                    lo, hi = min(v[:2] for v in spots), max(v[2:] for v in spots)
                    around = [n for n in ast.walk(tree) if isinstance(n, ast.Lambda) and (n.lineno, n.col_offset) <= lo
                              and hi <= (n.end_lineno, n.end_col_offset)]
                    if around:
                        found = ast.get_source_segment(source, max(around, key = lambda n: (n.lineno, n.col_offset)))
                for node in ast.walk(tree) if tree is not None and f.__name__ != '<lambda>' else ():
                    if isinstance(node, ast.FunctionDef) and node.name == f.__name__ and not node.decorator_list and (
                            node.lineno == code.co_firstlineno and f.__name__ not in used):
                        used.add(f.__name__)
                        defs.append(textwrap.dedent(ast.get_source_segment(source, node, padded = True)))
                        found = f.__name__
                        break
                # The names of its module it uses, under those names: modules imported, but for numpy, pandas, and
                # viscose, which the script brings, functions written as functions are, and values as data
                if found is not None:
                    functions[id(f)] = found
                for name in code.co_names if found is not None else ():
                    if name not in f.__globals__ or name in ('np', 'pd', 'vc') or name in taken:
                        continue
                    held, own = f.__globals__[name], name in used
                    taken.add(name)
                    if inspect.ismodule(held):
                        said = f'import {held.__name__}' + ('' if held.__name__ == name else f' as {name}')
                        if said not in imports:
                            imports.append(said)
                    else:
                        said = function(held) if callable(held) and not isinstance(held, type) else lit(
                            held, len(name) + 3, name)
                        if said == name:
                            continue
                        if own:
                            raise TypeError(f'to_code cannot write {qual}: it uses {name}, which the script names '
                                            'other data; rename one of them')
                        data.append(f'{name} = {said}')
                    used.add(name)
            if found is None:
                raise TypeError(f'to_code cannot write the function {module}.{qual}: define it in a module, or as a '
                                'lambda or a function of its own that uses no names of the function around it')
            functions[id(f)] = found
            return found
        def palette(p):
            # By name only the palettes viscose ships, as another package's, though registered here, is not where the
            # script may run
            p = _asked(p)
            base = SHIPPED.get(p.name[:-5]) if p.name.endswith('-dark') else None
            if SHIPPED.get(p.name) == p or base is not None and base.dark() == p:
                return repr(p.name)
            if base is not None and base.dark(p.paper) == p:
                return f'vc.palettes[{base.name!r}].dark({p.paper!r})'
            return hoist('palette', lambda c: pack('vc.Palette(', [
                f'{f.name} = {lit(getattr(p, f.name), c + 14 + len(f.name), f.name)}' for f in fields(Palette)
                if f.init], ')', c))
        def hoist(hint, make):
            key = make(0)
            if key not in hoisted:
                name = hoisted[key] = fresh(hint)
                data.append(f'{name} = {make(len(name) + 3)}')
            return hoisted[key]
        def lit(v, col, hint = 'v'):
            if v is None or isinstance(v, (bool, np.bool_)):
                return repr(None if v is None else bool(v))
            if isinstance(v, str):
                # Text too long for its line goes on lines of its own, broken after its words
                said = repr(str(v))
                if col + len(said) <= CODE_WIDTH or ' ' not in v.strip():
                    return said
                pieces = ['']
                for word in re.findall(r'\S+\s*|\s+', str(v)):
                    if pieces[-1] and col + 1 + len(repr(pieces[-1] + word)) > CODE_WIDTH:
                        pieces.append('')
                    pieces[-1] += word
                return '(' + ('\n' + ' ' * (col + 1)).join(map(repr, pieces)) + ')'
            if isinstance(v, (datetime.timedelta, np.timedelta64)):
                v = np.timedelta64(v, 'us') if isinstance(v, datetime.timedelta) else v
                return f'np.timedelta64({int(v.astype(np.int64))}, {np.datetime_data(v.dtype)[0]!r})'
            if _binned(v):
                return repr(str(v))
            if isinstance(v, numbers.Integral):
                return repr(int(v))
            if isinstance(v, (numbers.Real, decimal.Decimal)):
                v = float(v)
                return repr(v) if math.isfinite(v) else 'np.nan' if v != v else 'np.inf' if v > 0 else '-np.inf'
            if isinstance(v, Axes):
                if id(v) not in names:
                    raise TypeError('to_code can write only the axes of the figure itself')
                return names[id(v)]
            if isinstance(v, Palette):
                return palette(v)
            # Dates and times as their own types write themselves, a pandas Timestamp with its time zone
            if isinstance(v, np.datetime64):
                # Its text says its unit, but for a missing one
                return (f"np.datetime64('NaT', {np.datetime_data(v.dtype)[0]!r})" if np.isnat(v) else
                        f'np.datetime64({str(np.datetime_as_string(v))!r})')
            if type(v).__name__ == 'NAType':
                return 'pd.NA'
            # A datetime's zone, whose repr names a module the script does not import, by its offset, as viscose draws
            # its wall-clock time
            if isinstance(v, datetime.date):
                return ('pd.NaT' if type(v).__name__ == 'NaTType' else 'pd.' + repr(v)
                        if type(v).__name__ == 'Timestamp' else f'datetime.datetime.fromisoformat({v.isoformat()!r})'
                        if getattr(v, 'tzinfo', None) is not None else repr(v))
            if isinstance(v, tuple):
                return pack('(', [lit(u, col + 1, hint) for u in v], ',)' if len(v) == 1 else ')', col)
            if isinstance(v, list):
                return pack('[', [lit(u, col + 1, hint) for u in v], ']', col)
            if isinstance(v, range):
                return repr(v)
            if isinstance(v, (set, frozenset)):
                items = [lit(u, col + 1, hint) for u in sorted(v, key = repr)]
                found = pack('{', items, '}', col) if items else 'set()'
                return f'frozenset({found})' if isinstance(v, frozenset) else found
            if isinstance(v, dict):
                keys = [lit(k, col + 1) for k in v]
                return pack('{', [f'{k}: {lit(u, col + 3 + len(k), hint)}' for k, u in zip(keys, v.values())], '}',
                            col)
            if (array := _pandas_array(v)) is not None:
                return lit(array, col, hint)
            kind = _pandas(v) or type(v).__name__
            if _pandas(v):
                # As the source writes and open reads them, so that the script's tables hold what the file's do
                plain = lambda index: type(index).__name__ == 'RangeIndex' and index.start == 0 and index.step == 1
                index = [] if kind in ('Index', 'RangeIndex', 'Categorical') or plain(v.index) else [
                    'index = ' + lit(v.index, col + 8, 'index')]
                if kind == 'DataFrame':
                    # Columns as their values, which a DataFrame takes by place, where Series would be aligned on the
                    # index, as the source sets the index after them
                    head = 'pd.DataFrame('
                    # By name, or by place where two columns share one, which is then set after them
                    found = {c if v.columns.is_unique else j: v.iloc[:, j] for j, c in enumerate(v.columns)}
                    kinds = {c: _nullable(s) for c, s in found.items() if _nullable(s)}
                    return pack(head, [lit({c: s.values if str(s.dtype) == 'category' else _pandas_array(s.array)
                                            for c, s in found.items()}, col + len(head), hint)] + index, ')', col) + (
                        '' if not kinds else f'.astype({lit(kinds, col)})') + (
                        '' if v.columns.is_unique else f'.set_axis({lit(list(v.columns), col)}, axis = 1)')
                if type(v).__name__ == 'MultiIndex':
                    head = 'pd.MultiIndex.from_tuples('
                    return pack(head, [lit(v.tolist(), col + len(head), hint), f'names = {lit(list(v.names), 0)}'], ')',
                                col)
                if kind in ('Index', 'RangeIndex'):
                    return pack('pd.Index(', [lit(np.asarray(v), col + 9, hint)] + (
                        [] if v.name is None else [f'name = {lit(v.name, 0)}']), ')', col)
                cat = v if kind == 'Categorical' else v.cat if str(v.dtype) == 'category' else None
                values = lit(np.asarray(v, dtype = object) if cat is not None else _pandas_array(v.array), col + 15,
                             hint)
                if cat is not None:
                    values = pack('pd.Categorical(', [values, 'categories = ' + lit(list(cat.categories), 0),
                                                      f'ordered = {bool(cat.ordered)}'], ')', col + 10)
                if kind == 'Categorical':
                    return values
                return pack('pd.Series(', [values] + index + ([] if v.name is None else [
                    f'name = {lit(v.name, 0)}']) + ([] if not _nullable(v) else [f'dtype = {_nullable(v)!r}']), ')',
                            col)
            if isinstance(v, np.ndarray):
                if v.dtype.kind not in 'biufOUSmM':
                    raise TypeError(f'to_code cannot write an array of {v.dtype}')
                if v.dtype.kind in 'biufmM' and v.size > SOURCE_JSON and path is not None:
                    key = (v.dtype.str, v.shape, v.tobytes())
                    if key not in stored:
                        # Named in the .npz apart from the script's own names, so the variable can take the same
                        base, k = re.sub(r'\W+', '_', str(hint)).strip('_') or 'v', 1
                        while any(name == (base if k == 1 else f'{base}_{k}') for name, _ in stored.values()):
                            k += 1
                        stored[key] = (base if k == 1 else f'{base}_{k}', v)
                    return f'arrays[{stored[key][0]!r}]'
                if v.size == 0:
                    return f'np.empty({v.shape!r}, dtype = {v.dtype.str!r})'
                values = v.tolist()
                if v.dtype.kind == 'M':
                    # As ISO text in the coarsest unit that holds every one exactly, such as '2024-03-01'
                    unit = next(u for u in ('D', 's', 'ms', 'us', 'ns', np.datetime_data(v.dtype)[0]) if np.array_equal(
                        v.astype(f'M8[{u}]').astype(v.dtype), v, equal_nan = True))
                    values = np.datetime_as_string(v.astype(f'M8[{unit}]')).tolist()
                elif v.dtype.kind == 'm':
                    values = v.view(np.int64).tolist()
                if v.dtype.kind == 'O':
                    if v.ndim != 1 or any(isinstance(u, (list, tuple, np.ndarray)) for u in values):
                        raise TypeError('to_code writes an array of objects only as one row of plain values')
                    dtype = ['dtype = object']
                else:
                    dtype = [] if np.array(values).dtype == v.dtype else [f'dtype = {v.dtype.str!r}']
                return pack('np.array(', [lit(values, col + 9, hint)] + dtype, ')', col)
            if _is_picture(v):
                said = [f'{f.name} = {lit(getattr(v, f.name), 0)}' for f in fields(v) if f.name not in ('pixels', 'svg')
                        and getattr(v, f.name) is not None]
                if v.svg is None:
                    return pack('vc.Picture(', [lit(v.pixels, col + 11, 'picture')] + said, ')', col)
                if path is None or len(v.svg) <= SOURCE_JSON:
                    return pack('vc.Picture(', ['svg = ' + lit(v.svg, col + 17)] + said, ')', col)
                # A long drawing lies beside the script, as bytes of UTF-8
                packed = lit(np.frombuffer(v.svg.encode('utf-8').ljust(SOURCE_JSON + 1), np.uint8), col, 'drawing')
                return pack('vc.Picture(', [f'svg = {packed}.tobytes().decode()'] + said, ')', col)
            if callable(v):
                return function(v)
            raise TypeError(f'to_code cannot write a {type(v).__module__}.{kind}')
        def arg(v, hint, col):
            # Data goes to the top as a variable named after what it is given as, once for all who take it
            table = isinstance(v, np.ndarray) or _pandas(v)
            if table or isinstance(v, (list, tuple, dict, set)) and not any(isinstance(u, Axes) for u in v):
                found = lit(v, col, hint)
                if table or len(found) > CODE_INLINE or '\n' in found:
                    return hoist(hint, lambda c: lit(v, c, hint))
                return found
            return lit(v, col, hint)
        def build(fig, prefix, col):
            pal, made, out, start, texts = palette(fig.pal), fig._made, [], 0, fig._texts
            asked, written, early = ('', ''), fig._base, []
            titled = lambda: pack('fig.suptitle(', [lit(v, col + 13) for v in (fig._title, fig._subtitle)[
                :1 + bool(fig._subtitle)]], ')', col)
            def called(ax, name, args, kwargs):
                pic = args[0] if args and _is_picture(args[0]) else None
                if pic and path is None and pic.file and (pic.svg is not None or pic.pixels.size > SOURCE_JSON):
                    # Code on its own reads the picture from its file, as it would take millions of numbers
                    args = (pic.file, )
                    kwargs = {**{k: getattr(pic, k) for k in ('crop', 'levels', 'pixel_size', 'page') if getattr(
                        pic, k) is not None and (k != 'crop' or pic.crop != (0, 0, *pic.size))}, **kwargs}
                head = f'{names[id(ax)]}.{name}('
                params = [p.name for p in inspect.signature(getattr(Axes, name)).parameters.values()
                          if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)][1:]
                parts = [arg(tables.get(id(v), v), 'data' if hasattr(v, 'columns') and not i else params[i] if
                             i < len(params) else 'v', col + len(head)) for i, v in enumerate(args)]
                parts += [f'{k} = {arg(tables.get(id(v), v), k, col + len(head) + len(k) + 3)}' for k, v in
                          kwargs.items()]
                return pack(head, parts, ')', col)
            if made and made[0] == 'clustermap':
                _, given, start, labels = made
                drawn = fig._calls[0][2][0]
                values = np.empty_like(drawn)
                values[np.ix_(fig.row_order, fig.col_order)] = drawn
                if labels is None:
                    table = arg(values, 'data', 0)
                else:
                    table = hoist('data', lambda c: pack('pd.DataFrame(', [
                        arg(values, 'values', 0), 'index = ' + lit(list(labels[0]), c + 21, 'rows'),
                        'columns = ' + lit(list(labels[1]), c + 23, 'columns')], ')', c))
                head = 'fig, ax = vc.clustermap('
                parts = [table] + [f'{k} = {arg(v, k, col + len(head) + len(k) + 3)}' for k, v in given.items()
                                   if k not in ('figsize', 'unit')]
                if fig._base != (576.0, 576.0):
                    text, unit, written = size(fig._base, (given.get('unit', 'in'), ))
                    if written != fig._base:
                        text, unit, written = size(fig._base, ('in', 'mm'))
                    parts += [f'figsize = {text}'] + ([f'unit = {unit!r}'] if unit != 'in' else [])
                out.append(pack(head, parts + [f'palette = {pal}'], ')', col))
                names.update({id(ax): 'ax' if i == 0 else f'fig.axes[{i}]' for i, ax in enumerate(fig.axes)})
                asked = (given.get('title', ''), given.get('subtitle', ''))
            elif made and made[0] == 'compose':
                _, given, start, found, (nrows, ncols), base, ntexts = made
                texts = fig._texts[ntexts:]
                mosaic, made_by = [[None] * ncols for _ in range(nrows)], []
                for k, (p, stub) in enumerate(zip(found, fig._panel_figures())):
                    letter = prefix + (chr(ord('a') + k) if k < 26 else str(k))
                    maker = fresh('panel_' + letter)
                    body = build(stub, letter + '_', 4)
                    panels.append(f'def {maker}():\n' + '\n'.join('    ' + line for line in body) + '\n    return fig')
                    made_by.append((fresh(letter), maker))
                    (r0, c0), (rs, cs) = p['cell'], p['span']
                    for r in range(r0, r0 + rs):
                        mosaic[r][c0:c0 + cs] = [made_by[-1][0]] * cs
                out.append(', '.join(v for v, _ in made_by) + ' = ' + ', '.join(f + '()' for _, f in made_by))
                head = 'fig = vc.compose('
                rows = [pack('[', [v or 'None' for v in row], ']', col + len(head) + 1) for row in mosaic]
                parts = [rows[0] if nrows == 1 else pack('[', rows, ']', col + len(head))]
                parts += [f'{k} = {arg(v, k, col + len(head) + len(k) + 3)}' for k, v in given.items()
                          if k not in ('figsize', 'unit')]
                if 'figsize' in given or fig._base != base:
                    text, unit, written = size(fig._base, (given.get('unit', 'in'), ))
                    if written != fig._base:
                        text, unit, written = size(fig._base, ('in', 'mm'))
                    parts += [f'figsize = {text}'] + ([f'unit = {unit!r}'] if unit != 'in' else [])
                out.append(pack(head, parts + [f'palette = {pal}'], ')', col))
                names.update({id(ax): f'fig.axes[{i}]' for i, ax in enumerate(fig.axes)})
                asked = (given.get('title', ''), given.get('subtitle', ''))
            else:
                grid = [ax for ax in fig.axes if ax._fixed is None]
                if any(ax._fixed is None for ax in fig.axes[len(grid):]):
                    raise ValueError('to_code writes axes placed by add_axes after those of the grid, not among them')
                text, unit, written = size(fig._base, ('in', 'mm'))
                tail = [f'figsize = {text}'] + ([f'unit = {unit!r}'] if unit != 'in' else []) + [f'palette = {pal}']
                shared = any(len(ax._share[a]) > 1 for ax in grid for a in 'xy')
                if grid:
                    nrows, ncols, wr, hr = fig._grid
                    ratios = ([f'width_ratios = {lit(wr, 0)}'] if any(v != 1 for v in wr) else []) + (
                        [f'height_ratios = {lit(hr, 0)}'] if any(v != 1 for v in hr) else [])
                    full = [ax._cell for ax in grid] == [(r, c) for r in range(nrows) for c in range(ncols)] and all(
                        tuple(ax._span) == (1, 1) for ax in grid)
                    share = []
                    if full:
                        for axis in 'xy':
                            kinds = {False: lambda i: [i], True: lambda i: range(len(grid)),
                                     'row': lambda i: range(i - i % ncols, i - i % ncols + ncols),
                                     'col': lambda i: range(i % ncols, len(grid), ncols)}
                            kind = next((k for k, group in kinds.items() if all(
                                [id(a) for a in ax._share[axis]] == [id(grid[j]) for j in group(i)]
                                for i, ax in enumerate(grid))), None)
                            share += [] if kind is False else [None if kind is None else f'share{axis} = {kind!r}']
                    if full and None not in share:
                        many = nrows * ncols > 1
                        head = 'fig, axes = vc.subplots(' if many else 'fig, ax = vc.subplots('
                        out.append(pack(head, ([f'{nrows}', f'{ncols}'] if many else []) + tail[:-1] + ratios + share
                                        + tail[-1:], ')', col))
                        names.update({id(ax): ('ax' if not many else f'axes[{i}]' if 1 in (nrows, ncols) else
                                               f'axes[{i // ncols}, {i % ncols}]') for i, ax in enumerate(grid)})
                    elif shared or [ax._cell for ax in grid] != sorted(tuple(ax._cell) for ax in grid):
                        # One by one, as facet leaves cells empty among axes that share, and jointplot starts below
                        w, h = text[1:-1].split(', ')
                        out.append(pack('fig = vc.Figure(', [w, h, tail[-1]] + tail[1:-1], ')', col))
                        for i, ax in enumerate(grid):
                            names[id(ax)] = f'fig.axes[{i}]'
                            mates = [f'share{k} = {names[id(ax._share[k][0])]}' for k in 'xy' if
                                     ax._share[k][0] is not ax]
                            (r, j), (rs, cs) = ax._cell, ax._span
                            first, last = r * ncols + j + 1, (r + rs - 1) * ncols + j + cs
                            out.append(pack('fig.add_subplot(', [str(nrows), str(ncols), str(
                                first if first == last else (first, last))] + mates + (ratios if not i else []), ')',
                                            col))
                    else:
                        cells = [['.'] * ncols for _ in range(nrows)]
                        for i, ax in enumerate(grid):
                            label = chr(ord('a') + i) if i < 26 else f'p{i}'
                            names[id(ax)] = f'axes[{label!r}]'
                            for r in range(ax._cell[0], ax._cell[0] + ax._span[0]):
                                cells[r][ax._cell[1]:ax._cell[1] + ax._span[1]] = [label] * ax._span[1]
                        head = 'fig, axes = vc.subplot_mosaic('
                        out.append(pack(head, [lit(cells, col + len(head))] + tail[:-1] + ratios + tail[-1:], ')',
                                        col))
                else:
                    w, h = text[1:-1].split(', ')
                    out.append(pack('fig = vc.Figure(', [w, h, tail[-1]] + tail[1:-1], ')', col))
                if any(ax._inset and ax._inset[2:] for ax in fig.axes) and (fig._title, fig._subtitle) != asked:
                    # A title takes room from the schematic, and so comes before the plots in its steps
                    out.append(titled())
                    asked = (fig._title, fig._subtitle)
                for i, ax in enumerate(fig.axes[len(grid):], len(grid)):
                    lone = len(fig.axes) == 1
                    names[id(ax)] = 'ax' if lone else f'fig.axes[{i}]'
                    if ax._inset:
                        x, _, *wide, _ = ax._fixed
                        if ax._inset[2:] and ax._inset[0] not in [v[0] for v in early]:
                            # The schematic comes before the plots in its steps
                            early.append(next(v for v in fig._calls[start:] if v[0] is ax._inset[0] and v[1] == (
                                'schematic')))
                            out.append(called(*early[-1]))
                        placed = ([f'rect = {lit(tuple(ax._fixed[:4]), 0)}'] if x is not None else
                                  [f'size = {lit(tuple(wide), 0)}'] if tuple(wide) != (0.42, 0.42) else [])
                        if ax._inset[2:]:
                            # A plot in a step is as large as its schematic makes it, which compose sees to for a
                            # panel's, and says so only where that was given, or is not what it would come to here
                            parent, _, name, scale, given = ax._inset
                            own = given or not prefix and (scale != parent._flow_scaled() or any(
                                v[0] is parent and v[1] != 'schematic' for v in fig._calls))
                            placed = [f'at = {name!r}'] + [f'scale = {scale!r}'] * bool(own)
                        out.append(pack(names[id(ax._inset[0])] + '.inset(',
                                        placed + ['zoom = True'] * ax._inset[1], ')', col))
                        continue
                    unit = [] if ax._fixed[4] == 'fraction' else [f'unit = {ax._fixed[4]!r}']
                    out.append(pack('ax = fig.add_axes(' if lone else 'fig.add_axes(',
                                    [lit(tuple(ax._fixed[:4]), 0)] + unit, ')', col))
            if (fig._title, fig._subtitle) != asked:
                out.append(titled())
            out += [called(*call) for call in fig._calls[start:] if not any(call is v for v in early)]
            for t in texts:
                method = Figure.panel if t.get('under') else Figure.text if t['title'] is None else Figure.letter
                params = list(inspect.signature(method).parameters.values())[1:]
                said = [(p, t['s'] if p.name in ('s', 'char', 'letter') else t['panel'] if p.name == 'axes' else
                         t.get(p.name, p.default)) for p in params]
                head, first = f'fig.{method.__name__}(', sum(p.default is p.empty for p in params)
                out.append(pack(head, [lit(v, col + len(head)) for p, v in said[:first]] + [
                    f'{p.name} = {lit(v, col + len(head) + len(p.name) + 3)}' for p, v in said[first:]
                    if v != p.default], ')', col))
            if not fig.legible:
                out.append('fig.legible = False')
            if fig._alt:
                out.append(f'fig.alt_text = {lit(fig._alt, col + 15)}')
            if fig._held is True:
                out.append(f'fig.set_size({exact(fig._base[0], lambda x: x * 72.0, fig._base[0] / 72.0)}, '
                           f'{exact(fig._base[1], lambda x: x * 72.0, fig._base[1] / 72.0)})')
            if fig._medium is not None:
                m, zoom = fig._medium, fig._zoom
                said = repr(m.name) if media.get(m.name) == m else pack('vc.Medium(', [
                    f'{f.name} = {lit(getattr(m, f.name), col + 35 + len(f.name))}' for f in fields(Medium)], ')',
                    col + 22)
                w = m.width * UNITS['mm'] / zoom
                # The height that for_medium gives the page the script draws, which then says it where it falls short
                h = written[1] * w / written[0]
                h = min(h, m.height * UNITS['mm'] / zoom) if m.height else h
                mm = UNITS['mm']
                tall = [] if h == fig._base[1] and not fig._cramped() else [
                    'height = ' + exact(fig._base[1], lambda x: x * mm / zoom, fig._base[1] * zoom / mm)]
                out.append(pack('fig = fig.for_medium(', [said] + tall, ')', col))
            return out
        main = build(self, '', 0)
        # Blocks apart by an empty line, and functions by two, as PEP 8 has them
        blocks = [(v, True) for v in defs] + ([('\n'.join(data), False)] if data else []) + [
            (v, True) for v in panels] + [('\n'.join(main), False)]
        if stored:
            blocks.insert(0, (f"arrays = np.load(Path(__file__).with_name({path.with_suffix('.npz').name!r}))", False))
        text = ''.join(('\n\n\n' if was or now else '\n\n') + block for (_, was), (block, now) in
                       zip([(None, False)] + blocks, blocks))
        head = [line for mod, line in (('datetime', 'import datetime'), ('np', 'import numpy as np'),
                                       ('pd', 'import pandas as pd'), ('Path', 'from pathlib import Path'))
                if re.search(rf'\b{mod}\b[.(]', text)]
        code = '\n'.join(head + ['import viscose as vc'] + imports) + text + '\n'
        if path is not None:
            path.write_text(code, encoding = 'utf-8')
            if stored:
                np.savez_compressed(path.with_suffix('.npz'), **{name: v for name, v in stored.values()})
        return code

    def elements(self):
        """Everything on the page that edit changes, as Elements in drawing order, the page and the plot areas first,
        each once with the box around all it draws: what a figure editor outlines, steps through, and offers."""
        return list(self._found()[0].values())

    def find(self, x, y, reach = FIND_REACH):
        """The Element at (x, y), in page points from the lower left: the topmost thing drawn there, where a line or a
        mark smaller than the reach is found within `reach` points, else the plot area there, else the page."""
        found, hits = self._found()
        for k, op, (left, bottom, right, top) in reversed(hits):
            if not (left - reach <= x <= right + reach and bottom - reach <= y <= top + reach):
                continue
            # Nothing is found where its axes clip it
            if op['clip']:
                (cx, cy, cw, ch), (a, b, c, d, e, f) = op['clip'][0]
                us = [a * u + c * v + e for u in (cx, cx + cw) for v in (cy, cy + ch)]
                vs = [b * u + d * v + f for u in (cx, cx + cw) for v in (cy, cy + ch)]
                if not (min(us) <= x <= max(us) and min(vs) <= y <= max(vs)):
                    continue
            if op['kind'] == 'path' and (right - left > 2 * reach or top - bottom > 2 * reach):
                a, b, c, d, e, f = op['ctm']
                rings = []
                for seg in op['path']:
                    if seg[0] == 'm' or not rings:
                        rings.append([])
                    rings[-1] += [(a * seg[j] + c * seg[j + 1] + e, b * seg[j] + d * seg[j + 1] + f)
                                  for j in range(1, len(seg) - 1, 2)]
                if op['stroke'] and not op['fill']:
                    # A line within reach of any of its pieces
                    far, near = op['line_width'] * math.hypot(a, b) / 2 + reach, False
                    for ring in rings:
                        for (u0, v0), (u1, v1) in zip(ring, ring[1:]):
                            run = (u1 - u0) ** 2 + (v1 - v0) ** 2
                            t = 0.0 if not run else min(1.0, max(0.0, ((x - u0) * (u1 - u0) + (y - v0) * (v1 - v0)) /
                                                                 run))
                            near = near or math.hypot(x - u0 - t * (u1 - u0), y - v0 - t * (v1 - v0)) <= far
                    if not near:
                        continue
                elif sum(((v0 > y) != (v1 > y)) and x < u0 + (y - v0) * (u1 - u0) / (v1 - v0)
                         for ring in rings for (u0, v0), (u1, v1) in zip(ring, ring[1:] + ring[:1])) % 2 == 0:
                    continue
            if k[0] != 'marks' or op.get('part') is None:
                return found[k]
            # The names a highlight knows this mark by: a point's own name, a bar's category, a box's or a violin's
            ax, part = self.axes[k[1]], op['part']
            keys = ()
            for a in (a for a in ax.artists if a.get('call') == k[2]):
                if a['kind'] == 'points' and a.get('names') is not None and str(part) in {str(v) for v in a['names']}:
                    keys = (str(part), )
                elif a['kind'] == 'bars' and isinstance(part, (int, np.integer)) and part < len(a['x']):
                    keys = tuple(ax._own(a)[part])
                elif a['kind'] in ('box', 'violin'):
                    keys = next((tuple(ax._group_names(a, i)[:1]) for i in range(len(a['groups'])) if
                                 ' '.join(ax._group_names(a, i)) == part), ())
                if keys:
                    break
            return found[k]._replace(part = keys, name = found[k].name + ', ' + keys[0]) if keys else found[k]
        inside = [e for e in found.values() if e.kind == 'axes' and e.box[0] <= x <= e.box[2] and
                  e.box[1] <= y <= e.box[3]]
        return inside[-1] if inside else found[('figure', None, None, None)]

    def _found(self):
        """The page's Elements by (kind, axes, call, key), and per drawn op its element's key, the op, and its box, for
        the page as laid out now, kept until its size, palette, or calls change."""
        key = (self.width, self.height, len(self._calls), id(self.pal))
        if getattr(self, '_finding', (None, ))[0] == key:
            return self._finding[1]
        ops = self._shapes()
        found = {('figure', None, None, None): [(0.0, 0.0, self.width, self.height), 'page']}
        hits, sources, shaded = [], {}, {}
        for i, ax in enumerate(self.axes):
            x0, y0, w, h = ax.rect
            found[('axes', i, None, None)] = [(x0, y0, x0 + w, y0 + h), 'axes %d' % (i + 1)]
            # The call that drew what each legend entry names, whose label it is, also one that stands for other axes
            for own in (ax, *(v for v in ax._served if v is not ax)):
                for j, item in enumerate(own.legend_items):
                    drawn = [a for a in own._members.get(j) or () if a.get('call') is not None]
                    if drawn:
                        sources.setdefault((i, item[0]), drawn[0]['call'])
        named = {'xname': 'x axis name', 'yname': 'y axis name', 'title': 'title', 'xticks': 'x tick labels',
                 'yticks': 'y tick labels', 'colorbar': 'color bar', 'suptitle': 'title', 'subtitle': 'subtitle'}
        for op in ops:
            scope, name, call = op.get('scope'), op.get('name') or '', op.get('call')
            if scope is None:
                if name in ('title', 'subtitle'):
                    k = ('suptitle' if name == 'title' else 'subtitle', None, None, None)
                elif op.get('page') is not None and (not (lead := self._texts[op['page']]).get('lead') or
                                                     lead.get('under')):
                    k = ('text', None, None, op['page'])
                else:
                    continue
            else:
                i, part = int(scope[0][1:]), scope[1]
                if part == 'frame' or op.get('grain'):
                    continue
                if name.startswith(('x label', 'y label')):
                    k = (name[0] + 'tick', i, None, name[8:])
                elif name in ('x name', 'y name', 'title'):
                    k = (name.replace(' ', ''), i, None, None)
                elif name.startswith('legend'):
                    k = ('legend', i, sources.get((i, op.get('series'))), op.get('series'))
                elif name.startswith('color bar'):
                    k = ('colorbar', i, None, None)
                elif call is not None and self._calls[call][1] == 'schematic' and op.get('part') in {
                        p.name for a in self.axes[i].artists if a.get('call') == call for p in (
                            *a['flow']['steps'], *a['flow']['groups'])}:
                    k = ('step', i, call, op['part'])
                elif call is not None:
                    note = part == 'text' and self._calls[call][1] in ('annotate', 'text')
                    if not note and call not in shaded:
                        shaded[call] = self._shaded(call)
                    k = ('note', i, call, None) if note else ('marks', i, call, op.get('series') if op.get(
                        'series') in shaded[call] else None)
                elif op.get('series') is not None and part == 'text':
                    k = ('label', i, sources.get((i, op['series'])), op['series'])
                else:
                    continue
            a, b, c, d, e, f = op['ctm']
            if op['kind'] == 'text':
                size, s = op['size'], op['text']
                w = op['ttf'].string_width(s, size) + op.get('char_space', 0.0) * len(s) if isinstance(s, str) else size
                pts = [(u, v) for u in (op['x'], op['x'] + w) for v in (op['y'] - 0.25 * size, op['y'] + 0.8 * size)]
            elif op['kind'] == 'image':
                pts = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
            else:
                pts = [(seg[j], seg[j + 1]) for seg in op['path'] for j in range(1, len(seg) - 1, 2)]
            if not pts:
                continue
            us, vs = [a * u + c * v + e for u, v in pts], [b * u + d * v + f for u, v in pts]
            pad = op['line_width'] * math.hypot(a, b) / 2 if op['kind'] == 'path' and op['stroke'] else 0.0
            box = (min(us) - pad, min(vs) - pad, max(us) + pad, max(vs) + pad)
            hits.append((k, op, box))
            # A tick label is found on its own, and the axis's labels together hold them all
            for k in [k, (k[0] + 's', k[1], None, None)] if k[0] in ('xtick', 'ytick') else [k]:
                if k in found:
                    was = found[k][0]
                    found[k][0] = (min(was[0], box[0]), min(was[1], box[1]), max(was[2], box[2]), max(was[3], box[3]))
                    continue
                kind, _, call, series = k
                found[k] = [box, named.get(kind) or (self._calls[call][1] + ' ' + str(self._calls[call][2][0])
                                                     if kind == 'note' and self._calls[call][2] else
                                                     self._calls[call][1] + ('' if op.get('series') is None else
                                                                             ' %s' % (op['series'], ))
                                                     if kind == 'marks' else
                                                     'legend' if kind == 'legend' and series is None else
                                                     '%s tick label %s' % (kind[0], series) if kind in ('xtick',
                                                                                                    'ytick') else
                                                     '%s %s' % (kind, series if kind != 'text' else
                                                                self._texts[series]['s']))]
        # A tick label that names a category or a heatmap's row or column otherwise than the data does is highlighted
        # by the data's name
        parts = {}
        for k in found:
            if k[0] in ('xtick', 'ytick') and k[3] is not None and k[3] in self.axes[k[1]]._full[k[0][0]][1]:
                ax, axis = self.axes[k[1]], k[0][0]
                ticks, labels = ax._full[axis]
                at = ticks[labels.index(k[3])]
                own = {v: str(c) for c, v in ax._cats[axis].items()}.get(at)
                heat = next((a for a in ax.artists if a['kind'] == 'heat'), None)
                names = heat and (heat['rows'] if axis == 'y' else heat['columns'])
                if own is None and names and 0 <= at < len(names):
                    own = names[len(names) - 1 - int(at) if axis == 'y' else int(at)]
                if own is not None and own != k[3]:
                    parts[k] = (own, )
        made = ({k: Element(*k, box, name, parts.get(k)) for k, (box, name) in found.items()}, hits)
        self._finding = (key, made)
        return made

    def properties(self, element):
        """What edit changes on an Element, by name, with its value now, None where the palette or the layout decides:
        for the page its title, subtitle, palette, medium, legible, and, without a medium, which sets it, its size
        (width, height) in inches, which frees a page held to a window; for a plot area its xlim and ylim (None or (low,
        high), None for an end left automatic), xscale, yscale, grid, spines (whether its left and bottom axis lines
        show, a pair, where None gives one back to the palette), and highlight (the names held in focus, a list, or
        None); for what a plot call drew its label, color (a shade such as 'a2', or any color), alpha, size (the call's
        s, lw, or width), and its own highlight where it takes one, where each group in a shade of its own, such as a
        level of a hue, has its own color and shares the rest; for an annotation its text, color, size, and bold, and
        for a schematic's step or group its text, note, and color; text for axis names, titles, legend entries, labels
        naming a series, and the page's texts, with a size where the figure takes one; the size of tick labels, and the
        place of a legend. One tick label has its text, its color (set_xticks' emphasis, bold, or None), and its axis's
        size and turn. highlit is whether a highlight holds a series (a legend entry or a label naming it), a category
        or a heatmap's row or column (a tick label), or what find gave as an Element's part (a point, a bar, a box), and
        edit puts it into every highlight in force on the axes, or takes it out. shown, where it appears, is True, and
        edit takes it out with shown = False."""
        e = element
        if e.kind == 'figure':
            return {'title': self._title, 'subtitle': self._subtitle, 'palette': _asked(self.pal).name,
                    'medium': self._medium.name if self._medium else None, 'legible': self.legible,
                    **({} if self._medium else {'size': (self._base[0] / 72.0, self._base[1] / 72.0)})}
        if e.kind in ('suptitle', 'subtitle'):
            return {'text': self._subtitle if e.kind == 'subtitle' else self._title}
        if e.kind == 'text':
            t = self._texts[e.key]
            made = self._made if self._made and self._made[0] == 'compose' else None
            # A letter or heading that compose set comes from its arguments, which an edit cannot reach
            if made and e.key < made[6] and not any(_brought(made, self._texts, e.key)):
                return {}
            heads = {} if t['title'] is None else {'title': t['title'], 'subtitle': t.get('subtitle', '')}
            return {'text': t['s'], **heads, 'size': t['size'], **({'color': t['color']} if 'color' in t else {}),
                    **({'shown': True} if not made or e.key >= made[6] else {})}
        host = self.axes[e.axes]
        # What an entry of a legend that stands for several axes names may be on another of them
        ax = host if e.kind != 'legend' or e.call is None else self._calls[e.call][0]
        # What a highlight in force on the axes holds: the axes' own and those that plot calls set for their marks
        focus = set().union(*(f for f in [ax._focus, *(a.get('focus') for a in ax.artists)] if f is not None))
        keys = e.part or ((e.key, ) if e.kind in (
            'legend', 'label', 'marks', 'step', 'xtick', 'ytick') and e.key is not None else ())
        highlit = {'highlit': all(k in focus for k in keys)} if keys and not (
            e.kind in ('xtick', 'ytick') and ax._numbers[e.kind[0]]) else {}
        if e.kind == 'axes':
            # Only what shows: a diagram lays itself out, a picture has no scale, polar axes go around once, and axes
            # without lines, or without a tick of y for a grid, show neither
            self._layout()
            kinds = {a['kind'] for a in ax.artists}
            bare, drawn = 'ticks' in ax._hidden, kinds & {*DIAGRAMS}
            sides = '' if drawn - {'picture'} or not kinds and bare else 'y' if ax._polar else 'xy'
            return {**{f'{k}lim': getattr(ax, f'_{k}lim') for k in sides},
                    **{f'{k}scale': getattr(ax, f'_{k}scale') for k in sides if not drawn and (
                        k == 'x' or 'track' not in kinds)},
                    **({} if 'grid' in ax._hidden or 'track' in kinds or not len(ax.yticks) else {'grid': ax.grid_on}),
                    **({} if 'spines' in ax._hidden else {'spines': tuple(
                        s in ax._spines() for s in ('left', 'bottom'))}),
                    'highlight': None if ax._focus is None else sorted(ax._focus)}
        if e.kind in ('xname', 'yname'):
            return {'text': ax.xlabel if e.kind == 'xname' else ax.ylabel, 'size': ax._label_size[e.kind[0]]}
        if e.kind == 'title':
            return {'text': ax._title_raw, 'size': ax._title_fixed}
        if e.kind in ('xticks', 'yticks', 'xtick', 'ytick'):
            axis = e.kind[0]
            one = {'text': e.key, 'color': (ax._xemph if axis == 'x' else ax._yemph).get(e.key), **highlit,
                   'shown': True} if e.key is not None else {}
            return {**{k: v for k, v in one.items() if k != 'shown'}, 'size': ax._tick_opts[axis].get('labelsize'),
                    **({'rotation': ax._xrot} if axis == 'x' and not ax._polar else {}),
                    **{k: v for k, v in one.items() if k == 'shown'}}
        if e.kind == 'legend':
            return {'place': host._legend_opts, **({'text': e.key} if self._naming(e) else {}), **highlit}
        if e.kind == 'label':
            return {**({'text': e.key} if self._naming(e) else {}), **highlit}
        if e.kind == 'colorbar':
            bars = [kwargs.get('label', args[0] if args else '') for a, name, args, kwargs in self._calls
                    if a is ax and name == 'colorbar']
            return {'text': bars[-1]} if bars else {}
        _, method, args, kwargs = self._calls[e.call]
        sig = inspect.signature(getattr(Axes, method))
        given, params = sig.bind_partial(ax, *args, **kwargs).arguments, sig.parameters
        value = lambda p: given.get(p, params[p].default)
        if e.kind == 'note':
            return {'text': value('s'), 'color': value('color'), 'size': value('size'), 'bold': value('bold'),
                    'shown': True}
        if e.kind == 'step':
            notes, colors = ({str(k): v for k, v in (value(p) or {}).items()} for p in ('notes', 'colors'))
            # A plot finds its step by name, also in a composed page's account of its panels
            plotted = self._made and any(a._inset and a._inset[0] is ax and e.key in a._inset[2:] for a in self.axes)
            return {**({} if plotted else {'text': e.key}), 'note': notes.get(e.key, ''), 'color': colors.get(e.key),
                    **highlit}
        size = next((p for p in SIZES if p in params), None)
        if method == 'scatter' and value('size') is not None or method == 'kdeplot' and None not in (
                value('x'), value('y')):
            # A column sizes the points, and a density in the plane has no lines
            size = None
        own = _keyset(value('highlight')) if 'highlight' in params else None
        # Groups in shades of their own are named by the data, and each has its color, not all of them one
        hued = 'hue_order' in params and value('hue') is not None or bool(self._shaded(e.call))
        plain = {} if hued else {p: value(p) for p in ('label', 'color') if p in params and (
            p == 'label' or 'c' not in params or value('c') is None)}
        if e.key is not None:
            plain = {'color': value('colors').get(e.key) if isinstance(value('colors'), dict) else None}
        return {**plain, **({'alpha': value('alpha')} if 'alpha' in params else {}),
                **({'size': value(size)} if size else {}), **({'text': value('text')} if method == 'bracket' else {}),
                **({'highlight': None if own is None else sorted(own)} if 'highlight' in params else {}), **highlit,
                **({'shown': True} if self._deletable(e.call) else {})}

    def _shaded(self, i):
        """The groups that plot call `i` draws each in a shade of its own, such as the levels of a hue, by the label of
        each with its color as asked for; none where the call has one color."""
        ax, method, args, kwargs = self._calls[i]
        sig = inspect.signature(getattr(Axes, method))
        given, series = sig.bind_partial(ax, *args, **kwargs).arguments, ax._series()
        if not {'color', 'colors'} <= {*sig.parameters}:
            return {}
        # As asked for, before a color that would not show moved to one that does
        asked = {id(target): was for target, key, was in reversed(self._recolored) if key == 'rgb'}
        found = {}
        for a in ax.artists:
            if a.get('call') == i and id(a) in series and a.get('rgb') is not None:
                rgb = asked.get(id(a), a['rgb'])
                own = {tuple(self.pal.color(v if isinstance(v, str) else tuple(v))) for v in (
                    rgb if isinstance(rgb, (list, np.ndarray)) else [rgb])}
                if len(own) == 1:
                    found.setdefault(series[id(a)], own.pop())
        return found if len(found) > 1 or given.get('hue') is not None or given.get('colors') is not None else {}

    def _naming(self, element):
        """Where the call that drew a series gives its name: (parameter, None) for its label, (parameter, place) for
        one of a list of labels, such as stacked bars', or None where the name comes from the data, as a hue level's."""
        if element.call is None:
            return None
        ax, method, args, kwargs = self._calls[element.call]
        given = inspect.signature(getattr(Axes, method)).bind_partial(ax, *args, **kwargs).arguments
        if given.get('label') == element.key:
            return 'label', None
        listed = [str(v) for v in given.get('labels') or ()] if method == 'stacked_bar' else []
        return ('labels', listed.index(element.key)) if element.key in listed else None

    def _deletable(self, i):
        """Whether call `i` can leave the figure's log, as no call can that a clustermap made, nor one of a composed
        panel that a clustermap or compose made, since to_code writes those as that call, nor a picture, on which the
        rest of its axes lies, nor a schematic with plots in its steps."""
        made, call = self._made, self._calls[i]
        if call[1] == 'picture' or call[1] == 'schematic' and any(ax._inset and ax._inset[0] is call[0] and ax._inset[
                2:] for ax in self.axes):
            return False
        if not made:
            return True
        if made[0] == 'clustermap':
            return i >= made[2]
        start = 0
        for panel in made[3]:
            if start <= i < start + panel['calls']:
                return not panel['made']
            start += panel['calls']
        return True

    def edit(self, element = None, **changes):
        """A new figure with `changes` made to an Element (the page without one), by the names properties gives:
        `edit(e, color = 'b1')`, `edit(e, text = 'Day')`, `edit(None, palette = 'aura-dark')`; None gives a setting
        back to the palette or the layout, and shown = False takes the element out. Every change is one to the calls
        that drew the figure, an argument of the call that drew the element or a setting call such as set_xlim or
        legend, changed or added, so that the new figure saves, reopens from its file, changes palette, and comes out
        of to_code as if written that way. Undoing is keeping the figure before."""
        e = element or Element('figure')
        offered = self.properties(e)
        if set(changes) - set(offered):
            raise ValueError(f"{e.name or e.kind} takes {', '.join(offered) or 'no changes'}, not "
                             f"{', '.join(sorted(set(changes) - set(offered)))}")
        calls, texts, heads = list(self._calls), [dict(t) for t in self._texts], [self._title, self._subtitle]
        legible, palette, medium, size, drop = self.legible, None, None, None, set()
        # What a clustermap drew itself, a composed panel's too, changes by calls after its own, which its arguments
        # write again
        made = _remade(self._made)
        clustered = list(_clustered(made))
        locked = {j for first, past, _ in clustered for j in range(first, past)}
        setting = lambda *args, **kwargs: _setting(calls, *args, locked = locked, **kwargs)
        host = None if e.axes is None else self.axes[e.axes]
        # An entry of a legend that stands for several axes can name what is on another of them
        ax = host if e.kind != 'legend' or e.call is None else self._calls[e.call][0]
        # A clustermap's own highlight is its argument, and a composed panel's own text is its panel's, which to_code
        # writes, so a change to either goes there too
        def highlit(j, keys):
            _rebind(calls, j, highlight = keys)
            for first, past, given in clustered:
                if first <= j < past:
                    given.pop('highlight', None)
                    given.update({'highlight': keys} if keys is not None else {})
        def highlights():
            # Each highlight of a plot call's own on the axes, with that call's place
            for j, (a, method, args, kwargs) in enumerate(calls):
                if a is ax and method != 'highlight':
                    own = inspect.signature(getattr(Axes, method)).bind_partial(a, *args, **kwargs).arguments.get(
                        'highlight')
                    if own is not None:
                        yield j, _keyset(own)
        def renamed(old, new):
            # A series renamed keeps its highlight and where its label was dragged, as the old name now names nothing,
            # unless another mark has it too
            others = [a for a in ax.artists if a.get('call') != e.call and not a.get('direct')]
            series = ax._series()
            if any(series.get(id(a)) == old or any(old in own for own in ax._own(a) or ()) for a in others):
                return
            swapped = lambda keys: sorted((keys - {old}) | ({str(new)} if new else set())) or None
            for j, own in list(highlights()):
                if old in own:
                    highlit(j, swapped(own))
            if old in (ax._focus or ()):
                setting(ax, 'highlight', keys = swapped(ax._focus))
            if new and old in ax._nudge:
                setting(ax, 'legend', nudge = {str(new) if k == old else k: v for k, v in ax._nudge.items()})
            for host in self.axes:
                if not new or host._legend_call is None or not any(a is ax for a in host._served) or (
                        calls[host._legend_call][1] != 'legend'):
                    continue
                # What the legend that stands for these axes names of it, beside the old name where other axes keep that
                _, _, args, kwargs = calls[host._legend_call]
                given = inspect.signature(Axes.legend).bind_partial(host, *args, **kwargs).arguments
                stays = any(old == item[0] for a in host._served if a is not ax for item in a.legend_items)
                for k in ('entries', 'emphasis'):
                    v = given.get(k) or ()
                    v = [v] if isinstance(v, str) else v
                    if old in map(str, v):
                        named = [(w, v[u] if isinstance(v, dict) else None) for u in v for w in (
                            [u] if str(u) != old else [old, str(new)] if stays else [str(new)])]
                        _rebind(calls, host._legend_call, **{k: dict(named) if isinstance(v, dict) else
                                                             [w for w, _ in named]})
        # A step goes by its name, so that changes last
        for prop, value in sorted(changes.items(), key = lambda v: e.kind == 'step' and v[0] == 'text'):
            if e.kind == 'figure':
                if prop in ('title', 'subtitle'):
                    heads[prop == 'subtitle'] = value or ''
                elif prop == 'palette':
                    palette = value
                elif prop == 'medium':
                    medium = value
                elif prop == 'size':
                    size = value
                else:
                    legible = bool(value)
            elif e.kind in ('suptitle', 'subtitle'):
                heads[e.kind == 'subtitle'] = value or ''
            elif e.kind == 'text':
                if prop != 'shown':
                    value = _check_length(prop, value) if prop == 'size' else value or '' if prop in (
                        'title', 'subtitle') else value
                    texts[e.key][{'text': 's'}.get(prop, prop)] = value
                    for _, p, k in _brought(made, self._texts, e.key):
                        p['texts'][k][{'text': 's'}.get(prop, prop)] = value
                elif not value:
                    drop.add(('text', e.key))
            elif prop == 'highlit':
                # Into every highlight in force on the axes, or out of it, or into the axes' own where none is
                keys, held = {str(k) for k in e.part or (e.key, )}, list(highlights())
                for j, own in held:
                    highlit(j, sorted(own | keys if value else own - keys) or None)
                if value and not held or ax._focus is not None:
                    setting(ax, 'highlight', keys = sorted((ax._focus or set()) | keys if value else
                                                           (ax._focus or set()) - keys) or None)
            elif e.kind == 'step':
                _, _, args, kwargs = calls[e.call]
                given = inspect.signature(Axes.schematic).bind_partial(ax, *args, **kwargs).arguments
                if prop == 'text':
                    new = str(value)
                    if new != e.key and new in {p.name for a in ax.artists if a['kind'] == 'steps' for p in (
                            *a['flow']['steps'], *a['flow']['groups'])}:
                        raise ValueError(f'The schematic has a step {new!r} already')
                    swap = lambda v: new if str(v) == e.key else v
                    # Whatever names the step goes on naming it
                    _rebind(calls, e.call, steps = _renamed(given['steps'], e.key, new), **{
                        k: {swap(u): w for u, w in v.items()} if isinstance(v, dict) else swap(v) if isinstance(v, str)
                        else [(*map(swap, u[:2]), *u[2:]) if k == 'links' else swap(u) for u in v] for k, v in
                        given.items() if k in ('links', 'notes', 'glyphs', 'plots', 'colors', 'direction', 'highlight')
                        and v is not None and not (k == 'direction' and isinstance(v, str))})
                    if e.key in (ax._focus or ()):
                        setting(ax, 'highlight', keys = sorted({*map(swap, ax._focus)}))
                else:
                    param = prop + 's'
                    own = {k: v for k, v in (given.get(param) or {}).items() if str(k) != e.key}
                    _rebind(calls, e.call, **{param: {**own, **({e.key: value} if value else {})} or None})
            elif e.kind == 'axes' and prop == 'spines':
                setting(ax, 'set_spines', **dict(zip(('left', 'bottom'), value or (None, None))))
            elif e.kind == 'axes' and prop == 'highlight':
                setting(ax, 'highlight', keys = list(value) if value else None)
            elif e.kind == 'axes':
                if prop in ('xlim', 'ylim'):
                    setting(ax, 'set_' + prop, prop, lo = (value or (None, None))[0], hi = (value or (None, None))[1])
                elif prop in ('xscale', 'yscale'):
                    setting(ax, 'set_' + prop, prop, s = value or 'linear')
                else:
                    setting(ax, 'grid', on = bool(value))
            elif e.kind in ('xname', 'yname', 'title'):
                method = {'xname': 'set_xlabel', 'yname': 'set_ylabel', 'title': 'set_title'}[e.kind]
                setting(ax, method, method[4:], base = {'s': offered['text'] or ''},
                        **{{'text': 's'}.get(prop, prop): value or '' if prop == 'text' else value})
            elif e.kind in ('xtick', 'ytick') and prop in ('text', 'color', 'shown'):
                # One label among its axis's: its emphasis, or every tick written out with it renamed or left out, in
                # one call for all that changes of it
                axis = e.kind[0]
                turn = {'rotation': changes.get('rotation', ax._xrot) or 0.0} if e.kind == 'xtick' else {}
                emphasis = dict(ax._xemph if axis == 'x' else ax._yemph)
                hand, labels = (ax._xticks, ax._xtl) if axis == 'x' else (ax._yticks, ax._ytl)
                cats = ax._cats[axis]
                pairs = (sorted((v, str(k)) for k, v in cats.items()) if hand is None and cats else
                         list(zip(hand, labels)) if hand is not None and labels is not None else
                         list(zip(*ax._full[axis])))
                if 'color' in changes:
                    emphasis = {**{k: v for k, v in emphasis.items() if k != e.key},
                                **({e.key: changes['color']} if changes['color'] else {})}
                if not {'text', 'shown'} & {*changes}:
                    # Ticks set by hand, or by a heatmap from its labels, are written out, as set_xticks without them
                    # would make them automatic
                    held = {} if hand is None else {'ticks': [float(v) for v, _ in pairs],
                                                    'labels': [k for _, k in pairs]}
                    setting(ax, 'set_%sticks' % axis, emphasis = emphasis or None, **held, **turn)
                    continue
                if not changes.get('shown', True):
                    pairs = [(v, k) for v, k in pairs if k != e.key]
                    emphasis = {k: v for k, v in emphasis.items() if k != e.key}
                elif 'text' in changes:
                    new = changes['text'] or ''
                    pairs = [(v, new if k == e.key else k) for v, k in pairs]
                    emphasis = {new if k == e.key else k: v for k, v in emphasis.items()}
                setting(ax, 'set_%sticks' % axis, ticks = [float(v) for v, _ in pairs], labels = [k for _, k in pairs],
                        emphasis = emphasis or None, **turn)
            elif e.kind in ('xticks', 'yticks', 'xtick', 'ytick') and prop == 'size':
                axis = e.kind[0]
                setting(ax, 'tick_params', base = {'axis': axis}, labelsize = value,
                        where = lambda args, kwargs: kwargs.get('axis', args[0] if args else 'both') == axis)
            elif e.kind in ('xticks', 'xtick'):
                setting(ax, 'tick_params', base = {'axis': 'x'}, labelrotation = value or 0.0,
                        where = lambda args, kwargs: kwargs.get('axis', args[0] if args else 'both') == 'x')
            elif e.kind == 'legend' and prop == 'place':
                setting(host, 'legend', loc = value or 'direct')
            elif e.kind in ('legend', 'label'):
                param, place = self._naming(e)
                renamed(e.key, value)
                if place is not None:
                    a, method, args, kwargs = calls[e.call]
                    value = [value if k == place else v for k, v in enumerate(inspect.signature(getattr(
                        Axes, method)).bind_partial(a, *args, **kwargs).arguments[param])]
                _rebind(calls, e.call, **{param: value})
            elif e.kind == 'colorbar':
                j = max(i for i, (a, name, _, _) in enumerate(calls) if a is ax and name == 'colorbar')
                if j in locked:
                    calls.append(calls[j])
                    j = len(calls) - 1
                _rebind(calls, j, label = value or '')
            elif prop == 'shown':
                if not value:
                    drop.add(e.call)
                    # With the last marks on a color scale goes the bar that shows it
                    scaled = {a.get('call') for a in ax.artists if a.get('mapped') or a['kind'] == 'heat'}
                    if scaled == {e.call}:
                        drop |= {i for i, (a, name, _, _) in enumerate(calls) if name == 'colorbar' and a._cbar and
                                 a._cbar['source'] is ax}
            elif prop == 'highlight':
                highlit(e.call, list(value) if value else None)
            elif prop == 'color' and e.kind == 'marks' and e.key is not None:
                # One group's color, for which the others are written out beside it
                was = self._shaded(e.call)
                ax, method, args, kwargs = calls[e.call]
                given = inspect.signature(getattr(Axes, method)).bind_partial(ax, *args, **kwargs).arguments
                hue = _column(given.get('data'), given.get('hue'))
                # Levels without data, which draw nothing, need a color in the dict too
                others = [] if hue is None else _levels(hue, given.get('hue_order'))[1]
                names = {self.pal.color(k): k for k in ('a0', 'a1', 'a2', 'a3', 'b0', 'b1', 'b2', 'b3')}
                shades = {k: names.get(v, _css(v)) for k, v in was.items()}
                auto = self.pal.contrast(len(was))[list(was).index(e.key)]
                _rebind(calls, e.call, colors = {**{k: 'muted' for k in others if k not in shades}, **shades,
                                                 e.key: value or names.get(self.pal.color(auto), auto)})
            else:
                params = inspect.signature(getattr(Axes, calls[e.call][1])).parameters
                own = {'text': 's' if e.kind == 'note' else 'text',
                       'size': 'size' if e.kind == 'note' else next((p for p in SIZES if p in params), 'size')}
                param = own.get(prop, prop)
                if prop == 'label' and offered['label']:
                    renamed(str(offered['label']), value)
                # None gives the call's own default back, or no text
                if value is None:
                    value = '' if params[param].default is params[param].empty else params[param].default
                _rebind(calls, e.call, **{param: value})
        held = [i for i, call in enumerate(calls) if call[1] in ('bracket', 'annotate', 'text') and call[0] is calls[
            e.call][0] and i not in drop] if drop and e.kind == 'marks' else []
        # Brackets and notes over groups that only these marks gave leave with them, each that the figure fails on
        for taken in ([], *([i] for i in held)):
            try:
                self._rebuilt([v for i, v in enumerate(calls) if i not in drop and (not taken or i not in held or (
                    i in taken))], texts, heads, legible, made)
            except ValueError:
                drop |= {*taken}
            else:
                if not taken:
                    break
        for i in sorted((i for i in drop if isinstance(i, int)), reverse = True):
            calls.pop(i)
            made = _without(made, i)
        texts = [t for k, t in enumerate(texts) if ('text', k) not in drop]
        fig = self._rebuilt(calls, texts, heads, legible, made, palette, medium, size)
        fig._edits = importlib.import_module('.revision', __package__).noted(self, e, changes, now = fig)
        if self._maker:
            name, given, n = self._maker
            fig._maker = name, given, n - sum(isinstance(i, int) and i < n for i in drop)
        return fig

    def _rebuilt(self, calls, texts, heads, legible, made, palette = None, medium = None, size = None):
        """This figure drawn again from other calls, texts, titles, and settings, in its palette as asked for or
        another, on a page of another size in inches, which no window holds, and laid out for its medium or another,
        with dark mode off, so that a light figure stays light."""
        # From a stand-in, as this figure can be in use on another thread, such as a window's or a preview's
        stand = copy.copy(self)
        stand._calls, stand._texts, (stand._title, stand._subtitle) = calls, texts, heads
        stand.legible, stand._made = legible, made
        if size:
            stand._base, stand._held = (float(size[0]) * 72.0, float(size[1]) * 72.0), False
            stand._shaped = stand._flowed = None
        with _light():
            fig = stand.in_palette(palette or _asked(self.pal))
        rooms = lambda ax: [k for a in ax.artists if a['kind'] == 'steps' for k in a['flow']['rooms']]
        for a, b in zip(self.axes, fig.axes):
            if a._inset and a._inset[2:]:
                # A plot stays in its step, which may go by another name now
                named = rooms(b._inset[0])[rooms(a._inset[0]).index(a._inset[2])]
                b._inset = (*b._inset[:2], named, *b._inset[3:])
        fig._rescale(stand._base[0] / self._base[0], stand._base[1] / self._base[1])
        return fig.for_medium(medium) if medium else fig._restepped()

    def drag(self, element, dx, dy):
        """A new figure with an Element moved by (dx, dy) page points, right and up, where it moves (DRAGGABLE): an
        annotation pinned where it is dropped (annotate's pin), with a hairline to its point once it stands apart from
        it, as spread labels and drawings keep the place they had until then; text placed with ax.text, which stays
        put in data; a label naming a series directly, through legend's nudge; a legend, to the place nearest where it
        is dropped: a corner inside the plot, right of it, below it, or above it, or, for one that stands for several
        axes or already lies somewhere on the page, right there; a scale bar, to the corner nearest; and the page's own
        text. Like edit, it changes only the calls, so that the figure keeps the move wherever it goes."""
        e = element
        if not self.moves(e):
            raise ValueError(f'{e.name or e.kind} does not move; what moves is {", ".join(DRAGGABLE)}, but no letter '
                             'or heading that compose or panel set')
        found, hits = self._found()
        ax = None if e.axes is None else self.axes[e.axes]
        if e.kind == 'text':
            t = self._texts[e.key]
            x0, y0, x1, y1 = self._sheet(t.get('panel'))
            x, y = ((t['x'] + dx / UNITS['mm'], t['y'] - dy / UNITS['mm']) if t['unit'] == 'mm' else
                    (t['x'] + dx / float(x1 - x0), t['y'] + dy / float(y1 - y0)))
            return self._put(e, x = x, y = y)
        if e.kind == 'legend':
            # Right of the plot, below, or above it where dropped there, else inside at the corner nearest the drop, or
            # where it is dropped on the page for one placed there or standing for several axes
            given = ax._legend_asked
            if not isinstance(ax._legend_loc, str) or len(ax._served) > 1:
                spot = ax._legend_drawn
                x0, y0, x1, y1 = self._sheet(self._brought_by(ax._legend_call))
                x, y = spot[0] + dx, spot[1] + dy
                at = ((x - x0) / UNITS['mm'], (y1 - y) / UNITS['mm']) if given['unit'] == 'mm' else (
                    (x - x0) / (x1 - x0), (y - y0) / (y1 - y0))
                return self._put(e, loc = tuple(float(v) for v in at))
            x0, y0, w, h = ax.rect
            box = [v.box for k, v in found.items() if k[0] == 'legend' and k[1] == e.axes]
            cx = (min(b[0] for b in box) + max(b[2] for b in box)) / 2 + dx
            cy = (min(b[1] for b in box) + max(b[3] for b in box)) / 2 + dy
            place = ('right' if cx > x0 + w else 'below' if cy < y0 else 'above' if cy > y0 + h else '%s %s' % (
                'upper' if cy > y0 + h / 2 else 'lower', 'left' if cx < x0 + w / 2 else 'right'))
            return self._put(e, loc = place)
        if e.kind == 'marks':
            x0, y0, w, h = ax.rect
            left, base, right, top = ax._bar(next(a for a in ax.artists if a.get('call') == e.call))[0]
            return self._put(e, loc = '%s %s' % ('upper' if (base + top) / 2 + dy > y0 + h / 2 else 'lower',
                                                 'left' if (left + right) / 2 + dx < x0 + w / 2 else 'right'))
        if e.kind == 'label':
            was = ax._nudge.get(e.key, (0.0, 0.0))
            return self._put(e, nudge = (was[0] + dx, was[1] + dy))
        a = next(a for a in ax.artists if a['kind'] == 'text' and a.get('call') == e.call)
        if self._calls[e.call][1] == 'text':
            x0, y0, w, h = ax.rect
            if a['frac']:
                x, y = a['x'] + dx / w, a['y'] + dy / h
            else:
                px, py = ax.page(a['x'], a['y'])
                x, y = (float(v) for v in ax.data(float(px) + dx, float(py) + dy))
            return self._put(e, x = x, y = y)
        px, py = ax._anchor(a)
        spots = ax._place_glyphs()
        if id(a) in spots:
            # A spread drawing keeps the size and place it had, its root where it was
            gx, gy, _, pts = spots[id(a)]
            g, _, cut = ax._note(a)
            left = g.extent(pts, cut)[0]
            return self._put(e, offset = (float(gx - px + left + dx), float(gy - py + dy)), ha = 'left', va = 'center',
                             size = pts / text.GLYPH_SYMBOL, spread = False, pin = True)
        if a.get('free'):
            x, y, _, _ = ax._place_names()[id(a)]
            return self._put(e, offset = (float(x - px + dx), float(y - py + dy)), ha = 'left', va = 'center',
                             spread = False, pin = True)
        if a['spread']:
            # A spread label's first line as drawn, back to where the whole label is placed
            op = next(op for k, op, _ in hits if k == (e.kind, e.axes, e.call, e.key) and op['kind'] == 'text')
            lines, size = a['s'].count('\n') + 1, a['size'] or ax.pal.tick_size
            lift = {'center': 0.5, 'bottom': 1.0}.get(a['va'], 0.0) * (lines - 1) * size * a['linespacing']
            turn = math.radians(a['rotation'])
            x, y = op['ctm'][4] + lift * math.sin(turn), op['ctm'][5] - lift * math.cos(turn)
            return self._put(e, offset = (float(x - px + dx), float(y - py + dy)), ha = a['_ha'], spread = False,
                             pin = True)
        return self._put(e, offset = (float(a['_dx'] + dx), float(a['dy'] + dy)), ha = a['_ha'], pin = True)

    def _put(self, element, **place):
        """A new figure with an Element where `place` says, as drag and a figure drawn again from other data put it: a
        page text's x and y, a legend's or a scale bar's loc, the nudge of a label naming a series, or what places an
        annotation beside its point."""
        e = element
        calls, texts, made = list(self._calls), [dict(t) for t in self._texts], _remade(self._made)
        ax = None if e.axes is None else self.axes[e.axes]
        if e.kind == 'text':
            texts[e.key].update(place)
            # A composed panel's own text moves on its panel too, as its region there is its page there
            for _, p, k in _brought(made, self._texts, e.key):
                p['texts'][k].update(place)
        elif e.kind == 'legend':
            _setting(calls, ax, 'legend', **place)
        elif e.kind == 'label':
            _setting(calls, ax, 'legend', base = {'loc': ax._legend_opts or 'direct', 'rest': ax._legend_fallback},
                     nudge = {**ax._nudge, e.key: place['nudge']})
        else:
            _rebind(calls, e.call, **place)
        fig = self._rebuilt(calls, texts, [self._title, self._subtitle], self.legible, made)
        fig._edits = importlib.import_module('.revision', __package__).noted(self, e, place, True, fig)
        return fig

    def with_data(self, *data, brackets = None, **panels):
        """The figure drawn again from new data, with all that made it what it is: its palette, page, and medium, its
        edits by hand, and its annotations, each at its own point. `data` is a table with the columns that the figure
        draws from, such as next month's DataFrame, or whatever its plot calls took as their data: groups by name, sets,
        or a graph. A figure of several tables takes as many, in the order in which it draws them, None for one that
        stays. A figure drawn from bare values, as most functions of a library draw, takes the same figure drawn again
        from the new data by the same code, or a file that one was saved to: everything is as in that one, and what was
        changed by hand in this one, in the editor or with edit and drag, comes along. Panels of a composed or a plain
        figure go by their letters, as in fig.with_data(b = table).

        An annotation follows the point it marks, by the name that the point has in the table, and leaves with it, and a
        text above a group stays above it. Groups keep their order and colors, and new ones come after them. A bracket's
        p-value was true of the old data, so brackets over data that changed leave, unless `brackets` gives each its new
        text or p-value, as {('WT', 'KO'): 0.02}, or as {('b', 'WT', 'KO'): 0.02} where several panels join them. A
        warning names what was written or drawn by hand and may no longer hold, such as 'n = 20', or limits that now cut
        values off, and vc.compare(old, new) tells what changed."""
        return importlib.import_module('.revision', __package__).with_data(self, data, brackets, panels)

    def source_data(self, path = None, name = ''):
        """The numbers behind every panel, as journals ask for them with a figure: {sheet: {table: {column: values}}},
        with a sheet per panel, called by its letter after `name`, as in 'Fig. 2b' for name = 'Fig. 2'. A plot of groups
        gives every value with its group and sample, and a table of what it draws of them, such as n, the mean, and its
        interval; a fit gives its points and its line, a heatmap its matrix in the order drawn, and a bracket whom it
        compares. Columns are called as the figure calls them. With a `path`, they are written as an Excel workbook
        (.xlsx), each sheet with its panel's heading and what its marks mean over the tables, or as a .zip of CSV files.
        vc.source_data puts all figures of a paper in one file."""
        found = importlib.import_module('.journal', __package__).tables(self, name)
        if path is not None:
            found.save(path)
        return found

    def legend_text(self, path = None, name = '', test = None, n = None, errorbar = None, stars = (0.05, 0.01, 0.001)):
        """A draft of the half of the figure's legend that says what its marks mean, panel by panel, in the words that
        journals ask for: what boxes, whiskers, bands, and error bars are, the exact n of every group, the cutoffs
        behind the stars, how a heatmap was clustered, and what scale bars measure, each defined once. What only you
        know comes in by name: `test`, the test behind the p-values, such as "two-sided Welch's t-test", `n`, what n
        counts, such as 'mice', or all of it, such as '5 mice per group', where a panel draws no values, and
        `errorbar`, what error bars drawn from given lengths are, such as 'sem', each for all panels or as {'b': ...}
        by letter; a warning names what is still missing. `stars` holds the cutoffs, as in vc.stars, and `name` the
        figure's number, as in 'Fig. 2'. For a figure laid out for a journal, statistics are written its way, such as
        s.e.m. and P in Nature's. With a `path`, a Word file (.docx) is written, with its letters in bold and its
        scripts in place. Returns the text."""
        return importlib.import_module('.journal', __package__).legend(self, path, name, test, n, errorbar, stars)

    def moves(self, element):
        """Whether drag moves an Element: an annotation, a label naming a series, a legend, a scale bar, or a page text,
        but no letter or heading that compose or panel set, which lie over their plots."""
        e = element
        if e.kind == 'marks':
            return self._calls[e.call][1] == 'scale_bar'
        if e.kind == 'text' and self._texts[e.key].get('lead'):
            return False
        return e.kind in DRAGGABLE and not (e.kind == 'text' and self._made and self._made[0] == 'compose' and
                                            e.key < self._made[6] and not any(_brought(self._made, self._texts, e.key)))

    def _panel_figures(self):
        """The figure each panel of a composed figure was, as a stand-in that in_palette draws, from what compose kept
        of it and the calls it brought, as they are now."""
        found, at, done = [], 0, 0
        for p in self._made[3]:
            stub, axes = Figure.__new__(Figure), [Axes.__new__(Axes) for _ in p['layout']]
            twins = {id(a): b for a, b in zip(self.axes[at:at + p['axes']], axes)}
            for a, ax, h in zip(self.axes[at:at + p['axes']], axes, p['layout']):
                ax._cell, ax._span, ax._fixed = h['cell'], h['span'], h['fixed']
                ax._share = {u: [axes[i] for i in g] for u, g in h['share'].items()}
                ax._align = {u: axes[i] for u, i in h['align'].items()}
                ax._inset = h.get('inset') and (axes[h['inset'][0]], *h['inset'][1:])
                ax._outer, ax._cats, ax._veil = a._outer, a._cats, a._veil
            swap = lambda v: (twins.get(id(v), v) if isinstance(v, Axes) else [swap(u) for u in v] if
                              type(v) is list and v and isinstance(v[0], Axes) else v)
            stub.axes, stub.pal, stub._medium, stub._zoom, stub._panels = axes, self.pal, None, 1.0, bool(
                p['made'] and p['made'][0] == 'compose')
            stub._calls = [(twins[id(ax)], name, tuple(map(swap, args)), {u: swap(v) for u, v in kw.items()})
                           for ax, name, args, kw in self._calls[done:done + p['calls']]]
            if p.get('scale'):
                _stretched(stub._calls, *(1.0 / v for v in p['scale']))
            stub._base, stub._grid, stub._held, stub.legible = p['size'], p['grid'], p['held'], p['legible']
            stub._title, stub._subtitle, stub._alt, stub._made = p['title'], p['subtitle'], p['alt'], p['made']
            stub._edits, stub._maker, stub._shaped, stub._flowed = p.get('edits', []), p.get('maker'), None, None
            stub._texts = [{u: [axes[i] for i in v] if u == 'panel' else v for u, v in t.items()} for t in p['texts']]
            if p['order']:
                stub.row_order, stub.col_order = p['order']
            at, done = at + p['axes'], done + p['calls']
            found.append(stub)
        return found

    def add_axes(self, rect, unit = 'fraction'):
        """Axes whose plot area is a fixed rectangle: (left, bottom, width, height) in figure fractions, or with
        unit = 'mm' (left, top, width, height) in millimeters from the page's top left, as a journal's layout is drawn.
        Their labels go around it."""
        if np.shape(rect) != (4, ) or not (np.isfinite(rect).all() and min(rect[2:]) > 0):
            raise ValueError('Axes take a rectangle of four numbers, (left, bottom, width, height), or (left, top, '
                             f'width, height) in millimeters, with a width and a height above zero, got {rect!r}')
        ax = Axes(self, self.pal)
        ax._fixed = (*rect, _unit(unit, ('fraction', 'mm')))
        self.axes.append(ax)
        return ax

    def add_subplot(self, nrows = 1, ncols = 1, index = 1, sharex = None, sharey = None, width_ratios = None,
                    height_ratios = None):
        """Axes in cell `index` (from 1, row by row) of an nrows x ncols grid of the page, as in matplotlib, laid out
        as `subplots` lays out its axes: its tick labels, names, title, and legend take exactly the room they need
        and the plot keeps the rest. Every call on one figure names the same grid, whose columns and rows take the
        width and height ratios given last. `sharex` and `sharey` are axes of the page whose limits, scale, ticks,
        and categories these share, as in subplots: the plot areas line up, and only the lowest of a column shows
        x's tick labels and name, only the first of a row y's. Axes that span cells take the first and the last of
        them, as add_subplot(2, 3, (1, 2)) does for two of the upper row. One number of three digits reads as
        matplotlib's: add_subplot(121) is add_subplot(1, 2, 1)."""
        if (ncols, index) == (1, 1) and 111 <= nrows <= 999:
            nrows, ncols, index = map(int, str(nrows))
        cells = index if isinstance(index, (tuple, list)) else [index]
        if not all(isinstance(v, (int, np.integer)) for v in (nrows, ncols, *cells)) or len(cells) not in (1, 2):
            raise ValueError('add_subplot takes whole numbers of rows and columns, and a cell or the first and the '
                             f'last of several, such as (1, 2), got {nrows!r}, {ncols!r}, and {index!r}')
        if self._grid is not None and tuple(self._grid[:2]) != (nrows, ncols):
            raise ValueError(f'This figure is a {self._grid[0]} x {self._grid[1]} grid, not {nrows} x {ncols}')
        first, last = cells[0], cells[-1]
        if not 1 <= first <= last <= nrows * ncols:
            raise ValueError(f'A {nrows} x {ncols} grid has cells 1 to {nrows * ncols}, got {index}')
        grid = self._grid or (nrows, ncols, [1] * ncols, [1] * nrows)
        self._grid = (nrows, ncols, _ratios(width_ratios, grid[2], 'width_ratios'),
                      _ratios(height_ratios, grid[3], 'height_ratios'))
        ax = Axes(self, self.pal)
        ax._cell, end = divmod(first - 1, ncols), divmod(last - 1, ncols)
        ax._span = end[0] - ax._cell[0] + 1, end[1] - ax._cell[1] + 1
        if min(ax._span) < 1:
            raise ValueError(f'Cell {last} of a {nrows} x {ncols} grid does not lie below and to the right of {first}')
        for other in (v for v in self.axes if v._cell):
            if all(a < b + n and b < a + m for a, m, b, n in zip(ax._cell, ax._span, other._cell, other._span)):
                raise ValueError(f'Cell {other._cell[0] * ncols + other._cell[1] + 1} of this grid has axes already, '
                                 'which new ones would lie over')
        self.axes.append(ax)
        for axis, other in (('x', sharex), ('y', sharey)):
            if other is None:
                continue
            if other not in self.axes or other._fixed is not None:
                raise ValueError(f'share{axis} takes axes of this figure\'s grid')
            group = sorted(other._share[axis] + [ax], key = self.axes.index)
            for a in group:
                a._share[axis], a._cats[axis] = group, group[0]._cats[axis]
                for name in ('lim', 'margin', 'scale', 'warp'):
                    setattr(a, f'_{axis}{name}', getattr(other, f'_{axis}{name}'))
                # As subplots labels them: x below the lowest of a column, y beside the first of a row
                a._outer[axis] = any((b._cell[1] == a._cell[1] and b._cell[0] > a._cell[0]) if axis == 'x' else
                                     (b._cell[0] == a._cell[0] and b._cell[1] < a._cell[1]) for b in group)
                if a._outer[axis]:
                    # Hidden from here on, as set_xlabel on such axes keeps it
                    setattr(a, axis + 'label', '')
        return ax

    def _own(self, axes):
        """Axes of this figure given as one of them, a list, or what subplots returns, as a list."""
        found = [axes] if isinstance(axes, Axes) else list(np.ravel(np.asarray(axes, dtype = object)))
        if not found or not all(any(ax is own for own in self.axes) for ax in found):
            raise ValueError('Give axes of this figure, one or a list of them')
        return found

    def _sheet(self, axes = None):
        """The page's (left, bottom, right, top), or those of the region that the `axes` of a composed panel take, on
        which what was placed on the panel's own page lies."""
        if axes is None:
            return 0.0, 0.0, self.width, self.height
        return (min(a._room[0] for a in axes), min(a._room[1] for a in axes),
                max(a._room[0] + a._room[2] for a in axes), max(a._room[1] + a._room[3] for a in axes))

    def _brought_by(self, call):
        """The axes of the innermost composed panel that plot call number `call` came with, None for a call of the
        page's own."""
        own, made, axes, calls = None, self._made, 0, 0
        while made and made[0] == 'compose':
            for p in made[3]:
                if calls <= call < calls + p['calls']:
                    own, made = [ax for ax in self.axes[axes:axes + p['axes']] if not ax._inset], p['made']
                    break
                axes, calls = axes + p['axes'], calls + p['calls']
            else:
                break
        return own

    def legend(self, loc = 'right', glyphs = None, of = None, entries = None, columns = None, width = None,
               size = None, ha = None, emphasis = None, unit = 'mm'):
        """One legend for the whole page, right of its plots, below them, or above them, under any heading, or with its
        top at (x, y), in millimeters from the page's top left: it names each series once, whichever axes show it, and
        takes the place of their own legends. `of` gives one to some of the axes, so that a page can hold several, such
        as one per panel. All else is as in Axes.legend: `entries` picks and orders the series it names, or names what
        was colored by hand, `columns` or `width` set its rows, `size` its type, and `emphasis` the names in bold. With
        'title', the figure's title and headings are the legend, as each series' name in them takes its color."""
        if not self.axes:
            raise ValueError('A legend needs axes whose series it names')
        of = list(self.axes) if of is None else self._own(of)
        own = {k: v for k, v in dict(entries = entries, columns = columns, width = width, size = size, ha = ha,
                                     emphasis = emphasis).items() if v is not None}
        own.update({} if unit == 'mm' else {'unit': unit})
        if loc == 'title':
            # Each axes looks for its own series in the titles
            for ax in of:
                ax.legend('title', glyphs = glyphs, **own)
            return self
        def box(ax):
            # Its left, top, right, and bottom, counted down the page, in cells or in the unit it was placed in
            if ax._cell:
                (row, col), (rows, cols) = ax._cell, ax._span
                return col, row, col + cols, row + rows
            x, y, w, h, held = ax._fixed
            return (x, y, x + w, y + h) if held == 'mm' else (x, -y - h, x + w, -y)
        # The axes it stands beside: the top one at the right, or the leftmost one at the bottom or the top
        corner = min([ax for ax in of if ax._cell] or [ax for ax in of if not ax._inset] or of, key = lambda ax: (
            0 if ax._inset else {'right': (-box(ax)[2], box(ax)[1]), 'below': (-box(ax)[3], box(ax)[0]),
                                 'above': (box(ax)[1], box(ax)[0])}.get(loc if isinstance(loc, str) else None, 0)))
        corner.legend(loc, glyphs = glyphs, of = of, **own)
        return self

    def text(self, x, y, s, size = None, color = 'ink', bold = None, ha = 'left', va = 'baseline', rotation = 0.0,
             unit = 'fraction', linespacing = 1.25, width = None):
        """Text on the page, outside any axes: at (x, y) in figure fractions from the lower left, or with unit = 'mm'
        in millimeters from the top left, with several lines `linespacing` sizes apart. Without a size it takes the
        palette's for axis names. `width`, in the same unit, breaks it at its words into lines no wider, about as long
        as each other, anew for each palette and medium."""
        # Only a color the palette knows and a place text can take, which would otherwise fail once saved
        self.pal.color(color)
        _check_place(ha, va)
        _check_type(size, rotation)
        x, y = _spotted(x, y)
        self._texts.append(dict(x = x, y = y, s = str(s), size = size, color = color, bold = bold,
                                ha = ha, va = va, rotation = rotation, unit = _unit(unit, ('fraction', 'mm')),
                                title = None, linespacing = linespacing,
                                **({} if width is None else {'width': _check_length('width', width)})))
        return self

    def letter(self, x, y, char, title = '', size = None, unit = 'mm', subtitle = '', title_size = None,
               width = None):
        """A panel's letter, bold and with its top at (x, y), in millimeters from the page's top left or with
        unit = 'fraction' in figure fractions, and an optional heading on its baseline beside it, in the palette's
        manner of axis names, with a subtitle under it in the size of its tick labels. Without a size the letter is
        three points larger than axis names, and the heading takes theirs, or `title_size`, with its subtitle in
        proportion. Headings start at one distance from their letters, so that those in a column line up, and break at
        their words where they would run past `width` from the letter, in the same unit. For axes on a grid, `panel`
        finds the place and makes the room."""
        more = dict(subtitle = str(subtitle), title_size = _check_length('title_size', title_size),
                    width = _check_length('width', width))
        x, y = _spotted(x, y)
        self._texts.append(dict(x = x, y = y, s = str(char), size = _check_length('size', size),
                                unit = _unit(unit, ('fraction', 'mm')), title = str(title),
                                **{k: v for k, v in more.items() if v}))
        return self

    def panel(self, axes, title = '', subtitle = '', letter = None, size = None):
        """Makes axes of the figure's grid one panel: its letter, its heading, and its subtitle stand at its top left,
        over the plots, which make room for them, as compose sets those of the figures it takes. `axes` is one or a
        list, such as axes[0] of subplots(2, 3) for its first row. Panels take the letters a, b, c, ... as they are
        made, unless `letter` names one or is empty for none. Heading and subtitle break at their words where the panel
        ends, and a legend above the same axes goes under them: fig.panel(axes[0], 'Transcriptomics', 'Two groups, six
        samples each') and fig.legend('above', of = axes[0]). Made again for the same axes, a panel takes the new
        heading. `size` sets the letter, as in `letter`."""
        axes = self._own(axes)
        if any(not ax._cell for ax in axes):
            raise ValueError('A panel takes axes on a grid, which make room for its heading; over axes placed by '
                             'add_axes, letter sets one')
        found = next((t for t in self._texts if t.get('under') and {*map(id, t['panel'])} == {*map(id, axes)}), None)
        if letter is None:
            # The one it has, or the next that no other has
            used = {t['s'] for t in self._texts if t.get('lead')}
            letter = found['s'] if found else next(v for v in map(_lettered, itertools.count()) if v not in used)
        made = dict(x = 0.0, y = 0.0, s = str(letter), size = _check_length('size', size), unit = 'mm',
                    title = str(title), subtitle = str(subtitle), panel = axes, lead = True, under = True)
        if found:
            found.update(made)
        else:
            self._texts.append(made)
        return self

    def _titles(self):
        """The title and the line under it as set, the title's size and how far its first line stands below the page's
        top, how far down the subtitle's first line and the plots follow it, and how wide they run. Lines break at
        their words where they would run off a page that cannot grow to hold them: one held to a window's size or a
        medium's width, and any past three times its own. On a page held to its size, a title that breaks is set at the
        largest size, down to that of the axis names, that leaves the plots their room (TITLE_SHARE), and where even
        that is too much, only the lines that fit, as is the subtitle."""
        pal = self.pal
        caps = bool(pal.extra.get('subtitle_caps'))
        room = self._base[0] - 36.0 if self._held else 3.0 * self._base[0] - 48.0
        top, track = self._type_range()[0] or math.inf, 0.9 if caps else 0.0
        most = TITLE_SHARE[1] * self._base[1] if self._held is True else math.inf
        subtitle, line = text.spaced(pal, self._subtitle, caps), 1.25 * min(pal.subtitle_size, top)
        if text.width(subtitle, pal.subtitle_size, pal.subtitle_bold, track) > room:
            subtitle = _first_lines(subtitle, pal.subtitle_size, pal.subtitle_bold, room,
                                    1 + max((most - 66.0) / line, 0), track)
        under = 20.0 + line * subtitle.count('\n') if subtitle else 0.0
        title, size, first, down = self._title, pal.title_size, 38.0, 0.0
        if not title:
            # A subtitle alone stands as high as a title would
            first = 18.0 - text.CAP_HEIGHT * (pal.title_size - pal.subtitle_size)
        if text.width(title, size, pal.title_bold) > room:
            least = min(size, max(pal.label_size, 9.0 * pal.spacing)) if self._held is True else size
            for size in np.linspace(size, least, 9):
                title = _wrap_words(self._title, size, pal.title_bold, room)
                # The first line's capitals keep their distance from the page's top
                first = 38.0 - text.CAP_HEIGHT * (pal.title_size - size)
                down = 1.25 * min(size, top) * title.count('\n')
                if first + 8.0 + down + under <= TITLE_SHARE[0] * self._base[1]:
                    break
            line = 1.25 * min(size, top)
            title = _first_lines(self._title, size, pal.title_bold, room,
                                 1 + max((most - first - 8.0 - under) / line, 0))
            down = line * title.count('\n')
        wide = max(text.width(title, size, pal.title_bold),
                   text.width(subtitle, pal.subtitle_size, pal.subtitle_bold, track))
        return title, subtitle, float(size), first, first + down + 20.0, first + 8.0 + down + under, wide

    def set_size(self, width, height):
        """A new size in inches, for a figure that follows a window: the page keeps exactly this size from now on, and
        labels that would otherwise widen it turn, thin out, or squeeze the plot."""
        self._base = self.width, self.height = width * 72.0, height * 72.0
        self._held, self._shaped, self._flowed = True, None, None
        return self

    def layout(self):
        """Settle limits, ticks, and positions now, for placing things by `Axes.page`; saving does this by itself."""
        self._layout()
        return self

    def _headed(self, t, room = None):
        """A panel letter's heading and subtitle as set within `room` points of the letter's left edge, by default on
        one line each: the heading, how far right of that edge it starts, the subtitle, how far right and how far under
        the letter's baseline its own first one starts, the sizes of both, and how far down their last line lies."""
        pal, size = self.pal, t['size'] or self.pal.label_size + 3.0
        large = t.get('title_size') or pal.label_size
        # A subtitle that compose takes from a figure is set as its heading is, which it runs on after where both fit
        after = whole = bool(t.get('lead') and not t.get('under'))
        # Under its own heading it takes the tick labels' size, and a little less than the heading's in any palette
        small, caps = large if whole else min(pal.tick_size / pal.label_size, 0.92) * large, bool(
            pal.extra.get('subtitle_caps'))
        track, tracked = 0.9 if pal.caps else 0.0, 0.9 if caps else 0.0
        head, sub = text.spaced(pal, t['title']), text.spaced(pal, t.get('subtitle', ''), caps)
        # Headings line up whatever their letters, as each starts past the widest of the page's letters of that size
        with text.family(pal.font):
            start = max(text.width(v['s'], size, True) for v in self._texts if v['title'] is not None and v['s'] and (
                v['size'] or pal.label_size + 3.0) == size) + 0.45 * size if t['s'] else 0.0
        x, fall = start, 0.0
        if after and head:
            x += text.width(head, large, pal.label_bold, tracking = track) + 0.6 * large
        if room is not None and (not after or x - start + (text.width(sub, small, False, tracking = tracked) if sub
                                                           else 0.0) > room - start):
            head = _wrap_even(head, large, pal.label_bold, room - start, track)
            sub, after = _wrap_even(sub, small, False, room - start, tracked), False
        if not after:
            x = start
            if head and sub:
                fall = 1.25 * large * (_extra_lines(head) + 1) if whole else (
                    1.25 * large * _extra_lines(head) + 0.85 * large + text.CAP_HEIGHT * small)
        return head, start, sub, x, fall, large, small, max(1.25 * large * _extra_lines(head),
                                                            fall + 1.25 * small * _extra_lines(sub))

    def _head_over(self, axes):
        """How far right on the page the heading over those axes starts, None where there is none."""
        first = min((ax._cell[1] for ax in axes if ax._cell), default = None)
        for t in sorted((t for t in self._texts if t.get('lead') and (t['title'] or t.get('subtitle'))),
                        key = lambda t: len(t['panel'])):
            if first == min(ax._cell[1] for ax in t['panel']) and all(any(a is ax for a in t['panel']) for ax in axes):
                found = self._heads.get(id(t)) or self._headed(t)
                return self._sheet(t['panel'])[0] + t['x'] * (UNITS['mm'] if t['unit'] == 'mm' else 1.0) + found[1]
        return None

    def _leads(self, placed):
        """Room for each panel's letter and heading over the plots in its top row, under those of a panel holding it,
        which go first and lie higher by what they take (`_drops`), and for a legend above its axes, which goes under
        the heading over them. Once the axes are `placed`, a heading too long for its panel breaks at its words, with
        its subtitle on lines of its own (`_heads`). True if the room changed."""
        pal, before = self.pal, [ax._lead for ax in self.axes]
        self._drops, self._heads = {}, {}
        for ax in self.axes:
            ax._lead = 0.0
        over = [(t['panel'], t) for t in self._texts if t.get('lead')] + [
            ([v for v in ax._served if v._cell], ax) for ax in self.axes if ax._legend_keep and
            ax._legend_loc == 'above' and ax._cell]
        for axes, t in sorted(over, key = lambda v: (-len(v[0]), isinstance(v[1], Axes))):
            top = min(a._cell[0] for a in axes)
            tops = [a for a in axes if a._cell[0] == top]
            drop = self._drops[id(t)] = max(a._lead for a in tops)
            if isinstance(t, Axes):
                more = (t._legend_grid()[1] if placed else t._legend_natural())[1] + 6.0 * pal.spacing
            else:
                x0, _, x1, _ = self._sheet(axes)
                found = self._heads[id(t)] = self._headed(t, x1 - x0 if placed else None)
                size = t['size'] or pal.label_size + 3.0
                more = text.CAP_HEIGHT * size + 0.3 * pal.label_size + 6.0 * pal.spacing + found[-1]
            for a in tops:
                a._lead = drop + more
        return any(abs(ax._lead - was) > 0.01 for ax, was in zip(self.axes, before))

    @_in_font
    def _layout(self):
        """Fit each axes into its grid cell, leaving exactly the room its labels need."""
        # Brackets stretch an axis shared by several, so all start over before any sets its limits
        for ax in self.axes:
            ax._lift, ax._lead, ax._merged = {'x': 1.0, 'y': 1.0}, 0.0, False
        # One legend that stands for several axes takes the place of theirs
        for ax in self.axes:
            for other in ax._served:
                other._merged = other._merged or other is not ax and len(other._served) == 1
        # Colors that the last layout made legible go back to what was drawn, as a moved color is no shade of its hue
        # any more, and checked again it would move once more, so that a second save wrote other colors
        for target, key, was in reversed(getattr(self, '_recolored', [])):
            target[key] = was
        self._recolored, self.adjusted = [], []
        for ax in self.axes:
            ax._limits()
        # A composed page shows a legend once: a legend whose every entry, label and swatch alike, a later one in
        # reading order shows too gives way to it, so the legend kept stands right of or below the panels it serves,
        # and one that adds entries stays. Of legends above their plots, where reading starts, the first is kept
        if self._panels:
            shown, found = set(), sorted((a for a in self.axes if a._cell and a._legend_keep and a._legend_loc),
                                         key = lambda a: a._cell)
            key = lambda e: (e[0], tuple(round(float(v), 3) for v in e[1]), e[2], repr(e[3]),
                             round(float(e[4] or 0), 3))
            for ax in [a for a in found if a._legend_loc == 'above'] + [a for a in found[::-1] if
                                                                       a._legend_loc != 'above']:
                every = {key(e) for e in ax._items() if e[2] != 'header'}
                if every and every <= shown:
                    ax._merged, ax._legend_keep, ax._legend_loc = True, [], None
                else:
                    shown |= {key(e) for e in map(ax._items().__getitem__, ax._legend_keep) if e[2] != 'header'}
        # What the last layout placed tells nothing of this one
        self._leads(False)
        # A first pass places the axes so that labels can be fitted to them, and later ones place them around the
        # result, with the y limits that the brackets need in their height
        for _ in range(5):
            self._place()
            lifted, led = [ax._fit_tops() for ax in self.axes], self._leads(True)
            if not any([ax._fit_labels() for ax in self.axes]) and not any(lifted) and not led:
                break
        if self.legible:
            self._legible()
            for ax in self.axes:
                for a, found in ax._suited() if ax._pictured() else ():
                    self._recolored += [(a, k, a.get(k)) for k in found]
                    a.update(found)

    def _legible(self):
        """Every text and mark meets APCA's contrast for what it is against the page (LC_TEXT for text that is read,
        LC_LARGE for large or heavy text, LC_MARK for marks that carry data), and colors of different hues that tell an
        axes' data apart stay CVD_MIN apart for every reader, as normal vision and protanopia, deuteranopia, and
        tritanopia see them; a hue's own shades differ in lightness, which all readers see. A color that fails takes the
        nearest of its hue's shades that passes, by lightness, or else its own hue at most 0.2 lighter or darker with
        most of its chroma, in every axes alike; colors from a scale, whose shades are data, and glyphs, which keep
        their own, stay as they are. A color that passes is never touched, so a figure checks out the same each time it
        is laid out, and a pale shade set on purpose stays as long as it can be seen."""
        pal = self.pal
        page = pal.color('paper')
        # The palette's own text, of which the axis lines and guides keep the colors they had
        if id(pal) not in _legibles:
            texts = {'tick_color': (pal.tick_color or pal.muted, LC_TEXT), 'label_color': (pal.label_color or pal.ink,
                     LC_TEXT), 'subtitle_color': (pal.subtitle_color or pal.muted, LC_TEXT), 'ink': (pal.ink, LC_TEXT),
                     'title_color': (pal.title_color or pal.ink, LC_LARGE if pal.title_size >= 24 else LC_TEXT)}
            fixed = {k: _css(legible(pal.color(c), page, target)) for k, (c, target) in texts.items()
                     if apca(pal.color(c), page) < target}
            _legibles[id(pal)] = (pal, replace(pal, **fixed) if fixed else pal,
                                  list(dict.fromkeys((_css(pal.color(texts[k][0])), v, 'contrast')
                                                     for k, v in fixed.items())))
            # The copy that the next layout starts from says what moved, too
            _legibles.setdefault(id(_legibles[id(pal)][1]), _legibles[id(pal)])
        _, self.pal, notes = _legibles[id(pal)]
        self.adjusted += [n for n in notes if n not in self.adjusted]
        for ax in self.axes:
            ax.pal = ax._sized(self.pal)
        # Each color to a millionth, as one worked out twice can differ by a rounding, and what it has moved to so far
        key, swap, why = lambda rgb: tuple(round(float(v), 6) for v in rgb), {}, {}
        now = lambda rgb: swap.get(rgb, rgb)
        hues = [[_hex(s) for s in hue] for hue in (pal.a, pal.b)]
        @functools.cache
        def hue(rgb):
            # Which of the palette's hues a color is a shade of, if any; a hue's shades differ in lightness, which every
            # reader sees, and are ordered so on purpose
            return next((i for i, h in enumerate(hues) if any(np.allclose(s, rgb, atol = 1e-3) for s in h)), None)
        @functools.cache
        def steps(rgb):
            # What a color can move to, nearest first in OKLab, as (distance, color, lightness, contrast): its own hue
            # at most 0.2 lighter or darker with most of its chroma, which keeps the palette's effects through
            # Palette.shades, or another shade of its hue where that is nearer
            L, C, h = _oklch(rgb)
            own = [] if hue(rgb) is None else [s for s in hues[hue(rgb)] if not np.allclose(s, rgb, atol = 1e-3)]
            moved = [_hex(_from_oklch(L + k * 0.02, C, h)) for k in range(-10, 11) if k and 0 <= L + k * 0.02 <= 1]
            ranked = sorted((float(np.linalg.norm(_oklab(v) - _oklab(rgb))), v) for v in
                            own + [v for v in moved if _oklch(v)[1] >= 0.6 * C])
            return [(d, tuple(float(u) for u in v), _oklch(v)[0], apca(v, page)) for d, v in ranked]
        # What every color the figure shows must reach, and the colors that tell each axes' data apart, in order: a
        # color moves in every axes alike, so it must do for all of them
        need, shown = {}, []
        for ax in self.axes:
            found = {}
            for a in ax.artists:
                # Labels that name a series take its color, made legible as they are drawn, and what lies on a picture
                # is seen against that (see Axes._suited)
                if a['kind'] == 'text' and a.get('direct') or ax._pictured() and a['kind'] in ('text', 'arrow'):
                    continue
                if a['kind'] == 'text' and not a.get('glyph'):
                    size, bold = a['size'] or ax.pal.tick_size, pal.text_bold if a['bold'] is None else a['bold']
                    colors, target = [a['rgb']], LC_LARGE if size >= 24 or bold and size >= 16 else LC_TEXT
                elif a['kind'] in LEVELS and a.get('alpha', 1.0) >= 1.0 and not a.get('mapped'):
                    # A mark with a rim is seen by whichever of its fill and rim stands out more against the page, as a
                    # ring's white fill or a dot's white rim must not count, nor be moved for everything of their color
                    colors = a['rgb'] if isinstance(a['rgb'], list) else [
                        max((v for v in (a['rgb'], (a.get('edge') or (None, ))[0]) if v is not None),
                            key = lambda v: abs(apca(v, page)), default = None)]
                    # A network's edge is a thin line among many, for which the palest shades that marks take are too
                    # faint
                    target = LC_MARK * (2 if a['kind'] == 'edges' else 1)
                    found.update((key(rgb), None) for rgb in colors if rgb is not None)
                else:
                    continue
                for rgb in (key(rgb) for rgb in colors if rgb is not None):
                    need[rgb] = max(need.get(rgb, 0.0), target)
            shown.append(list(found))
        # Where no step brings a color to what its text needs, its marks still get what marks need
        need.update({rgb: LC_MARK for group in shown for rgb in group if need[rgb] > LC_MARK and
                     max([apca(rgb, page)] + [v[3] for v in steps(rgb)]) < need[rgb]})
        def best(rgb, vision, strict = False):
            # The least change from the color as drawn that reaches its target beside the marks of every axes that shows
            # it as one (text may share a color with them), as they stand by now. It stays as far apart from its own
            # hue's colors for every reader as colors of different hues must (a clear of 0.03 had moved Aura's a1 next
            # to a2, two groups in one pink) and 0.03 clear of the rest, whose clashes for a reader the pass over hues
            # settles by moving whichever color needs the smaller change (holding a pale shade apart from another
            # hue's pale shade here had darkened it at its low chroma into a gray). That pass, `vision`, holds it apart
            # from the other hues' colors too, and keeps its place by lightness among its own hue's, as two categories
            # must never merge or trade places
            L, own = _oklch(rgb)[0], hue(rgb)
            beside = [(now(o), own is not None and hue(o) == own) for o in dict.fromkeys(
                o for group in shown if rgb in group for o in group if o != rgb)]
            for d, cand, lightness, contrast in steps(rgb):
                if contrast >= need[rgb] and all(
                        (apart(cand, o) >= CVD_MIN if kin or vision or strict else
                         np.linalg.norm(_oklab(cand) - _oklab(o)) >= 0.03) and
                        (not (vision and kin) or (lightness - _oklch(o)[0]) * (L - _oklch(o)[0]) > 0)
                        for o, kin in beside):
                    return d, cand
            return None
        # A color moved for contrast keeps 0.03 clear of other hues' colors and leaves their clashes for a reader to the
        # pass over hues; where that pass cannot settle one, the whole check runs again with every move held apart from
        # every color as far as different hues must be
        for strict in (False, True):
            swap.clear()
            why.clear()
            unsettled = False
            for rgb, target in need.items():
                found = best(rgb, False, strict) if apca(rgb, page) < target else None
                if found:
                    swap[rgb], why[rgb] = found[1], 'contrast'
            for group in shown:
                # Only colors of different hues can run together for a reader; of a pair that does, whichever needs the
                # smaller change moves
                sights = np.array([seen(now(rgb)) for rgb in group])
                for j in range(1, len(group)):
                    for _ in range(len(group)):
                        near = np.flatnonzero(np.linalg.norm(sights[:j] - sights[j], axis = 2).min(axis = 1) < CVD_MIN)
                        clash = [i for i in near if hue(group[i]) is None or hue(group[i]) != hue(group[j])]
                        if not clash:
                            break
                        options = [(*found, k) for k in [j] + clash if (found := best(group[k], True))]
                        if not options:
                            unsettled |= any(why.get(group[k]) == 'contrast' for k in [j] + clash)
                            break
                        _, cand, k = min(options, key = lambda v: (v[0], v[2]))
                        swap[group[k]], why[group[k]], sights[k] = cand, 'color vision', seen(cand)
            if not unsettled:
                break
        for rgb, cand in swap.items():
            if (_css(rgb), _css(cand), why[rgb]) not in self.adjusted:
                self.adjusted.append((_css(rgb), _css(cand), why[rgb]))
        if not swap:
            return
        recolor = lambda rgb: swap.get(key(rgb), rgb) if rgb is not None else None
        for ax in self.axes:
            for a in ax.artists:
                if isinstance(a.get('rgb'), (tuple, list)) and not a.get('mapped'):
                    self._recolored.append((a, 'rgb', a['rgb']))
                    a['rgb'] = [recolor(v) for v in a['rgb']] if isinstance(a['rgb'], list) else recolor(a['rgb'])
                if a.get('edge'):
                    self._recolored.append((a, 'edge', a['edge']))
                    a['edge'] = (recolor(a['edge'][0]), a['edge'][1])
            # Each entry in place, so that entries added after this layout stay
            for i, (s, rgb, *rest) in enumerate(ax.legend_items):
                if recolor(rgb) is not rgb:
                    self._recolored.append((ax.legend_items, i, ax.legend_items[i]))
                    ax.legend_items[i] = (s, recolor(rgb), *rest)
            # Entries given by hand name the colors of marks, and move with them
            for i, (s, rgb, *rest) in enumerate(ax._legend_given or ()):
                if recolor(rgb) is not rgb:
                    self._recolored.append((ax._legend_given, i, ax._legend_given[i]))
                    ax._legend_given[i] = (s, recolor(rgb), *rest)

    def _place(self):
        """Rectangles for all axes. Labels that would take most of a cell, or run off the page, widen the figure instead
        of squeezing the plot, as matplotlib's bbox_inches = 'tight' does."""
        titled = bool(self._title or self._subtitle)
        pad, gap, head = 16.0, 10.0, self._titles()[5] if titled else 10.0
        self.width, self.height = self._base
        if titled and not self._held:
            self.width = max(self.width, 32.0 + pad + self._titles()[-1])
        # Each axes' margins; on a composed page, plots whose cells start at one column or row, or end at one row,
        # take the widest of their margins there, so that their left edges, tops, and bottoms line up while every
        # cell keeps its size. Right edges stay free, as a legend or color bar there would push the plots beside
        # it aside
        margins = {id(ax): ax._margins() for ax in self.axes}
        celled = [ax for ax in self.axes if ax._fixed is None]
        if (self._panels or any(t.get('lead') for t in self._texts)) and self._grid is not None:
            edges = {}
            for ax in celled:
                l, r, b, t = margins[id(ax)]
                (row, col), (rs, cs) = ax._cell, ax._span
                for key, v in ((('l', col), l), (('b', row + rs - 1), b), (('t', row), t)):
                    if key[0] == 't' or not ax._pictured():
                        edges[key] = max(edges.get(key, v), v)
            for ax in celled:
                (row, col), (rs, cs) = ax._cell, ax._span
                # A picture stands flush with its panel's letter and keeps no room for its neighbors' tick labels
                l, r, b, _ = margins[id(ax)]
                margins[id(ax)] = (l, r, b, edges['t', row]) if ax._pictured() else (
                    edges['l', col], r, edges['b', row + rs - 1], edges['t', row])
        # The strips of a blot, one over the other, are as wide as each other, whatever stands beside each, and
        # pictures in a row start at one height
        framed = [ax for ax in celled if ax._pictured()]
        for ax in framed:
            l, r, b, t = margins[id(ax)]
            over = [margins[id(o)] for o in framed if (o._cell[1], o._span[1]) == (ax._cell[1], ax._span[1])]
            level = [margins[id(o)][3] for o in framed if o._cell[0] == ax._cell[0]]
            margins[id(ax)] = max(v[0] for v in over), max(v[1] for v in over), b, max(level)
        if self._grid is not None:
            nrows, ncols, wr, hr = self._grid
            extra = np.zeros((ncols, 2))
            aligned = any(len(group) > 1 for ax in self.axes for group in [*ax._share.values(), ax._served])
            # Letters, headings, and a legend above take their room from the page, not from their row's share of it,
            # which can be as thin as a clustermap's branches
            leads = np.array([max([ax._lead for ax in celled if ax._cell[0] == i], default = 0.0) for i in range(
                nrows)])
            # The rows of pictures alone, or of plots that keep their proportions, each as tall as they are at their
            # full width, which leaves no strip of the page empty; a page held to both its sides, as in a responsive
            # SVG, fits them into it
            inside = [[ax for ax in celled if ax._cell[0] <= i < ax._cell[0] + ax._span[0]] for i in range(nrows)]
            alone = [i for i, found in enumerate(inside) if self._held is not True and found and all(
                ax._shape() and ax._span[0] == 1 for ax in found)]
            for ax in self.axes:
                # A page held to its width, as a medium's column is, grows only taller, as far as the medium allows
                if ax._fixed is None and self._held is not True:
                    l, r, b, t = margins[id(ax)]
                    (row, col), (rs, cs) = ax._cell, ax._span
                    # What overhangs on the left goes into the first column of the axes, and on the right its last
                    extra[col, 0], extra[col + cs - 1, 1] = (max(extra[col, 0], ax._over[0]),
                                                             max(extra[col + cs - 1, 1], ax._over[1]))
                    share_w, share_h = sum(wr[col:col + cs]) / sum(wr), sum(hr[row:row + rs]) / sum(hr)
                    grow_w = (l + r) / PLOT_SHARE_MARGINS / share_w + 2 * pad + gap * (ncols - 1)
                    around = pad + head + gap * (nrows - 1) + leads.sum()
                    # Of which a cell over several rows holds those of all of them
                    t -= leads[row:row + rs].sum()
                    grow_h = (b + t) / PLOT_SHARE_MARGINS / share_h + around
                    # Axis names that would still not fit at their smallest
                    name_w, name_h = ax._axis_name_widths(LABEL_MIN)
                    grow_w = max(grow_w, (name_w + l + r) / share_w + 2 * pad + gap * (ncols - 1))
                    grow_h = max(grow_h, (name_h + b + t) / share_h + around)
                    tall = (self._medium.height * UNITS['mm'] / self._zoom if self._medium and self._medium.height else
                            self._base[1] * 3)
                    if not self._held:
                        self.width = min(max(self.width, grow_w), self._base[0] * 3)
                    if row not in alone:
                        self.height = max(self.height, min(grow_h, tall))
                    # Labels that must all show get the room they need, however much that is, and glyphs as much as
                    # the page may grow, before any is left out
                    glyphs = [bool(ax._tick_opts[axis].get('glyphs')) for axis in 'xy']
                    if ax.xrot and (ax.show_all[0] or glyphs[0]) and not self._held:
                        need = (ax._tick_need('x') + l + r) / share_w + 2 * pad + gap * (ncols - 1)
                        self.width = max(self.width, need if ax.show_all[0] else min(need, self._base[0] * 3))
                    if ax.show_all[1] or glyphs[1]:
                        need = (ax._tick_need('y') + b + t) / share_h + around
                        self.height = max(self.height, need if ax.show_all[1] else min(need, tall))
                    elif not ax._tick_opts['y'].get('fit', True):
                        # Names that all stay, which margins shared by rows leave their share of the rest
                        need = ax._tick_need('y') / share_h + around + (sum(max([margins[id(v)][2] for v in celled if (
                            v._cell[0] + v._span[0] - 1 == i)], default = 0.0) + max([margins[id(v)][3] - leads[
                                i] for v in celled if v._cell[0] == i], default = 0.0) for i in range(
                                    nrows)) if aligned else (b + t) / share_h)
                        self.height = max(self.height, min(need, tall))
            total_w = self.width - 2 * pad - gap * (ncols - 1)
            total_h = self.height - pad - head - gap * (nrows - 1)
            cw = np.asarray(wr, float) / sum(wr) * total_w
            ch = np.asarray(hr, float) / sum(hr) * (total_h - leads.sum()) + leads
            # Axes that share an axis line up: each column takes its widest margins, each row its tallest, and the plot
            # areas divide what is left by the ratios
            if aligned:
                sides, levels = np.zeros((ncols, 2)), np.zeros((nrows, 2))
                for ax in self.axes:
                    if ax._fixed is None:
                        l, r, b, t = margins[id(ax)]
                        # An axes spanning cells meets the left of its first column and the right of its last, the
                        # bottom of its last row and the top of its first
                        (row, col), (rs, cs) = ax._cell, ax._span
                        sides[col, 0], sides[col + cs - 1, 1] = max(sides[col, 0], l), max(sides[col + cs - 1, 1], r)
                        end = row + rs - 1
                        levels[end, 0], levels[row, 1] = max(levels[end, 0], b), max(levels[row, 1], t)
                for ax in celled:
                    (row, col), (rs, cs) = ax._cell, ax._span
                    margins[id(ax)] = (sides[col, 0], sides[col + cs - 1, 1], levels[row + rs - 1, 0], levels[row, 1])
                cw = np.asarray(wr, float) / sum(wr) * (total_w - sides.sum()) + sides.sum(axis = 1)
                ch = np.asarray(hr, float) / sum(hr) * (total_h - levels.sum()) + levels.sum(axis = 1)
            self.width += extra.sum()
            def across(ax):
                # A cell spanning columns takes the gaps between them and what they grew by inside it
                col, cs = ax._cell[1], ax._span[1]
                return cw[col] if cs == 1 else (sum(cw[col:col + cs]) + gap * (cs - 1) + extra[col:col + cs].sum()
                                                - extra[col, 0] - extra[col + cs - 1, 1])
            if alone:
                for i in alone:
                    # A plot, unlike a picture, makes its row no taller than its share of the page's longer side
                    most = max(self._base) * hr[i] / sum(hr) - pad - head
                    ch[i] = max(min(ax._proportioned(max(across(ax) - l - r, 10.0), math.inf)[1], math.inf if (
                        ax._pictured()) else max(most - b - t, 10.0)) + b + t for ax, (l, r, b, t) in (
                            (ax, margins[id(ax)]) for ax in inside[i]))
                most = self._medium.height * UNITS['mm'] / self._zoom if self._medium and self._medium.height else (
                    3 * max(self._base))
                rest = pad + head + gap * (nrows - 1)
                # Where the page would be taller than it may, the pictures share what there is
                ch[alone] *= min(1.0, max(most - rest - (sum(ch) - sum(ch[alone])), 10.0) / sum(ch[alone]))
                self.height = rest + float(sum(ch))
            # What each row took, with the gap under it, for compose
            self._heights = [float(v) + gap for v in ch]
        for ax in self.axes:
            l, r, b, t = margins[id(ax)]
            if ax._inset:
                ax._room = (0.0, 0.0, self.width, self.height)
            elif ax._fixed is not None:
                fx, fy, fw, fh, unit = ax._fixed
                mm = UNITS['mm']
                ax.rect = ((fx * mm, self.height - (fy + fh) * mm, fw * mm, fh * mm) if unit == 'mm' else
                           (fx * self.width, fy * self.height, fw * self.width, fh * self.height))
                ax._room = (0.0, 0.0, self.width, self.height)
            else:
                (row, col), (rs, cs) = ax._cell, ax._span
                cx = pad + sum(cw[:col]) + gap * col + extra[:col].sum() + extra[col, 0]
                cy = pad + sum(ch[row + rs:]) + gap * (nrows - row - rs)
                wide = across(ax)
                tall = ch[row] if rs == 1 else sum(ch[row:row + rs]) + gap * (rs - 1)
                ax.rect = (cx + l, cy + b, max(wide - l - r, 10.0), max(tall - b - t, 10.0))
                ax._room = (cx, cy, wide, tall)
                ax._legend_y = cy + 10.0
        # A picture or a plot with an aspect keeps its proportions, from the top left of its room, and one right under
        # another moves up to it where no plot beside them starts there
        risen = {}
        for ax in sorted((v for v in self.axes if v._shape() and not v._inset), key = lambda v: v._cell or (0, 0)):
            x, y, w, h = ax.rect
            pw, ph = ax._proportioned(w, h)
            up = 0.0
            if ax._cell:
                (row, col), (rs, cs) = ax._cell, ax._span
                level = [o for o in celled if o._cell[0] == row]
                up = risen.get((row, col, cs), 0.0) if level == [ax] else 0.0
                risen[row + rs, col, cs] = up + h - ph
                ax._room = (ax._room[0], ax._room[1] + up, *ax._room[2:])
            ax.rect = (x, y + up + h - ph, pw, ph)
        # Dendrograms share their matrix's rows or columns, whatever room its labels took
        for ax in self.axes:
            for axis, other in ax._align.items():
                x, y, w, h = ax.rect
                ox, oy, ow, oh = other.rect
                ax.rect = (ox, y, ow, h) if axis == 'x' else (x, oy, w, oh)
        for ax in self.axes:
            if ax._inset:
                ax.rect = ax._inset_rect(margins[id(ax)])
                if ax._shape() and not ax._pictured():
                    x, y, w, h = ax.rect
                    pw, ph = ax._proportioned(w, h)
                    ax.rect = (x + (w - pw) / 2, y + (h - ph) / 2, pw, ph)
            if ax._polar:
                # Its circle takes the largest square there, in the middle
                x, y, w, h = ax.rect
                ax.rect = (x + max(w - h, 0.0) / 2, y + max(h - w, 0.0) / 2, min(w, h), min(w, h))

    def _width_unlabeled(self):
        """The width of the settled page without the room glycan labels took on its right. Only the last column's growth
        can go, as earlier ones have other columns to their right and axes at fixed fractions move with the page."""
        if self._grid is None or any(ax._fixed is not None and not ax._inset for ax in self.axes):
            return self.width
        last = [ax for ax in self.axes if ax._cell and ax._cell[1] + ax._span[1] == self._grid[1]]
        grown = max([ax._over[1] for ax in last], default = 0.0)
        needed = max([ax._over_plain for ax in last], default = -math.inf)
        return min(self.width, max(self.width - grown, self.width + needed))

    @_in_font
    def _canvas(self, stamp_dpi = None, marker_forms = False, layout = True, shapes = False, hover = False,
                shadow = False):
        """Everything drawn onto a fresh display list; `stamp_dpi` names a raster output, where many discs become an
        image, `marker_forms` a PDF, where markers of one size can be one stored shape, `shapes` PowerPoint, where each
        op notes what drew it, which names its shape, `hover` an interactive SVG, where each mark also notes its
        names and hover text, and `shadow` the pass that the soft shadow is made from, which leaves out what casts
        none."""
        if layout:
            self._layout()
        c = pdfwrite.Canvas(BytesIO(), pagesize = (self.width, self.height))
        c.stamp_dpi = stamp_dpi
        c.marker_forms = marker_forms
        c.shapes = shapes or hover
        c.hover = hover
        c.shadow = shadow
        pal = self.pal
        # Lines no thinner than a medium takes, in the page's own points (see marks._style)
        c.thinnest, c.paper = (self._medium.min_line / self._zoom if self._medium else 0.0), pal.color('paper')
        for i, ax in enumerate(self.axes):
            n = len(c.ops)
            ax._draw_axes(c, True)
            marks.tag(c, n, scope = ('a%d' % i, 'frame'))
        written = []
        for i, ax in enumerate(self.axes):
            n = len(c.ops)
            if ax._inset and ax._inset[0] not in written:
                # An inset covers the text of its axes as it does their marks
                written.append(ax._inset[0])
                written[-1]._draw_text(c)
                marks.tag(c, n, scope = ('a%d' % self.axes.index(written[-1]), 'text'))
                n = len(c.ops)
            ax._draw_marks(c)
            marks.tag(c, n, scope = ('a%d' % i, 'marks'))
        for i, ax in enumerate(self.axes):
            n = len(c.ops)
            ax._draw_axes(c, False)
            marks.tag(c, n, scope = ('a%d' % i, 'frame'))
        if self._title or self._subtitle:
            title, subtitle, size, first, second, _, _ = self._titles()
            # The first axes to name a series gives its name's color
            inks = {k: v for ax in self.axes[::-1] for k, v in ax._title_inks().items()}
            n = len(c.ops)
            text.draw(c, 30.0, self.height - first, title, size, _around(pal, pal.color(
                pal.title_color or pal.ink), title, inks), pal.title_bold, named = inks)
            marks.tag(c, n, name = 'title')
            if subtitle:
                n = len(c.ops)
                text.draw(c, 30.0, self.height - second, subtitle, pal.subtitle_size,
                          _around(pal, pal.color(pal.subtitle_color or pal.muted), subtitle, inks), pal.subtitle_bold,
                          tracking = 0.9 if pal.extra.get('subtitle_caps') else 0.0, named = inks)
                marks.tag(c, n, name = 'subtitle')
        for i, ax in enumerate(self.axes):
            n = len(c.ops)
            if ax not in written:
                ax._draw_text(c)
                marks.tag(c, n, scope = ('a%d' % i, 'text'))
        for k, t in enumerate(self._texts):
            # A composed panel's texts are placed on its own region, the cells its axes take, as on a page of its own
            x0, y0, x1, y1 = self._sheet(t.get('panel'))
            x, y = ((x0 + t['x'] * UNITS['mm'], y1 - t['y'] * UNITS['mm']) if t['unit'] == 'mm' else
                    (x0 + t['x'] * (x1 - x0), y0 + t['y'] * (y1 - y0)))
            room = t.get('width') and t['width'] * (UNITS['mm'] if t['unit'] == 'mm' else x1 - x0)
            n = len(c.ops)
            if t['title'] is None:
                size, bold = t['size'] or pal.label_size, pal.text_bold if t['bold'] is None else t['bold']
                text.draw(c, x, y, _wrap_even(t['s'], size, bold, room) if room else t['s'], size,
                          pal.color(t['color']), bold, t['ha'], t['va'], t['rotation'], linespacing = t['linespacing'])
                marks.tag(c, n, page = k)
                continue
            y -= self._drops.get(id(t), 0.0)
            size = t['size'] or pal.label_size + 3.0
            # Panel letters stand apart from a medium's largest type, as journals set them larger
            with text.family(pal.font):
                text.draw(c, x, y, t['s'], size, pal.color(pal.title_color or pal.ink), True, va = 'top')
            # The heading starts on the letter's baseline, past the letter, and its subtitle after it or under it
            head, start, under, after, fall, large, small, _ = self._heads.get(id(t)) or self._headed(t, room)
            base = y - text.CAP_HEIGHT * size
            inks = {k: v for ax in (t['panel'] if t.get('lead') else ())[::-1] for k, v in ax._title_inks().items()}
            text.draw(c, x + start, base, head, large, _around(pal, pal.color(
                pal.label_color or pal.ink), head, inks), pal.label_bold, tracking = 0.9 if pal.caps else 0.0,
                      named = inks)
            text.draw(c, x + after, base - fall, under, small, _around(pal, pal.color(
                pal.subtitle_color or pal.muted), under, inks), False,
                      tracking = 0.9 if pal.extra.get('subtitle_caps') else 0.0, named = inks)
            marks.tag(c, n, page = k, **({'name': 'panel ' + (t['s'] or t['title'])} if t.get('lead') else {}))
        # What the shadow falls on comes first (see _lay_shadow)
        c.ops.sort(key = lambda op: not op.get('ground'))
        return c

    def _shadow(self, dpi, layout = True):
        """The palette's soft shadow for an output at `dpi`: its straight-alpha RGBA at no more than SHADOW_DPI, the
        (top, bottom, left, right) box on the output's own pixel grid where some alpha survives rounding, beyond which
        it can be left out, the output's rows and columns, and the page's drawing state. None for a palette without one
        or a page without marks."""
        if not (self.pal.shadow or self.pal.shine):
            return None
        res = min(dpi, SHADOW_DPI)
        c = self._canvas(stamp_dpi = res, layout = layout, shadow = True)
        marks = [op for op in c.ops if op.get('mark') and (self.pal.shadow or op.get('shines'))]
        if not marks:
            return None
        arr = _shadow_layer(marks, self.width, self.height, res, self.pal.shadow, self.pal.shine)
        seen = arr[..., 3] * 255.0 + 0.5 >= 1.0
        ys, xs = np.flatnonzero(seen.any(axis = 1)), np.flatnonzero(seen.any(axis = 0))
        if not len(ys):
            return None
        sc = dpi / 72.0
        h, w = int(round(self.height * sc)), int(round(self.width * sc))
        fy, fx = h / arr.shape[0], w / arr.shape[1]
        y0, y1 = max(0, int((ys[0] - 0.5) * fy - 0.5)), min(h, int((ys[-1] + 1.5) * fy + 0.5) + 1)
        x0, x1 = max(0, int((xs[0] - 0.5) * fx - 0.5)), min(w, int((xs[-1] + 1.5) * fx + 0.5) + 1)
        return arr, (y0, y1, x0, x1), h, w, c.state

    def _shadow_op(self, dpi, layout = True):
        """The palette's soft shadow as an image op at no more than SHADOW_DPI to go under everything else, for PDF and
        SVG, or None."""
        found = self._shadow(min(dpi, SHADOW_DPI), layout)
        if found is None:
            return None
        arr, (y0, y1, x0, x1), h, w, state = found
        px = [(arr[y0:y1, x0:x1, k] * 255.0 + 0.5).astype(np.uint8) for k in range(4)]
        sc = min(dpi, SHADOW_DPI) / 72.0
        return dict(state, kind = 'image', w = x1 - x0, h = y1 - y0, rgb = np.dstack(px[:3]).tobytes(),
                    alpha = px[3].tobytes(), ctm = ((x1 - x0) / sc, 0.0, 0.0, (y1 - y0) / sc, x0 / sc, (h - y1) / sc))

    def _shadow_under(self, dpi):
        """The palette's soft shadow for a raster output, as the premultiplied layer that glycorender lays under the
        page: (top, left, planes) on the output's own pixels, scaled up from SHADOW_DPI where finer, or None."""
        found = self._shadow(dpi, False)
        if found is None:
            return None
        arr, (y0, y1, x0, x1), h, w, _ = found
        out = np.empty((4, y1 - y0, x1 - x0), np.float32)
        # In 8 bits, as an image would carry it, then premultiplied as glycorender would composite that image: a soft
        # gradient then keeps runs of equal values, which pack far smaller than values rounded pixel by pixel. A plane
        # and a band of rows per thread, as the whole page is millions of pixels each
        step = max(1, -(-(y1 - y0) // 3))
        def plane(job):
            k, r0 = job
            r1 = min(y1, r0 + step)
            v = arr[r0:r1, x0:x1, k] if dpi <= SHADOW_DPI else marks._upscale(arr[..., k], h, w, (r0, r1, x0, x1))
            v = np.multiply(v, 255.0, dtype = np.float32)
            v += 0.5
            np.take(BYTES, v.astype(np.uint8), out = out[k, r0 - y0:r1 - y0])
        def premultiply(job):
            k, r0 = job
            out[k, r0 - y0:r0 - y0 + step] *= out[3, r0 - y0:r0 - y0 + step]
        with raster.workers(12) as pool:
            list(pool.map(plane, [(k, r0) for k in range(4) for r0 in range(y0, y1, step)]))
            list(pool.map(premultiply, [(k, r0) for k in range(3) for r0 in range(y0, y1, step)]))
        return y0, x0, out

    def _raster(self, dpi, background):
        """The page's pixels at `dpi`, with its soft shadow computed on a thread beside the drawing and laid under it;
        they share nothing once laid out, and numpy releases the GIL for most of its work."""
        self._layout()
        grounds = any(a['kind'] == 'grounds' and a['flow']['groups'] for ax in self.axes for a in ax.artists)
        with raster.workers(1) as pool:
            # Without a layout of its own, which would move things while they are drawn
            shadow = pool.submit(self._shadow_op, dpi, False) if grounds else pool.submit(self._shadow_under, dpi)
            ops = _smoothed(self._canvas(stamp_dpi = dpi, layout = False).ops, dpi)
            return raster.render(_lay_shadow(ops, shadow.result()) if grounds else ops, self.width, self.height,
                                 dpi / 72.0, dpi / 72.0, self.pal.color(background),
                                 under = None if grounds else shadow.result)

    def to_png(self, dpi = 300.0, background = 'paper', press = None):
        """PNG bytes; background is any color, by default the palette's page, and None keeps the page transparent.
        With a `press` (see to_pdf), a soft proof: the page as that press prints it, with its paper as white. Where
        marks are translucent, a PDF/X blends inks and the proof light, so such a mark can print a little off it."""
        page = self._raster(dpi * self._zoom, background)
        if press:
            ink = _press(press)
            cmyk, back = _separations(page, ink)
            page[..., :3] = (np.clip(_srgb(ink.lab(cmyk)), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)[back].reshape(
                page.shape[:2] + (3,))
        said = ((('Title', self._name()), ) if self._title else ()) + (('Description', self._told()), )
        return raster.encode_png(page, said, (dpi, dpi))

    def to_rgba(self, dpi = 144.0, background = 'paper'):
        """The page as an array of shape (rows, columns, 4) of 8-bit RGBA, first row at the top, for showing it in a
        window without encoding a PNG; background is any color, by default the palette's page, and None keeps the page
        transparent."""
        page = self._raster(dpi * self._zoom, background)
        return page if page.shape[2] == 4 else np.dstack([page, np.full(page.shape[:2], 255, np.uint8)])

    def display_list(self, layout = True):
        """The page as glycorender's display list, each op in page points with its own state, for a window that paints
        with a painter of its own, which is much faster at high resolution; a palette's soft shadow and its page's color
        are not part of it. layout = False takes the page as `layout` last settled it."""
        return self._canvas(layout = layout).ops

    def _shapes(self):
        """The display list that PowerPoint's shapes are made from, each op noting what drew it, without the soft
        shadow, which each mark casts there as PowerPoint's own."""
        return self._canvas(shapes = True).ops

    def to_pptx(self, morph = 1.5):
        """A PowerPoint file of one slide as large as the page, in native shapes: text stays text in the palette's font,
        to edit in place; the palette is the deck's theme, its ink, muted text, page, and faint guides the theme's text
        and background colors and the six shades that series take first its accents, in the order an Office chart
        gives them, so that a deck's own theme or the Design tab recolors the figure as it does a chart; and every shape
        is named after what it draws, so that Morph carries one figure into the next (see vc.deck)."""
        from .drawingml import deck
        return deck([self], morph = morph)

    def to_pdf(self, press = None):
        """PDF bytes, with marks and text as vector; only a blurred shadow and very large heatmaps are images. With a
        `press`, a PDF/X-4 for print in that press's CMYK, with its ICC profile as the output intent: True for U.S. web
        offset on coated paper (CGATS TR 001, SWOP), or a printer's or a journal's own profile as a path or a Press.
        Every color goes through Press.separate, so that one the press cannot print keeps its lightness and hue and
        gives up only the chroma it must, rather than whatever a print shop's conversion would make of it."""
        return self._pdf(press)[0]

    def _page(self, press = None, marker_forms = False):
        """The page as print takes it, PDF and EPS alike: the palette's soft shadow under everything, the page's own
        color under that where it is not white, as such a page is white unless something covers it, every op's
        transform, its clips' too, scaled by a medium's zoom, which scales lines, gradients, and stored markers with
        it, and with a `press` every color through its separations."""
        self._layout()
        op = self._shadow_op(SHADOW_DPI, False)
        c = self._canvas(marker_forms = marker_forms, layout = False)
        # A tagged PDF, whose one figure the alt text describes
        c.setAlt(self._told())
        if self._title:
            c.setTitle(self._name())
        if press:
            c.cmyk = _press(press).separate
        c.ops = _lay_shadow(c.ops, op)
        if self.pal.color('paper') != (1.0, 1.0, 1.0):
            marks.polygon(c, [0.0, self.width, self.width, 0.0], [0.0, 0.0, self.height, self.height],
                          self.pal.color('paper'))
            c.ops.insert(0, c.ops.pop())
        if self._zoom != 1.0:
            z = self._zoom
            big = lambda m: tuple(v * z for v in m)
            c.ops = [dict(op, ctm = big(op['ctm']), clip = op.get('clip') and tuple((box, big(m)) for box, m in
                                                                                    op['clip'])) for op in c.ops]
            c.width, c.height = self.width * z, self.height * z
        return c

    def _name(self):
        """The figure's title as one line of plain text, as a file's metadata names it, or 'Figure'."""
        return text.clean(''.join(t for t, _, _ in text.runs(self._title.split('\n')[0]))) or 'Figure'

    def to_eps(self, dpi = 300.0, press = None):
        """Encapsulated PostScript bytes (EPSF-3.0), for a journal or an editor that asks for EPS: marks, gradients,
        and lines as vector, and text as text in the palette's font, embedded. PostScript has no transparency, so a
        region where anything is translucent, such as a soft shadow, Lumen's glow, or a band of a density field, is
        drawn with everything under it as one image at `dpi` on the printed page, exactly as the PNG draws it, and
        everything above it stays vector. With a `press` (see to_pdf), every color is that press's CMYK."""
        # An EPS file's header holds Latin-1, which a title in Greek is not
        title = self._name().encode('latin-1', 'replace').decode('latin-1')
        return self._page(press, True).to_eps(dpi, title, 'viscose')

    def to_tiff(self, dpi = 300.0, background = 'paper', press = None, compression = 'lzw'):
        """TIFF bytes at `dpi`, as journals take raster figures: LZW-compressed by default, which every reader takes,
        or compression = 'deflate', faster and smaller, or 'none'. `background` is as for to_png, and None keeps the
        page transparent; with a `press` (see to_pdf), the pixels are that press's CMYK, with its ICC profile."""
        return self._tiff(dpi, background, press, compression)

    def _tiff(self, dpi, background, press, compression, extra = ()):
        """TIFF bytes as to_tiff makes them, with `extra` private tags, such as the figure's source."""
        page = self._raster(dpi * self._zoom, background)
        if not press:
            return raster.encode_tiff(page, (dpi, dpi), compression, extra = extra, description = self._told())
        if background is None:
            raise ValueError('A TIFF in CMYK is printed on paper, so it needs a background')
        ink = _press(press)
        cmyk, back = _separations(page, ink)
        page = (np.clip(cmyk, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)[back].reshape(page.shape[:2] + (4,))
        return raster.encode_tiff(page, (dpi, dpi), compression, cmyk = True, icc = ink.icc(), extra = extra,
                                  description = self._told())

    def _pdf(self, press = None, made = None, force = False):
        """PDF bytes as to_pdf makes them, carrying the source that the future `made` gives, if it comes (see
        _carried), as an attachment, and why it stays out if it does."""
        target = BytesIO()
        c = self._page(press, True)
        c.target = target
        if press:
            ink = _press(press)
            c.pdfx = dict(profile = ink.icc(), condition = ink.condition, info = ink.info, registry = ink.registry,
                          title = self._name(), creator = 'viscose')
        # The file without its source, written only when a large source has to be weighed against it
        bare = []
        def size():
            c.save()
            bare.append(target.getvalue())
            return len(bare[0])
        carried, why = _carried(made, force, size)
        if carried is None and bare:
            return bare[0], why
        target.seek(0)
        target.truncate()
        if carried:
            c.attachments = [dict(name = SOURCE_NAME, data = carried[0], packed = carried[1], mime = SOURCE_MIME,
                                  description = SOURCE_ABOUT, relationship = 'Source')]
        c.save()
        return target.getvalue(), why

    def _svg_page(self, hover = False):
        """The display list that to_svg writes, the shadow under everything, and apart from it the glycan labels; with
        `hover`, each op notes what drew it, for an interactive SVG."""
        self._layout()
        op = self._shadow_op(SHADOW_DPI, False)
        c = self._canvas(hover = hover, layout = False)
        # Its title and alt text, which a screen reader announces
        c.setAlt(self._told())
        if self._title:
            c.setTitle(self._name())
        c.ops = _lay_shadow(c.ops, op and (dict(op, shadow = True) if hover else op))
        labels = [o for o in c.ops if o.get('label')]
        c.ops = [o for o in c.ops if not o.get('label')]
        return c, labels

    def _themes(self, themes):
        """The figure in its light palette and in that palette's dark version, on the page color `themes` names or the
        dark version's own, both drawn again by in_palette, which dark mode must leave alone while it runs, and both
        with the room of the dark page's sticker cuts around glyphs, so that they share one page."""
        pal = next((was for was, made, _ in _legibles.values() if made is self.pal), self.pal)
        paper = None if themes is True else themes
        light = next((was for was, made in _darks.values() if made is pal), None) if pal.is_dark else pal
        if light is None:
            raise ValueError(f'An SVG in both themes needs the light palette that {pal.name!r} is the dark version '
                             'of, and this one was made by hand; draw the figure in a light palette instead')
        with _light():
            # A figure drawn dark keeps its own page, such as a console's surface, unless given another
            dark = pal if pal.is_dark and paper is None else light.dark(paper)
            pair = self.in_palette(light), self.in_palette(dark)
        # One page for both, so the light one leaves the room of the dark one's sticker cuts too
        for fig in pair:
            fig._stickers = True
        return pair

    def to_svg(self, themes = False, interactive = False, dark_when = None, responsive = None):
        """SVG text on the palette's page, with text as outlines and images embedded. themes = True writes the figure in
        its palette and that palette's dark version (Palette.dark) at once, as one drawing whose colors follow the
        reader's light or dark mode through CSS, on a website, on GitHub, or in docs alike; a color for `themes` is the
        dark page's, such as the site's own dark background. Whatever reads no CSS, as most editors, sees the light
        page. A page with a theme switch of its own names its dark state in `dark_when`, a CSS selector such as
        'body.quarto-dark' (several separated by commas), and the figure inline in it then follows that switch instead
        of the reader's system. interactive = True adds a few lines of script and style, with no library: the pointer
        over a point, bar, box, cell, or line shows what it is and its values, and lights up everything of the same
        names in every panel, a sample by its `names` across a PCA, a heatmap's column, and its points over boxes alike,
        a series or a category by its label, and so in every other interactive figure on the same page, while the rest
        of each panel that holds one fades. It works where the SVG runs as a document or inline in a page, not as an
        <img>, and the page in print, in an editor, or in an <img> is the figure as drawn. `responsive` names one or
        more media for smaller or larger screens, such as 'phone' (see vc.media): the SVG then holds the figure laid out
        for each on a page of the same proportions, and the width it is shown at picks the one whose printed width lies
        nearest, as an <img> on a website or on GitHub, while inline in a page the page's own width does; what reads no
        CSS sees the figure as drawn."""
        if dark_when is not None and not themes:
            raise ValueError('dark_when names when the dark theme of an SVG in both themes shows, so it needs '
                             'themes = True')
        _selector(dark_when)
        if responsive:
            # The page as drawn, and for each medium the figure laid out for it on a page of the same proportions,
            # held to it, so each fills the drawing's box; each shows where the width the drawing is shown at lies
            # nearer its own printed width than any other's
            first = self.to_svg(themes, interactive, dark_when)
            # Its page as laid out, which its labels, or room for a dark page's sticker cuts, may have grown
            width, height = map(float, re.search(r'viewBox="0 0 (\S+) (\S+)"', first).groups())
            pages = [(first, width * self._zoom)]
            for found in [responsive] if isinstance(responsive, (str, Medium)) else responsive:
                fig = self.for_medium(found)
                fig._base, fig._held = (fig._base[0], fig._base[0] * height / width), True
                pages.append((fig.to_svg(themes, interactive, dark_when), fig._base[0] * fig._zoom))
            order = sorted(range(len(pages)), key = lambda i: pages[i][1])
            cuts = [(pages[i][1] + pages[j][1]) / 2 for i, j in zip(order, order[1:])]
            rules, nested = [], []
            for rank, i in enumerate(order):
                within = ['(min-width:%.2fpx)' % (cuts[rank - 1] + 0.01)] if rank else []
                within += ['(max-width:%.2fpx)' % cuts[rank]] if rank < len(cuts) else []
                if i and within:
                    rules.append('@media %s{#%s>.vcr%d{display:inline}#%s>.vcr0{display:none}}' % (
                        ' and '.join(within), THEME_PREFIX, i, THEME_PREFIX))
            for i, (doc, _) in enumerate(pages):
                doc = doc[doc.index('<svg'):]
                # A layout's ids are its own, as each layout defines its clips, gradients, and scope
                ids = sorted(set(re.findall(r'\bid="([^"]+)"', doc)), key = len, reverse = True) if i else []
                if ids:
                    named = '|'.join(map(re.escape, ids))
                    doc = re.sub(r'#(%s)\b' % named, r'#vcr%d\g<1>' % i, re.sub(r'\bid="(%s)"' % named,
                                                                                r'id="vcr%d\g<1>"' % i, doc))
                    doc = re.sub(r'(?<=aria-labelledby=")[^"]+', lambda m: ' '.join(
                        f'vcr{i}{v}' if v in ids else v for v in m.group().split()), doc)
                end = doc.index('>')
                head = re.sub(r' width="[^"]*" height="[^"]*"', ' width="100%" height="100%"', doc[:end], count = 1)
                nested.append(head + ' class="vcr%d"%s' % (i, ' display="none"' if i else '') + doc[end:])
            size = tuple(pdfwrite.fmt(v) for v in (width * self._zoom, height * self._zoom, width, height))
            svg = ('<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" id="%s" '
                   'width="%s" height="%s" viewBox="0 0 %s %s">\n<metadata>viscose</metadata>\n<style>%s</style>\n'
                   % ((THEME_PREFIX, ) + size + (''.join(rules), )) + ''.join(nested) + '</svg>\n')
            return svg.replace(THEME_PREFIX, 'vr%08x' % zlib.crc32(svg.encode()))
        figure = self
        if themes:
            figure, dark = self._themes(themes)
            d, dark_labels = dark._svg_page(interactive)
        c, labels = figure._svg_page(interactive)
        if themes:
            theme = _Themes(c.ops, d.ops)
            c.ops = theme.ops
            sheet = lambda f: dict(c.state, kind = 'path', fill = True, stroke = False, fill_rgb = f.pal.color('paper'))
            paper = theme.pair(sheet(figure), sheet(dark))
            # Glycan labels are the same text in either theme
            flat = lambda op: dict(op, fill = False) if op['kind'] == 'path' else op
            for op, other in zip(labels, dark_labels):
                op['theme'] = theme.pair(flat(op), flat(other))
        svg, table = c.to_svg(), None
        if any(op.get('picture') for op in c.ops):
            # A heatmap's cells stay cells in a browser, while a picture shown smaller than its pixels is smoothed
            parts = svg.split(SVG_PIXELATED)
            images = [op for op in _drawn(c.ops) if op['kind'] == 'image']
            svg = parts[0] + ''.join(('' if op.get('picture') else SVG_PIXELATED) + part for op, part in zip(
                images, parts[1:]))
        svg = _classed(svg, c.ops) if themes else svg
        if interactive:
            svg, table = _hovered(svg, c.ops)
        svg = _with_ids(svg, c.ops)
        # With glycan labels, the width the page needs without them, down to which annotate_figure can crop it
        bare = ' data-width-unlabeled="%.2f"' % figure._width_unlabeled() if labels else ''
        page = '<rect width="%g" height="%g" fill="%s"%s%s />\n' % (
            figure.width, figure.height, figure.pal.css('paper'), bare, ' class="%s"' % paper if themes and paper
            else '')
        svg = svg.replace('<g transform="matrix(', page + '<g transform="matrix(', 1)
        # Tells slate this is a figure, ahead of the gradients' long <defs> and through annotate_figure. It cannot be a
        # comment, as annotate_figure takes every comment and all that follows up to the next </g> for a label
        top = svg.index('\n', svg.index('<svg')) + 1
        svg = (svg[:top] + '<metadata>viscose</metadata>\n' + (theme.style(dark_when) if themes else '') +
               (_hover_style(figure.pal, dark.pal if themes else None, dark_when,
                             [row[1] for row in table]) if table else '') + svg[top:])
        if labels:
            svg = svg.replace('</svg>', _label_groups(c, labels, figure.height) + '\n</svg>')
        if table:
            # The script goes last, after all it reads, with each text once, such as a glycan named in every cell of
            # its row, and nothing in its table that could close it or its section
            texts = {}
            word = lambda found: None if found is None else [texts.setdefault(s, len(texts)) for s in found]
            table = [[word(names), word(said), word(series), axes, whole] for names, said, series, axes, whole in table]
            rows = json.dumps([list(texts), table], ensure_ascii = False, separators = (',', ':'))
            rows = rows.replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
            end = svg.rindex('</svg>')
            svg = svg[:end] + HOVER_SCRIPT.replace('__TABLE__', rows) + svg[end:]
        if themes or table:
            if themes and theme.grads:
                # The dark theme's own gradients, beside the light one's, which svgout.emit wrote
                svg = (svg.replace('</defs>', theme.defs() + '</defs>', 1) if '</defs>' in svg else
                       svg.replace('<rect ', '<defs>%s</defs>\n<rect ' % theme.defs(), 1))
            svg = svg.replace('<svg ', '<svg id="%s" ' % THEME_PREFIX, 1)
            svg = svg.replace(THEME_PREFIX, 'vc%08x' % zlib.crc32(svg.encode()))
        # A page for a medium shows larger or smaller than it is laid out, through its size against its viewBox, so its
        # drawing keeps the page points that glycowork reads
        if self._zoom != 1.0:
            end = svg.index('>', svg.index('<svg'))
            size = lambda z: ' width="%s" height="%s"' % tuple(pdfwrite.fmt(v * z) for v in (figure.width,
                                                                                             figure.height))
            svg = svg[:end].replace(size(1.0), size(self._zoom), 1) + svg[end:]
        return svg

    def save(self, path, dpi = None, background = 'paper', press = None, source = None, themes = False,
             interactive = False, dark_when = None, medium = None, responsive = None, compression = None, build = None):
        """Write the file format that the path's suffix names: png, pdf, svg, eps, tif (or tiff), or pptx, a slide of
        PowerPoint's own shapes whose text stays editable and which Morph carries into the next figure (see to_pptx and
        vc.deck). `dpi` and `background` are for PNG and TIFF, and `dpi` for what EPS draws as an image (see to_eps), as
        PDF, SVG, and PowerPoint are vector on the palette's page; `compression` is a TIFF's (see to_tiff). `press`
        makes a PDF a PDF/X-4 in that press's CMYK, an EPS and a TIFF that press's CMYK, and a PNG its soft proof (see
        to_pdf), which SVG, a screen format, has no place for. Every file carries the figure's source, the calls and
        data that drew it, as JSON: vc.open brings the figure back from the file alone, in another palette, dark, or at
        a journal's column width, and anyone can read its numbers. A figure's source takes a few kB, and is written
        while the page draws. source = False leaves it out, as a PDF/X does, which is the page alone for print; a source
        past 64 kB that is larger than the rest of the file, such as of 100,000 points, stays out with a warning, unless
        source = True. themes = True makes an SVG follow its reader's light or dark mode, or the theme switch of the
        page that `dark_when` names, and interactive = True gives it hover text and linked highlighting (see to_svg).
        `medium` lays the figure out for where it is seen and prints it at that size (see for_medium), its PNG at the
        medium's resolution unless `dpi` says otherwise (by default 300), and `responsive` gives an SVG further layouts
        for smaller screens (see to_svg). `build` reveals the figure in steps (see build): a slide each in PowerPoint,
        which Morph carries into the next, or an SVG that steps through them at a click or an arrow key, and plays them
        as an <img>."""
        if medium is not None:
            return self.for_medium(medium).save(path, dpi, background, press, source, themes, interactive, dark_when,
                                                responsive = responsive, compression = compression, build = build)
        dpi = dpi or (self._medium.dpi if self._medium else 300.0)
        path = Path(path)
        suffix = path.suffix.lower()
        if build is not None:
            taken = [name for name, v in (('press', press), ('source', source and suffix != '.pptx'),
                     ('themes', themes), ('interactive', interactive), ('dark_when', dark_when),
                     ('responsive', responsive), ('compression', compression)) if v]
            if taken:
                raise ValueError(f'A build-up is its steps in motion, which take no {" or ".join(taken)}')
            if suffix not in ('.pptx', '.svg'):
                raise ValueError('A build-up is a slide per step or an SVG that steps through them; save it as .pptx '
                                 'or .svg, or play it as a PNG or an MP4 with vc.animate(fig.build(...), path)')
            if suffix == '.svg':
                from .motion import animate
                return animate(self.build(build), path, loop = False, step = True)
        if themes and suffix != '.svg':
            raise ValueError('Only an SVG carries both themes, as CSS; a PNG or a PDF is one page, so draw it in the '
                             "palette's dark version for a dark one")
        if interactive and suffix != '.svg':
            raise ValueError('Only an SVG runs the script that makes a figure interactive; save it as .svg')
        if responsive and suffix != '.svg':
            raise ValueError('Only an SVG holds several layouts that the width it is shown at chooses between; save it '
                             'as .svg')
        if press and suffix == '.svg':
            raise ValueError('SVG is for screens and has no CMYK; for print, save a PDF with press, or a PNG for its '
                             'proof')
        if press and suffix == '.pptx':
            raise ValueError('A slide is for screens and has no CMYK; for print, save a PDF with press')
        if dark_when is not None and suffix != '.svg':
            raise ValueError('dark_when names when the dark theme of an SVG in both themes shows; save it as .svg')
        if source and press and suffix == '.pdf':
            raise ValueError("A PDF/X holds the page alone; every other file carries the figure's source")
        if suffix == '.pptx':
            from .drawingml import packed
            data, left = packed([self] if build is None else self.build(build), source = source)
            for why in left:
                warnings.warn(f'{path.name}: {why}', stacklevel = 2)
            path.write_bytes(data)
            return path
        if suffix not in ('.png', '.pdf', '.svg', '.eps', '.tif', '.tiff'):
            raise ValueError(f'Unsupported format {suffix!r}; use .png, .pdf, .svg, .eps, .tif, or .pptx' if suffix else
                             f"{path.name!r} names no format; end it in .png, .pdf, .svg, .eps, .tif, or .pptx")
        if compression is not None and suffix not in ('.tif', '.tiff'):
            raise ValueError('compression is for a TIFF; PNG, PDF, and EPS compress as they do')
        force, held = source is True, set()
        if suffix in ('.pdf', '.svg') and any(ax._pictured() for ax in self.axes):
            # These hold every pixel of a picture shown whole, which their source then only names
            self._layout()
            held = {a['pic'].key for ax in self.axes for a in ax.artists if a['kind'] == 'picture' and
                    a['pic'].svg is None and a['order'] not in ax._veil and ax._whole(a['pic'])}
        with raster.workers(1) as pool:
            made = None if source is False or press and suffix == '.pdf' else pool.submit(self._source, held)
            if suffix == '.pdf':
                data, why = self._pdf(press, made, force)
            elif suffix in ('.tif', '.tiff'):
                # A private tag; the file is written once, or twice where a large source has to be weighed against it
                bare = []
                def size():
                    bare.append(self._tiff(dpi, background, press, compression or 'lzw'))
                    return len(bare[0])
                carried, why = _carried(made, force, size)
                data = (self._tiff(dpi, background, press, compression or 'lzw', [(SOURCE_TAG, carried[1])])
                        if carried else bare[0] if bare else self._tiff(dpi, background, press, compression or 'lzw'))
            elif suffix == '.eps':
                data = self.to_eps(dpi, press)
                carried, why = _carried(made, force, lambda: len(data))
                if carried:
                    # Comment lines, which PostScript passes over, ahead of the trailer
                    lines = base64.encodebytes(carried[1]).decode('ascii').split()
                    end = data.rindex(b'%%Trailer')
                    data = data[:end] + ''.join(SOURCE_EPS + v + '\n' for v in lines).encode('ascii') + data[end:]
            elif suffix == '.png':
                data = self.to_png(dpi, background, press)
                carried, why = _carried(made, force, lambda: len(data))
                if carried:
                    # A private chunk that editors may copy, just before the end
                    chunk = SOURCE_CHUNK + carried[1]
                    data = data[:-12] + struct.pack('>I', len(carried[1])) + chunk + struct.pack(
                        '>I', zlib.crc32(chunk)) + data[-12:]
            else:
                data = self.to_svg(themes, interactive, dark_when, responsive)
                carried, why = _carried(made, force, lambda: len(data))
                if carried:
                    end = data.rindex('</svg>')
                    data = (data[:end] + '<metadata id="viscose-source">' + base64.b64encode(carried[1]).decode('ascii')
                            + '</metadata>\n' + data[end:])
                data = data.encode('utf-8')
        if why:
            warnings.warn(f'{path.name}: {why}', stacklevel = 2)
        path.write_bytes(data)
        return path

    def show(self, dpi = 144.0, viewer = True):
        """Show the figure: inline in Jupyter or slate, or in the system's image viewer from a terminal. A library that
        has just saved the figure passes viewer = False, or a script saving many figures opens a window for each."""
        # Shown now, a figure the pandas backend drew is not shown again as its Jupyter cell ends
        _PENDING[:] = [f for f in _PENDING if f is not self]
        show_png(lambda: self.to_png(dpi), viewer)

    def _repr_png_(self):
        return self.to_png(144.0)


def _spotted(x, y):
    """A place on the page, where what is missing would only fail once the figure is saved."""
    x, y = float(x), float(y)
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f'Text on the page needs its place in numbers, got ({x}, {y})')
    return x, y


def _lettered(i):
    """The letter of the panel that comes `i`th, from 0, or its two letters once the alphabet ends, from aa on."""
    return (chr(ord('a') + i // 26 - 1) if i > 25 else '') + chr(ord('a') + i % 26)


def _ratios(given, default, name):
    """How the columns' widths or the rows' heights compare, as given or by default, one number above zero for each."""
    ratios = list(default if given is None else given)
    if len(ratios) != len(default) or not all(v > 0 for v in ratios):
        raise ValueError(f'{name} needs {len(default)} numbers above zero, got {ratios!r}')
    return ratios


def _sized(figsize):
    """A page's width and height, as every function that makes a figure takes them."""
    if np.shape(figsize) != (2, ):
        raise ValueError(f'figsize is a width and a height, such as (4, 3), got {figsize!r}')
    return tuple(figsize)


def subplots(nrows = 1, ncols = 1, figsize = (8.0, 8.0), palette = None, width_ratios = None, height_ratios = None,
             unit = 'in', sharex = False, sharey = False):
    """A figure and its axes, as in matplotlib: one Axes, a 1D array for a single row or column, or a 2D array.
    `figsize` is in inches, or with unit = 'mm' in millimeters. `sharex` and `sharey` give axes the same limits, scale,
    ticks, and categories, each at one place in all of them: True or 'all' across the figure, 'row' within each row,
    'col' within each column. Then only the outer
    panels show those tick labels and the axis's name, the bottom row's for x shared by columns, the first column's for
    y shared by rows, and the plot areas line up across rows and columns."""
    if nrows < 1 or ncols < 1:
        raise ValueError(f'A figure needs at least one row and one column of axes, got {nrows} by {ncols}')
    fig = Figure(*_sized(figsize), palette, unit)
    fig._grid = (nrows, ncols, _ratios(width_ratios, [1] * ncols, 'width_ratios'),
                 _ratios(height_ratios, [1] * nrows, 'height_ratios'))
    for name, share in (('sharex', sharex), ('sharey', sharey)):
        if share not in (False, True, 'none', 'all', 'row', 'col'):
            raise ValueError(f"{name} has to be True, False, 'all', 'none', 'row', or 'col', got {share!r}")
    rows = [[Axes(fig, fig.pal) for _ in range(ncols)] for _ in range(nrows)]
    for r in range(nrows):
        for j in range(ncols):
            ax = rows[r][j]
            ax._cell = (r, j)
            fig.axes.append(ax)
            for axis, share in (('x', sharex), ('y', sharey)):
                if share in (True, 'all', 'row', 'col'):
                    ax._share[axis] = ([a for row in rows for a in row] if share in (True, 'all') else
                                       rows[r] if share == 'row' else [row[j] for row in rows])
                    # One list of categories for all, in order of first appearance in any, so that a category has one
                    # place in every panel, whichever groups each holds
                    ax._cats[axis] = ax._share[axis][0]._cats[axis]
            # As matplotlib labels them: x below the bottom row of a column that shares it, y beside the first column
            ax._outer = {'x': sharex in (True, 'all', 'col') and r < nrows - 1,
                         'y': sharey in (True, 'all', 'row') and j > 0}
    if nrows == 1 and ncols == 1:
        return fig, rows[0][0]
    grid = np.array(rows, dtype = object)
    return fig, grid.ravel() if nrows == 1 or ncols == 1 else grid


def facet(data, kind, col = None, row = None, wrap = None, col_order = None, row_order = None, sharex = True,
          sharey = True, figsize = None, palette = None, unit = 'in', legend = 'right', title = '', subtitle = '',
          glyphs = None, **kwargs):
    """Small multiples: one chart of each part of a table, on the same axes and in the same colors. `kind` names a plot
    method, such as 'scatter', 'boxplot', or 'lineplot', which takes the rest of the arguments as it does on one axes,
    such as x, y, and hue as columns, or is a function of an axes, its part of the table, and those arguments. `col` and
    `row` name the columns whose levels split the table, in `col_order` and `row_order`, and each panel takes theirs as
    its title. `wrap` breaks the panels of col onto rows of so many, by itself where there are more than four. `sharex`
    and `sharey` are as in subplots, the axes take the names of the x and y columns, and one legend at `legend` names
    the levels of hue for all panels (False for none). `glyphs` = 'glycan' titles the panels with drawings of those
    levels, in any way that tick_params takes. Returns the figure and an array of its axes, by row and column where both
    split the table."""
    given = {k: v for k, v in locals().items() if k not in ('data', 'palette', 'kwargs') and
             v is not inspect.signature(facet).parameters[k].default}
    given.update(kwargs)
    if col is None and row is None:
        raise ValueError('facet splits a table by the columns that col and row name')
    if not hasattr(data, 'columns') and not isinstance(data, dict):
        raise ValueError(f'facet takes a table, such as a DataFrame or a dict of columns, got {type(data).__name__}')
    data, kwargs = _worded(data, {**kwargs, 'col': col, 'row': row})
    col, row = kwargs.pop('col'), kwargs.pop('row')
    if not callable(kind) and (str(kind)[:1] == '_' or not callable(vars(Axes).get(str(kind)))):
        raise ValueError(f'facet draws a plot method of an axes by its name, or calls a function, got {kind!r}')
    if wrap is not None and (col is None or row is not None or wrap < 1):
        raise ValueError('wrap breaks the panels of col, without row, onto rows of at least one')
    (cs, cols), (rs, rows) = [([''], ['']) if k is None else _levels(_column(data, k), order) for k, order in
                              ((col, col_order), (row, row_order))]
    nrows, ncols = len(rows), len(cols)
    if not nrows or not ncols:
        raise ValueError(f'facet found nothing to split by {row if cols else col!r}: the table has no entries there')
    if row is None and (wrap or ncols > 4):
        ncols = min(ncols, wrap or math.ceil(math.sqrt(ncols)))
        nrows = math.ceil(len(cols) / ncols)
    fig = Figure(*_sized(figsize or (1.2 + 3.1 * ncols, 0.8 + 2.9 * nrows)), palette, unit)
    fig.suptitle(title, subtitle)
    takes = inspect.signature(kind if callable(kind) else getattr(Axes, kind)).parameters
    x, y, hue = (kwargs.get(k) for k in ('x', 'y', 'hue'))
    # The columns that the call names, where a function may mean something else by a word
    held = {k: _column(data, v) for k, v in kwargs.items() if k in ('x', 'y', 'hue', 'style', 'size', 'c') and
            isinstance(v, str) and (not callable(kind) or v in list(data))}
    # What a part of the table cannot know: all levels of hue with their colors, all categories, and all scales
    if 'legend' in takes:
        kwargs = {'legend': False, **kwargs}
    # Many numbers color points by a scale, and lines each in a color of their own
    scaled = 'vmin' in takes and kind != 'plot' and 'hue' in held and _numeric(held['hue'])
    if 'hue' in held and not (scaled and len(np.unique(_floats(held['hue']))) > 8):
        levels, colors = _levels(held['hue'], kwargs.get('hue_order'))[1], kwargs.get('colors')
        if not isinstance(colors, dict):
            colors = dict(zip(levels, itertools.cycle(fig.pal.contrast(len(levels)) if colors is None else colors)))
        kwargs = {**kwargs, 'hue_order': levels, 'colors': colors}
    by = None
    if 'order' in takes:
        sides = [k for k in 'xy' if k in held]
        named = [k for k in sides if _days(held[k]) is None and not _numeric(held[k])]
        # Numbers and dates that bars and lines stand at keep their places, while groups of values take theirs in turn
        by = named[0] if named else None if kind in ('lineplot', 'bar', 'barh') or len(sides) < 2 else (
            'y' if kwargs.get('orient') == 'h' else 'x')
        if by is not None and kwargs.get('order') is None:
            kwargs = {**kwargs, 'order': _levels(held[by], None)[1]}
    # A panel that holds nothing of what an order by hand names stays empty
    kept = [np.isin(*_levels(held[k], given[u])) for u, k in (('hue_order', 'hue'), ('order', by)) if
            k in held and given.get(u) is not None]
    def span(values):
        known = _floats(values)
        known = known[np.isfinite(known)]
        return (float(known.min()), float(known.max())) if known.size else (0.0, 1.0)
    shade = held.get('c', None if 'colors' in kwargs else held.get('hue'))
    if 'vmin' in takes and shade is not None:
        kwargs = {**dict(zip(('vmin', 'vmax'), span(shade))), **kwargs}
    if 'size_norm' in takes and 'size' in held:
        sizes = kwargs.get('sizes', takes['sizes'].default)
        if _numeric(held['size']):
            kwargs = {'size_norm': span(held['size']), **kwargs}
        elif not isinstance(sizes, dict):
            kinds = _levels(held['size'], None)[1]
            kwargs['sizes'] = dict(zip(kinds, np.linspace(*sizes, max(len(kinds), 2)).tolist()))
    if 'markers' in takes and 'style' in held and not isinstance(kwargs.get('markers'), dict):
        kwargs['markers'] = dict(zip(_levels(held['style'], None)[1], itertools.cycle(kwargs.get('markers') or [
            *marks.MARKERS])))
    bins, along = kwargs.get('bins', takes['bins'].default if 'bins' in takes else None), 'x' if 'x' in held else 'y'
    if kind == 'hist' and np.ndim(bins) == 0 and along in held and {'x': sharex, 'y': sharey}[along] in (True, 'all'):
        # The same bins for all panels, or their heights could not be compared
        days = _days(held[along])
        values = _floats(held[along]) if days is None else days
        kwargs['bins'] = np.histogram_bin_edges(values[np.isfinite(values)], bins = bins)
    panels, first = list(itertools.product(rows, cols)), {}
    for i in range(len(panels)):
        cell, mates = divmod(i, ncols), []
        for axis, share in (('x', sharex), ('y', sharey)):
            if share not in (False, True, None, 'none', 'all', 'row', 'col'):
                raise ValueError(f"share{axis} has to be True, False, 'all', 'none', 'row', or 'col', got {share!r}")
            mates.append(None if share in (False, None, 'none') else
                         (axis, {'row': cell[0], 'col': cell[1]}.get(share)))
        ax = fig.add_subplot(nrows, ncols, i + 1, *map(first.get, mates))
        for mate in mates:
            first.setdefault(mate, ax)
        first[None] = None
    for ax, (r, c) in zip(fig.axes, panels):
        on = np.ones(len(cs if row is None else rs), dtype = bool)
        for of, level, split in ((cs, c, col), (rs, r, row)):
            on &= of == level if split is not None else True
        for known in kept:
            on &= known | (on & known).any()
        part = data[on] if hasattr(data, 'columns') else {k: np.asarray(v)[on] for k, v in data.items()}
        if callable(kind):
            kind(ax, part, **kwargs)
        else:
            getattr(ax, kind)(part, **kwargs)
        ax.set_title(', '.join(k for k, split in ((r, row), (c, col)) if split is not None), glyph = glyphs)
        ax.set(**{f'{axis}label': k for axis, k in (('x', x), ('y', y)) if isinstance(k, str)})
    if legend and any(ax.legend_items for ax in fig.axes):
        fig.legend('right' if legend is True else legend)
    fig._maker = ('facet', {**given, 'col_order': cols, 'row_order': rows}, len(fig._calls))
    axes = np.array(fig.axes, dtype = object)
    return fig, axes if col is None or row is None else axes.reshape(nrows, ncols)


def jointplot(data = None, x = None, y = None, hue = None, kind = 'scatter', marginal = 'kde', color = None,
              colors = None, hue_order = None, figsize = (6.6, 6.2), palette = None, unit = 'in', legend = 'direct',
              title = '', subtitle = '', **kwargs):
    """Two variables against each other, with the distribution of each along its side, as in seaborn: x and y as columns
    of a table or as values, and the groups of `hue` in their colors. `kind` is 'scatter' for points, 'kde' for their
    density, or 'reg' for points with a regression line, and takes the rest of the arguments, as Axes.scatter, kdeplot,
    or regplot does; `marginal` is 'kde' for curves or 'hist' for bars. Returns the figure and its three axes: the
    plot's, that above it, and that at its right."""
    methods = {'scatter': 'scatter', 'kde': 'kdeplot', 'reg': 'regplot'}
    if kind not in methods or marginal not in ('kde', 'hist'):
        raise ValueError(f"kind has to be 'scatter', 'kde', or 'reg', and marginal 'kde' or 'hist', got {kind!r} and "
                         f'{marginal!r}')
    if x is None or y is None:
        raise ValueError('jointplot takes x and y, as columns of a table or one entry per point')
    data, kwargs = _worded(data, {**kwargs, 'x': x, 'y': y, 'hue': hue})
    x, y, hue = (kwargs.pop(k) for k in ('x', 'y', 'hue'))
    for name, v in (('x', x), ('y', y)):
        if not _numeric(values := _column(data, v)) and _days(values) is None:
            raise ValueError(f'jointplot takes numbers or dates, and {v if isinstance(v, str) else name} holds names')
    fig = Figure(*_sized(figsize), palette, unit)
    fig.suptitle(title, subtitle)
    joint = fig.add_subplot(2, 2, 3, width_ratios = [5, 1], height_ratios = [1, 5])
    top, side = fig.add_subplot(2, 2, 1, sharex = joint), fig.add_subplot(2, 2, 4, sharey = joint)
    # One color or one set of them for all three
    shade = 'a1' if color is None and hue is None else color
    shared = {k: v for k, v in dict(color = shade, colors = colors, hue_order = hue_order).items() if v is not None}
    getattr(joint, methods[kind])(data = data, x = x, y = y, hue = hue, legend = legend, **shared, **kwargs)
    # A hue that colors the points along a scale makes no groups for the sides
    shades = _column(data, hue)
    if kind == 'scatter' and hue is not None and _numeric(shades) and len(np.unique(_floats(shades))) > 8:
        hue, shared = None, {'color': 'a1'}
    for ax, by in ((top, {'x': x}), (side, {'y': y})):
        if marginal == 'kde':
            ax.kdeplot(data = data, hue = hue, legend = False, **by, **shared)
        else:
            ax.hist(data = data, hue = hue, legend = False, **by, **shared)
        ax.grid(False)
        ax.set_spines(left = False, bottom = False)
    top.set_yticks([])
    side.set_xticks([])
    joint.set(**{f'{axis}label': v for axis, v in (('x', x), ('y', y)) if isinstance(v, str)})
    return fig, (joint, top, side)


def upset(sets, top = 20, order = 'size', min_size = 1, number = True, color = None, highlight = None, figsize = None,
          palette = None, unit = 'in', title = '', subtitle = ''):
    """An UpSet plot, which shows the overlaps of more sets than a Venn diagram can: a column for each combination of
    sets, whose dots say which sets it is of and whose bar how many members those sets share that no other has, and at
    the left a bar for the size of each set. `sets` come as in Axes.venn, or as a table with a yes or no per set and
    member. The `top` combinations of at least `min_size` members show, in the `order` of their 'size' or of their
    'degree', how many sets they join. `number` writes the counts at the bars, and `highlight` keeps the combinations
    it names in full shade: 'A' for all with that set, and 'A and B' for the one of just those. Returns the figure and
    its three axes: the combinations' bars, the dots, and the sets' bars."""
    given = {k: v for k, v in locals().items() if k not in ('sets', 'palette') and
             v is not inspect.signature(upset).parameters[k].default}
    names, counts = _overlaps(sets)
    if order not in ('size', 'degree'):
        raise ValueError(f"order has to be 'size' or 'degree', got {order!r}")
    totals = [sum(n for held, n in counts.items() if held[i]) for i in range(len(names))]
    # The largest set on top, and of equal combinations the one of earlier sets first
    rows = sorted(range(len(names)), key = lambda i: -totals[i])
    names, totals = [names[i] for i in rows], [totals[i] for i in rows]
    found = sorted(((n, tuple(held[i] for i in rows)) for held, n in counts.items() if n >= max(min_size, 1)),
                   key = lambda v: (-v[0], sum(v[1]), [not h for h in v[1]]))[:top]
    if order == 'degree':
        found.sort(key = lambda v: sum(v[1]))
    if not found:
        raise ValueError(f'upset found no combination of sets with at least {min_size} members')
    joined = [[k for k, h in zip(names, held) if h] for _, held in found]
    tags = [' and '.join(v) for v in joined]
    if highlight is not None:
        # A combination's sets may come in any order
        known = {tuple(sorted(v)): tag for tag, v in zip(tags, joined)}
        asked = {known.get(tuple(sorted(k.split(' and '))), k) for k in _keyset(highlight)}
        if missing := asked - {*names, *tags}:
            raise ValueError(f'upset found no set or combination {sorted(missing)[0]!r} to highlight')
        highlight = [tag for tag, v in zip(tags, joined) if asked & {tag, *v}]
    n, m = len(found), len(names)
    fig = Figure(*_sized(figsize or (3.4 + 0.36 * n, 2.9 + 0.32 * m)), palette, unit)
    fig.suptitle(title, subtitle)
    shape = dict(width_ratios = [1, max(2.0, 0.34 * n)], height_ratios = [2.4, 0.32 * m])
    sizes = fig.add_subplot(2, 2, 2, **shape)
    dots = fig.add_subplot(2, 2, 4, sharex = sizes)
    whole = fig.add_subplot(2, 2, 3, sharey = dots)
    fill = 'a1' if color is None else color
    # Counts in full, however large
    written = lambda values: list(map(_tally, values)) if number is True else number
    counted = [v for v, _ in found]
    sizes.bar(tags, counted, color = fill, number = written(counted), highlight = highlight)
    whole.barh(names, totals, color = fill, number = written(totals))
    # A line down each column from its first set to its last
    spans = [(j, names.index(v[0]), names.index(v[-1]), tag) for j, (v, tag) in enumerate(zip(joined, tags)) if
             len(v) > 1]
    if spans:
        dots.vlines(*zip(*[v[:3] for v in spans]), color = fill, lw = 2.4, names = [v[3] for v in spans],
                    highlight = highlight)
    on = [(j, names.index(k), tag) for j, (v, tag) in enumerate(zip(joined, tags)) for k in v]
    off = [(j, i) for j, v in enumerate(joined) for i, k in enumerate(names) if k not in v]
    if off:
        # Beside a highlight these recede too, as a pale color in focus would step up
        dots.scatter(*zip(*off), 10, color = 'faint', z = 2, density = False, highlight = highlight and [])
    dots.scatter(*zip(*[v[:2] for v in on]), 52, color = fill, z = 4, density = False, names = [v[2] for v in on],
                 highlight = highlight)
    sizes.set(ylabel = 'Intersection size')
    whole.set(xlabel = 'Set size')
    whole.invert_xaxis()
    dots.invert_yaxis()
    # The sets' names stand between their bars and their dots
    whole.tick_params('y', labels = False, length = 0)
    whole.set_spines(left = False)
    for ax in (sizes, dots):
        ax.set_xticks([])
        ax.set_spines(bottom = False)
    dots.set_spines(left = False)
    dots.tick_params('y', length = 0, labels = True, fit = False)
    dots.grid(False)
    fig._maker = ('upset', given, len(fig._calls))
    return fig, (sizes, dots, whole)


def network(graph, figsize = None, palette = None, unit = 'in', title = '', subtitle = '', **kwargs):
    """A figure of one network, as Axes.network draws it with the same arguments, on a page large enough to show its
    drawings and names at their full size, or of `figsize`. Returns the figure and its axes."""
    def drawn(*size):
        fig = Figure(*size, palette, unit)
        fig.suptitle(title, subtitle)
        ax = fig.add_subplot()
        ax.network(graph, **kwargs)
        fig._maker = ('network', given, len(fig._calls))
        return fig, ax
    given = {k: v for k, v in dict(figsize = figsize, unit = unit, title = title, subtitle = subtitle).items() if
             v is not inspect.signature(network).parameters[k].default}
    given.update(kwargs)
    if figsize is not None:
        return drawn(*_sized(figsize))
    each = UNITS[_unit(unit, ('in', 'mm'))]
    fig, ax = drawn(576.0 / each, 432.0 / each)
    if not ax.artists:
        return fig, ax
    fig.layout()
    with text.family(fig.pal.font, *fig._type_range()):
        need = ax._net_plan(ax.artists[-1]['net'])[-1]
    # What the title and a legend take stays, and no page is smaller than a small figure or larger than a poster
    return drawn(*(float(min(max(v + 24.0 + whole - room, 216.0), 3400.0)) / each for v, whole, room in zip(
        need, (fig.width, fig.height), ax.rect[2:])))


def schematic(steps, figsize = None, palette = None, unit = 'in', title = '', subtitle = '', **kwargs):
    """A figure of one workflow, as Axes.schematic draws it with the same arguments. Its page is as large as the steps
    need, up to 10 inches wide, or of `figsize`, whose height may be None for as much as they take at that width, such
    as (183, None) in `unit` = 'mm'. Returns the figure and its axes."""
    def drawn(*size):
        fig = Figure(*size, palette, unit)
        fig.suptitle(title, subtitle)
        ax = fig.add_subplot()
        ax.schematic(steps, **kwargs)
        return fig, ax
    width, height = _sized(figsize or (None, None))
    if width is not None and height is not None:
        return drawn(width, height)
    each = UNITS[_unit(unit, ('in', 'mm'))]
    # A trial page, as free as the one asked for, tells its size
    free = width is None, height is None
    sizes = drawn(width or 720.0 / each, height or 720.0 / each)[0]._flow_page(*free)
    fig, ax = drawn(*(v or u / each for v, u in zip((width, height), sizes)))
    fig._flowed = free
    return fig, ax


def picture(image, width = None, crop = None, levels = None, pixel_size = None, page = None, palette = None,
            unit = 'in', title = '', subtitle = '', edge = None):
    """A figure of one picture that viscose did not draw, such as a micrograph, a blot, a gel, or a schematic, as
    Axes.picture takes it, on a page of its own proportions, to add a scale bar, lanes, or arrows to, and to compose
    with plots. `width` is the page's, in inches or with unit = 'mm' in millimeters, without which pixels are shown at
    300 to the inch where that takes 2.5 to 6 inches, and an SVG at its own size. Returns the figure and its axes."""
    from . import pictures
    pic = pictures.read(image, crop, levels, pixel_size, page)
    each = UNITS[_unit(unit, ('in', 'mm'))]
    if width is None:
        wide = pictures.natural(pic.svg)[0] * pic.crop[2] / pic.size[0] if pic.svg else min(max(
            pic.crop[2] * 72.0 / 300.0, 180.0), 432.0)
        # With the page's own margins
        width = (wide + 32.0) / each
    fig = Figure(width, width * pic.crop[3] / pic.crop[2], palette, unit)
    fig.suptitle(title, subtitle)
    ax = fig.add_subplot()
    ax.picture(pic, edge = edge)
    fig.layout()
    fig._base = float(fig.width), float(fig.height)
    return fig, ax


def _cells(mosaic):
    """A mosaic's rows, from one string with rows split by ';' or on lines of their own, or from a list of rows."""
    if isinstance(mosaic, str):
        mosaic = [row.strip() for row in re.split(r'[;\n]', mosaic.strip())]
    rows = [list(row) for row in mosaic]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError('A mosaic needs rows of equal length')
    return rows


def subplot_mosaic(mosaic, figsize = (8.0, 8.0), palette = None, width_ratios = None, height_ratios = None,
                   unit = 'in'):
    """A figure whose axes take rectangles of a grid, as in matplotlib: `mosaic` is a list of rows, each a list or a
    string of labels, or one string with rows split by ';' or on lines of their own, where a label repeated over a
    rectangle of cells makes one axes spanning them and '.' leaves a cell empty, such as [['a', 'b', 'c'], ['d', 'd',
    'd']] or 'abc;ddd'. Returns the figure and a dict of axes by label."""
    rows = _cells(mosaic)
    nrows, ncols = len(rows), len(rows[0])
    fig = Figure(*_sized(figsize), palette, unit)
    fig._grid = (nrows, ncols, _ratios(width_ratios, [1] * ncols, 'width_ratios'),
                 _ratios(height_ratios, [1] * nrows, 'height_ratios'))
    found = {}
    for r, row in enumerate(rows):
        for j, key in enumerate(row):
            if key != '.':
                found.setdefault(key, []).append((r, j))
    axes = {}
    for key, cells in found.items():
        (r0, j0), (r1, j1) = np.min(cells, axis = 0), np.max(cells, axis = 0)
        if len(cells) != (r1 - r0 + 1) * (j1 - j0 + 1):
            raise ValueError(f'Each label of a mosaic has to fill a rectangle of cells, and {key!r} does not')
        ax = Axes(fig, fig.pal)
        ax._cell, ax._span = (int(r0), int(j0)), (int(r1 - r0 + 1), int(j1 - j0 + 1))
        fig.axes.append(ax)
        axes[key] = ax
    return fig, axes


def compose(mosaic, figures = None, figsize = None, palette = None, unit = 'in', letters = True, width_ratios = None,
            height_ratios = None, title = '', subtitle = '', medium = None):
    """One figure of finished figures, such as those glycowork's plotting functions return, each a panel of it, drawn
    anew in one palette by the plot calls that made it, so that every panel keeps all it was given, glyphs and
    highlights included, and the page is laid out as one: each plot's labels take exactly their room, and a figure's own
    grid, a clustermap's included, fits into its panel. Plots line up across panels at their left edges, tops, and
    bottoms, and a legend that a later panel repeats shows once, there. `mosaic` is a list of figures for one row, or a
    list of rows of figures, where one figure repeated over a rectangle of cells spans them and None leaves a cell
    empty, such as [[volcano, heatmap], [pca, pca]]; or, as in subplot_mosaic, rows of labels such as 'ab;cc' with the
    figures by label in `figures`, '.' for an empty cell. A figure can also be the file that viscose saved
    it to, as such a file carries its source (see open), so figures that glycowork's functions saved compose as they
    are. Any other TIFF, PNG, JPEG, or SVG file is a panel that shows that picture with its pixels untouched, as
    vc.picture makes it, which also crops it and takes its scale bar, lanes, and labels. Without a `figsize`, in inches
    or with unit = 'mm' in millimeters, the page takes the panels at their own sizes, and the columns and rows keep
    those sizes' ratios unless `width_ratios` and `height_ratios` say otherwise. Each panel's letter, a, b, c, ... in
    reading order, or one given per panel in `letters`, or none with False, goes at its top left in bold, with the
    figure's own title as its heading. A composed figure can be a panel too: its own panels take the letters in turn,
    and its title heads them all. The palette is the first figure's unless `palette` names one; colors a caller took
    from a figure's palette follow, as in Figure.in_palette. Figures with axes placed by add_axes have no grid to fit
    and raise. A `medium` lays the page out for where it is seen, such as 'nature-2', a journal's two columns (see
    Figure.for_medium)."""
    given = {k: v for k, v in locals().items() if k not in ('mosaic', 'figures', 'palette', 'medium') and
             v is not inspect.signature(compose).parameters[k].default}
    labeled = figures is not None or isinstance(mosaic, str)
    rows = _cells([mosaic] if not labeled and all(isinstance(v, (Figure, str, Path)) or v is None for v in mosaic) else
                  mosaic)
    if labeled:
        missing = {v for r in rows for v in r if v != '.' and v not in (figures or {})}
        if missing:
            raise ValueError(f'No figure given for {", ".join(map(repr, sorted(missing, key = str)))}')
        rows = [[None if v == '.' else figures[v] for v in r] for r in rows]
    nrows, ncols = len(rows), len(rows[0])
    # A file viscose saved comes back from the source it carries, once however many cells it takes
    opened = {}
    for v in (v for r in rows for v in r if isinstance(v, (str, Path))):
        if Path(v).resolve() not in opened:
            data = Path(v).read_bytes()
            if _source_in(data) is None and data[:4] != b'%PDF':
                if b'<metadata>viscose</metadata>' in data:
                    warnings.warn(f'{Path(v).name} was saved by viscose without its source, so its panel keeps the '
                                  'palette and the type it was drawn in', stacklevel = 2)
                opened[Path(v).resolve()] = picture(v, palette = palette)[0]
            else:
                opened[Path(v).resolve()] = open(data)
    found = {}
    for r, row in enumerate(rows):
        for j, f in enumerate(row):
            f = opened[Path(f).resolve()] if isinstance(f, (str, Path)) else f
            if f is not None and not isinstance(f, Figure):
                raise TypeError(f'A mosaic holds viscose figures, files they were saved to, or None, got '
                                f'{type(f).__name__}')
            if f is not None:
                found.setdefault(id(f), (f, []))[1].append((r, j))
    if not found:
        raise ValueError('A mosaic needs at least one figure')
    panels = []
    for f, cells in found.values():
        (r0, j0), (r1, j1) = np.min(cells, axis = 0), np.max(cells, axis = 0)
        if len(cells) != (r1 - r0 + 1) * (j1 - j0 + 1):
            raise ValueError('Each figure of a mosaic has to fill a rectangle of cells')
        if f._grid is None or not f.axes or any(ax._fixed is not None and not ax._inset for ax in f.axes):
            raise ValueError('A figure with axes placed by add_axes has no grid to fit into a panel: draw it with '
                             'subplots, add_subplot, or subplot_mosaic')
        panels.append((f, (int(r0), int(j0)), (int(r1 - r0 + 1), int(j1 - j0 + 1))))
    # Letters run through the panels of a composed figure placed as a panel, which takes none of its own
    inner = [[t for t in f._texts if t.get('lead') and t['s']] for f, _, _ in panels]
    count = sum(len(found) or 1 for found in inner)
    if letters is True:
        letters = [_lettered(i) for i in range(count)]
    elif not letters:
        letters = [''] * count
    elif len(letters) != count:
        raise ValueError(f'{count} panels need as many letters, got {len(letters)}')
    letters = iter(map(str, letters))
    # Each column and row as large as the largest panel in it, by its share of the cells it spans
    natural, settled = [], {}
    for f, _, _ in panels:
        # A page of pictures takes the height they need, and its rows theirs
        if any(ax._pictured() and not ax._inset for ax in f.axes):
            f.layout()
            settled[id(f)] = (f.width, f.height), f._heights
    for axis, n in ((1, ncols), (0, nrows)):
        sizes = [max((settled.get(id(f), (f._base, ))[0][1 - axis] / span[axis] for f, cell, span in panels
                      if cell[axis] <= i < cell[axis] + span[axis]), default = 0.0) for i in range(n)]
        natural.append([v or float(np.mean([u for u in sizes if u])) for v in sizes])
    wr, hr = (_ratios(width_ratios, natural[0], 'width_ratios'), _ratios(height_ratios, natural[1], 'height_ratios'))
    # Every panel's own grid cuts its cells; all the cuts together make the page's grid, in which an axes spans the
    # columns and rows its own cell covers
    own = []
    for f, cell, span in panels:
        cuts = []
        # Fractions of the page's width, then of its height from the top
        for axis, ratios, sub in ((1, wr, f._grid[2]), (0, hr, settled[id(f)][1] if id(f) in settled else f._grid[3])):
            ends = np.concatenate([[0.0], np.cumsum(ratios)]) / sum(ratios)
            lo, hi = ends[cell[axis]], ends[cell[axis] + span[axis]]
            cuts.append(lo + (hi - lo) * np.concatenate([[0.0], np.cumsum(sub)]) / sum(sub))
        own.append(cuts)
    lines = []
    for axis in (0, 1):
        found_cuts = np.sort(np.concatenate([cuts[axis] for cuts in own]))
        lines.append(found_cuts[np.concatenate([[True], np.diff(found_cuts) > 1e-9])])
    at = lambda axis, v: int(np.argmin(np.abs(lines[axis] - v)))
    k = UNITS[_unit(unit, ('in', 'mm'))]
    base = (sum(natural[0]), sum(natural[1])) if figsize is None else tuple(v * k for v in _sized(figsize))
    if palette is None:
        # The first figure's as it is, also while dark mode is on
        with _light():
            fig = Figure(palette = _asked(panels[0][0].pal))
    else:
        fig = Figure(palette = palette)
    fig._base, fig.width, fig.height = base, *base
    fig._grid = (len(lines[1]) - 1, len(lines[0]) - 1, [float(v) for v in np.diff(lines[0])],
                 [float(v) for v in np.diff(lines[1])])
    fig.suptitle(title, subtitle)
    fig.legible, fig._panels = all(f.legible for f, _, _ in panels), True
    # Each panel as to_code writes it again: its place in the mosaic, how many axes and calls it brought, and what the
    # figure that drew it held besides its calls, with its axes by their place among its own
    made = []
    for (f, cell, span), (xs, ys), found in zip(panels, own, inner):
        def place(ax):
            (row, col), (rs, cs) = ax._cell, ax._span
            c0, r0 = at(0, xs[col]), at(1, ys[row])
            return (r0, c0), (at(1, ys[row + rs]) - r0, at(0, xs[col + cs]) - c0)
        at_axes = {id(ax): i for i, ax in enumerate(f.axes)}
        made.append(dict(cell = cell, span = span, axes = len(f.axes), calls = len(f._calls), size = f._base,
                         title = f._title, subtitle = f._subtitle, grid = f._grid, held = f._held,
                         legible = f.legible, alt = f._alt, made = f._made,
                         order = ([list(map(int, f.row_order)), list(map(int, f.col_order))] if
                                  hasattr(f, 'row_order') else None),
                         texts = [{k: [at_axes[id(a)] for a in v] if k == 'panel' else v for k, v in t.items()}
                                  for t in f._texts],
                         layout = [dict(cell = ax._cell, span = ax._span, fixed = ax._fixed,
                                        share = {k: [at_axes[id(a)] for a in g] for k, g in ax._share.items()},
                                        align = {k: at_axes[id(a)] for k, a in ax._align.items()},
                                        **({'inset': [at_axes[id(ax._inset[0])], *ax._inset[1:]]} if ax._inset else {}))
                                   for ax in f.axes],
                         **({'maker': f._maker} if f._maker else {})))
        if f._edits:
            # Edits of the panel's plots are the page's, where more can follow, and those of its own page stay its own
            made[-1]['edits'] = [e for e in f._edits if e['axes'] is None]
            fig._edits += importlib.import_module('.revision', __package__).seated(f._edits, {
                i: len(fig.axes) + i for i in range(len(f.axes))})
        twins, shade = f._replay(fig, place)
        axes = [twins[id(ax)] for ax in f.axes if not ax._inset]
        # The figure's own texts on its panel, as on its page; a panel of a composed figure keeps its own region and
        # heading, and takes the next letter
        for t in f._texts:
            t = {'panel': axes, **{u: [twins[id(a)] for a in v] if u == 'panel' else shade(v) if u == 'color' else v
                                   for u, v in t.items()}}
            if t.get('lead') and t['s']:
                t['s'] = next(letters)
            if not t.get('lead') or t['s'] or t['title'] or t.get('subtitle'):
                fig._texts.append(t)
        char = '' if found else next(letters)
        if char or f._title or f._subtitle:
            fig._texts.append(dict(x = 0.0, y = 0.0, s = char, size = None, unit = 'mm', title = f._title,
                                   subtitle = f._subtitle, panel = axes, lead = True))
    fig._made = ('compose', given, len(fig._calls), made, (nrows, ncols), base, len(fig._texts))
    return fig._restepped() if medium is None else fig.for_medium(medium)


def _given_labels(given, names, n, what):
    """Tick labels in any of seaborn's forms: a list, True for all, False for none, or an integer for every n-th. Gives
    the labels, the step between those shown, and whether they all stay."""
    if given is False:
        return None, 1, False
    if isinstance(given, (bool, int, np.integer)):
        return list(range(n)) if names is None else names, int(given), True
    if given is not None and len(given) != n:
        raise ValueError(f'{what} names the {n} {"columns" if what[0] == "x" else "rows"} of the data, got '
                         f'{len(given)} labels')
    return names if given is None else given, 1, False


def linkage(data, method = 'average', metric = 'euclidean', optimal_ordering = True):
    """Hierarchical clustering of the rows of data, joining the closest two clusters each time, in scipy's format: per
    merge the two clusters (rows by index, then merges by their step plus the number of rows), their distance, and the
    new size. Methods and metrics are clustermap's. With optimal_ordering, each link's children come in the order that
    puts neighbors as close as the tree allows, found exactly. Distances and merges are scipy's, apart from the order of
    exactly tied merges, so the result also goes into scipy's own functions."""
    m = np.asarray(data, dtype = float)
    if m.ndim != 2 or len(m) < 2 or not np.isfinite(m).all():
        raise ValueError('Clustering needs a table of finite values with at least two rows')
    if method not in LINKAGES:
        raise ValueError(f"Unknown method '{method}'; use one of {', '.join(LINKAGES)}")
    if method in ('centroid', 'median', 'ward') and metric != 'euclidean':
        raise ValueError(f"Method '{method}' needs metric = 'euclidean'")
    if not callable(metric) and metric not in METRICS:
        raise ValueError(f"Unknown metric '{metric}'; use one of {', '.join(METRICS)}, or a function of two rows")
    if metric == 'jensenshannon' and (m < 0).any():
        raise ValueError('The jensenshannon distance compares abundances, which cannot be negative')
    n = len(m)
    if callable(metric):
        d = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d[i, j] = d[j, i] = metric(m[i], m[j])
    elif metric in ('cosine', 'correlation'):
        u = m - m.mean(1, keepdims = True) if metric == 'correlation' else m
        with np.errstate(invalid = 'ignore', divide = 'ignore'):
            u = u / np.sqrt((u * u).sum(1, keepdims = True))
        d = np.clip(1.0 - u @ u.T, 0.0, 2.0)
    else:
        d = np.empty((n, n))
        p = m / m.sum(1, keepdims = True) if metric == 'jensenshannon' else m
        # Rows a block at a time, so that their differences take at most about 32 MB
        block = max(1, 4_000_000 // max(n * m.shape[1], 1))
        with np.errstate(invalid = 'ignore', divide = 'ignore'):
            for i in range(0, n, block):
                a, b = p[i:i + block, None, :], p[None, :, :]
                if metric in ('euclidean', 'sqeuclidean'):
                    d[i:i + block] = ((a - b) ** 2).sum(-1)
                elif metric == 'cityblock':
                    d[i:i + block] = np.abs(a - b).sum(-1)
                elif metric == 'chebyshev':
                    d[i:i + block] = np.abs(a - b).max(-1)
                elif metric == 'braycurtis':
                    d[i:i + block] = np.abs(a - b).sum(-1) / np.abs(a + b).sum(-1)
                elif metric == 'canberra':
                    d[i:i + block] = np.nan_to_num(np.abs(a - b) / (np.abs(a) + np.abs(b)), nan = 0.0).sum(-1)
                else:
                    half = (a + b) / 2
                    terms = np.where(a > 0, a * np.log(a / half), 0.0) + np.where(b > 0, b * np.log(b / half), 0.0)
                    d[i:i + block] = np.sqrt(np.maximum(terms.sum(-1) / 2, 0.0))
        if metric == 'euclidean':
            np.sqrt(d, out = d)
    np.fill_diagonal(d, 0.0)
    if not np.isfinite(d).all():
        raise ValueError(f'The {metric} distance is undefined between some rows, such as constant ones for correlation '
                         'or rows of zeros for cosine and jensenshannon')
    # Centroid, median, and Ward update squared distances
    squared = method in ('centroid', 'median', 'ward')
    work = d ** 2 if squared else d.copy()
    np.fill_diagonal(work, np.inf)
    size, ids, alive = np.ones(n), np.arange(n), np.ones(n, bool)
    near = work.argmin(1)
    best = work[np.arange(n), near]
    z = np.empty((n - 1, 4))
    for step in range(n - 1):
        i = int(best.argmin())
        i, j = sorted((i, int(near[i])))
        a, b, dij, ni, nj = work[i], work[j], work[i, j], size[i], size[j]
        if method == 'single':
            new = np.minimum(a, b)
        elif method == 'complete':
            new = np.maximum(a, b)
        elif method == 'average':
            new = (ni * a + nj * b) / (ni + nj)
        elif method == 'weighted':
            new = (a + b) / 2
        elif method == 'centroid':
            new = (ni * a + nj * b) / (ni + nj) - ni * nj * dij / (ni + nj) ** 2
        elif method == 'median':
            new = a / 2 + b / 2 - dij / 4
        else:
            new = ((ni + size) * a + (nj + size) * b - size * dij) / (ni + nj + size)
        z[step] = min(ids[i], ids[j]), max(ids[i], ids[j]), np.sqrt(max(dij, 0.0)) if squared else dij, ni + nj
        new[i] = new[j] = np.inf
        work[i], work[:, i], work[j], work[:, j] = new, new, np.inf, np.inf
        size[i], ids[i], alive[j], best[j] = ni + nj, n + step, False, np.inf
        # Only rows whose nearest cluster was just merged need a new search; any other can only come closer to it
        stale = alive & ((near == i) | (near == j))
        stale[i] = True
        closer = ~stale & (new < best)
        near[closer], best[closer] = i, new[closer]
        rows = np.flatnonzero(stale)
        near[rows] = work[rows].argmin(1)
        best[rows] = work[rows, near[rows]]
    return _optimal_order(z, d) if optimal_ordering else z


def _minplus(p, q):
    """The min-plus product of two matrices, in blocks small enough to stay in the processor's cache."""
    a, b = p.shape
    c = q.shape[1]
    if b <= min(a, c):
        out, part = p[:, :1] + q[:1], np.empty((a, c))
        for k in range(1, b):
            np.minimum(out, np.add(p[:, k:k + 1], q[k:k + 1], out = part), out = out)
        return out
    out = np.empty((a, c))
    if c < a:
        # Few columns: each reduces along contiguous rows of p plus one column of q
        qt, rows = np.ascontiguousarray(q.T), max(1, MINPLUS_BLOCK // b)
        for k in range(c):
            for i in range(0, a, rows):
                np.min(p[i:i + rows] + qt[k], axis = 1, out = out[i:i + rows, k])
        return out
    cols = min(c, max(1, MINPLUS_BLOCK // b))
    rows = max(1, MINPLUS_BLOCK // (b * cols))
    for j in range(0, c, cols):
        for i in range(0, a, rows):
            np.min(p[i:i + rows, :, None] + q[:, j:j + cols], axis = 1, out = out[i:i + rows, j:j + cols])
    return out


def _ends(c, s, n, lo, mid, hi, cost):
    """Where an order of cluster c that starts at leaf s can end, by rank, and at what cost."""
    if c < n:
        return np.array([s]), np.zeros(1)
    if s < mid[c]:
        return np.arange(mid[c], hi[c]), cost[c][s - lo[c]]
    return np.arange(lo[c], mid[c]), cost[c][:, s - mid[c]]


def _optimal_order(z, d):
    """Turns links so that neighboring leaves lie as close as the tree allows, by the sum of distances between
    neighbors, which Bar-Joseph et al. (2001) find exactly in cubic time. Gives z with each link's children in drawing
    order."""
    n = len(z) + 1
    kids = z[:, :2].astype(int)
    # Leaves in the tree's own order, so that each cluster is one stretch from lo to hi, its first child up to mid
    seq, stack = [], [2 * n - 2]
    while stack:
        c = stack.pop()
        if c < n:
            seq.append(c)
        else:
            stack += [kids[c - n, 1], kids[c - n, 0]]
    rank = np.empty(n, int)
    rank[seq] = np.arange(n)
    lo, hi = np.empty(2 * n - 1, int), np.empty(2 * n - 1, int)
    lo[:n], hi[:n] = rank, rank + 1
    for i, (a, b) in enumerate(kids):
        lo[n + i], hi[n + i] = lo[a], hi[b]
    mid = np.concatenate([rank, hi[kids[:, 0]]])
    near = d[np.ix_(seq, seq)]
    # Per cluster, the least cost of an order that starts at u in its first child and ends at w in its second
    cost = {}
    for i, (a, b) in enumerate(kids):
        if a < n:
            part = near[lo[a]:hi[a], lo[b]:hi[b]]
        else:
            part = np.vstack([_minplus(cost[a], near[mid[a]:hi[a], lo[b]:hi[b]]),
                              _minplus(cost[a].T, near[lo[a]:mid[a], lo[b]:hi[b]])])
        if b >= n:
            k = mid[b] - lo[b]
            part = np.hstack([_minplus(part[:, k:], cost[b].T), _minplus(part[:, :k], cost[b])])
        cost[n + i] = part
    u, w = np.unravel_index(cost[2 * n - 2].argmin(), cost[2 * n - 2].shape)
    stack, turn = [(2 * n - 2, lo[-1] + u, mid[-1] + w)], np.zeros(n - 1, bool)
    while stack:
        c, s, e = stack.pop()
        if c < n:
            continue
        first, second = kids[c - n]
        if s >= mid[c]:
            turn[c - n], first, second = True, second, first
        xs, cx = _ends(first, s, n, lo, mid, hi, cost)
        ys, cy = _ends(second, e, n, lo, mid, hi, cost)
        x, y = np.unravel_index((cx[:, None] + near[np.ix_(xs, ys)] + cy).argmin(), (len(xs), len(ys)))
        stack += [(first, s, xs[x]), (second, ys[y], e)]
    z = z.copy()
    z[turn, :2] = z[turn, 1::-1]
    return z


def _tree(z):
    """What scipy's dendrogram gives for drawing: the leaves in order, and each link's corners, children first."""
    z = np.asarray(z, dtype = float)
    n = len(z) + 1
    leaves, icoord, dcoord, x, h = [], [], [], {}, {}
    stack = [(2 * n - 2, False)]
    while stack:
        c, done = stack.pop()
        if c < n:
            x[c], h[c] = 10.0 * len(leaves) + 5.0, 0.0
            leaves.append(c)
        elif done:
            a, b = int(z[c - n, 0]), int(z[c - n, 1])
            icoord.append([x[a], x[a], x[b], x[b]])
            dcoord.append([h[a], z[c - n, 2], z[c - n, 2], h[b]])
            x[c], h[c] = (x[a] + x[b]) / 2, z[c - n, 2]
        else:
            stack += [(c, True), (int(z[c - n, 1]), False), (int(z[c - n, 0]), False)]
    return {'leaves': leaves, 'icoord': icoord, 'dcoord': dcoord}


def clustermap(data, xticklabels = None, yticklabels = None, method = 'average', metric = 'euclidean',
               cmap = 'diverging', figsize = (8.0, 8.0), palette = None, title = '', subtitle = '', show_all = False,
               row_linkage = None, col_linkage = None, row_cluster = True, col_cluster = True, vmin = None, vmax = None,
               center = 0.0, xlabel = '', ylabel = '', colorbar = True, colorbar_label = '', glyphs = None,
               highlight = None, unit = 'in', medium = None, annot = False, fmt = '.2f'):
    """A heatmap with both dendrograms and a color bar, as in seaborn. A DataFrame brings its own labels, and
    xticklabels and yticklabels can be True for all, False for none, or an integer for every n-th. Rows and columns are
    clustered by `method` (single, complete, average, weighted, centroid, median, or ward) on the `metric` distance
    (euclidean, sqeuclidean, cityblock, chebyshev, cosine, correlation, braycurtis, canberra, jensenshannon, or a
    function of two rows), and each tree's links turned so that neighbors are as alike as the tree allows. Linkages
    passed in scipy's format are drawn as they are. `glyphs` draws the rows' labels as glyphs where it can, such as
    'glycan' for SNFG drawings (see Axes.tick_params), or the (columns', rows') with a pair. `highlight` keeps the rows
    and columns it names in full shade, and the other cells recede (see Axes.highlight). `annot` writes each cell's
    value into it, formatted by `fmt`, or the texts of a table as large as the data (see Axes.heatmap). `figsize` is in
    inches, or with unit = 'mm' in millimeters, and `medium` lays the figure out for where it is seen, such as
    'nature-1' (see Figure.for_medium). Returns the figure and the heatmap's axes; the figure's row_order and col_order
    hold the data's rows and columns as drawn, first row at the top."""
    # What was given, which to_code writes again, and the data as its heatmap holds it, back in its own order
    given = {k: v for k, v in locals().items() if k not in ('data', 'palette', 'medium') and
             v is not inspect.signature(clustermap).parameters[k].default}
    frame = hasattr(data, 'index') and hasattr(data, 'columns')
    m = np.asarray(data, dtype = float)
    x, x_step, x_all = _given_labels(xticklabels, list(data.columns) if frame else None, m.shape[1], 'xticklabels')
    y, y_step, y_all = _given_labels(yticklabels, list(data.index) if frame else None, m.shape[0], 'yticklabels')
    # Each row's and column's own name, also where its label stays undrawn
    row_names = list(data.index) if y is None and frame else y
    column_names = list(data.columns) if x is None and frame else x
    # One row or column has nothing to be clustered with
    row_cluster, col_cluster = row_cluster and m.shape[0] > 1, col_cluster and m.shape[1] > 1
    if ((row_cluster and row_linkage is None) or (col_cluster and col_linkage is None)) and not np.isfinite(m).all():
        raise ValueError('Clustering needs finite values: fill in what is missing, pass row_linkage and col_linkage, '
                         'or set row_cluster and col_cluster to False')
    for name, found, n, what in (('row_linkage', row_linkage, m.shape[0], 'rows'), ('col_linkage', col_linkage,
                                 m.shape[1], 'columns')):
        if found is not None and np.shape(found) != (n - 1, 4):
            raise ValueError(f"{name} joins the data's {n} {what} in {n - 1} steps, a row of four numbers each, as "
                             f'linkage gives them, got an array of shape {np.shape(found)}')
    if not isinstance(annot, (bool, np.bool_)) and annot is not None:
        annot = np.asarray(annot, dtype = object)
        if annot.shape != m.shape:
            raise ValueError(f'annot writes into the cells of a table of shape {m.shape}, got shape {annot.shape}')
    rows = cols = None
    if row_cluster:
        rows = _tree(linkage(m, method, metric) if row_linkage is None else row_linkage)
    if col_cluster:
        cols = _tree(linkage(m.T, method, metric) if col_linkage is None else col_linkage)
    row_order = rows['leaves'][::-1] if row_cluster else list(range(m.shape[0]))
    col_order = cols['leaves'] if col_cluster else list(range(m.shape[1]))
    fig, axes = subplots(2, 2, figsize, palette, width_ratios = [1, 7], height_ratios = [1, 9], unit = unit)
    fig.suptitle(title, subtitle)
    names = (None if row_names is None else [row_names[i] for i in row_order],
             None if column_names is None else [column_names[i] for i in col_order])
    heat = axes[1][1].heatmap(m[row_order][:, col_order],
                              None if x is None else [x[i] if j % x_step == 0 else '' for j, i in enumerate(col_order)],
                              None if y is None else [y[i] if j % y_step == 0 else '' for j, i in enumerate(row_order)],
                              cmap = cmap, show_all = (show_all or x_all, show_all or y_all), vmin = vmin, vmax = vmax,
                              center = center, names = names, highlight = highlight, fmt = fmt, annot = annot[
                                  row_order][:, col_order] if isinstance(annot, np.ndarray) else annot)
    heat.set_xlabel(xlabel)
    heat.set_ylabel(ylabel)
    for axis, maker in zip('xy', glyphs if isinstance(glyphs, (tuple, list)) else (None, glyphs)):
        if maker:
            heat.tick_params(axis, glyphs = maker)
    top = axes[0][1].dendrogram(cols['icoord'], cols['dcoord'], 'top', m.shape[1]) if col_cluster else axes[0][1].off()
    left = axes[1][0].dendrogram(rows['icoord'], rows['dcoord'], 'left',
                                 m.shape[0]) if row_cluster else axes[1][0].off()
    corner = axes[0][0].off()
    if colorbar:
        corner.colorbar(colorbar_label, 'fill', heat)
    fig.axes = [heat, top, left, corner]
    top._align, left._align = {'x': heat}, {'y': heat}
    fig.row_order, fig.col_order = row_order, col_order
    fig._made = ('clustermap', given, len(fig._calls), (list(data.index), list(data.columns)) if frame else None)
    if medium is not None:
        fig = fig.for_medium(medium)
    return fig, fig.axes[0]


def _source_in(data, slide = None):
    """The source that the bytes of a file carry, or None; of a deck that carries several, the one on `slide`."""
    raw = None
    if data[:4] == b'%PDF':
        # The last such attachment, as an edited PDF appends; a stream is never inside an object stream, so its
        # dictionary is found as written, whichever program wrote the file last
        spots = list(re.finditer(rb'/Subtype\s*/application#2Fvnd\.viscose\+json', data))
        if spots:
            begin = re.compile(rb'stream\r?\n').search(data, spots[-1].end())
            entry = data[data.rfind(b'obj', 0, spots[-1].start()):begin.start()]
            length = re.search(rb'/Length\s+(\d+)(\s+\d+\s+R)?', entry)
            body = (data[begin.end():begin.end() + int(length.group(1))] if length and not length.group(2) else
                    data[begin.end():data.index(b'endstream', begin.end())].rstrip(b'\r\n'))
            raw = zlib.decompressobj().decompress(body) if b'FlateDecode' in entry else body
    elif data[:8] == b'\x89PNG\r\n\x1a\n':
        at = 8
        while at + 8 <= len(data) and raw is None:
            n, kind = struct.unpack('>I4s', data[at:at + 8])
            raw = zlib.decompress(data[at + 8:at + 8 + n]) if kind == SOURCE_CHUNK else None
            at += 12 + n
    elif data[:4] in (b'II*\x00', b'MM\x00*'):
        # The first directory's private tag, in either byte order
        order = '<' if data[:2] == b'II' else '>'
        at = struct.unpack(order + 'I', data[4:8])[0]
        for k in range(struct.unpack(order + 'H', data[at:at + 2])[0]):
            tag, _, n, where = struct.unpack(order + 'HHII', data[at + 2 + 12 * k:at + 14 + 12 * k])
            if tag == SOURCE_TAG:
                raw = zlib.decompress(data[where:where + n])
    elif data[:10] == b'%!PS-Adobe':
        lines = [v[len(SOURCE_EPS):] for v in data.split(b'\n') if v.startswith(SOURCE_EPS.encode('ascii'))]
        raw = zlib.decompress(base64.b64decode(b''.join(lines))) if lines else None
    elif data[:4] == b'PK\x03\x04':
        # By the slide's number, or where a slide holds several, by that and the figure's own there
        found = {n if len(own) == 1 else (n, k): v for n, own in importlib.import_module(
            '.drawingml', __package__).sources(data).items() for k, v in enumerate(own, 1)}
        if slide is None and len(found) > 1 or slide is not None and slide not in found:
            raise ValueError((f'This deck holds {len(found)} figures' if slide is None else
                              f'No figure that viscose saved is on slide {slide}') + (
                                  f"; vc.open's slide picks one of {_listed(map(str, found))}" if found else ''))
        raw = next(iter(found.values()), None) if slide is None else found[slide]
    else:
        found = re.search(rb'<metadata id="viscose-source">([A-Za-z0-9+/=\s]*)</metadata>', data)
        raw = zlib.decompress(base64.b64decode(found.group(1))) if found else None
    return raw


def open(file, palette = None, size = None, unit = 'in', functions = None, medium = None, slide = None):
    """A figure back from a PDF, SVG, PNG, EPS, TIFF, or PowerPoint file that viscose saved, from the calls and data it
    carries (see Figure.save), with no script needed: as it was drawn, or in another `palette`, such as a name, a dark
    version, or a palette with larger type through dataclasses.replace, at another `size`, (width, height) in inches or
    with unit = 'mm' in millimeters, such as a journal's column, or for a `medium`, such as 'nature-1', a journal's
    column with its type (see Figure.for_medium). The file can also come as its bytes. Nothing in a file runs as code:
    it names Axes' plot methods and holds JSON and arrays, so a function that a plot call took, such as a heatmap's
    `fmt`, comes back only from `functions`, a dict by the name the error gives. Of a deck with several figures, `slide`
    is the slide of the one to open, counted from 1, also in a deck that the slide was copied into; where a slide holds
    several, it is (slide, figure), such as (3, 2), from the back of the slide to its front. The figure comes back as
    viscose drew it, without what was changed in PowerPoint."""
    data = bytes(file) if isinstance(file, (bytes, bytearray, memoryview)) else Path(file).read_bytes()
    if slide is not None and data[:4] != b'PK\x03\x04':
        raise ValueError('slide picks a figure of a PowerPoint deck, and this file is none')
    raw = _source_in(data, slide)
    if raw is None:
        raise ValueError('This file carries no figure source: it was saved with source = False or as a PDF/X, by '
                         'another program, or before viscose 0.3.0, or 0.5.0 for a slide, or an editor dropped it')
    text_part, _, tail = raw.partition(b'\n')
    head = json.loads(text_part)
    if head.get('format', 0) > SOURCE_FORMAT:
        raise ValueError(f"This figure's source is in a newer format, from viscose {head.get('viscose')}")
    arrays = []
    for t in head['arrays']:
        if 'values' in t:
            values = t['values']
            if np.dtype(t['dtype']).kind == 'f':
                values = [math.nan if u is None else float(u) if isinstance(u, str) else u for u in values]
            arrays.append(np.array(values, dtype = t['dtype']).reshape(t['shape']))
        else:
            store = np.dtype(t['store'])
            grouped = np.frombuffer(tail, np.uint8, t['length'], t['offset']).reshape(store.itemsize, -1)
            arrays.append(np.frombuffer(grouped.T.tobytes(), store).astype(t['dtype']).reshape(t['shape']))
    # A figure and axes that hold what in_palette copies, which then draws them anew
    stub, axes, cats = Figure.__new__(Figure), [Axes.__new__(Axes) for _ in head['axes']], {}
    images = importlib.import_module('.pictures', __package__).held(data) if b'"shown":"' in text_part else {}
    dec = lambda v: _decode(v, arrays, axes, functions, images)
    for ax, h in zip(axes, head['axes']):
        ax._cell, ax._span, ax._fixed, ax._outer = dec(h['cell']), dec(h['span']), dec(h['fixed']), dec(h['outer'])
        ax._share = {k: [axes[i] for i in group] for k, group in h['share'].items()}
        ax._cats = {k: cats.setdefault((k, i), {}) for k, i in h['cats'].items()}
        ax._align, ax._veil = {k: axes[i] for k, i in h['align'].items()}, frozenset(h.get('veil', ()))
        ax._inset = (axes[h['inset'][0]], *h['inset'][1:]) if 'inset' in h else None
    found = head['figure']
    stub.axes = axes
    stub._base = dec(found['size'])
    stub._title, stub._subtitle, stub._held, stub.legible = found['title'], found['subtitle'], found['held'], found[
        'legible']
    stub._grid, stub._texts, stub._panels = dec(found['grid']), dec(found['texts']), found.get('panels', False)
    stub._alt, stub._made = found.get('alt'), dec(found.get('made'))
    stub._edits, stub._maker = dec(found.get('edits', [])), dec(found.get('maker'))
    stub._shaped, stub._flowed = dec(found.get('shaped')), dec(found.get('flowed'))
    kept, stub._zoom = found.get('medium', (None, 1.0))
    stub._medium = Medium(**kept) if kept else None
    for _, name, _, _ in head['calls']:
        if name[:1] == '_' or not hasattr(getattr(Axes, name, None), '__wrapped__'):
            raise ValueError(f'{name!r} is not a plot method of Axes')
    stub._calls = [(axes[i], name, dec(args), dec(kwargs)) for i, name, args, kwargs in head['calls']]
    if 'order' in found:
        stub.row_order, stub.col_order = dec(found['order'])
    spec = head['palette']
    # The palette it was drawn in, whose shades the calls may name by color, as in_palette carries them over
    stub.pal = (_named(spec) if isinstance(spec, str) else _named(spec['dark']).dark(spec['paper']) if 'dark' in spec
                else Palette(**{k: dec(v) for k, v in spec['settings'].items()}))
    if 'settings' in spec:
        # Files from before 0.4.6 spell out the dark version of a palette viscose ships, whose light one is known
        stub.pal = next((p for p in (v.dark() for v in SHIPPED.values()) if p == stub.pal), stub.pal)
    fig = stub.in_palette(stub.pal.name if palette is None and isinstance(spec, str) else
                          stub.pal if palette is None else palette)
    if size is not None and fig._medium is not None:
        # The size it prints at, which makes a medium of that width of the one it is for
        w, h = (v * UNITS[_unit(unit, ('in', 'mm'))] / UNITS['mm'] for v in size)
        fig = fig.for_medium(replace(fig._medium, width = w), height = h)
    elif size is not None:
        was = fig._base
        fig._base = fig.width, fig.height = tuple(v * UNITS[_unit(unit, ('in', 'mm'))] for v in size)
        fig._rescale(fig._base[0] / was[0], fig._base[1] / was[1])
        fig._edits = importlib.import_module('.revision', __package__).noted(
            fig, Element('figure'), {'size': tuple(v / 72.0 for v in fig._base)})
    return fig if medium is None else fig.for_medium(medium)


def _said(label):
    """A column's, an index entry's, or a group's label as text, the levels of a MultiIndex's apart by commas."""
    return ', '.join(map(str, label)) if isinstance(label, tuple) else str(label)


def _pandas_figure(ax, n, layout, figsize, palette, sharex = False, sharey = False):
    """The axes of n panels that the pandas backend draws: `ax` itself for one, else a new figure's, in `layout` rows
    and columns, of which one may be -1 to fit n, or else one above the other, a few inches each, with panels left
    over switched off. Returns (figure, the panels, all axes in rows and columns)."""
    if ax is not None:
        if not isinstance(ax, Axes):
            raise TypeError('The viscose backend draws on viscose Axes, as vc.subplots gives them, not on '
                            f'{type(ax).__module__}.{type(ax).__name__}')
        if n != 1:
            raise ValueError(f'ax takes one panel, and this plot has {n}; without ax it draws a figure of its own')
        return ax.figure, [ax], np.array([[ax]], dtype = object)
    rows, cols = (n, 1) if layout is None else layout
    rows, cols = (math.ceil(n / cols), cols) if rows == -1 else (rows, math.ceil(n / rows)) if cols == -1 else (
        rows, cols)
    if rows * cols < n:
        raise ValueError(f'A layout of {rows} by {cols} holds fewer than its {n} panels')
    figsize = figsize or ((6.4, 4.8) if rows * cols == 1 else (max(6.4, 3.6 * cols), max(4.8, 2.6 * rows)))
    fig, axes = subplots(rows, cols, figsize = figsize, palette = palette, sharex = sharex, sharey = sharey)
    grid = np.empty((rows, cols), dtype = object)
    grid.flat[:] = list(np.ravel(axes))
    for extra in grid.flat[n:]:
        extra.off()
    return fig, list(grid.flat[:n]), grid


def _pandas_boxes(a, groups, vert, color, alpha, width):
    """Box plots of {label: values} on an axes, in one color for all, a list of them, or some by label."""
    if isinstance(color, dict) and any(str(k) not in groups for k in color):
        raise ValueError(f"viscose's boxes take a color, one per box, or a dict by {', '.join(groups)}, got {color!r}")
    default = a.pal.contrast(len(groups))
    by = {str(k): v for k, v in color.items()} if isinstance(color, dict) else {}
    colors = (None if color is None else [by.get(k, d) for k, d in zip(groups, default)] if by else
              list(itertools.islice(itertools.cycle(color), len(groups))) if isinstance(color, (list, np.ndarray)) else
              [color] * len(groups))
    a.boxplot(groups, orient = None if vert else 'h', colors = colors, alpha = 1.0 if alpha is None else alpha,
              **({} if width is None else {'width': width}))


def _pandas_grid(n):
    """Rows and columns of a grid for n panels, as pandas lays out df.hist() and grouped box plots: one, two side by
    side, two by two for three or four, else k by k - 1 where that holds them, else k by k."""
    k = math.ceil(math.sqrt(n))
    return {1: (1, 1), 2: (1, 2), 3: (2, 2), 4: (2, 2)}.get(n) or ((k, k - 1) if k * (k - 1) >= n else (k, k))


def _pandas_shown(fig, rest):
    """Raise for arguments left in `rest`, which the plot cannot draw, or else note the figure to show once the
    running Jupyter cell ends, as matplotlib's inline backend shows its figures, so that whatever the cell changes on
    its axes shows too; outside Jupyter nothing shows by itself, and fig.save or fig.show does."""
    if rest:
        raise TypeError(f"viscose's pandas plots take no {', '.join(map(repr, rest))}")
    ipython = sys.modules.get('IPython')
    shell = ipython.get_ipython() if ipython is not None else None
    if shell is None or type(shell).__name__ == 'TerminalInteractiveShell':
        return
    if all(s is not shell for s in _HOOKED):
        shell.events.register('post_execute', _show_pending)
        _HOOKED.append(shell)
    if all(f is not fig for f in _PENDING):
        _PENDING.append(fig)


def _show_pending():
    while _PENDING:
        _PENDING.pop(0).show(viewer = False)


def plot(data, kind = 'line', **kwargs):
    """pandas' plots, drawn by viscose: pandas calls this once pd.options.plotting.backend = 'viscose', or for one call
    given backend = 'viscose', so that df.plot(), df.plot.bar(), s.plot.kde(), and the rest draw in the palette.
    Columns are named directly where they can be, else in a legend, a single series by its name on the value axis,
    the index by its name, dates on an axis of dates, and each point of a scatter plot by its row, for highlights and
    hover text. It takes pandas' arguments, x, y, ax, subplots (True, or groups of columns), sharex, sharey, layout,
    figsize, use_index, title, grid, legend, style, logx, logy, loglog, xticks, yticks, xlim, ylim, rot, fontsize,
    yerr, xlabel, ylabel, label, color (one, a list, or a dict by column), alpha, linewidth, marker, markersize,
    linestyle, stacked, width, bins, density, bw_method, ind, s, c, vert, and colormap, as one of viscose's scales, as
    the palette brings its own colors, and viscose's own palette and highlight. Kinds are line, bar, barh, area, hist,
    box, kde, and scatter; pie and hexbin raise, naming what shows the same. Returns the Axes, or with subplots an
    array of them, as pandas does, and in Jupyter the figure shows once the cell ends."""
    if kind in PANDAS_INSTEAD:
        raise ValueError(PANDAS_INSTEAD[kind])
    if kind not in PANDAS_KINDS:
        raise ValueError(f"pandas' kind of plot has to be one of {', '.join(PANDAS_KINDS)}, got {kind!r}")
    for key, v in kwargs.items():
        if kind not in PANDAS_OWN.get(key, PANDAS_KINDS) and v is not None and v is not False:
            raise ValueError(f"viscose's {kind} plots take no {key}, which is for {_listed(PANDAS_OWN[key])}" + (
                ', while ax.plot(x, y, c = ...) colors a line along its way' if (kind, key) == ('line', 'c') else ''))
    o = {{'linewidth': 'lw', 'markersize': 'ms', 'linestyle': 'ls'}.get(k, k): v for k, v in kwargs.items()}
    for key, why in (('table', 'viscose draws no table under a plot'),
                     ('secondary_y', 'viscose draws one y axis per plot; subplots = True gives each column its own'),
                     ('xerr', 'viscose draws error bars along y, as yerr gives them')):
        if o.pop(key, None) not in (None, False):
            raise ValueError(why)
    for key in ('mark_right', 'include_bool', 'sort_columns', 'position'):
        o.pop(key, None)
    by = o.pop('by', None)
    # pandas hands a backend x and y as given, where an integer names a column by its place, unless the columns are
    # integers themselves
    columns = data.columns if _pandas(data) == 'DataFrame' else None
    placed = lambda v: (columns[v] if columns is not None and isinstance(v, numbers.Integral) and not isinstance(
        v, bool) and columns.inferred_type not in ('integer', 'mixed-integer') else v)
    for key in ('x', 'y'):
        if o.get(key) is not None:
            o[key] = [placed(v) for v in o[key]] if isinstance(o[key], list) else placed(o[key])
    # pandas' name for the columns whose values these two draw
    if kind in ('box', 'hist') and (column := o.pop('column', None)) is not None:
        o['y'] = column
    # Grouped, a box plot is a panel per column with a box per group, and a histogram a panel per group
    if by is not None and kind in ('box', 'hist'):
        o.pop('x', None)
        keep = {k: o.pop(k) for k in ('ax', 'figsize', 'layout', 'grid', 'palette', 'highlight') if k in o}
        y = o.pop('y', None)
        if kind == 'hist':
            return hist_frame(data, column = y, by = by, bins = o.pop('bins', 10), legend = o.pop('legend', False),
                              **keep, **o)
        drawn = boxplot_frame(data, column = y, by = by, rot = o.pop('rot', 0), fontsize = o.pop('fontsize', None),
                              **keep, **o)
        # The axes by the column each shows, as pandas gives them for df.plot.box(by = ...)
        shown = (data.to_frame() if _pandas(data) == 'Series' else data if y is None else
                 data[y if isinstance(y, list) else [y]]).select_dtypes('number').columns
        return importlib.import_module('pandas').Series(list(drawn), index = [c for c in shown if c not in (
            by if isinstance(by, list) else [by])], dtype = object)
    series = _pandas(data) == 'Series'
    label = o.pop('label', None)
    name = (data.name if label is None else label) if series else None
    frame = (data if name is None else data.rename(name)).to_frame() if series else data
    x, y, ax, title, legend = (o.pop(k, None) for k in ('x', 'y', 'ax', 'title', 'legend'))
    color, style, alpha, lw, marker, ms, ls, yerr, width, colormap = (o.pop(k, None) for k in (
        'color', 'style', 'alpha', 'lw', 'marker', 'ms', 'ls', 'yerr', 'width', 'colormap'))
    palette, highlight, figsize, split = o.pop('palette', None), o.pop('highlight', None), o.pop('figsize', None), (
        o.pop('subplots', False))
    stacked, layout, given = o.pop('stacked', kind == 'area'), o.pop('layout', None), {}
    bins, density, bw, ind = o.pop('bins', 10), o.pop('density', False), o.pop('bw_method', None), o.pop('ind', None)
    vert = o.pop('vert', o.pop('orientation', 'vertical') != 'horizontal')
    if not vert and kind != 'box':
        raise ValueError("viscose's histograms stand upright, and only box plots lie across; barh draws bars across")
    if isinstance(title, list) and not split:
        raise ValueError('A list of titles takes subplots = True, a title for each panel')
    if colormap is not None and colormap not in ('sequential', 'sequential_r', 'diverging'):
        raise ValueError(f"viscose's color scales come from the palette, 'sequential', 'sequential_r', or "
                         f"'diverging', not {colormap!r}")
    scale = colormap or 'sequential'
    dashed = _dashed(ls)
    if kind == 'scatter':
        if x is None or y is None:
            raise ValueError('A scatter plot takes x and y, as columns')
        fig, panels, out = _pandas_figure(ax, 1, None, figsize, palette)
        a = panels[0]
        # The index only names the points, as in pandas, where use_index changes nothing for a scatter
        c, s, _ = o.pop('c', None), o.pop('s', None), o.pop('use_index', None)
        column = lambda v: v is not None and np.ndim(v) == 0 and v in frame.columns
        if column(s):
            given.update(size = frame[s].to_numpy(dtype = float), size_label = _said(s))
        elif s is not None:
            given['s'] = s
        if column(c) and frame[c].dtype.kind in 'biuf':
            given.update(c = frame[c].to_numpy(dtype = float), cmap = scale)
        elif column(c):
            given.update(hue = frame[c], hue_label = _said(c))
        elif np.ndim(c) == 1 and len(c) == len(frame) and np.asarray(c).dtype.kind in 'biuf':
            # A value per point, as pandas maps it onto a color scale
            given.update(c = np.asarray(c, dtype = float), cmap = scale)
        elif c is not None or color is not None:
            given['color'] = color if c is None else c
        a.scatter(frame[x], frame[y], alpha = 1.0 if alpha is None else alpha, marker = marker or 'o',
                  names = [_said(v) for v in frame.index], **given)
        if 'c' in given:
            a.colorbar(_said(c) if column(c) else '')
        groups, values, index = [[None]], None, frame.index
    else:
        if isinstance(yerr, str):
            # A column of them, looked up before x and y pick theirs
            if yerr not in frame.columns:
                raise ValueError(f'yerr names a column, and {yerr!r} is none of them')
            yerr, frame = frame[yerr], frame.drop(columns = yerr)
        if x is not None:
            frame = frame.set_index(x)
        if y is not None:
            frame = frame[y if isinstance(y, list) else [y]]
            # A label for the column y names, or labels for those it lists, as pandas names them
            if label is not None and not series:
                frame = frame.set_axis(list(label) if isinstance(y, list) and isinstance(label, (list, tuple)) else
                                       [label] * frame.shape[1], axis = 1)
        if not o.pop('use_index', True):
            frame = frame.reset_index(drop = True)
        values = frame.select_dtypes('number')
        if values.shape[1] == 0:
            raise TypeError('no numeric data to plot')
        index = values.index
        index = index.to_timestamp() if type(index).__name__ == 'PeriodIndex' else index
        if type(index).__name__ == 'TimedeltaIndex':
            # Durations in the largest unit of which the span holds two, which the axis name then gives
            seconds = index.total_seconds().to_numpy()
            span = np.nanmax(seconds) - np.nanmin(seconds) if np.isfinite(seconds).any() else 0.0
            unit, size = next((u for u in (('days', 86400.0), ('h', 3600.0), ('min', 60.0)) if span >= 2 * u[1]),
                              ('s', 1.0))
            values = values.set_axis(seconds / size)
            values.index.name = unit if index.name is None else f'{_said(index.name)} ({unit})'
            index = values.index
        xs = np.array([_said(v) for v in index], dtype = object) if type(index).__name__ == 'MultiIndex' else index
        # Rows of labels, not of numbers or dates, some of them alike, each keep a place of their own
        again = (index.dtype.kind == 'O' and index.inferred_type not in ('integer', 'floating', 'mixed-integer-float',
                                                                         'decimal') and
                 _days(index) is None and len({_said(v) for v in index}) < len(index))
        xs = np.arange(len(index)) if again else xs
        # Columns by their place, as two may share a name
        cols = list(values.columns)
        groups = ([[j] for j in range(len(cols))] if split is True else [
            [j for c in g for j, d in enumerate(cols) if d == c] for g in split] + [
            [j] for j, d in enumerate(cols) if all(d not in g for g in split)] if split else [list(range(len(cols)))])
        if isinstance(title, list) and len(title) != len(groups):
            raise ValueError(f'A list of titles has a title for each of the {len(groups)} panels, got {len(title)}')
        sharex, sharey = o.pop('sharex', None), o.pop('sharey', False)
        fig, panels, out = _pandas_figure(ax, len(groups), layout, figsize, palette, bool(split) and (
            ax is None if sharex is None else sharex), bool(split) and sharey)
        # A color or a style for all columns, or one per column, by place or by name
        pick = lambda v, j: (v.get(cols[j]) if isinstance(v, dict) else v[j % len(v)] if isinstance(
            v, (list, tuple)) and not all(isinstance(u, numbers.Real) for u in v) else v)
        days = _days(index)
        names = [_said(v) for v in index] if days is None else [_date_text(v) for v in days]
        # Dates on the first of every month, or every year, by the month or the year alone, and a missing one as no date
        found = [] if days is None else [_date(v) for v in days if np.isfinite(v)]
        if found and all(not (d.day - 1 or d.hour or d.minute) for d in found):
            names = [str(_date(v).year) if all(d.month == 1 for d in found) else f'{MONTHS[_date(v).month - 1]} '
                     f'{_date(v).year}' if np.isfinite(v) else 'no date' for v in days]
        for a, group in zip(panels, groups):
            several = len(group) > 1 or legend is True
            # Error bars by column, from a table or dict of them, or one set for all
            errors = lambda c: (yerr.get(cols[c]) if isinstance(yerr, dict) else yerr[cols[c]] if
                                _pandas(yerr) == 'DataFrame' else yerr)
            if kind in ('bar', 'barh'):
                horizontal, matrix = kind == 'barh', values.iloc[:, group].to_numpy(dtype = float)
                place = names if len(set(names)) == len(names) else np.arange(len(names), dtype = float)
                if stacked and not horizontal:
                    a.stacked_bar(place, np.nan_to_num(matrix), labels = [_said(cols[c]) for c in group] if several
                                  else None, colors = None if color is None else [pick(color, c) for c in group],
                                  width = width, alpha = 1.0 if alpha is None else alpha)
                # Where stacked segments end, up from zero and down from it, for their error bars
                up, down = np.zeros(len(names)), np.zeros(len(names))
                for j, c in enumerate(group):
                    lab = _said(cols[c]) if several else None
                    if stacked and horizontal:
                        # Positive values stack right from zero and negative ones left, as stacked_bar stacks them
                        prior = np.nan_to_num(matrix[:, :j])
                        a.barh(place, np.nan_to_num(matrix[:, j]), left = np.where(matrix[:, j] < 0, np.where(
                            prior < 0, prior, 0.0).sum(axis = 1), np.where(prior > 0, prior, 0.0).sum(axis = 1)),
                               color = pick(color, c), label = lab, stacked = True, height = width,
                               alpha = 1.0 if alpha is None else alpha)
                    elif not stacked and len(group) == 1:
                        draw = a.barh if horizontal else a.bar
                        # A series takes a list of colors bar by bar, as pandas does, and a table column by column
                        draw(place, matrix[:, j], color = color if series and not isinstance(color, dict) else
                             pick(color, c), label = lab, alpha = 1.0 if alpha is None else alpha,
                             **({} if width is None else {'height' if horizontal else 'width': width}))
                    elif not stacked:
                        k = len(group)
                        at = np.arange(len(names)) + (j - (k - 1) / 2) * (width or 0.8) / k
                        draw = a.barh if horizontal else a.bar
                        draw(at, matrix[:, j], (width or 0.8) / k * 0.9, color = pick(color, c), label = lab,
                             alpha = 1.0 if alpha is None else alpha)
                    v = np.nan_to_num(matrix[:, j])
                    top = np.where(v < 0, down, up) + v
                    up, down = up + np.where(v > 0, v, 0.0), down + np.where(v < 0, v, 0.0)
                    if errors(c) is not None:
                        k = len(group)
                        at = (place if k == 1 or stacked else np.arange(len(names)) + (j - (k - 1) / 2) * (width or 0.8)
                              / k)
                        a.errorbar(at, top if stacked else matrix[:, j], np.asarray(errors(c), dtype = float))
                if not stacked and len(group) > 1 or not isinstance(place, list):
                    (a.set_yticks if horizontal else a.set_xticks)(list(range(len(names))), names)
            elif kind == 'box':
                _pandas_boxes(a, {_said(cols[c]): values.iloc[:, c].dropna().to_numpy(dtype = float) for c in group},
                              vert, color, alpha, width)
            else:
                every = values.iloc[:, group].to_numpy(dtype = float)
                edges = np.histogram_bin_edges(every[np.isfinite(every)], bins) if kind == 'hist' else None
                base = np.zeros(len(edges) - 1 if kind == 'hist' else 0)
                # Stacked lines and areas pile up from zero, columns of positive values up and of negative ones down
                up, down = np.zeros(len(index)), np.zeros(len(index))
                for c in group:
                    v, lab, said = (values.iloc[:, c].to_numpy(dtype = float), _said(cols[c]) if several else None,
                                    pick(style, c))
                    if said and any(ch in 'bgrcmykw' for ch in said):
                        raise ValueError(f"A style's color letter, as in {said!r}, is matplotlib's; viscose takes a "
                                         "color as color = a shade of the palette, such as 'a0', or any hex color")
                    dash = dashed if ls is not None else next((d for key, d in DASHES.items() if said and key in said),
                                                              None)
                    if stacked and kind in ('line', 'area'):
                        if (v > 0).any() and (v < 0).any():
                            raise ValueError('When stacked is True, each column must be either all positive or all '
                                             f'negative. Column {cols[c]!r} contains both positive and negative values')
                        neg = (v < 0).any()
                        lower = down if neg else up
                        v = lower + np.nan_to_num(v)
                        up, down = (up, v) if neg else (v, down)
                    # matplotlib's '.' is a small point, which here is a point
                    dot = marker or next((m for m in said or '' if m in marks.MARKERS),
                                         bool(said) and '.' in said and 'o')
                    if (kind == 'line' and dot and said and ls is None and
                            not any(key in said for key in DASHES)):
                        a.scatter(xs, v, color = pick(color, c), label = lab, marker = dot,
                                  alpha = 1.0 if alpha is None else alpha, **({} if ms is None else {'s': ms ** 2}))
                    elif kind == 'line':
                        a.plot(xs, v, pick(color, c), lw, lab, dot or False, 1.0 if alpha is None else alpha, dash,
                               **({} if ms is None else {'ms': ms ** 2}))
                    elif kind == 'area':
                        a.fill_between(xs, v, lower if stacked else 0.0, pick(color, c), 0.5 if alpha is None else
                                       alpha, lab)
                        a.plot(xs, v, a.artists[-1]['rgb'], lw, dash = dash)
                    elif kind == 'hist' and stacked:
                        counts = np.histogram(v[np.isfinite(v)], edges, density = density)[0]
                        a.bar((edges[:-1] + edges[1:]) / 2, counts, np.diff(edges) * 0.94, base, pick(color, c), lab,
                              1.0 if alpha is None else alpha, stacked = True)
                        base = base + counts
                    elif kind == 'hist':
                        a.hist(v, edges, pick(color, c), lab, density, (0.6 if len(group) > 1 else 1.0) if
                               alpha is None else alpha)
                    else:
                        v = v[np.isfinite(v)]
                        if callable(bw):
                            raise ValueError("viscose's kde takes bw_method as 'scott', 'silverman', or a number")
                        # Scott's or Silverman's factor, or one given, times the spread; nothing to draw without one
                        sigma = (len(v) ** -0.2 if bw in (None, 'scott') else (len(v) * 0.75) ** -0.2 if
                                 bw == 'silverman' else float(bw)) * np.std(v, ddof = 1) if len(v) > 1 else 0.0
                        lo, hi = (v.min(), v.max()) if len(v) else (0.0, 1.0)
                        grid = (np.linspace(lo - 0.5 * (hi - lo), hi + 0.5 * (hi - lo), 1000 if ind is None else ind)
                                if ind is None or np.ndim(ind) == 0 else np.asarray(ind, dtype = float))
                        if sigma > 0:
                            a.plot(grid, _kde(v, grid, sigma), pick(color, c), lw, lab, dash = dash,
                                   alpha = 1.0 if alpha is None else alpha, label_at = 'peak')
                    if kind == 'line' and errors(c) is not None:
                        a.errorbar(xs, v, np.asarray(errors(c), dtype = float), color = a.artists[-1]['rgb'])
                if kind in ('line', 'area') and again:
                    a.set_xticks(list(range(len(names))), names)
    for i, (a, group) in enumerate(zip(panels, groups)):
        value = (None if kind in ('scatter', 'box') or len(group) > 1 or legend is True else
                 name if series else _said(cols[group[0]]))
        across = None if index.name is None and not any(index.names) else _said(
            index.name if index.name is not None else tuple(v for v in index.names if v is not None))
        names_of = {'scatter': (_said(x), _said(y)), 'barh': (value, across), 'hist': (value, (
            'Density' if density else 'Count')), 'kde': (value, 'Density'), 'box': (None, None)}.get(
            kind, (across, value))
        xlabel, ylabel = o.get('xlabel', names_of[0]), o.get('ylabel', names_of[1])
        if xlabel is not None:
            a.set_xlabel(str(xlabel))
        if ylabel is not None:
            a.set_ylabel(str(ylabel))
        if o.get('grid') is not None:
            a.grid(bool(o['grid']))
        for axis in 'xy':
            log = o.get('log' + axis) or o.get('loglog')
            if log == 'sym':
                raise ValueError('viscose has no symmetric log scale; a function scale, set_xscale(\'function\', '
                                 'functions = (...)), draws one')
            if log:
                (a.set_xscale if axis == 'x' else a.set_yscale)('log')
            if o.get(axis + 'ticks') is not None:
                (a.set_xticks if axis == 'x' else a.set_yticks)(list(o[axis + 'ticks']))
            if o.get(axis + 'lim') is not None:
                (a.set_xlim if axis == 'x' else a.set_ylim)(*o[axis + 'lim'])
        if o.get('rot') is not None:
            a.tick_params('x', labelrotation = o['rot'])
        if o.get('fontsize') is not None:
            a.tick_params(labelsize = o['fontsize'])
        if title is not None and (isinstance(title, list) or not split):
            a.set_title(str(title[i] if isinstance(title, list) else title))
        if highlight is not None:
            a.highlight(highlight)
        if a.legend_items and legend is not False:
            a.legend()
    if title is not None and split and not isinstance(title, list):
        fig.suptitle(str(title))
    for key in ('xlabel', 'ylabel', 'grid', 'logx', 'logy', 'loglog', 'xticks', 'yticks', 'xlim', 'ylim', 'rot',
                'fontsize'):
        o.pop(key, None)
    _pandas_shown(fig, o)
    # One above the other as a row of axes, as pandas gives them, and a layout asked for in its rows and columns
    return (out.ravel() if layout is None else out) if split else panels[0]


def hist_frame(data, column = None, by = None, grid = True, xlabelsize = None, xrot = None, ylabelsize = None,
               yrot = None, ax = None, sharex = False, sharey = False, figsize = None, layout = None, bins = 10,
               legend = False, **kwargs):
    """pandas' df.hist() through viscose: a histogram per numeric column, each titled by it, in a grid; with `by`, a
    column or values to group the rows by, a panel per group, its columns' histograms on common bins. It takes
    pandas' arguments and color, alpha, density, palette, and highlight; y labels lie level, as viscose sets them,
    whatever yrot says. Returns the axes as a grid, or with `by` in a row, as pandas does."""
    o = dict(kwargs)
    color, alpha, density = o.pop('color', None), o.pop('alpha', None), o.pop('density', False)
    palette, highlight = o.pop('palette', None), o.pop('highlight', None)
    frame = data.to_frame() if _pandas(data) == 'Series' else data
    keys = frame[by] if np.ndim(by) == 0 and by is not None and by in frame.columns else [
        frame[b] for b in by] if isinstance(by, list) and all(b in frame.columns for b in by) else by
    frame = frame if column is None else frame[column if isinstance(column, list) else [column]]
    values = frame.select_dtypes('number')
    if values.shape[1] == 0:
        raise TypeError('no numeric data to plot')
    parts = ([(_said(c), values[[c]]) for c in values.columns] if keys is None else
             [(_said(k), part) for k, part in values.groupby(keys)])
    fig, panels, out = _pandas_figure(ax, len(parts), layout or _pandas_grid(len(parts)), figsize, palette, sharex,
                                      sharey)
    for a, (title, part) in zip(panels, parts):
        every = part.to_numpy(dtype = float)
        edges = np.histogram_bin_edges(every[np.isfinite(every)], bins)
        for c in part.columns:
            a.hist(part[c].to_numpy(dtype = float), edges, color, _said(c) if legend or part.shape[1] > 1 else None,
                   density, (0.6 if part.shape[1] > 1 else 1.0) if alpha is None else alpha)
        a.set_title(title)
        a.grid(grid)
        a.tick_params('x', labelsize = xlabelsize, labelrotation = xrot)
        a.tick_params('y', labelsize = ylabelsize)
        if highlight is not None:
            a.highlight(highlight)
        if a.legend_items:
            a.legend()
    _pandas_shown(fig, o)
    # Grouped, the panels in a row, as pandas gives them
    return out if keys is None else out.ravel()


def hist_series(data, by = None, ax = None, grid = True, xlabelsize = None, xrot = None, ylabelsize = None,
                yrot = None, figsize = None, bins = 10, legend = False, **kwargs):
    """pandas' s.hist() through viscose: the series's histogram, its name on the x axis, or with `by`, values to group
    it by, a panel per group, as hist_frame draws them. Returns the Axes, or the grid of them with `by`."""
    if by is not None:
        return hist_frame(data, by = by, grid = grid, xlabelsize = xlabelsize, xrot = xrot, ylabelsize = ylabelsize,
                          ax = ax, figsize = figsize, bins = bins, legend = legend, **kwargs)
    found = hist_frame(data, grid = grid, xlabelsize = xlabelsize, xrot = xrot, ylabelsize = ylabelsize, ax = ax,
                       figsize = figsize, bins = bins, legend = legend, **kwargs)
    a = found[0, 0]
    a.set_title('')
    if data.name is not None:
        a.set_xlabel(_said(data.name))
    return a


def boxplot_frame(data, column = None, by = None, ax = None, fontsize = None, rot = 0, grid = True, figsize = None,
                  layout = None, return_type = None, **kwargs):
    """pandas' df.boxplot() through viscose: a box per numeric column, each value over it, as viscose draws boxes; with
    `by`, a column or columns to group the rows by, a panel per column with a box per group. It takes pandas'
    arguments and vert, color, alpha, width, palette, and highlight. Returns the Axes, or with `by` an array of them;
    return_type 'dict' or 'both', which give matplotlib's lines, raises."""
    if return_type not in (None, 'axes'):
        raise ValueError(f"viscose's box plots return their axes, not {return_type!r}, which holds matplotlib's lines")
    o = dict(kwargs)
    palette, highlight, color, alpha, width = (o.pop(k, None) for k in ('palette', 'highlight', 'color', 'alpha',
                                                                       'width'))
    vert = o.pop('vert', o.pop('orientation', 'vertical') != 'horizontal')
    frame = data.to_frame() if _pandas(data) == 'Series' else data
    values = (frame if column is None else frame[column if isinstance(column, list) else [column]]).select_dtypes(
        'number').drop(columns = [] if by is None else [c for c in np.atleast_1d(by) if c in frame.columns],
                       errors = 'ignore')
    if values.shape[1] == 0:
        raise TypeError('no numeric data to plot')
    boxes = ([(None, {_said(c): values[c].dropna().to_numpy(dtype = float) for c in values.columns})] if by is None else
             [(_said(c), {_said(k): part.dropna().to_numpy(dtype = float) for k, part in values[c].groupby(
                 [frame[b] for b in by] if isinstance(by, list) else frame[by])}) for c in values.columns])
    fig, panels, out = _pandas_figure(ax, len(boxes), layout or (1, len(boxes)), figsize, palette)
    for a, (title, groups) in zip(panels, boxes):
        _pandas_boxes(a, groups, vert, color, alpha, width)
        if title is not None:
            a.set_title(title)
        if by is not None:
            (a.set_xlabel if vert else a.set_ylabel)(_said(by if np.ndim(by) == 0 else tuple(by)))
        a.grid(grid)
        if rot:
            a.tick_params('x', labelrotation = rot)
        if fontsize is not None:
            a.tick_params(labelsize = fontsize)
        if highlight is not None:
            a.highlight(highlight)
    _pandas_shown(fig, o)
    return panels[0] if by is None else out.ravel()


def boxplot_frame_groupby(grouped, subplots = True, column = None, fontsize = None, rot = 0, grid = True, ax = None,
                          figsize = None, layout = None, sharex = False, sharey = True, **kwargs):
    """pandas' grouped.boxplot() through viscose: with subplots, a panel per group, titled by it, with a box per
    numeric column, returned as a pandas Series of axes by group, as pandas does; without, one axes with a box per
    group and column."""
    o = dict(kwargs)
    palette, highlight, color, alpha, width = (o.pop(k, None) for k in ('palette', 'highlight', 'color', 'alpha',
                                                                       'width'))
    vert = o.pop('vert', o.pop('orientation', 'vertical') != 'horizontal')
    parts = [(_said(k), (part if column is None else part[column if isinstance(column, list) else [column]])
              .select_dtypes('number').drop(columns = grouped.keys if isinstance(grouped.keys, list) else
                                            [grouped.keys], errors = 'ignore')) for k, part in grouped]
    boxes = ([(k, {_said(c): part[c].dropna().to_numpy(dtype = float) for c in part.columns}) for k, part in parts]
             if subplots else [(None, {f'{k}, {_said(c)}': part[c].dropna().to_numpy(dtype = float)
                                       for k, part in parts for c in part.columns})])
    fig, panels, out = _pandas_figure(ax, len(boxes), layout or _pandas_grid(len(boxes)), figsize, palette, sharex,
                                      sharey)
    for a, (title, groups) in zip(panels, boxes):
        _pandas_boxes(a, groups, vert, color, alpha, width)
        if title is not None:
            a.set_title(title)
        a.grid(grid)
        if rot:
            a.tick_params('x', labelrotation = rot)
        if fontsize is not None:
            a.tick_params(labelsize = fontsize)
        if highlight is not None:
            a.highlight(highlight)
    _pandas_shown(fig, o)
    if not subplots:
        return panels[0]
    return importlib.import_module('pandas').Series(panels, index = [k for k, _ in parts], dtype = object)
