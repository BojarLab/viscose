"""Figures in motion: one figure carried into the next, as an animated PNG, an MP4, or an animated SVG that a browser
plays as an <img> too and steps through at a click. A file of its own, as a whole output family that only vc.animate
and a stepped SVG load. Shapes pair across figures by the names PowerPoint's Morph pairs them on (drawingml.name_ops),
so the same calls on new data, at new limits, or in another palette move what they share and fade the rest."""
import difflib
import functools
import json
from xml.sax.saxutils import escape
import math
import shutil
import subprocess
import zlib
from pathlib import Path
import numpy as np
from glycorender import raster
from . import marks
from .drawingml import name_ops
from .figure import SHADOW_DPI, SVG_PIXELATED, THEME_PREFIX, _css, _shadow_layer, _smoothed

# What a transition's time does on its way, as SMIL's spline and as the same curve for frames drawn here
EASE = '0.42 0 0.58 1'
LINEAR, RISE, POUR, GONE = '0 0 1 1', '0.16 0.84 0.44 1', '0.35 0.2 0.75 0.75', '0 0.7 0.1 1'
TRANSITIONS = ('rise', 'pour', 'morph', 'fade', 'wipe', 'iris')
ENTRANCES = TRANSITIONS[:2]
# How many transitions' time marks take to enter, and how many seconds the axes stand bare before the first do
ENTER, BARE = 2.5, 0.4
# The share of its time after which a mark that moves in shows in full color
SHOWN = 0.2
# How each kind of mark enters: growing from its baseline, drawn from left to right, opening from its own middle, or
# appearing where it stands, in a wave across the axes; points fly in, and everything else fades in once those stand
GROW, DRAW, OPEN, POP = ('bars', 'stems', 'vsegs', 'density'), ('line', 'band', 'shape', 'hsegs', 'track', 'ridges'), (
    'box', 'violin', 'interval', 'errors'), ('heat', 'nodes', 'venn', 'boxes')
# Steps a stepped SVG through its states, each held at the end of its hold on the timeline: forward at a click, the
# space bar, Page Down, or the right arrow, which plays the transition, and back at Page Up or the left arrow, which
# jumps
STEP_SCRIPT = '''<script><![CDATA[(function(){
var s=document.currentScript.parentNode,holds=__HOLDS__,k=0,goal=null;
s.pauseAnimations();s.setCurrentTime(holds[0]);s.setAttribute('tabindex','0');s.style.outline='none';
function tick(){if(goal===null)return;if(s.getCurrentTime()>=goal){s.pauseAnimations();s.setCurrentTime(goal);
goal=null;}else requestAnimationFrame(tick);}
function go(i){if(i<0||i>=holds.length)return;if(i===k+1){k=i;goal=holds[i];s.unpauseAnimations();tick();}
else{k=i;goal=null;s.pauseAnimations();s.setCurrentTime(holds[i]);}}
s.addEventListener('click',function(){s.focus();go(k+1);});
var alone=document.documentElement===s||document.documentElement.hasAttribute('data-viscose');
(alone?document:s).addEventListener('keydown',function(e){
if(e.key==='ArrowRight'||e.key===' '||e.key==='PageDown'){go(k+1);e.preventDefault();}
else if(e.key==='ArrowLeft'||e.key==='PageUp'){go(k-1);e.preventDefault();}});
})();]]></script>
'''


def _ease(t, curve = EASE):
    """One of SMIL's splines as a function of time, by bisection on its curve's x."""
    if curve == LINEAR:
        return t
    x1, y1, x2, y2 = map(float, curve.split())
    lo, hi = 0.0, 1.0
    for _ in range(30):
        u = (lo + hi) / 2
        x = 3 * (1 - u) ** 2 * u * x1 + 3 * (1 - u) * u * u * x2 + u ** 3
        lo, hi = (u, hi) if x < t else (lo, u)
    u = (lo + hi) / 2
    return 3 * (1 - u) ** 2 * u * y1 + 3 * (1 - u) * u * u * y2 + u ** 3


def _moved(m, dx, dy, k):
    """A transform followed by a scale of k and a move by (dx, dy)."""
    return tuple(v * k for v in m[:4]) + (m[4] * k + dx, m[5] * k + dy)


def _swell(op):
    """How much larger than its own units an op's transform draws its lines."""
    m = op['ctm']
    return math.sqrt(abs(m[0] * m[3] - m[1] * m[2]))


def _named(fig, dx, dy, k = 1.0):
    """A figure's display list as PowerPoint's shapes come from it, each op named, a line of text's further runs and
    its halo after the line, and scaled by k and moved by (dx, dy) points onto a page that holds every figure of the
    animation."""
    ops = fig._shapes()
    name_ops(ops)
    lines, count = {}, {}
    for op in ops:
        if op['kind'] == 'text' and '_name' in op and op.get('line'):
            lines[op['line'][0]] = op['_name']
    for op in ops:
        if '_name' not in op:
            base = lines.get(op['line'][0], 'piece') if op.get('line') else 'piece'
            n = count[base] = count.get(base, 0) + 1
            op['_name'] = '%s ~%d' % (base, n)
        if dx or dy or k != 1:
            op['ctm'] = _moved(op['ctm'], dx, dy, k)
            if op.get('clip'):
                op['clip'] = [(box, _moved(m, dx, dy, k)) for box, m in op['clip']]
    return ops


def _merged(orders):
    """One drawing order for names that several figures draw in orders of their own, each kept."""
    out = []
    for names in orders:
        seen = set(out)
        if not out:
            out = list(names)
            continue
        merged = []
        for kind, i0, i1, j0, j1 in difflib.SequenceMatcher(None, out, names, autojunk = False).get_opcodes():
            merged += out[i0:i1] + ([] if kind == 'equal' else [v for v in names[j0:j1] if v not in seen])
        out = merged
    return out


def _numbers(op):
    """What morphs in an op, as one flat list of numbers, and the structure that must match for two ops to morph."""
    k = op['kind']
    if k == 'path':
        shape = tuple(s[0] for s in op['path'])
        nums = [v for s in op['path'] for v in s[1:]]
    elif k == 'text':
        shape, nums = (op['text'], id(op['ttf'])), [op['x'], op['y'], op['size'], op['char_space']]
    else:
        shape, nums = (op['w'], op['h'], op['rgb'], op.get('alpha')), []
    grad = op.get('fill_grad')
    paint = (k, bool(op.get('fill')), bool(op.get('stroke')), bool(op.get('even_odd')),
             None if grad is None else (grad[0], len(grad[2])), None if op.get('dash') is None else len(op['dash'][0]),
             len(op.get('clip') or ()))
    nums += list(op['ctm']) + list(op.get('fill_rgb') or ()) + list(op.get('stroke_rgb') or ()) + [
        op.get('fill_alpha', 1.0), op.get('stroke_alpha', 1.0), op.get('line_width', 1.0)]
    if grad is not None:
        nums += list(grad[1]) + [v for o, c in grad[2] for v in (o, *c)]
    if op.get('dash') is not None:
        nums += list(op['dash'][0]) + [op['dash'][1]]
    for box, m in op.get('clip') or ():
        nums += list(box) + list(m)
    return (shape, paint), nums


def _rebuilt(op, nums):
    """The op with its numbers in place of its own, the inverse of _numbers."""
    out, i = dict(op), 0
    def take(n):
        nonlocal i
        i += n
        return nums[i - n:i]
    k = op['kind']
    if k == 'path':
        out['path'] = [(s[0], *take(len(s) - 1)) for s in op['path']]
    elif k == 'text':
        out['x'], out['y'], out['size'], out['char_space'] = take(4)
    out['ctm'] = tuple(take(6))
    for key in ('fill_rgb', 'stroke_rgb'):
        if op.get(key) is not None:
            out[key] = tuple(min(1.0, max(0.0, v)) for v in take(len(op[key])))
    out['fill_alpha'], out['stroke_alpha'], width = take(3)
    if 'line_width' in op:
        out['line_width'] = width
    grad = op.get('fill_grad')
    if grad is not None:
        geo = tuple(take(len(grad[1])))
        stops = tuple((v[0], tuple(min(1.0, max(0.0, c)) for c in v[1:])) for v in (take(5) for _ in grad[2]))
        out['fill_grad'] = (grad[0], geo, stops)
    if op.get('dash') is not None:
        pattern = take(len(op['dash'][0]))
        out['dash'] = (pattern, take(1)[0])
    if op.get('clip'):
        out['clip'] = [(tuple(take(4)), tuple(take(6))) for _ in op['clip']]
    return out


def _faded(op, share):
    """The op at `share` of its opacity."""
    return dict(op, fill_alpha = op.get('fill_alpha', 1.0) * share, stroke_alpha = op.get('stroke_alpha', 1.0) * share)


def _between(a, b, t):
    """The ops `t` of the way from op a to op b: one op where they morph, else both, cross-fading, either None."""
    if a is not None and b is not None:
        (sa, na), (sb, nb) = _numbers(a), _numbers(b)
        if sa == sb:
            return [_rebuilt(a, [u + (v - u) * t for u, v in zip(na, nb)])]
    return ([_faded(a, 1.0 - t)] if a is not None and t < 1 else []) + ([_faded(b, t)] if b is not None and t > 0
                                                                          else [])


def _stretched(op, x, y, sx, sy, dx = 0.0, dy = 0.0):
    """The op scaled about the page's point (x, y) and then moved."""
    a, b, c, d, e, f = op['ctm']
    return dict(op, ctm = (a * sx, b * sy, c * sx, d * sy, (e - x) * sx + x + dx, (f - y) * sy + y + dy))


def _extent(ops):
    """The box (left, bottom, right, top) that ops take on the page, by their paths' points, a picture's corners, and
    a line of text's, from below its descenders to above its accents."""
    reach = lambda op: sum(op['ttf'].width(op['ttf'].gid(ch)) * op['size'] / 1000.0 + op['char_space'] for ch in
                           op['text'])
    pts = [_page(op['ctm'], *p) for op in ops for p in (
        [v for s in op['path'] for v in zip(s[1::2], s[2::2])] if op['kind'] == 'path' else
        [(op['x'] + u, op['y'] + v * op['size']) for u in (0.0, reach(op)) for v in (-0.3, 1.0)]
        if op['kind'] == 'text' else [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)])]
    xs, ys = zip(*pts) if pts else ((0.0, ), (0.0, ))
    return min(xs), min(ys), max(xs), max(ys)


def _entries(fig, place, ops, how):
    """How each op that enters a figure does, by name, as (the op it starts from, the one it ends as, when it starts
    and ends, as shares of the time that entering takes, and the curve it moves on)."""
    found, groups, k = {}, {}, place[2]
    for name, op in ops.items():
        scope, kind = op.get('scope') or ('page', 'page'), str(op.get('artist') or 'text').split()[0]
        groups.setdefault((scope[0], op.get('artist'), kind), []).append((name, op))
    def window(own):
        # What is drawn from left to right shows through this, as far as the widest stroke of its glow reaches
        left, bottom, right, top = _extent(own)
        pad = max([12.0 * k] + [op['line_width'] * _swell(op) / 2 for op in own if op['kind'] == 'path' and
                                op['stroke']])
        return left - pad, bottom - pad, right - left + 2 * pad, top - bottom + 2 * pad
    drawn = {(scope, artist): window([op for _, op in own]) for (scope, artist, kind), own in groups.items() if
             kind == 'line'}
    # When a line being drawn passes each share of its way, for the points on it
    ways = np.linspace(0.0, 1.0, 101)
    passed = [_ease(v) for v in ways]
    for (scope, artist, kind), members in groups.items():
        ax = fig.axes[int(scope[1:])] if scope[0] == 'a' and scope[1:].isdigit() else None
        x0, y0, w, h = (v * k + d for v, d in zip(ax.rect if ax else (0.0, 0.0, fig.width, fig.height),
                                                  (*place[:2], 0.0, 0.0)))
        flat = ax is not None and any(a.get('horizontal') for a in ax.artists if a['kind'] == kind)
        share = lambda x, y: min(max((y - y0) / (h or 1.0) if flat else (x - x0) / (w or 1.0), 0.0), 1.0)
        whole, parts = (window if kind in DRAW else _extent)([op for _, op in members]), {}
        if kind in GROW and ax is not None:
            # From zero, or from the axis where zero lies beyond it, as all of a stack does
            at, lim, to = (ax._tx, ax.xlim, 0) if flat else (ax._ty, ax.ylim, 1)
            zero = 0.0 if min(lim) <= 0.0 <= max(lim) and getattr(ax, '_%sscale' % 'yx'[flat]) != 'log' else lim[0]
            base = float(at(np.float64(zero))) * k + place[to]
        for name, op in members:
            parts.setdefault(op.get('part') if kind in (*OPEN, *POP, 'points') else None, []).append(op)
        boxes, places = {part: _extent(own) for part, own in parts.items()}, {part: n for n, part in enumerate(parts)}
        for i, (name, op) in enumerate(members):
            left, bottom, right, top = _extent([op])
            x, y, start, end, first, last, curve = (left + right) / 2, (bottom + top) / 2, op, op, 0.8, 1.0, LINEAR
            tier, polar = op.get('tier'), ax is not None and ax._polar
            if tier:
                # Each band of a field rises onto the one around it
                first = 0.6 * tier[0] / tier[1]
                start, last, curve = _stretched(op, x, y, 0.5, 0.5), first + 0.4, RISE
            elif polar and kind in GROW + DRAW + OPEN + ('points', ):
                # Around a circle, all marks open from its middle
                start, first, last, curve = _stretched(op, x0 + w / 2, y0 + h / 2, 0.001, 0.001), 0.0, 0.8, EASE
            elif kind == 'density':
                # A ridge rises from its own baseline
                first = 0.0
                start, last, curve = _stretched(op, x, whole[1], 1.0, 0.001), 0.8, EASE
            elif kind in GROW and ax is not None:
                first = 0.45 * share(x, y)
                start = _stretched(op, base, y, 0.001, 1.0) if flat else _stretched(op, x, base, 1.0, 0.001)
                last, curve = first + 0.55, RISE
            elif kind in DRAW:
                # Through a window that widens
                box = lambda u: ((*whole[:2], whole[2] * u, whole[3]), (1.0, 0.0, 0.0, 1.0, 0.0, 0.0))
                start, end = (dict(op, clip = [*(op.get('clip') or ()), box(u)]) for u in (0.0, 1.0))
                first, last, curve = (0.12, 0.92, EASE) if kind == 'band' else (0.0, 0.8, EASE)
            elif kind in OPEN:
                a, b, c, d = boxes[op.get('part')]
                u = share((a + c) / 2, (b + d) / 2) if not flat else min(max(((b + d) / 2 - y0) / (h or 1.0), 0.0), 1.0)
                first = 0.55 + 0.2 * u if kind in ('interval', 'errors') else 0.45 * u
                start = _stretched(op, (a + c) / 2, (b + d) / 2, *((0.001, 1.0) if flat else (1.0, 0.001)))
                last, curve = first + (0.25 if kind in ('interval', 'errors') else 0.55), RISE
            elif kind in POP:
                a, b, c, d = boxes[op.get('part')]
                across, down = (((a + c) / 2 - x0) / (w or 1.0), 1.0 - ((b + d) / 2 - y0) / (h or 1.0))
                first = 0.6 * min(max((across + down) / 2, 0.0), 1.0)
                start, last, curve = _stretched(op, (a + c) / 2, (b + d) / 2, 0.001, 0.001), first + 0.4, RISE
            elif kind == 'points' and op['kind'] == 'path' and (line := drawn.get((
                    scope, op.get('rides') or f"line {op.get('series')}"))):
                # As the line that it came with, or that has its name, gets there
                first = 0.8 * float(np.interp((x - line[0]) / line[2], passed, ways))
                start, last, curve = _stretched(op, x, y, 0.001, 0.001), min(first + 0.2, 1.0), RISE
            elif kind == 'points' and op['kind'] == 'path':
                # The layers of a point fly together, each point a little before or after its neighbors
                own = op['part'] if isinstance(op.get('part'), (int, np.integer)) else (
                    i if op.get('part') is None else places[op['part']])
                early = own * 0.6180339887 % 1.0
                start = _stretched(op, x, y, 1.0, 1.0, 0.0, (y0 if how == 'rise' else y0 + h) - y)
                # Rising they slow down, in a wave across the axes, and falling they come down as rain does, the further
                # the longer
                first = 0.3 * share(x, y) + 0.2 * early if how == 'rise' else 0.55 * early
                last, curve = (first + 0.5, RISE) if how == 'rise' else (first + 0.12 + 0.28 * min(
                    max((y0 + h - y) / (h or 1.0), 0.0), 1.0), POUR)
            elif kind == 'points':
                first, last = 0.3, 0.8
            found[name] = start, end, first, last, curve
    return found


class _Film:
    """The figures of an animation, each as its named ops on one page as large as the largest, centered on it."""
    def __init__(self, figures, how):
        if not figures:
            raise ValueError('An animation needs at least one figure')
        if how not in TRANSITIONS:
            raise ValueError(f'how is one of {TRANSITIONS}, got {how!r}')
        self.figures, self.how = figures, how
        # Figures for a medium at the size they print at, on a page in the first one's points, `zoom` times as large
        # on screen, so that figures of one medium keep their own points
        self.zoom = figures[0]._zoom
        for f in figures:
            f.layout()
        self.width = max(f.width * f._zoom for f in figures) / self.zoom
        self.height = max(f.height * f._zoom for f in figures) / self.zoom
        self.places = [((self.width - f.width * k) / 2, (self.height - f.height * k) / 2, k)
                       for f, k in ((f, f._zoom / self.zoom) for f in figures)]
        self.states = [{op['_name']: op for op in _named(f, *place)} for f, place in zip(figures, self.places)]
        # With an entrance, the first figure's axes stand bare before it, and each figure's own marks enter in turn
        self.entries, self.leaving = [{} for _ in figures], {}
        if how in ENTRANCES:
            self.figures, self.places = [figures[0], *figures], self.places[:1] + self.places
            bare = {}
            for k, op in self.states[0].items():
                # Axes, titles, and all else that does not show data
                layer, said = (op.get('scope') or ('page', 'page'))[1], op.get('name')
                if op.get('artist') is None and layer != 'marks' and (
                        layer != 'text' or said and not said.startswith('legend ')):
                    bare[k] = op
            self.states = [bare] + self.states
            entering = zip(figures, self.places[1:], self.states, self.states[1:])
            self.entries = [{}] + [_entries(f, place, {k: op for k, op in new.items() if k not in old}, how)
                                   for f, place, old, new in entering]
            # What the last figure shows goes back as it would have come into that one
            self.leaving = _entries(figures[-1], self.places[-1], {k: op for k, op in self.states[-1].items() if
                                                                   k not in bare}, how)
        self.order = _merged([list(s) for s in self.states])

    def frame(self, i, j, t, dpi):
        """The page `t` of the way from figure i to figure j, as 8-bit RGB, with its soft shadow cast by the marks as
        they stand, and its paper between the two figures' papers. What enters does so each in its own time, and goes
        back the way it came where the last figure gives way to the first's bare axes."""
        a, b, ops, late = self.figures[i], self.figures[j], [], t
        t = _ease(t) if i != j else t
        for name in self.order:
            old, new = self.states[i].get(name), self.states[j].get(name)
            entry = self.entries[j].get(name) if i < j else self.leaving.get(name) if i > j else None
            if entry and i < j:
                # Unseen before its own time, and soon in full color, or at its end where it only fades in
                start, end, first, last, curve = entry
                u = min(max((late - first) / (last - first), 0.0), 1.0)
                if u > 0.0:
                    ops += [_faded(op, u if start is end else min(u / SHOWN, 1.0))
                            for op in _between(start, end, _ease(u, curve))]
            elif entry and entry[0] is not entry[1]:
                ops += [_faded(op, 1.0 - t) for op in _between(*entry[:2], 1.0 - t)]
            else:
                ops += _between(old, new, t)
        paper = tuple(u + (v - u) * t for u, v in zip(a.pal.color('paper'), b.pal.color('paper')))
        strength, shine = (u + (v - u) * t for u, v in ((a.pal.shadow, b.pal.shadow), (a.pal.shine, b.pal.shine)))
        sc, under = dpi / 72.0, None
        cast = [op for op in ops if op.get('mark')]
        if (strength or shine) and cast:
            # A shadow in motion at half the resolution of one at rest, as soft as ever and drawn in half the time
            res = min(dpi, SHADOW_DPI) / (1 if t in (0.0, 1.0) else 2)
            layer = _shadow_layer(cast, self.width, self.height, res, strength, shine)
            h, w = int(round(self.height * sc)), int(round(self.width * sc))
            planes = np.stack([layer[..., k] if res == dpi else marks._upscale(layer[..., k], h, w, (0, h, 0, w))
                               for k in range(4)]).astype(np.float32)
            planes[:3] *= planes[3]
            under = (0, 0, planes)
        return raster.render(_smoothed(ops, dpi), self.width, self.height, sc, sc, paper, under = under)

    def _pace(self, hold, transition):
        """How long each figure is held, and how long the way from it to the next takes, which is longer where marks
        enter; the last one's leads back to the first."""
        enters = [any(start is not end for start, end, *_ in v.values()) for v in self.entries[1:] + self.entries[:1]]
        return ([min(BARE, hold) if self.how in ENTRANCES and i == 0 else hold for i in range(len(self.figures))],
                [transition * (ENTER if v else 1.0) for v in enters])

    def frames(self, hold, transition, fps, dpi, loop):
        """Every frame and its time on screen: each figure held, then the transition to the next, a frame per 1 / fps
        seconds, and with `loop` back to the first."""
        count, (holds, moves) = len(self.figures), self._pace(hold, transition)
        # Each figure, then the frames from it to the next, and with a loop from the last back to the first
        jobs = []
        for i in range(count):
            jobs.append((i, i, 0.0))
            n = max(1, round(moves[i] * fps))
            if i + 1 < count or (loop and count > 1):
                jobs += [(i, (i + 1) % count, f / n) for f in range(1, n)]
        stills = {}
        def draw(job):
            i, j, t = job
            if self.how in ('morph', *ENTRANCES) or i == j:
                return self.frame(i, j, t, dpi)
            a, b, t = stills[i], stills[j], _ease(t)
            h, w = a.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w] / h
            if self.how == 'fade':
                m = np.float32(t)
            else:
                # A soft edge, a fifth of the page's height, sweeping across or opening as a circle
                d = (xx + .45 * yy) / (w / h + .45) if self.how == 'wipe' else np.hypot(xx - w / h / 2, yy - .5)
                m = np.clip((t * 1.2 - d) / .2, 0, 1).astype(np.float32)[..., None]
            return np.round(a * (1 - m) + b * m).astype(np.uint8)
        # The stills first, which blends need, then the rest a few at a time, as drawing a frame holds the
        # interpreter's lock for part of its time and leaves numpy's threads idle for the rest
        with raster.workers(4) as pool:
            stills.update(zip(range(count), pool.map(draw, [(i, i, 0.0) for i in range(count)])))
            drawn = list(pool.map(lambda job: stills[job[0]] if job[0] == job[1] else draw(job), jobs))
        return [(px, holds[i] if i == j else 1.0 / fps) for (i, j, _), px in zip(jobs, drawn)]

    def svg(self, hold, transition, loop, step):
        """An animated SVG: each name one element, or one per run of figures where its shape changes in kind, whose
        geometry, colors, opacity, clip, and gradient SMIL moves from figure to figure, held `hold` seconds and moved
        over `transition`. With `step`, a script stops it at each figure until a click or a key."""
        n, (holds, moves) = len(self.figures), self._pace(hold, transition)
        starts = [sum(holds[:i]) + sum(moves[:i]) for i in range(n)]
        total = starts[-1] + holds[-1] + (moves[-1] if loop and n > 1 else 0.0) or hold or 1.0
        @functools.cache
        def timing(window = None):
            # Two keyframes per figure, its hold's start and end, and for a loop the first again at the end
            times = [v / total for at, held in zip(starts, holds) for v in (at, at + held)] + [1.0] * (loop and n > 1)
            splines = [LINEAR if k % 2 == 0 else EASE for k in range(len(times) - 1)]
            if window:
                # What enters figure i does so within the way there, from and to shares of it, on a curve of its own
                i, first, last, curve, *gone = window
                left = starts[i] - moves[i - 1]
                times[2 * i - 1:2 * i + 1] = ((left + v * moves[i - 1]) / total for v in (first, last))
                splines[2 * i - 1] = curve
                splines[2 * n - 1:] = gone * (loop and n > 1) or splines[2 * n - 1:]
            return 'dur="%ss" keyTimes="%s" calcMode="spline" keySplines="%s" %s' % (
                _num(total), ';'.join('%.6f' % min(1.0, v) for v in times), ';'.join(splines),
                'repeatCount="indefinite"' if loop else 'fill="freeze"')
        def animate(attr, values, tag = 'animate', window = None):
            values = [v for i in range(n) for v in (values[i], values[i])] + ([values[0]] if loop and n > 1 else [])
            if len(set(values)) == 1:
                return ''
            return '<%s attributeName="%s" values="%s" %s/>' % (tag, attr, ';'.join(values), timing(window))
        defs, body, clips = [], [], {}
        # The page's paper, between figures as each has it
        papers = [_css(f.pal.color('paper')) for f in self.figures]
        body.append('<rect width="%s" height="%s" fill="%s">%s</rect>' % (_num(self.width), _num(self.height),
                                                                          papers[0], animate('fill', papers)))
        # Each figure's soft shadow, an image that fades in and out with its figure
        for i, f in enumerate(self.figures):
            # Under bare axes lies none, and under marks that enter it follows them, and is gone before they are
            op = None if i == 0 and self.how in ENTRANCES else f._shadow_op(SHADOW_DPI, False)
            if op is not None:
                op['ctm'] = _moved(op['ctm'], *self.places[i])
                body.append(_image(op, animate('opacity', ['1' if k == i else '0' for k in range(n)],
                                               window = (i, 0.5, 1.0, EASE, GONE) if self.entries[i] else None)))
        for name in self.order:
            runs = []
            for i, state in enumerate(self.states):
                op = state.get(name)
                if op is None:
                    continue
                shape = _outline(op)
                key = (shape[0], _numbers(op)[0][1]) if op['kind'] != 'image' else (_numbers(op)[0], op['ctm'])
                if runs and runs[-1][0] == key:
                    runs[-1][1][i] = (op, shape)
                else:
                    runs.append((key, {i: (op, shape)}))
            for _, found in runs:
                i = min(found)
                body.append(self._track(found, n, animate, defs, clips, self.entries[i].get(name) and (
                    i, *self.entries[i][name])))
        for (rects, window), cid in clips.items():
            x, y, w, h = rects[0]
            moving = ''.join(animate(attr, [_num(r[k]) for r in rects], window = window)
                             for k, attr in enumerate(('x', 'y', 'width', 'height')))
            defs.append('<clipPath id="%sm%s"><rect x="%s" y="%s" width="%s" height="%s">%s</rect></clipPath>'
                        % (THEME_PREFIX, cid, _num(x), _num(y), _num(w), _num(h), moving))
        # What the last figure shows, which a build-up's last step shows whole, for a screen reader
        said = '<title id="{0}t">%s</title><desc id="{0}d">%s</desc>\n'.format(THEME_PREFIX) % (
            escape(self.figures[-1]._name()), escape(self.figures[-1]._told()))
        svg = ('<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="%s" height="%s" '
               'viewBox="0 0 %s %s" role="img" aria-labelledby="{0}t {0}d">\n<metadata>viscose</metadata>\n%s%s'
               '<g transform="matrix(1 0 0 -1 0 %s)">\n%s\n</g>\n'.replace('{0}', THEME_PREFIX)
               % (_num(self.width * self.zoom), _num(self.height * self.zoom), _num(self.width), _num(self.height),
                  said,
                  '<defs>%s</defs>\n' % ''.join(defs) if defs else '', _num(self.height), '\n'.join(body)))
        if step:
            svg += STEP_SCRIPT.replace('__HOLDS__', json.dumps([round(v + u, 6) for v, u in zip(starts, holds)]))
        # Ids of its own, by its content, as several animations can stand in one page
        return (svg + '</svg>\n').replace(THEME_PREFIX, 'vm%08x' % zlib.crc32(svg.encode('utf-8')))

    def _track(self, found, n, animate, defs, clips, entry = None):
        """One element over the figures, from its op in each figure that has it here: in the others it is
        transparent, where it stands as in the nearest figure that has it, or, before the one that it enters, as its
        `entry` starts."""
        near = lambda i: found[min(found, key = lambda k: (abs(k - i), k > i))]
        seq, window, seen = [near(i) for i in range(n)], None, None
        if entry:
            i, start, end, first, last, curve = entry
            seq = [(start, _outline(start))] * i + [(end, seq[i][1])] + seq[i + 1:]
            window, seen = (i, first, last, curve), (i, first, last if start is end else first + SHOWN * (
                last - first), LINEAR)
        op, every = seq[0][0], animate
        animate = lambda attr, values, tag = 'animate': every(attr, values, tag, window)
        shown = every('opacity', ['1' if i in found else '0' for i in range(n)], window = seen)
        if op['kind'] == 'image':
            return _clipped(_image(op, shown), seq, clips, window)
        ds = [shape[1] for _, shape in seq]
        attrs = ['d="%s"' % ds[0]]
        moving = [animate('d', ds), shown]
        filled = op['kind'] == 'text' or op['fill']
        if filled:
            grad = op.get('fill_grad')
            if grad is not None:
                gid = '%sg%d' % (THEME_PREFIX, len(defs))
                defs.append(_gradient(gid, [o for o, _ in seq], animate))
                attrs.append('fill="url(#%s)"' % gid)
            else:
                fills = [_css(o['fill_rgb']) for o, _ in seq]
                attrs.append('fill="%s"' % fills[0])
                moving.append(animate('fill', fills))
            alphas = [_num(o['fill_alpha']) for o, _ in seq]
            attrs.append('fill-opacity="%s"' % alphas[0])
            moving.append(animate('fill-opacity', alphas))
            if op.get('even_odd'):
                attrs.append('fill-rule="evenodd"')
        else:
            attrs.append('fill="none"')
        if op['kind'] == 'path' and op['stroke']:
            strokes = [_css(o['stroke_rgb']) for o, _ in seq]
            widths = [_num(o['line_width'] * _swell(o)) for o, _ in seq]
            alphas = [_num(o['stroke_alpha']) for o, _ in seq]
            attrs += ['stroke="%s"' % strokes[0], 'stroke-width="%s"' % widths[0], 'stroke-opacity="%s"' % alphas[0]]
            moving += [animate('stroke', strokes), animate('stroke-width', widths), animate('stroke-opacity', alphas)]
            if op['cap']:
                attrs.append('stroke-linecap="%s"' % ('butt', 'round', 'square')[op['cap']])
            if op['join']:
                attrs.append('stroke-linejoin="%s"' % ('miter', 'round', 'bevel')[op['join']])
            if op.get('dash') and op['dash'][0]:
                attrs.append('stroke-dasharray="%s"' % ','.join(_num(v * _swell(op)) for v in op['dash'][0]))
        return _clipped('<path %s>%s</path>' % (' '.join(attrs), ''.join(moving)), seq, clips, window)


def _clipped(el, seq, clips, window):
    """An element within the clip its op has in each figure, noted among the animation's clips."""
    boxes = [_clip_box(op) for op, _ in seq]
    if all(b is None for b in boxes):
        return el
    rects = tuple(b or (-1e5, -1e5, 2e5, 2e5) for b in boxes)
    cid = clips.setdefault((rects, window if len(set(rects)) > 1 else None), len(clips))
    return '<g clip-path="url(#%sm%s)">%s</g>' % (THEME_PREFIX, cid, el)


def _num(v):
    s = ('%.2f' % v).rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s


def _page(m, x, y):
    return m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]


def _outline(op):
    """An op's geometry on the page as SVG path data, with the commands that two figures' data must share to morph:
    a path's segments, or a line of text's glyph outlines, as glycorender's SVG writer draws them."""
    m = op['ctm']
    if op['kind'] == 'image':
        return None, ''
    out = []
    if op['kind'] == 'path':
        for s in op['path']:
            if s[0] == 'h':
                out.append('Z')
                continue
            pts = [_page(m, s[i], s[i + 1]) for i in range(1, len(s), 2)]
            out.append({'m': 'M', 'l': 'L', 'c': 'C'}[s[0]] + ' '.join('%s %s' % (_num(x), _num(y)) for x, y in pts))
    else:
        ttf, pen = op['ttf'], op['x']
        gids = [ttf.gid(ch) for ch in op['text']]
        k = op['size'] / ttf.units_per_em
        for i, gid in enumerate(gids):
            for cmd, a in ttf.outline(gid):
                if cmd == 'Z':
                    out.append('Z')
                    continue
                pts = [_page(m, a[j] * k + pen, a[j + 1] * k + op['y']) for j in range(0, len(a), 2)]
                out.append(cmd + ' '.join('%s %s' % (_num(x), _num(y)) for x, y in pts))
            pen += ttf.width(gid) * op['size'] / 1000.0 + op['char_space']
            if i + 1 < len(gids):
                pen += ttf.kern(gid, gids[i + 1]) * k
    d = ''.join(out)
    return ''.join(c for c in d if c.isalpha()), d


def _clip_box(op):
    """The op's clip on the page as one rectangle (x, y, width, height), or None."""
    box = None
    for (x, y, w, h), m in op.get('clip') or ():
        pts = [_page(m, px, py) for px, py in ((x, y), (x + w, y), (x, y + h), (x + w, y + h))]
        lo = (min(p[0] for p in pts), min(p[1] for p in pts))
        hi = (max(p[0] for p in pts), max(p[1] for p in pts))
        if box is not None:
            lo = (max(lo[0], box[0]), max(lo[1], box[1]))
            hi = (min(hi[0], box[0] + box[2]), min(hi[1], box[1] + box[3]))
        box = (lo[0], lo[1], max(0.0, hi[0] - lo[0]), max(0.0, hi[1] - lo[1]))
    return box


def _gradient(gid, ops, animate):
    """A gradient on the page whose geometry and stops move with its ops' over the figures."""
    kind, _, stops = ops[0]['fill_grad']
    geos = []
    for op in ops:
        m, geo = op['ctm'], op['fill_grad'][1]
        if kind == 'radial':
            cx, cy = _page(m, geo[0], geo[1])
            geos.append((cx, cy, geo[2] * _swell(op)))
        else:
            geos.append(_page(m, geo[0], geo[1]) + _page(m, geo[2], geo[3]))
    names = ('cx', 'cy', 'r') if kind == 'radial' else ('x1', 'y1', 'x2', 'y2')
    attrs = ' '.join('%s="%s"' % (a, _num(geos[0][k])) for k, a in enumerate(names))
    moving = ''.join(animate(a, [_num(g[k]) for g in geos]) for k, a in enumerate(names))
    inner = ''
    for s in range(len(stops)):
        at = [op['fill_grad'][2][s] for op in ops]
        inner += '<stop offset="%s" stop-color="%s" stop-opacity="%s">%s%s%s</stop>' % (
            _num(at[0][0]), _css(at[0][1][:3]), _num(at[0][1][3]), animate('offset', [_num(v[0]) for v in at]),
            animate('stop-color', [_css(v[1][:3]) for v in at]), animate('stop-opacity', [_num(v[1][3]) for v in at]))
    tag = 'radialGradient' if kind == 'radial' else 'linearGradient'
    return '<%s id="%s" gradientUnits="userSpaceOnUse" %s>%s%s</%s>' % (tag, gid, attrs, moving, inner, tag)


def _image(op, moving):
    """An image op as glycorender's SVG writer places it, pixelated unless it is a picture, with its opacity's
    animation."""
    import base64
    px = np.frombuffer(op['rgb'], np.uint8).reshape(op['h'], op['w'], 3)
    if op.get('alpha') is not None:
        px = np.dstack([px, np.frombuffer(op['alpha'], np.uint8).reshape(op['h'], op['w'], 1)])
    data = base64.b64encode(raster.encode_png(px)).decode()
    return ('<image width="1" height="1" preserveAspectRatio="none" opacity="%s" transform="matrix(%s) '
            'matrix(1 0 0 -1 0 1)"%s href="data:image/png;base64,%s">%s</image>'
            % (_num(op.get('fill_alpha', 1.0)), ' '.join('%.6g' % v for v in op['ctm']),
               '' if op.get('picture') else SVG_PIXELATED, data, moving))


def _mp4(frames, path, fps):
    """Frames and their times as an H.264 MP4 at `fps`, through ffmpeg where it is on the PATH, else OpenCV's writer;
    neither is a dependency, so where neither is, it says so."""
    shown = [px for px, t in frames for _ in range(max(1, round(t * fps)))]
    h, w = shown[0].shape[:2]
    # H.264 in 4:2:0 takes even sizes
    pad = lambda px: np.pad(px[..., :3], ((0, h % 2), (0, w % 2), (0, 0)), mode = 'edge')
    found = shutil.which('ffmpeg')
    if found:
        size = '%dx%d' % (w + w % 2, h + h % 2)
        with subprocess.Popen([found, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', size,
                               '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
                               '-movflags', '+faststart', str(path)], stdin = subprocess.PIPE) as run:
            for px in shown:
                run.stdin.write(np.ascontiguousarray(pad(px)).tobytes())
            run.stdin.close()
            if run.wait():
                raise RuntimeError(f'ffmpeg could not write {path}')
        return
    try:
        import cv2
    except ImportError:
        raise RuntimeError('An MP4 needs ffmpeg on the PATH or OpenCV (pip install opencv-python); an animated PNG '
                           '(.png) or SVG (.svg) needs neither') from None
    size = (w + w % 2, h + h % 2)
    for api, code in ((getattr(cv2, 'CAP_MSMF', None), 'avc1'), (None, 'avc1'), (None, 'mp4v')):
        args = (str(path), api, cv2.VideoWriter_fourcc(*code), float(fps), size) if api is not None else (
            str(path), cv2.VideoWriter_fourcc(*code), float(fps), size)
        out = cv2.VideoWriter(*args)
        if out.isOpened():
            break
    else:
        raise RuntimeError(f'OpenCV has no MP4 encoder here to write {path}; install ffmpeg')
    for px in shown:
        out.write(np.ascontiguousarray(pad(px)[..., ::-1]))
    out.release()


def animate(figures, path, hold = 1.0, transition = 0.8, how = 'morph', fps = 30, dpi = 100.0, loop = True,
            step = False):
    """Figures played one after another, each held `hold` seconds and carried into the next over `transition`, as the
    path's suffix names: .png an animated PNG, which browsers, GitHub, and Office play, .mp4 a video, .svg an animated
    SVG, which browsers play as an <img> too, and .html a page of that SVG. how = 'morph' pairs the figures' shapes by
    name, as PowerPoint's Morph does: draw them with the same calls on new data, at new limits, in another palette, or
    with a highlight, and bars grow, points fly to their new places, ticks slide, and colors turn, while what only one
    figure has fades. how = 'rise' plays one figure alone, or opens a series of them: on bare axes, bars grow from their
    baseline, lines draw themselves, points erupt from the axis, a field's bands rise one onto the other, and names
    come last; with 'pour', points fall in from above. Marks that a later figure adds, as the steps of a build-up do,
    enter the same way, and the rest morphs. Entering takes two and a half times the `transition`. 'fade', 'wipe', and
    'iris' blend whole pages instead (PNG and MP4). Pages of other sizes are centered on one as large as the largest,
    and figures for a medium play at the size they print at. `fps` and `dpi` are for PNG and MP4, and `loop` plays it
    again and again (PNG and SVG), with the last figure carried back into the first, which lets an MP4 repeat without a
    jump. With `step` an SVG or HTML page waits at each figure for a click, the space bar, or an arrow key, as a talk's
    slides do, while as an <img> it plays. Fig.build gives the figures of a build-up. Returns the path."""
    figures = [figures] if hasattr(figures, '_calls') else list(figures)
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in ('.png', '.apng', '.mp4', '.svg', '.html'):
        raise ValueError(f'Unsupported format {suffix!r}; use .png, .mp4, .svg, or .html')
    if not (fps > 0 and dpi > 0 and hold >= 0 and transition >= 0):
        raise ValueError('fps and dpi are above zero, and hold and transition are seconds from zero up, got '
                         f'fps = {fps}, dpi = {dpi}, hold = {hold}, and transition = {transition}')
    if step and suffix not in ('.svg', '.html'):
        raise ValueError(f'Only an SVG or an HTML page waits for a click at each step; {suffix} plays through')
    film = _Film(figures, how)
    if suffix in ('.svg', '.html'):
        if how not in ('morph', *ENTRANCES):
            raise ValueError(f"An animated SVG morphs; {how!r} blends pixels, so save it as .png or .mp4")
        svg = film.svg(hold, transition, loop, step)
        if suffix == '.html':
            svg = ('<!doctype html>\n<html data-viscose><head><meta charset="utf-8"><title>%s</title><style>'
                   'body{margin:0;display:grid;place-items:center;min-height:100vh;background:%s}svg{max-width:100vw;'
                   'max-height:100vh;height:auto}</style></head><body>\n%s</body></html>\n'
                   % (escape(path.stem), _css(figures[0].pal.color('paper')), svg[svg.index('<svg'):]))
        path.write_text(svg, encoding = 'utf-8')
        return path
    frames = film.frames(hold, transition, fps, dpi * film.zoom, loop)
    if suffix == '.mp4':
        _mp4(frames, path, fps)
    else:
        path.write_bytes(raster.encode_apng([px for px, _ in frames], [t for _, t in frames], 0 if loop else 1,
                                            (('Description', figures[-1]._told()), ), (dpi, dpi)))
    return path
