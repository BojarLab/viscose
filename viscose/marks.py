"""Mark drawing in page points. This is where each palette's special effects live."""
import math
from io import BytesIO
import numpy as np
from glycorender import pdfwrite, raster
from .palettes import _from_oklch, _hex, _oklch, mix, ramp


KAPPA = 0.5522847498
# Vertices on the unit circle's scale; None is a true circle
_CROSS = [(-1, -.35), (-.35, -.35), (-.35, -1), (.35, -1), (.35, -.35), (1, -.35), (1, .35), (.35, .35), (.35, 1),
          (-.35, 1), (-.35, .35), (-1, .35)]
MARKERS = {'o': None,
           'X': [(x * .71 - y * .71, x * .71 + y * .71) for x, y in _CROSS],
           's': [(-.88, -.88), (.88, -.88), (.88, .88), (-.88, .88)],
           'D': [(0, -1.2), (1.2, 0), (0, 1.2), (-1.2, 0)],
           '^': [(-1.05, -.8), (1.05, -.8), (0, 1.15)],
           'v': [(-1.05, .8), (0, -1.15), (1.05, .8)],
           'P': _CROSS,
           '*': [(math.sin(i * math.pi / 5) * (1.25 if i % 2 == 0 else .55),
                  math.cos(i * math.pi / 5) * (1.25 if i % 2 == 0 else .55)) for i in range(10, 0, -1)],
           '>': [(-.8, -1.05), (1.15, 0), (-.8, 1.05)],
           '<': [(.8, 1.05), (-1.15, 0), (.8, -1.05)],
           # A hexagon standing on a corner and a pentagon on a side, with the area of the unit circle
           'h': [(1.1 * math.cos(math.radians(90 + 60 * i)), 1.1 * math.sin(math.radians(90 + 60 * i)))
                 for i in range(6)],
           'p': [(1.15 * math.cos(math.radians(90 + 72 * i)), 1.15 * math.sin(math.radians(90 + 72 * i)))
                 for i in range(5)]}
# From this many discs on, a raster output stamps them instead of tracing each one's curves, this many at a time: a
# smaller batch finds more of its pixels opaque already, a larger one costs less around them
STAMP_MIN, STAMP_BATCH = 50, 100
# The pixels a disc of each reach can touch around its center, as (rows, columns) and their centers
_REACH = {}
# Dense plots of ringed or layered points are drawn in at most about this many overlapping groups; in PowerPoint, a
# call's points are a shape each up to SHAPE_POINTS, so that Morph moves each to its own place
POINT_GROUPS, SHAPE_POINTS = 200, 2000
# A stamped marker other than a disc takes its coverage from a table per size, with its center on the nearest of this
# many positions per pixel and axis; a scatter with more sizes than this stays vector
SPRITE_PHASES, SPRITE_SIZES = 8, 4
# A stamped layer counts the opaque pixels of each block of this many pixels square, so that a mark whose reach lies
# within opaque blocks costs nothing
CELL = 8
# A glowing line's strokes under it, as (width in line widths, alpha), from the bottom up
GLOW = ((4.2, 0.06), (2.7, 0.1), (1.6, 0.2))
# Steps of a scale that a line colored along its way shows, too many to tell apart
GRADES = 48
# A scatter whose marks pile up this many deep somewhere, on average around a spot, gets a field in their place where
# they lie CROWD_EDGE deep or more, in CROWD_BANDS bands of its hue's shades, one hairline of the page CROWD_GAP points
# wide apart. Depth is counted on a grid of CROWD_CELL points and spread over CROWD_SPREAD mark radii, or CROWD_SMOOTH
# points at least, which keeps the bands' edges smooth where the marks are few enough to count
CROWD, CROWD_EDGE, CROWD_BANDS, CROWD_GAP = 4.0, 1.2, 5, 0.5
CROWD_CELL, CROWD_SPREAD, CROWD_SMOOTH = 1.0, 4.0, 3.0
# Outlines keep only the vertices that hold them within this many points of the curve the grid traced, which is far
# smoother than its cells
CROWD_TOL = 0.1
# The outer bands' opacity, from the edge in, over a grain of the points they hold, thinned to cover the page
# CROWD_GRAIN deep, about as sparse as the points left around the field, which so dissolve into it, while the bands
# further in are opaque in their exact shades; vector output draws the grain as one image of CROWD_DPI, as under the
# field it is texture, not marks to zoom into
CROWD_VEIL, CROWD_GRAIN, CROWD_DPI = (0.5, 0.75), 0.4, 100
# How far a band's soft shadow reaches over the one around it, in points, in so many steps, and its color on a dark page
CROWD_CAST, CROWD_SOFT, SHADE = 4.5, 6, (0.0, 0.0, 0.0)


def isolines(m, level):
    """Where a grid crosses a level, by marching squares: one (columns, rows) pair of arrays per stretch, in grid units
    between cell centers, open stretches first, then loops. Each grid edge the level crosses holds one point, where a
    straight line between its ends says, and a saddle's center says which corners stay joined."""
    known, above = np.isfinite(m), m >= level
    across = (above[:, :-1] != above[:, 1:]) & known[:, :-1] & known[:, 1:]
    up = (above[:-1] != above[1:]) & known[:-1] & known[1:]
    spots = {}
    for r, j in np.argwhere(across):
        spots['h', r, j] = j + (level - m[r, j]) / (m[r, j + 1] - m[r, j]), r
    for r, j in np.argwhere(up):
        spots['v', r, j] = j, r + (level - m[r, j]) / (m[r + 1, j] - m[r, j])
    links = {k: [] for k in spots}
    for r, j in np.argwhere(across[:-1] | across[1:] | up[:, :-1] | up[:, 1:]):
        low, high, left, right = ('h', r, j), ('h', r + 1, j), ('v', r, j), ('v', r, j + 1)
        ends = [k for k in (low, high, left, right) if k in spots]
        if len(ends) == 2:
            pairs = [ends]
        elif len(ends) == 4:
            center = m[r:r + 2, j:j + 2].mean() >= level
            pairs = [(low, right), (left, high)] if above[r, j] == center else [(left, low), (high, right)]
        else:
            continue
        for a, b in pairs:
            links[a].append(b)
            links[b].append(a)
    lines = []
    for start in [k for k, v in links.items() if len(v) == 1] + list(links):
        if not links[start]:
            continue
        chain, at = [start], start
        while links[at]:
            step = links[at].pop()
            links[step].remove(at)
            chain.append(step)
            at = step
        lines.append(tuple(np.array(v, dtype = float) for v in zip(*[spots[k] for k in chain])))
    return lines


def _upscale(plane, h, w, box):
    """The (y0, y1, x0, x1) window of a bilinear resize to (h, w) of one channel, for a layer so soft that its
    full-resolution detail would be wasted. Plane by plane, whose long inner loops run several times faster, and columns
    first, on only the rows of the small grid that the window reaches, so that the large one only gathers whole rows."""
    spots = []
    for axis, n, lo, hi in ((0, h, box[0], box[1]), (1, w, box[2], box[3])):
        u = np.clip((np.arange(lo, hi) + 0.5) * plane.shape[axis] / n - 0.5, 0.0, plane.shape[axis] - 1.0)
        i = np.minimum(u.astype(int), plane.shape[axis] - 2)
        spots.append((i, (u - i).astype(np.float32)))
    (ri, rt), (ci, ct) = spots
    plane = plane[ri[0]:ri[-1] + 2]
    plane = np.take(plane, ci, axis = 1) * (1 - ct) + np.take(plane, ci + 1, axis = 1) * ct
    return plane[ri - ri[0]] * (1 - rt)[:, None] + plane[ri - ri[0] + 1] * rt[:, None]


def tones(pal, rgb):
    """A color's field scale, from faint to strong against the page: its hue's four shades where it is one of the
    palette's, else mixes towards the page and away from it."""
    for hue in (pal.a, pal.b):
        shades = [pal.color(s) for s in hue]
        if any(np.allclose(s, rgb, atol = 1e-3) for s in shades):
            return shades[::-1]
    away = (1.0,) * 3 if pal.is_dark else (0.0,) * 3
    return [mix(rgb, 0.3, pal.color('paper')), mix(rgb, 0.65, pal.color('paper')), tuple(rgb), mix(rgb, 0.6, away)]


def thinned(xs, ys):
    """An outline in page points with only the vertices that keep it within CROWD_TOL of where it ran, by Douglas and
    Peucker, where a closed outline's first span measures from its start."""
    keep, todo = np.zeros(len(xs), dtype = bool), [(0, len(xs) - 1)]
    keep[[0, -1]] = True
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        dx, dy = xs[j] - xs[i], ys[j] - ys[i]
        span = math.hypot(dx, dy)
        d = (np.abs(dx * (ys[i + 1:j] - ys[i]) - dy * (xs[i + 1:j] - xs[i])) / span if span > 1e-9
             else np.hypot(xs[i + 1:j] - xs[i], ys[i + 1:j] - ys[i]))
        m = int(np.argmax(d))
        if d[m] > CROWD_TOL:
            keep[i + 1 + m] = True
            todo += [(i, i + 1 + m), (i + 1 + m, j)]
    return xs[keep], ys[keep]


def crowd(pal, parts, box):
    """Where a scatter's marks pile up past telling them apart. `parts` are (xs, ys, radii, rgb) per color in page
    points, and `box` the (x, y, width, height) they may reach. Gives per part its bands, or None where its marks never
    pile up CROWD deep, which of its marks stay drawn, those outside the field, and which of the others lie under its
    translucent outer bands (CROWD_VEIL), where they show through. Depth is the marks' area per cell,
    spread over CROWD_SPREAD mark radii, so that a depth of one covers the page once. The field holds what lies
    CROWD_EDGE deep or more, cut into CROWD_BANDS bands on a log scale up to nearly the deepest, each the outline of
    where the depth reaches its level, as (color, outlines in page points), from the faintest of its hue's shades
    outside to the strongest at the core, so that dense data read as a map of its density and sparse data as points."""
    bx, by, bw, bh = box
    gw, gh = max(2, int(math.ceil(bw / CROWD_CELL))), max(2, int(math.ceil(bh / CROWD_CELL)))
    out = []
    for xs, ys, rs, rgb in parts:
        rs = np.broadcast_to(np.asarray(rs, dtype = float), np.shape(xs))
        if not len(xs):
            out.append((None, np.ones(0, bool), np.zeros(0, bool)))
            continue
        ix = np.clip(((xs - bx) / CROWD_CELL).astype(int), 0, gw - 1)
        iy = np.clip(((by + bh - ys) / CROWD_CELL).astype(int), 0, gh - 1)
        depth = np.bincount(iy * gw + ix, weights = math.pi * rs * rs / CROWD_CELL ** 2,
                            minlength = gw * gh).reshape(gh, gw).astype(np.float32)
        depth = raster.box_blur(depth, max(CROWD_SMOOTH, CROWD_SPREAD * float(np.median(rs))) / CROWD_CELL)
        if depth.max() < CROWD:
            out.append((None, np.ones(len(xs), bool), np.zeros(len(xs), bool)))
            continue
        # Band levels from the edge to nearly the deepest, so that the strongest band holds a core, not a speck
        top = max(float(np.percentile(depth[depth >= CROWD_EDGE], 99.5)), CROWD_EDGE * 1.5)
        level = np.log(np.maximum(depth, 1e-9) / CROWD_EDGE) / math.log(top / CROWD_EDGE) * CROWD_BANDS
        # Bordered below the edge, so that every outline closes on itself
        grid = np.pad(level, 1, constant_values = -1.0)
        shades = ramp(tones(pal, rgb), (np.arange(CROWD_BANDS) + 0.5) / CROWD_BANDS)
        bands = []
        for k in range(CROWD_BANDS):
            loops = []
            for u, v in isolines(grid, k):
                xs_, ys_ = bx + (u - 0.5) * CROWD_CELL, by + bh - (v - 0.5) * CROWD_CELL
                loops.append(thinned(xs_, ys_))
            bands.append((tuple(float(v) for v in shades[k]), loops))
        # A point within a quarter band of an opaque one reaches under its translucent neighbor. The grain thins out to
        # CROWD_GRAIN deep by a golden-ratio sequence, which keeps every draw the same, as more points only pile up into
        # noise under the veil, which costs bytes and time
        at = level[iy, ix]
        thin = (np.arange(len(xs)) * 0.6180339887498949) % 1.0 < CROWD_GRAIN / np.maximum(depth[iy, ix], CROWD_GRAIN)
        out.append(([b for b in bands if b[1]], at < 0.0, (at >= 0.0) & (at < len(CROWD_VEIL) + 0.25) & thin))
    return out


def field(pal, rgb, outlines):
    """The bands of a density whose outlines are known, for crowd_op, from the faintest of the color's shades outside to
    the strongest at the core."""
    shades = ramp(tones(pal, rgb), (np.arange(len(outlines)) + 0.5) / len(outlines))
    return [(tuple(float(v) for v in shade), loops) for shade, loops in zip(shades, outlines)]


def block(c, pal, x, y, w, h, rgb, r, reach = 1.0):
    """A block with rounded corners in the palette's manner of bars, its shades running up its height, such as a
    protein's domain, whose width is data and whose height is not. They go `reach` of the way to the next shades, less
    than all of it under text."""
    dark, base, light = (v if reach == 1.0 else mix(v, reach, pal.color(rgb)) for v in pal.shades(rgb))
    shades = {'deep': (dark, base, light), 'soft': (light, base), 'sear': (light, base), 'fire': (light, base)}.get(
        pal.bar)
    if pal.lip:
        _stand(c, pal, x, y, w, h, rgb, corners = r)
    rounded(c, x, y, w, h, r, rgb, 1.0, shades and ((x, y, x, y + h), shades))


def bend(c, start, middle, turn, reach, ways):
    """Bend what was drawn since op `start` along a strip, `turn` long and `reach` high from (0, 0), around the circle
    of that radius on `middle`, which it goes around in the direction `ways`, 1 for clockwise, from the top, with lines
    cut off where they leave the circle. A gradient up the strip runs outward through the middle of its shape."""
    def at(x, y):
        angle = ways * math.tau * x / turn
        return middle[0] + y * math.sin(angle), middle[1] + y * math.cos(angle)
    for op in c.ops[start:]:
        if op['kind'] not in ('path', 'strokes'):
            continue
        # As points no farther than 2 degrees apart, back on the strip
        a, b, d, e, f, g = op['ctm']
        flat, here, first = [], (0.0, 0.0), (0.0, 0.0)
        for seg in op['path']:
            pts = [(a * x + d * y + f, b * x + e * y + g) for x, y in zip(seg[1::2], seg[2::2])] or [first]
            if seg[0] == 'm':
                flat.append([pts[0]])
                first = pts[0]
            else:
                p0, p1, p2, p3 = (here, *pts) if len(pts) == 3 else (here, here, pts[-1], pts[-1])
                steps = 8 if len(pts) == 3 else max(1, math.ceil(abs(p3[0] - p0[0]) / turn * 180.0))
                for t in (i / steps for i in range(1, steps + 1)):
                    u = 1.0 - t
                    w = (u ** 3, 3 * u * u * t, 3 * u * t * t, t ** 3) if len(pts) == 3 else (u, 0.0, 0.0, t)
                    flat[-1].append(tuple(sum(k * p[i] for k, p in zip(w, (p0, p1, p2, p3))) for i in (0, 1)))
            here = pts[-1]
        closed, path = op['fill'] or any(seg[0] == 'h' for seg in op['path']), []
        for run in flat:
            going, cut = False, run[:1]
            for (x, y), (x1, y1) in zip(run, run[1:]):
                # A stroke ends where it crosses the middle or the rim
                cut += [(x + (v - y) / (y1 - y) * (x1 - x), v) for v in ((0.0, reach) if y1 > y else (reach, 0.0)) if
                        not closed and (y - v) * (y1 - v) < 0]
                cut.append((x1, y1))
            for x, y in cut:
                inside = closed or -0.5 <= y <= reach + 0.5
                if inside:
                    path.append(('l' if going else 'm', *at(x, min(max(y, 0.0), reach))))
                going = inside
            if closed and going:
                path.append(('h', ))
        op['path'], op['ctm'] = path, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        if op['fill_grad']:
            kind, (x1, y1, x2, y2), stops = op['fill_grad']
            xs = [x for run in flat for x, _ in run]
            mid = (min(xs) + max(xs)) / 2 if abs(x2 - x1) < 1e-6 else None
            op['fill_grad'] = (kind, (*at(x1 if mid is None else mid, y1), *at(x2 if mid is None else mid, y2)), stops)


def raise_ops(c, pal, start):
    """Lay the slab of a palette with a lip under what was drawn since op `start`, as _stand does under a bar."""
    under = []
    for op in c.ops[start:]:
        if op['kind'] in ('path', 'strokes') and op['fill_alpha' if op['fill'] else 'stroke_alpha'] >= 1.0:
            rgb = tuple(op['fill_rgb'] if op['fill'] else op['stroke_rgb'])
            under.append({**op, 'ctm': (1.0, 0.0, 0.0, 1.0, pal.lip, -pal.lip), 'fill_grad': None,
                          'fill_rgb' if op['fill'] else 'stroke_rgb': slab(pal, rgb)})
    c.ops[start:start] = under


def region_shades(pal, rgb):
    """The shades that run up a Venn diagram's circles in the palette's manner of bars, from the lowest circle's foot to
    the highest one's top, or the one shade of a flat palette."""
    dark, mid, light = pal.shades(rgb)
    return {'deep': (dark, mid, light), 'soft': (mid, light), 'sear': (dark, mid, light),
            'fire': (dark, mid, light)}.get(pal.bar, (rgb, ))


def region(c, pal, circles, loops, rgb):
    """A region of a Venn diagram, whose loops of arcs layouts.regions gives and whose circles lie on the page."""
    shades = region_shades(pal, rgb)
    c.saveState()
    _style(c, rgb)
    if len(shades) > 1:
        low, high = min(y - r for _, y, r in circles), max(y + r for _, y, r in circles)
        c.setFillGradient('linear', (0.0, low, 0.0, high), [(k / (len(shades) - 1), v) for k, v in enumerate(shades)])
    c.state['even_odd'] = True
    c.drawPath(_arcs(c, circles, loops), fill = 1, stroke = 0)
    c.restoreState()


def outlined(c, loops, rgb, alpha = 1.0):
    """The area within outlines on the page, each as its points' x and y, of which one within another is a hole."""
    p = c.beginPath()
    for xs, ys in loops:
        p.moveTo(float(xs[0]), float(ys[0]))
        for x, y in zip(xs[1:].tolist(), ys[1:].tolist()):
            p.lineTo(x, y)
        p.close()
    c.saveState()
    _style(c, rgb, alpha)
    c.state['even_odd'] = True
    c.drawPath(p, fill = 1, stroke = 0)
    c.restoreState()


def seams(c, pal, circles, regions):
    """The page's color along every arc between two regions of a Venn diagram, which keeps them apart as the palette's
    marks and cells lie apart, but not around the whole, where a shadow follows."""
    # An arc between two regions runs forward around the one within its circle and backward around the other
    found = [[arc] for loops in regions.values() for loop in loops for arc in loop if arc[2] < arc[1]]
    c.saveState()
    _style(c, stroke = pal.color('paper'), lw = max(1.0, 1.6 * pal.heat_gap), cap = 0, join = 1)
    if found:
        c.drawPath(_arcs(c, circles, found, False), fill = 0, stroke = 1)
    c.restoreState()


def _arcs(c, circles, loops, closed = True):
    """A path along loops of arcs (circle, start angle, end angle), each arc of up to a right angle as one curve, which
    lies off by less than a thousandth of its radius."""
    p = c.beginPath()
    for loop in loops:
        for k, (i, start, end) in enumerate(loop):
            x, y, r = circles[i]
            n = max(1, math.ceil(abs(end - start) / (math.pi / 2) - 1e-9))
            step = (end - start) / n
            bend = 4 / 3 * math.tan(step / 4) * r
            for m in range(n):
                t, u = start + m * step, start + (m + 1) * step
                ax, ay, bx, by = (x + r * math.cos(t), y + r * math.sin(t), x + r * math.cos(u), y + r * math.sin(u))
                if not k and not m:
                    p.moveTo(ax, ay)
                p.curveTo(ax - bend * math.sin(t), ay + bend * math.cos(t), bx + bend * math.sin(u),
                          by - bend * math.cos(u), bx, by)
        if closed:
            p.close()
    return p


def _swept(loops, dx, dy, ahead = True):
    """What a band's outlines sweep over as they move by (dx, dy), as outlines again: with `ahead` by the edges that
    lead the way, which covers the page beside the band, as the side of a sheet that lies on it does, and else by those
    that trail, which covers the band's own rim. An outline within an odd number of the others is a hole, as even-odd
    filling has it, which leads where the band trails."""
    out = []
    for k, (xs, ys) in enumerate(loops):
        x, y = xs[0], ys[0]
        held = 0
        for u, v in loops[:k] + loops[k + 1:]:
            if u.min() < x < u.max() and v.min() < y < v.max():
                u1, v1 = np.roll(u, -1), np.roll(v, -1)
                cut = (v > y) != (v1 > y)
                held += int(np.sum(x < u[cut] + (y - v[cut]) * (u1[cut] - u[cut]) / (v1[cut] - v[cut])))
        turn = float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) * (-1.0) ** held
        # Whether each edge, to the next vertex, moves outward
        pace = np.diff(ys, append = ys[:1]) * dx - np.diff(xs, append = xs[:1]) * dy
        leads = pace * (turn if ahead else -turn) > 0.0
        for i in np.flatnonzero(leads & ~np.roll(leads, 1)).tolist():
            n = int(np.argmin(np.roll(leads, -i)))
            at = np.arange(i, i + n + 1) % len(xs)
            out.append((np.r_[xs[at], xs[at[::-1]] + dx], np.r_[ys[at], ys[at[::-1]] + dy]))
    return out


def _bordered(c, loops, rgb, alpha = 1.0, stroke = None, lw = 0.0, stroke_alpha = 1.0, even_odd = True):
    """Outlines filled and stroked as one path."""
    if not loops:
        return
    p = c.beginPath()
    for xs, ys in loops:
        p.moveTo(xs[0], ys[0])
        for x, y in zip(xs[1:], ys[1:]):
            p.lineTo(x, y)
        p.close()
    c.saveState()
    _style(c, rgb, alpha, stroke, lw, stroke_alpha, join = 1)
    c.state['even_odd'] = even_odd
    c.drawPath(p, fill = int(rgb is not None), stroke = int(stroke is not None))
    c.restoreState()


def crowd_op(c, pal, bands):
    """A field's bands from `crowd`, from the edge in, each filled in its shade. The outer ones are rings, from their
    outline to the next one in, at CROWD_VEIL's opacities, so that the points under them show through where they are
    fewest and the field grows out of them; the others lie opaque over each other. Outlines fill by the even-odd rule,
    as a band's holes are outlines of their own. The palette's `field` tells how a band lies on the one around it, as a
    sheet of paper on the next: behind a hairline of the page, or wider ones, or ink, on a slab, over a soft shadow,
    with light on its rim, or glowing. All of that lies beside a band or on its rim, so that what is left of each keeps
    the shade that stands for its density."""
    if not bands:
        return
    inner, gap = [outlines for _, outlines in bands[1:]] + [[]], CROWD_GAP * pal.spacing
    paper, (pale, deep) = pal.color('paper'), [rgb for rgb, _ in (bands[0], bands[-1])][::-1 if pal.is_dark else 1]
    for k, (rgb, outlines) in enumerate(bands):
        alpha, n = CROWD_VEIL[k] if k < len(CROWD_VEIL) else 1.0, len(c.ops)
        if pal.field == 'slab':
            d = pal.lip * pal.spacing
            _bordered(c, _swept(outlines, d, -d), slab(pal, rgb), even_odd = False)
        elif pal.field in ('shade', 'lit'):
            # As soft as the shadow of a mark, in steps that each reach further
            for i in range(1, CROWD_SOFT + 1):
                reach = CROWD_CAST * pal.spacing * i / CROWD_SOFT
                _bordered(c, _swept(outlines, 0.45 * reach, -0.9 * reach), SHADE if pal.is_dark else deep,
                          0.45 / CROWD_SOFT, even_odd = False)
        elif pal.field == 'glow' and k:
            for wide, faint in GLOW:
                _bordered(c, outlines, None, stroke = rgb, lw = 2.2 * wide * pal.spacing, stroke_alpha = 1.6 * faint)
        soft = c.ops[n:] if pal.field != 'slab' else []
        ring = outlines + (inner[k] if alpha < 1.0 else [])
        if pal.field in ('slab', 'shade', 'lit'):
            _bordered(c, ring, rgb, alpha)
        elif pal.field == 'line':
            _bordered(c, ring, rgb, alpha)
            _bordered(c, outlines, None, stroke = pal.color('a0'), lw = 0.45 * pal.spacing)
        elif pal.field == 'cut':
            _bordered(c, ring, rgb, alpha)
            _bordered(c, outlines, None, stroke = paper, lw = pal.heat_gap * pal.spacing)
        elif pal.field == 'glow':
            _bordered(c, ring, rgb, alpha)
        else:
            _bordered(c, ring, rgb, alpha, paper, gap, alpha)
        if pal.field == 'lit' and k:
            rim = len(c.ops)
            for i in range(1, CROWD_SOFT + 1):
                reach = 0.6 * CROWD_CAST * pal.spacing * i / CROWD_SOFT
                _bordered(c, _swept(outlines, 0.5 * reach, -reach, False), pale, 0.6 / CROWD_SOFT,
                          even_odd = False)
            soft += c.ops[rim:]
        # Soft steps cast no shadow and give off no light of their own, in any format
        for op in soft:
            op['grain'] = True
        # Which band it is of, from the edge in, for vc.animate
        tag(c, n, tier = (k, len(bands)))


def tag(c, n, **found):
    """Note on the ops from `n` on what drew them, for PowerPoint, which names each shape after it; a note made
    closer to the mark, such as a point's own index, stays."""
    if getattr(c, 'shapes', False):
        for op in c.ops[n:]:
            for k, v in found.items():
                op.setdefault(k, v)


def _style(c, rgb = None, alpha = 1.0, stroke = None, lw = None, stroke_alpha = 1.0, cap = 0, join = 0, dash = None):
    if rgb is not None:
        c.setFillColorRGB(*rgb, alpha = alpha)
    if stroke is not None:
        c.setStrokeColorRGB(*stroke, alpha = stroke_alpha)
        # A medium's thinnest line holds for every line drawn here, but for gaps of the page's own color
        floor = getattr(c, 'thinnest', 0.0)
        if floor and lw is not None and tuple(stroke) != getattr(c, 'paper', None):
            lw = max(lw, floor)
        c.setLineWidth(lw)
        c.setLineCap(cap)
        c.setLineJoin(join)
        c.setDash(dash)


def _marker_path(p, unit, x, y, r):
    if unit is None:
        k = r * KAPPA
        p.ops.extend((('m', x - r, y), ('c', x - r, y + k, x - k, y + r, x, y + r),
                      ('c', x + k, y + r, x + r, y + k, x + r, y), ('c', x + r, y - k, x + k, y - r, x, y - r),
                      ('c', x - k, y - r, x - r, y - k, x - r, y), ('h',)))
    else:
        p.ops.append(('m', x + unit[0][0] * r, y + unit[0][1] * r))
        p.ops.extend([('l', x + ux * r, y + uy * r) for ux, uy in unit[1:]])
        p.ops.append(('h',))


def _stamp_buffer(c, xs, ys, rs, marker):
    """A transparent layer at the output resolution, over the part of the clip that the marks can reach."""
    sc = c.stamp_dpi / 72.0
    (bx, by, bw, bh), _ = c.state['clip'][0]
    reach = float(np.max(rs)) + 3.0 if marker == 'o' else 1.4 * float(np.max(rs)) + 9.0
    px0 = int(math.floor(max(bx, float(np.min(xs)) - reach) * sc))
    py0 = int(math.floor(max(by, float(np.min(ys)) - reach) * sc))
    nx = int(math.ceil(min(bx + bw, float(np.max(xs)) + reach) * sc)) - px0
    ny = int(math.ceil(min(by + bh, float(np.max(ys)) + reach) * sc)) - py0
    if nx <= 0 or ny <= 0:
        return None
    # Per block, how many of its pixels are opaque, and how many it has within the layer, which marks whose areas add up
    # to the layer's count, as only those cover much of it many times over
    rows = np.minimum(CELL, ny - np.arange(-(-ny // CELL)) * CELL)
    cols = np.minimum(CELL, nx - np.arange(-(-nx // CELL)) * CELL)
    return dict(sc = sc, px0 = px0, py0 = py0, nx = nx, ny = ny, rgb = np.zeros((3, ny * nx), np.float32),
                alpha = np.zeros(ny * nx, np.float32), last = np.zeros(ny * nx, np.int32), sprites = {},
                opaque = np.zeros(len(rows) * len(cols), np.int32), full = np.outer(rows, cols).ravel(),
                ncx = len(cols), filled = False, dense = len(xs) * math.pi * float(np.mean(rs) * sc) ** 2 >= nx * ny)


def _hidden(buf, cx, cy, lo, hi):
    """Which marks centered on pixels (cx, cy), reaching from lo to hi pixels around them, lie on opaque blocks of the
    layer, where they would change nothing."""
    ncx = buf['ncx']
    ncy = len(buf['full']) // ncx
    step = np.arange((hi - lo) // CELL + 2)
    gx = [np.clip((cx + v) // CELL, 0, ncx - 1) for v in (lo, hi)]
    gy = [np.clip((cy + v) // CELL, 0, ncy - 1) for v in (lo, hi)]
    ids = (np.minimum(gy[0][:, None] + step, gy[1][:, None])[:, :, None] * ncx
           + np.minimum(gx[0][:, None] + step, gx[1][:, None])[:, None, :])
    return (buf['opaque'][ids] == buf['full'][ids]).all(axis = (1, 2))


def _in_order(found):
    """Arrays per marker size, whose last one names the marker of each entry, as one set in drawing order."""
    if len(found) == 1:
        return found[0]
    parts = [np.concatenate(v) for v in zip(*found)]
    order = np.argsort(parts[-1], kind = 'stable')
    return [v[order] for v in parts]


def _under(buf, spots, fill, edge, rgb, alpha, stroke):
    """Paint coverage per entry under what the layer already holds. Drawing runs from the top down, so that pixels gone
    opaque cost nothing."""
    opacity, premul, last = buf['alpha'], buf['rgb'], buf['last']
    color, pen = np.asarray(rgb, np.float32), np.asarray((0.0, 0.0, 0.0) if stroke is None else stroke, np.float32)
    # The stroke lies over the fill and is opaque, as it is when a path is both filled and stroked
    body = fill * (1.0 - edge) * np.float32(alpha)
    a = body + edge
    drawn = a > 0.0
    spots, body, edge, a = spots[drawn], body[drawn], edge[drawn], a[drawn]
    # Several marks can reach one pixel, and writing them all at once would keep only the last: each round takes the
    # topmost one left at each pixel, as the last index written to a pixel stays there. The first round holds every
    # pixel once
    pixels = None
    while len(spots):
        n = np.arange(len(spots), dtype = np.int32)
        last[spots] = n
        top = last[spots] == n
        s = spots[top]
        pixels = s if pixels is None else pixels
        under = 1.0 - opacity[s]
        # A plane at a time, each a flat gather and scatter; without a stroke its term adds nothing (zero times black)
        b, e = body[top], edge[top]
        for plane, v, ink in zip(premul, color, pen):
            plane[s] += (b * v if stroke is None else b * v + e * ink) * under
        opacity[s] += a[top] * under
        left = ~top
        spots, body, edge, a = spots[left], body[left], edge[left], a[left]
        left = opacity[spots] < 0.999
        spots, body, edge, a = spots[left], body[left], edge[left], a[left]
    # Each pixel turns opaque once, in its block's count, and the layer notes when a block first fills. Counting too few
    # only skips fewer marks, so a few pixels at a time are not worth counting
    done = pixels[opacity[pixels] >= 0.999] if buf['dense'] and pixels is not None else ()
    if len(done) >= CELL * CELL:
        blocks = done // buf['nx'] // CELL * buf['ncx'] + done % buf['nx'] // CELL
        buf['opaque'] += np.bincount(blocks, minlength = len(buf['opaque'])).astype(np.int32)
        buf['filled'] = buf['filled'] or bool((buf['opaque'][blocks] == buf['full'][blocks]).any())


def _stamp(buf, xs, ys, rs, rgb, alpha, stroke, lw):
    """Paint discs of one color into the layer, from each disc's coverage of the pixels around its center."""
    sc, nx, ny, opacity = buf['sc'], buf['nx'], buf['ny'], buf['alpha']
    cx = (xs * sc - buf['px0']).astype(np.float32)
    cy = (buf['py0'] + ny - ys * sc).astype(np.float32)
    cr, hw = (rs * sc).astype(np.float32), float(lw * sc / 2.0)
    reach = np.ceil(cr + hw + 1.0).astype(int)
    found = []
    for k in np.unique(reach).tolist():
        if k not in _REACH:
            # The pixels around a center that a disc of this reach can touch, from any position within its pixel, and
            # their centers
            off = np.arange(-k, k + 1)
            near = off[:, None] ** 2 + off[None, :] ** 2 <= (k + 2) ** 2
            oy, ox = (v[near] for v in np.meshgrid(off, off, indexing = 'ij'))
            _REACH[k] = oy, ox, (oy + 0.5).astype(np.float32), (ox + 0.5).astype(np.float32)
        oy, ox, my, mx = _REACH[k]
        i = np.flatnonzero(reach == k)
        if buf['filled'] and len(i) >= CELL:
            i = i[~_hidden(buf, np.floor(cx[i]).astype(int), np.floor(cy[i]).astype(int), -k, k)]
        px, py = np.floor(cx[i]), np.floor(cy[i])
        ix, iy = px.astype(np.int32)[:, None] + ox, py.astype(np.int32)[:, None] + oy
        on = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        spots = (iy * nx + ix)[on]
        seen = opacity[spots] < 0.999
        spots = spots[seen]
        # Each pixel's offset from its disc's center, from the same table
        dx = mx - (cx[i] - px)[:, None]
        dy = my - (cy[i] - py)[:, None]
        found.append((spots, np.sqrt(dx * dx + dy * dy)[on][seen], np.repeat(i, on.sum(axis = 1))[seen]))
    spots, d, who = _in_order(found)
    fill = np.clip(cr[who] + 0.5 - d, 0.0, 1.0)
    edge = np.clip(hw + 0.5 - np.abs(d - cr[who]), 0.0, 1.0) if stroke is not None else np.zeros_like(fill)
    _under(buf, spots, fill, edge, rgb, alpha, stroke)


def _stamp_shapes(buf, xs, ys, rs, rgb, alpha, stroke, lw, marker):
    """Paint markers of one color into the layer, from a table of each one's coverage, each within a sixteenth of a
    pixel of where it belongs."""
    sc, nx, ny, opacity = buf['sc'], buf['nx'], buf['ny'], buf['alpha']
    qx = np.floor((xs * sc - buf['px0']) * SPRITE_PHASES + 0.5).astype(int)
    qy = np.floor((buf['py0'] + ny - ys * sc) * SPRITE_PHASES + 0.5).astype(int)
    phase = (qy % SPRITE_PHASES) * SPRITE_PHASES + qx % SPRITE_PHASES
    found = []
    for r in np.unique(rs):
        key = (marker, float(r), float(lw), stroke is not None)
        if key not in buf['sprites']:
            # One marker's fill and stroke coverage, as seen from the pixels that either ever reaches, per position of
            # its center within a pixel, drawn by the rasterizer itself
            unit = MARKERS[marker]
            # A miter stays within five line widths of its corner at the default limit
            k = int(math.ceil((1.4 * float(r) + 5.0 * lw) * sc)) + 2
            page = (2 * k + 1) / sc
            pen = pdfwrite.Canvas(BytesIO(), pagesize = (page, page))
            _style(pen, (0.0, 0.0, 0.0), 1.0, (0.0, 0.0, 0.0), lw, 1.0)
            cover, inked = (np.zeros((SPRITE_PHASES ** 2, 2 * k + 1, 2 * k + 1), np.float32) for _ in range(2))
            for py in range(SPRITE_PHASES):
                for px in range(SPRITE_PHASES):
                    p = pen.beginPath()
                    _marker_path(p, unit, (k + px / SPRITE_PHASES) / sc, (k + 1 - py / SPRITE_PHASES) / sc, float(r))
                    pen.ops = []
                    pen.drawPath(p, fill = 1, stroke = 0)
                    cover[py * SPRITE_PHASES + px] = raster.render(pen.ops, page, page, sc, sc)[..., 3] / 255.0
                    if stroke is not None:
                        pen.ops = []
                        pen.drawPath(p, fill = 0, stroke = 1)
                        inked[py * SPRITE_PHASES + px] = raster.render(pen.ops, page, page, sc, sc)[..., 3] / 255.0
            oy, ox = np.nonzero(cover.max(axis = 0) + inked.max(axis = 0))
            buf['sprites'][key] = oy - k, ox - k, cover[:, oy, ox], inked[:, oy, ox]
        oy, ox, fill, edge = buf['sprites'][key]
        i = np.flatnonzero(rs == r)
        if buf['filled'] and len(i) >= CELL:
            i = i[~_hidden(buf, qx[i] // SPRITE_PHASES, qy[i] // SPRITE_PHASES, min(oy.min(), ox.min()),
                           max(oy.max(), ox.max()))]
        ix, iy = (qx[i] // SPRITE_PHASES)[:, None] + ox, (qy[i] // SPRITE_PHASES)[:, None] + oy
        on = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        spots = (iy * nx + ix)[on]
        seen = opacity[spots] < 0.999
        found.append((spots[seen], fill[phase[i]][on][seen], edge[phase[i]][on][seen],
                      np.repeat(i, on.sum(axis = 1))[seen]))
    spots, fill, edge, _ = _in_order(found)
    _under(buf, spots, fill, edge, rgb, alpha, stroke)


def _stamp_op(c, buf):
    """The finished layer as one image, whose pixels lie on the output's own."""
    sc, nx, ny = buf['sc'], buf['nx'], buf['ny']
    # Only the covered pixels: the rest of a sparse layer stays zero
    drawn = np.flatnonzero(buf['alpha'] > 0)
    a, rgb = buf['alpha'][drawn], np.zeros((ny * nx, 3), np.uint8)
    rgb[drawn] = (np.clip(buf['rgb'][:, drawn].T / a[:, None], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    alpha = np.zeros(ny * nx, np.uint8)
    alpha[drawn] = (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    op = dict(c.state)
    op.update(kind = 'image', w = nx, h = ny, rgb = rgb.tobytes(), alpha = alpha.tobytes(), fill_alpha = 1.0,
              ctm = (nx / sc, 0.0, 0.0, ny / sc, buf['px0'] / sc, buf['py0'] / sc))
    c.ops.append(op)


def shapes(c, xs, ys, rs, rgb, alpha = 1.0, stroke = None, lw = 0.0, marker = 'o', form = False):
    """Markers of one color as a single compound path, which keeps thousands of points light in every format, or as one
    stored shape placed at each point, to a hundredth of a point, if `form` says that they have one size."""
    if not len(xs):
        return
    unit = MARKERS[marker]
    p = c.beginPath()
    place = [(0.0, 0.0, float(rs[0]))] if form else zip(xs.tolist(), ys.tolist(), rs.tolist())
    for x, y, r in place:
        _marker_path(p, unit, x, y, r)
    c.saveState()
    _style(c, rgb, alpha, stroke, lw, 1.0)
    if form:
        c.drawMarkers(p, np.round(xs, 2).tolist(), np.round(ys, 2).tolist(), fill = 0 if rgb is None else 1,
                      stroke = 1 if stroke is not None else 0)
    else:
        c.drawPath(p, fill = 0 if rgb is None else 1, stroke = 1 if stroke is not None else 0)
    c.restoreState()


def polyline(c, xs, ys, rgb, lw, alpha = 1.0, cap = 1, join = 1, dash = None):
    polylines(c, [(xs, ys)], rgb, lw, alpha, cap, join, dash)


def polylines(c, lines, rgb, lw, alpha = 1.0, cap = 1, join = 1, dash = None):
    """Several (xs, ys) lines of one style as one path."""
    p = c.beginPath()
    for xs, ys in lines:
        p.moveTo(xs[0], ys[0])
        for x, y in zip(xs[1:], ys[1:]):
            p.lineTo(x, y)
    c.saveState()
    _style(c, stroke = rgb, lw = lw, stroke_alpha = alpha, cap = cap, join = join, dash = dash)
    c.drawPath(p, fill = 0, stroke = 1)
    c.restoreState()


def polygon(c, xs, ys, rgb, alpha = 1.0, grad = None):
    """A filled outline; grad is ((x1, y1, x2, y2), colors), with colors evenly spaced and of three or four values."""
    # A flat outline has no area, though a PDF reader may paint one as a hairline
    if max(ys) <= min(ys):
        return
    p = c.beginPath()
    p.moveTo(xs[0], ys[0])
    for x, y in zip(xs[1:], ys[1:]):
        p.lineTo(x, y)
    p.close()
    c.saveState()
    if grad is not None:
        c.setFillColorRGB(0.0, 0.0, 0.0, alpha = alpha)
        c.setFillGradient('linear', grad[0], [(i / (len(grad[1]) - 1), col) for i, col in enumerate(grad[1])])
    else:
        _style(c, rgb, alpha)
    c.drawPath(p, fill = 1, stroke = 0)
    c.restoreState()


def rounded(c, x, y, w, h, r, rgb, alpha = 1.0, grad = None, lw = None):
    """A rectangle with rounded corners; r is one radius, or one each for the lower left, lower right, upper right,
    and upper left corner, and grad is as in `polygon`. With `lw`, its outline alone, that wide."""
    bl, br, tr, tl = (min(v, w / 2, h / 2) for v in (r if isinstance(r, tuple) else (r, ) * 4))
    kbl, kbr, ktr, ktl = (v * (1 - KAPPA) for v in (bl, br, tr, tl))
    p = c.beginPath()
    p.moveTo(x + bl, y)
    p.lineTo(x + w - br, y)
    if br:
        p.curveTo(x + w - kbr, y, x + w, y + kbr, x + w, y + br)
    p.lineTo(x + w, y + h - tr)
    if tr:
        p.curveTo(x + w, y + h - ktr, x + w - ktr, y + h, x + w - tr, y + h)
    p.lineTo(x + tl, y + h)
    if tl:
        p.curveTo(x + ktl, y + h, x, y + h - ktl, x, y + h - tl)
    p.lineTo(x, y + bl)
    if bl:
        p.curveTo(x, y + kbl, x + kbl, y, x + bl, y)
    p.close()
    c.saveState()
    if grad is not None:
        c.setFillColorRGB(0.0, 0.0, 0.0, alpha = alpha)
        c.setFillGradient('linear', grad[0], [(i / (len(grad[1]) - 1), col) for i, col in enumerate(grad[1])])
    elif lw is not None:
        _style(c, stroke = rgb, lw = lw, stroke_alpha = alpha)
    else:
        _style(c, rgb, alpha)
    c.drawPath(p, fill = lw is None, stroke = lw is not None)
    c.restoreState()


def slab(pal, rgb):
    """The color of the slab a mark with a lip stands on: its next darker shade, or its own color darkened where it
    has none. On a dark page, whose next shades are lighter ones, it is the mark's own color halfway to the page's
    lightness, which leaves it visible under any shade. A receded mark's is its own color a little darker, as shades
    that recede come too close to tell a slab from its mark."""
    if pal.is_dark or pal.receded(rgb):
        L, C, h = _oklch(pal.color(rgb))
        # A mark darker than a dark page still stands on a darker slab
        L = min((L + _oklch(pal.color('paper'))[0]) / 2.0, 0.8 * L) if pal.is_dark else 0.9 * L
        return _hex(_from_oklch(L, C, h))
    dark, base, _ = pal.shades(rgb, mixed = True)
    return mix(base, 0.55, (0.0, 0.0, 0.0)) if np.allclose(dark, base, atol = 1e-3) else dark


def _stand(c, pal, x, y, w, h, rgb, foot = '', corners = 0.0):
    """The slab under a bar, a box, or a piece of a stack, which shows below it and to its right, though never past the
    side it stands on its axis with, its `foot`, 'bottom' or 'right'; `corners` are the mark's own, as in rounded."""
    d = min(pal.lip, 0.3 * min(w, h))
    right, low = x + w if foot == 'right' else x + w + d, y if foot == 'bottom' else y - d
    if np.any(corners):
        rounded(c, x + d, low, right - x - d, y + h - d - low, corners, slab(pal, rgb))
    else:
        polygon(c, [x + d, right, right, x + d], [low, low, y + h - d, y + h - d], slab(pal, rgb))


def _layers(pal, xs, ys, r, rgb, edge, lip = 0.0):
    """A group of points in the palette's manner, as (xs, ys, radii, color, stroke, stroke width) from the bottom up,
    the slab of a `lip` first."""
    if edge is not None:
        return [(xs, ys, r, rgb, edge[0], edge[1])]
    # A small point's slab stays within its reach, or it would read as a second point
    d = np.minimum(lip * 0.7, 0.5 * r)
    under = [(xs + d, ys - d, r, slab(pal, rgb), None, 0.0)] if lip else []
    if pal.point == 'sphere':
        dark, base, light = pal.shades(rgb, mixed = True)
        # Light falls on a sphere the same way on any page, while a dark palette's next shade is a lighter one
        if pal.is_dark:
            dark, light = light, dark
        big = r > 2.0
        return under + [(xs, ys, r * 1.2, dark, None, 0.0), (xs, ys, r, base, None, 0.0),
                        (xs[big] - r[big] * 0.22, ys[big] + r[big] * 0.22, r[big] * 0.5, light, None, 0.0)]
    if pal.point == 'crust':
        # The rim keeps its width on large points, as a share of the radius would turn them into targets
        return under + [(xs, ys, r, pal.shades(rgb, mixed = True)[0], None, 0.0),
                        (xs, ys, r - np.minimum(0.3 * r, 1.3), rgb, None, 0.0)]
    if pal.point == 'ring':
        return under + [(xs, ys, r, rgb, pal.color('paper'), 0.35)]
    if pal.point == 'cut':
        # A ring as wide as a small point's radius would eat the point
        return under + [(xs, ys, r, rgb, pal.color('paper'), min(1.1, 0.25 * float(np.min(r))))]
    return under + [(xs, ys, r, rgb, None, 0.0)]


def points(c, pal, xs, ys, area, rgb, alpha = 1.0, marker = 'o', edge = None, ids = None, hovers = None):
    """Scatter marks in the palette's manner; `area` is in points squared, as in matplotlib. `edge` is (color,
    width), and with `rgb` None it is all that shows. `ids` names each point, for PowerPoint, which draws up to
    SHAPE_POINTS of them as a shape each, so that each moves to its own place, and `hovers` gives each its names and
    text for an interactive SVG."""
    n = len(xs)
    if not n:
        return
    xs, ys = np.asarray(xs, dtype = float), np.asarray(ys, dtype = float)
    r = np.broadcast_to(np.sqrt(np.maximum(np.asarray(area, dtype = float), 0.0) * pal.point_scale) / 2.0, xs.shape)
    # An area of zero draws nothing, though a ring around it would show
    drawn = r > 0.0
    xs, ys, r = xs[drawn], ys[drawn], r[drawn]
    n = len(xs)
    if not n:
        return
    # Later points must cover earlier ones, or one path's rings would all lie over all its fills. Groups do that and
    # keep dense plots light; points that look alike when merged need no order.
    step = max(1, n // POINT_GROUPS) if edge is not None or pal.point != 'flat' or alpha < 1.0 else n
    # A slab would show through a translucent mark, and has no place under one that is only a ring
    lip = pal.lip if edge is None and alpha >= 1.0 else 0.0
    # Points of one path lie over all their slabs, in every format alike
    lifted = bool(lip) and step == n
    single = getattr(c, 'shapes', False) and n <= SHAPE_POINTS
    if single:
        ids = np.arange(n) if ids is None else np.asarray(ids, dtype = object)[drawn]
        hovers = None if hovers is None else [h for h, d in zip(hovers, drawn) if d]
        # PowerPoint draws each point as a shape of its own, while an interactive SVG draws them as every other format
        # does, so that its page is the same, and where they come in groups, puts an unpainted disc over each, which
        # the pointer finds and which fills in while it is lit
        step = step if getattr(c, 'hover', False) else 1
    pixels = getattr(c, 'stamp_dpi', None)
    stamped = (pixels and n >= STAMP_MIN and c.state['clip'] and (marker == 'o' or len(np.unique(r)) <= SPRITE_SIZES))
    step = step if not stamped else n if lifted else min(step, STAMP_BATCH)
    starts = list(range(0, n, step))
    if pixels and 1 < len(starts) <= 2 * POINT_GROUPS and (stamped and (pal.point != 'cut' or np.min(r) == np.max(
            r)) or edge is None and pal.point not in ('cut', 'ring')):
        # Groups that touch none of those before them give the same pixels at once, and take one pass instead of many.
        # Rims move by a shade where the rasterizer strokes many at once, so those it draws stay apart
        reach = (1.2 if marker == 'o' else 1.6) * r + lip + 144.0 / pixels + (0.0 if edge is None else edge[1]) + 0.6
        last, group = np.full(n, -1), np.arange(n) // step
        for k in range(0, n, 500):
            own = slice(k, k + 500)
            near = np.hypot(xs[own, None] - xs, ys[own, None] - ys) <= reach[own, None] + reach
            near &= group < group[own, None]
            last[own] = np.where(near.any(axis = 1), n - 1 - np.argmax(near[:, ::-1], axis = 1), -1)
        runs = [0]
        for start in starts[1:]:
            if last[start:start + step].max() >= runs[-1]:
                runs.append(start)
        starts = runs
    if not stamped:
        form = getattr(c, 'marker_forms', False) and np.min(r) == np.max(r)
        first = len(c.ops)
        if single and step == 1 and lifted:
            for lx, ly, lr, color, stroke, lw in _layers(pal, xs, ys, r, rgb, edge, lip):
                for i in range(n):
                    at = len(c.ops)
                    shapes(c, lx[i:i + 1], ly[i:i + 1], lr[i:i + 1], color, alpha, stroke, lw, marker, form)
                    tag(c, at, part = ids[i], **({} if hovers is None else {'hover': hovers[i]}))
            return
        for start, end in zip(starts, [*starts[1:], n]):
            chosen, at = slice(start, end), len(c.ops)
            for lx, ly, lr, color, stroke, lw in _layers(pal, xs[chosen], ys[chosen], r[chosen], rgb, edge, lip):
                shapes(c, lx, ly, lr, color, alpha, stroke, lw, marker, form)
            if single and step == 1:
                tag(c, at, part = ids[start], **({} if hovers is None else {'hover': hovers[start]}))
        if single and step > 1:
            # The groups fade with the rest of their panel, and have nothing to say of their own
            tag(c, first, hover = ((), ()))
            # Over the point itself, not the slab under it
            lx, ly, lr, _, _, _ = _layers(pal, xs, ys, r, rgb, edge)[0]
            for i in range(n):
                at = len(c.ops)
                shapes(c, lx[i:i + 1], ly[i:i + 1], lr[i:i + 1], rgb if rgb is not None else edge[0], 0.0, None, 0.0,
                       marker)
                tag(c, at, part = ids[i], hit = True, **({} if hovers is None else {'hover': hovers[i]}))
        return
    buf = _stamp_buffer(c, xs, ys, r, marker)
    if buf is None:
        return
    rgb, alpha = ((0.0, 0.0, 0.0), 0.0) if rgb is None else (rgb, alpha)
    for start, end in zip(reversed(starts), reversed([*starts[1:], n])):
        chosen = slice(start, end)
        for lx, ly, lr, color, stroke, lw in reversed(_layers(pal, xs[chosen], ys[chosen], r[chosen], rgb, edge,
                                                              lip)):
            for k in reversed(range(0, len(lx), STAMP_BATCH)):
                batch = slice(k, k + STAMP_BATCH)
                if marker == 'o':
                    _stamp(buf, lx[batch], ly[batch], lr[batch], color, alpha, stroke, lw)
                else:
                    _stamp_shapes(buf, lx[batch], ly[batch], lr[batch], color, alpha, stroke, lw, marker)
    _stamp_op(c, buf)


def line(c, pal, xs, ys, rgb, lw = None, alpha = 1.0, dash = None):
    """A line in the palette's manner, with its glow under it as strokes of its color, ever wider and fainter. Round
    ends lengthen every dash by the line's width, which closes the gaps of a wide line. Where they would, each dash
    gives them up, down to a dot, and each gap makes room for them, in a pattern large enough that the narrowest gap is
    as wide as the line, and a dash at least as long as its gap is twice as long as wide."""
    lw = pal.line_width if lw is None else lw
    cap = 0 if pal.bar == 'needle' else 1
    wide = lw * (pal.crust or 1.0)
    if dash and cap:
        dash = tuple(dash) * (1 + len(dash) % 2)
        gap = min(dash[1::2])
        if 0 < gap < 1.4 * wide:
            on = max(dash[::2])
            k = max(1.0, wide / gap, 2.0 * wide / on if on >= gap else 0.0)
            dash = tuple(v * k + wide if i % 2 else max(v * k - wide, 0.01) for i, v in enumerate(dash))
    if pal.glow and getattr(c, 'stamp_dpi', None):
        # Raster output blends strokes of one color once, the line too where it shares the glow's ends and has no
        # dashes, and no crust or slab to lie over
        both = dash is None and cap == 1 and not pal.crust and not pal.lip
        p = c.beginPath()
        p.moveTo(xs[0], ys[0])
        for x, y in zip(xs[1:], ys[1:]):
            p.lineTo(x, y)
        c.saveState()
        _style(c, stroke = rgb, lw = lw, stroke_alpha = alpha, cap = 1, join = 1)
        c.drawStrokes(p, [lw * k for k, _ in GLOW] + [lw] * both, [a * alpha for _, a in GLOW] + [alpha] * both)
        c.restoreState()
        if both:
            return
    elif pal.glow:
        for k, a in GLOW:
            polyline(c, xs, ys, rgb, lw * k, a * alpha)
    if pal.lip and alpha >= 1.0:
        d = min(0.6 * pal.lip, 0.42 * lw)
        polyline(c, np.asarray(xs, dtype = float) + d, np.asarray(ys, dtype = float) - d, slab(pal, rgb), lw, alpha,
                 cap = cap, dash = dash)
    if pal.crust:
        polyline(c, xs, ys, pal.shades(rgb, mixed = True)[0], lw * pal.crust, alpha, cap = cap, dash = dash)
    polyline(c, xs, ys, rgb, lw, alpha, cap = cap, dash = dash)


def graded(c, pal, xs, ys, at, paint, lw = None, alpha = 1.0):
    """A line in the palette's manner whose color runs along a scale: `at` holds each point's place on it, from 0 to 1,
    and `paint` gives the color of a place. Each of the scale's GRADES steps is one path of every stretch of the line
    that lies in it. Its glow takes the color of its middle, and its rim and its slab are its own color, darker or
    lighter, as a palette's shades would jump from one hue to the next along a scale."""
    lw = pal.line_width if lw is None else lw
    at = np.clip(np.asarray(at, dtype = float), 0.0, 1.0) * GRADES
    step = np.minimum(at.astype(int), GRADES - 1)
    way, cuts, held = [(float(xs[0]), float(ys[0]))], [0], [int(step[0])]
    for i in range(1, len(xs)):
        turn = 1 if step[i] > step[i - 1] else -1
        for k in range(int(step[i - 1]), int(step[i]), turn):
            # Where the line passes from one step of the scale into the next
            t = (k + (turn > 0) - at[i - 1]) / (at[i] - at[i - 1])
            cuts.append(len(way))
            way.append((float(xs[i - 1] + t * (xs[i] - xs[i - 1])), float(ys[i - 1] + t * (ys[i] - ys[i - 1]))))
            held.append(k + turn)
        way.append((float(xs[i]), float(ys[i])))
    way, cuts = np.array(way), cuts + [len(way) - 1]
    gone, (wx, wy) = np.r_[0.0, np.cumsum(np.hypot(*np.diff(way, axis = 0).T))], way.T
    # Opaque stretches run a hair into each other along the line, as flush ends would let the page through; round ones
    # would pile up on its edges
    over, runs = 0.3 if alpha >= 1.0 else 0.0, {}
    starts, stops = np.maximum(gone[cuts[:-1]] - over, 0.0), np.minimum(gone[cuts[1:]] + over, gone[-1])
    inner = zip(np.searchsorted(gone, starts, 'right').tolist(), np.searchsorted(gone, stops).tolist())
    # Each stretch runs from where it starts over the line's points to where it stops
    tips = [np.interp(at, gone, v) for v in (wx, wy) for at in (starts, stops)]
    for k, (i, j), x0, x1, y0, y1, there in zip(held, inner, *tips, stops > starts):
        if there:
            runs.setdefault(k, []).append((np.concatenate(([x0], wx[i:j], [x1])),
                                           np.concatenate(([y0], wy[i:j], [y1]))))
    if not runs:
        return
    steps = [(tuple(paint((k + 0.5) / GRADES)), found) for k, found in sorted(runs.items())]
    ends = [] if pal.bar == 'needle' or alpha < 1.0 else [(0, 1), (-1, -2)]
    def stroke(shade, wide, dx = 0.0, dy = 0.0):
        # The line's own ends are round, as those of other lines, under the stretches that start there
        for i, j in ends:
            away = way[j] - way[i]
            to = way[i] + away * min(0.05 / max(math.hypot(*away), 1e-9), 1.0)
            polyline(c, [way[i][0] + dx, to[0] + dx], [way[i][1] + dy, to[1] + dy], shade(tuple(paint((
                held[i] + 0.5) / GRADES))), wide)
        for rgb, found in steps:
            polylines(c, [(x + dx, y + dy) for x, y in found], shade(rgb), wide, alpha, cap = 0)
    if pal.glow:
        for k, a in GLOW:
            polyline(c, xs, ys, paint(float(np.mean(at)) / GRADES), lw * k, a * alpha)
    if pal.lip and alpha >= 1.0:
        d = min(0.6 * pal.lip, 0.42 * lw)
        stroke(lambda rgb: slab(pal, rgb) if pal.is_dark else mix(rgb, 0.6, (0.0, 0.0, 0.0)), lw, d, -d)
    if pal.crust:
        stroke(lambda rgb: mix(rgb, 0.6, pal.color(pal.ink)), lw * pal.crust)
    stroke(lambda rgb: rgb, lw)


def arrow(c, pal, x0, y0, x1, y1, rgb, lw, alpha = 1.0, head = None, bend = 0.0, both = False):
    """A shaft ending in a filled head at (x1, y1), and with `both` in another at (x0, y0), scaled to the palette's line
    weight, with the head `head` points long if given. With a `bend`, the shaft is an arc whose middle stands that share
    of its length off the straight line, to the left of its direction for a positive bend."""
    width = lw * pal.line_width / 2.0
    n = math.hypot(x1 - x0, y1 - y0)
    if not n:
        return
    # The arc's control point; the head points along the arc where it ends
    cx, cy = (x0 + x1) / 2 - bend * (y1 - y0), (y0 + y1) / 2 + bend * (x1 - x0)
    tx, ty = (x1 - cx, y1 - cy) if bend else (x1 - x0, y1 - y0)
    ux, uy = tx / math.hypot(tx, ty), ty / math.hypot(tx, ty)
    head = min(max(6.0, width * 3.2) if head is None else head, n / 2 if both else n)
    bx, by = x1 - ux * head, y1 - uy * head
    if both:
        # The head at the start points along the arc there, against its direction
        vx, vy = (cx - x0, cy - y0) if bend else (x1 - x0, y1 - y0)
        vx, vy = vx / math.hypot(vx, vy), vy / math.hypot(vx, vy)
        tip(c, x0, y0, -vx, -vy, head, rgb, alpha)
        x0, y0 = x0 + vx * head, y0 + vy * head
    if head < n and bend:
        t = np.linspace(0.0, 1.0, 24)[:, None]
        q = (1 - t) ** 2 * np.array([x0, y0]) + 2 * t * (1 - t) * np.array([cx, cy]) + t ** 2 * np.array([bx, by])
        polyline(c, q[:, 0], q[:, 1], rgb, width, alpha, cap = 0)
    elif head < n:
        polyline(c, [x0, bx], [y0, by], rgb, width, alpha, cap = 0)
    tip(c, x1, y1, ux, uy, head, rgb, alpha)


def tip(c, x, y, ux, uy, size, rgb, alpha = 1.0):
    """An arrow's filled head, `size` points long, that ends at (x, y) and points along (ux, uy)."""
    half, bx, by = size * 0.42, x - ux * size, y - uy * size
    polygon(c, [x, bx - uy * half, bx + uy * half], [y, by + ux * half, by - ux * half], rgb, alpha)


def traced(steps, n = 16):
    """Points along steps, as `route` takes them, n on each."""
    out, at, t = [], np.array(steps[0], dtype = float), np.linspace(0.0, 1.0, n)[:, None]
    for step in steps[1:]:
        ends = np.reshape(step, (-1, 2)).astype(float)
        p, q, r = ends if len(ends) == 3 else (at + (ends[0] - at) / 3, at + 2 * (ends[0] - at) / 3, ends[0])
        out.append((1 - t) ** 3 * at + 3 * t * (1 - t) ** 2 * p + 3 * t * t * (1 - t) * q + t ** 3 * r)
        at = ends[-1]
    return np.concatenate(out)


def route(c, steps, rgb, lw, alpha = 1.0, dash = None):
    """A line along steps, the first a point and each further one a point to run straight to or, as six numbers,
    a curve's two control points and its end."""
    p = c.beginPath()
    p.moveTo(*steps[0])
    for step in steps[1:]:
        (p.curveTo if len(step) == 6 else p.lineTo)(*step)
    c.saveState()
    _style(c, stroke = rgb, lw = lw, stroke_alpha = alpha, cap = 0, join = 1, dash = dash)
    c.drawPath(p, fill = 0, stroke = 1)
    c.restoreState()


def bar(c, pal, x, y, w, h, rgb, horizontal = False, alpha = 1.0, flip = False, reach = 0.7, corners = True):
    """A bar in the palette's manner; (x, y) is its lower left corner, and the base is at y, or at x if horizontal, or
    at the opposite end if `flip`. A needle's top reaches past either side by `reach` bar widths. Without `corners`
    it stays square where the palette rounds a bar's value end, as a box does, whose two ends are both data."""
    if w <= 0 or h <= 0:
        return
    dark, base, light = pal.shades(rgb)
    xs, ys = [x, x + w, x + w, x], [y, y, y + h, y + h]
    axis = (x, y, x + w, y) if horizontal else (x, y, x, y + h)
    axis = (axis[2], axis[3], axis[0], axis[1]) if flip else axis
    grad = None
    if pal.bar == 'deep':
        grad = (axis, (dark, base, light))
    elif pal.bar == 'soft':
        grad = (axis, (light, base))
    elif pal.bar in ('sear', 'fire'):
        # One scale from the bar's base to the far side of the plot, so that its height sets how brown its tip gets
        (bx, by, bw, bh), _ = c.state['clip'][0] if c.state['clip'] else ((x, y, w, h), None)
        grad = ((axis[0], axis[1], bx if flip else bx + bw, axis[3]) if horizontal else (
            axis[0], axis[1], axis[2], by if flip else by + bh), (light, base, dark))
    r = min(pal.bar_round, 0.3 * (h if horizontal else w)) if corners and pal.bar != 'needle' else 0.0
    r = 0.0 if r <= 0 else (((r, 0.0, 0.0, r) if flip else (0.0, r, r, 0.0)) if horizontal else
                            (r, r, 0.0, 0.0) if flip else (0.0, 0.0, r, r))
    if pal.lip and alpha >= 1.0:
        _stand(c, pal, x, y, w, h, rgb, 'right' if horizontal and flip else '' if horizontal or flip else 'bottom', r)
    if r:
        rounded(c, x, y, w, h, r, rgb, alpha, grad)
    else:
        polygon(c, xs, ys, None if grad else rgb, alpha, grad)
    if pal.bar == 'needle' and horizontal:
        tip = x if flip else x + w
        polyline(c, [tip, tip], [y - h * reach, y + h * (1 + reach)], dark, 0.9, alpha, cap = 0)
    elif pal.bar == 'needle':
        tip = y if flip else y + h
        polyline(c, [x - w * reach, x + w * (1 + reach)], [tip, tip], dark, 0.9, alpha, cap = 0)


def turn(horizontal, xs, ys):
    """Page coordinates of a mark drawn up the page, (across, along), for one laid across it, where they swap."""
    return (ys, xs) if horizontal else (xs, ys)


def box(c, pal, x, w, stats, rgb, alpha = 1.0, horizontal = False):
    """A box plot's whiskers, box in the palette's manner of bars, and median; (x, w) is the box's left edge and width,
    and `stats` holds the lower whisker, quartile, median, quartile, and upper whisker in page points. A box across the
    page takes x and w up the page and its stats across."""
    low, q1, median, q3, high = stats
    lw, mid = max(pal.line_width * 0.5, 0.9), x + w / 2
    # A shade darker than the box, as a pale one would otherwise leave them hard to see
    polylines(c, [turn(horizontal, *v) for v in (([mid, mid], [low, q1]), ([mid, mid], [q3, high]),
                                                 ([mid - w / 4, mid + w / 4], [low, low]),
                                                 ([mid - w / 4, mid + w / 4], [high, high]))],
              pal.shades(rgb)[0], lw, alpha, cap = 0)
    place = (q1, x, q3 - q1, w) if horizontal else (x, q1, w, q3 - q1)
    if pal.lip and alpha >= 1.0 and pal.bar in ('needle', 'sear', 'fire') and q3 > q1:
        _stand(c, pal, *place, rgb, '' if horizontal else 'bottom')
    # A needle's wide top would read as part of the data here
    if pal.bar == 'needle':
        polygon(c, *turn(horizontal, [x, x + w, x + w, x], [q1, q1, q3, q3]), rgb, alpha)
    elif pal.bar in ('sear', 'fire') and q3 > q1:
        # A box's place on the axis is its data, and on the plot's scale one low down would lose its group's color
        polygon(c, *turn(horizontal, [x, x + w, x + w, x], [q1, q1, q3, q3]), None, alpha,
                ((q1, x, q3, x) if horizontal else (x, q1, x, q3), pal.shades(rgb)[1:][::-1]))
    else:
        bar(c, pal, *place, rgb, horizontal, alpha, corners = False)
    # A receded box's median recedes with it
    on = pal.color(pal.on(rgb))
    polyline(c, *turn(horizontal, [x, x + w], [median, median]), pal.recede(on) if pal.receded(rgb) else on,
             max(lw, 1.4), alpha, cap = 0)


def violin(c, pal, xs, ys, cx, half, rgb, alpha = 1.0, horizontal = False):
    """A violin in the palette's manner of bars, its shades running across it from its middle at `cx` out to `half` on
    either side; a needle's palette draws it pale inside a hairline, as its bars are slender. A violin across the page
    takes xs and cx up the page and ys across."""
    dark, base, light = pal.shades(rgb)
    across = (ys[0], cx - half, ys[0], cx + half) if horizontal else (cx - half, ys[0], cx + half, ys[0])
    xs, ys = turn(horizontal, xs, ys)
    if pal.lip and alpha >= 1.0:
        # A slender violin's slab stays within its reach, as a slender bar's does
        d = min(pal.lip, 0.3 * min(np.ptp(xs), np.ptp(ys)))
        polygon(c, np.asarray(xs, dtype = float) + d, np.asarray(ys, dtype = float) - d, slab(pal, rgb))
    if pal.bar in ('deep', 'sear', 'fire'):
        polygon(c, xs, ys, None, alpha, (across, (dark, light, dark)))
    elif pal.bar == 'soft':
        polygon(c, xs, ys, None, alpha, (across, (light, base, light)))
    elif pal.bar == 'needle':
        polygon(c, xs, ys, light, alpha)
        p = c.beginPath()
        p.moveTo(xs[0], ys[0])
        for x, y in zip(xs[1:], ys[1:]):
            p.lineTo(x, y)
        p.close()
        c.saveState()
        _style(c, stroke = rgb, lw = 0.9, stroke_alpha = alpha, cap = 1, join = 1)
        c.drawPath(p, fill = 0, stroke = 1)
        c.restoreState()
    else:
        polygon(c, xs, ys, rgb, alpha)


def density(c, pal, xs, ys, base, rgb, alpha = 1.0, horizontal = False):
    """The area under a curve in the palette's manner of bars, its shades running from `base` to the curve's peak, or
    from its own color on where others show through it, as dark shades over each other turn to mud. One that runs up the
    page takes xs up it and ys, and the base, across."""
    dark, mid, light = pal.shades(rgb)
    px, py = np.r_[xs[0], xs, xs[-1]], np.r_[base, ys, base]
    across = (base, xs[0], max(ys), xs[0]) if horizontal else (xs[0], base, xs[0], max(ys))
    px, py = turn(horizontal, px, py)
    shades = {'deep': (dark, mid, light)[alpha < 1.0:], 'soft': (light, mid),
              'sear': (light, mid, dark)[:3 - (alpha < 1.0)], 'fire': (light, mid, dark)[:3 - (alpha < 1.0)]}
    if pal.lip and alpha >= 1.0:
        d = min(pal.lip, 0.3 * min(np.ptp(px), np.ptp(py)))
        polygon(c, px + d, py - d, slab(pal, rgb))
    if pal.bar in shades:
        polygon(c, px, py, None, alpha, (across, shades[pal.bar]))
    else:
        polygon(c, px, py, light if pal.bar == 'needle' else rgb, alpha)


def inner_box(c, pal, x, w, stats, rgb, alpha = 1.0, horizontal = False):
    """The quartiles and median inside a violin, as a slim bar `w` wide on a line between the whiskers, with the median
    a dot in the page's color; `stats` are the lower whisker, quartile, median, quartile, and upper whisker in page
    points, across the page if `horizontal`, with x up it."""
    low, q1, median, q3, high = stats
    dark = pal.shades(rgb)[0]
    # A needle's violin is pale, so its own color stands out on it; others take a darker shade, or ink if none is
    # darker, which recedes with its violin
    on = pal.color(pal.on(rgb))
    ink = (rgb if pal.bar == 'needle' else dark if dark != pal.color(rgb) else pal.recede(on) if pal.receded(rgb) else
           on)
    polyline(c, *turn(horizontal, [x, x], [low, high]), ink, max(w * 0.22, 0.8), alpha, cap = 0)
    if q3 > q1:
        polygon(c, *turn(horizontal, [x - w / 2, x + w / 2, x + w / 2, x - w / 2], [q1, q1, q3, q3]), ink, alpha)
    shapes(c, *turn(horizontal, np.array([x]), np.array([median])), np.array([w * 0.36]), pal.color('paper'), alpha)


def segment(c, pal, x, y, w, h, rgb, gap, alpha = 1.0, horizontal = False, flip = False):
    """One piece of a stacked bar, with a gap to the piece before it on the side of the bar's base, which is at the
    bottom, or at the left if horizontal, or at the opposite end if `flip`; the first piece has none."""
    dark, base, light = pal.shades(rgb)
    if horizontal:
        x, w = x if flip else x + gap, w - gap
    else:
        y, h = y if flip else y + gap, h - gap
    if w <= 0 or h <= 0:
        return
    axis = (x, y, x + w, y) if horizontal else (x, y, x, y + h)
    axis = (axis[2], axis[3], axis[0], axis[1]) if flip else axis
    grad = None
    if pal.bar in ('deep', 'soft'):
        grad = (axis, (base, light))
    elif pal.bar == 'sear':
        grad = (axis, (base, dark))
    # Every corner, as a piece has no base of its own, and less than a bar's, as pieces are short
    r = min(0.6 * pal.bar_round, 0.2 * (h if horizontal else w))
    if pal.lip and alpha >= 1.0:
        _stand(c, pal, x, y, w, h, rgb, '' if gap or horizontal != flip else 'right' if horizontal else 'bottom', r)
    if r:
        rounded(c, x, y, w, h, r, rgb, alpha, grad)
    else:
        polygon(c, [x, x + w, x + w, x], [y, y, y + h, y + h], None if grad else rgb, alpha, grad)


def ridge(c, pal, xs, base, ys, rgb, top_rgb, peak):
    """One ridge of a ridgeline, with the page's color behind it so that it hides the ridges at its back."""
    paper = pal.color('paper')
    px = np.r_[xs, xs[::-1]]
    py = np.r_[ys, np.full(len(xs), base)]
    if pal.lip:
        # A ridge's color is a mix along the stack, so its slab is that color darkened
        d = min(pal.lip, 0.3 * float(np.ptp(py)))
        polygon(c, px + d, np.maximum(py - d, base), mix(rgb, 0.6, (0.0, 0.0, 0.0)))
    if pal.ridge == 'deep':
        polygon(c, px, py, paper)
        polygon(c, px, py, None, 1.0, ((xs[0], base, xs[0], base + peak), (rgb, top_rgb)))
        polyline(c, xs, ys, paper, pal.ridge_crest)
    elif pal.ridge == 'sear':
        polygon(c, px, py, paper)
        polygon(c, px, py, None, 1.0, ((xs[0], base, xs[0], base + peak), (top_rgb, rgb)))
        polyline(c, xs, ys, pal.shades(rgb, mixed = True)[0], pal.ridge_crest)
    elif pal.ridge == 'tint':
        polygon(c, px, py, top_rgb)
        polyline(c, xs, ys, rgb, pal.ridge_crest)
    else:
        polygon(c, px, py, rgb)
        polyline(c, xs, ys, paper, pal.ridge_crest)


def heat_cell(c, pal, x, y, w, h, rgb, under):
    """A heatmap's cell, over a slab in the color `under` where the palette has a lip."""
    # A gap that suits a large cell would swallow a small one
    g = min(pal.heat_gap, 0.2 * min(w, h)) / 2.0
    if pal.lip:
        # Cell and slab share the cell's room, as its neighbors leave no other
        d = min(0.6 * pal.lip, 0.12 * min(w, h))
        if pal.heat_round:
            rounded(c, x + g + d, y + g, w - 2 * g - d, h - 2 * g - d, pal.heat_round * min(w, h), under)
        else:
            polygon(c, [x + g + d, x + w - g, x + w - g, x + g + d], [y + g, y + g, y + h - g - d, y + h - g - d],
                    under)
        x, y, w, h = x, y + d, w - d, h - d
    if pal.heat_round:
        rounded(c, x + g, y + g, w - 2 * g, h - 2 * g, pal.heat_round * min(w, h), rgb)
    else:
        polygon(c, [x + g, x + w - g, x + w - g, x + g], [y + g, y + g, y + h - g, y + h - g], rgb)
