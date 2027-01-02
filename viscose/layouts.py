"""Where the parts of a diagram go: the circles of a Venn diagram, the nodes of a network, and what stands in a row,
such as the drawings over a protein's sites."""
import bisect
import itertools
import math
import numpy as np


def regions(circles):
    """The regions into which circles, (x, y, radius) each, cut each other, by which of them hold it, as a tuple of
    booleans: each as its boundary's loops, lists of arcs (circle, start angle, end angle) that run with the region at
    their left, so that an area sums up along them."""
    arcs = {}
    for i, (x, y, r) in enumerate(circles):
        if not r > 0:
            continue
        cuts = []
        for j, (u, v, q) in enumerate(circles):
            d = math.hypot(u - x, v - y)
            if j != i and q > 0 and abs(r - q) < d < r + q:
                mid, half = math.atan2(v - y, u - x), math.acos(np.clip((r * r + d * d - q * q) / (2 * r * d), -1, 1))
                cuts += [(mid - half) % (2 * math.pi), (mid + half) % (2 * math.pi)]
        cuts = sorted(cuts) or [0.0]
        for start, end in zip(cuts, cuts[1:] + [cuts[0] + 2 * math.pi]):
            if end - start < 1e-9:
                continue
            mid = (start + end) / 2
            px, py = x + r * math.cos(mid), y + r * math.sin(mid)
            # Of two circles in the same place, the first lies within the second
            held = [j != i and math.hypot(px - u, py - v) < q * (1 + 1e-9 * (j - i)) for j, (u, v, q) in
                    enumerate(circles)]
            inside = tuple(h or j == i for j, h in enumerate(held))
            arcs.setdefault(inside, []).append((i, start, end))
            if any(held):
                arcs.setdefault(tuple(held), []).append((i, end, start))
    at = lambda i, t: (circles[i][0] + circles[i][2] * math.cos(t), circles[i][1] + circles[i][2] * math.sin(t))
    out = {}
    for key, found in arcs.items():
        loops, left = [], list(found)
        while left:
            loop = [left.pop(0)]
            while left:
                # The next arc starts where this one ends, unless the loop has come back to its start
                end = at(*loop[-1][::2])
                gaps = [math.dist(end, at(a[0], a[1])) for a in left]
                if math.dist(end, at(loop[0][0], loop[0][1])) <= min(gaps):
                    break
                loop.append(left.pop(int(np.argmin(gaps))))
            loops.append(loop)
        if area(circles, loops) > 1e-9 * max(r for _, _, r in circles) ** 2:
            out[key] = loops
    return out


def area(circles, loops):
    """The area that loops of arcs enclose, exactly, by Green's theorem."""
    total = 0.0
    for i, start, end in (arc for loop in loops for arc in loop):
        x, y, r = circles[i]
        total += r * r * (end - start) + r * x * (math.sin(end) - math.sin(start)) - r * y * (
            math.cos(end) - math.cos(start))
    return total / 2


def level(n):
    """Two or three circles of one size in which every region has room for its number."""
    return [(-0.29, 0.0, 0.5), (0.29, 0.0, 0.5)] if n == 2 else [(-0.29, 0.17, 0.5), (0.29, 0.17, 0.5),
                                                                  (0.0, -0.33, 0.5)]


def venn(counts):
    """Circles for two or three sets whose regions have areas in proportion to `counts`, by which sets hold them as
    regions() names them, and by how much of the whole a region's area is off at most: nothing for two circles, while
    three can only come as close as circles allow, by least squares over all seven regions, each weighed by its own
    count, so that no small one vanishes. Where a region with a count would have next to no place, or a set is empty,
    three equal circles that hold every region take their place, whose areas say nothing, and None."""
    n = len(next(iter(counts)))
    total = float(sum(counts.values())) or 1.0
    share = {k: v / total for k, v in counts.items()}
    sizes = [sum(v for k, v in share.items() if k[i]) for i in range(n)]
    radii = [math.sqrt(v / math.pi) for v in sizes]
    def apart(i, j):
        """How far apart two circles lie whose overlap has the area it should."""
        r, q = radii[i], radii[j]
        want = sum(v for k, v in share.items() if k[i] and k[j])
        if want <= 0 or min(r, q) <= 0:
            return (r + q) * 1.04
        if want >= min(sizes[i], sizes[j]) * (1 - 1e-12):
            # One within the other, near its edge
            return abs(r - q) * 0.9
        lo, hi = abs(r - q), r + q
        for _ in range(60):
            d = (lo + hi) / 2
            a = math.acos(np.clip((d * d + r * r - q * q) / (2 * d * r), -1, 1))
            b = math.acos(np.clip((d * d + q * q - r * r) / (2 * d * q), -1, 1))
            lens = r * r * (a - math.sin(2 * a) / 2) + q * q * (b - math.sin(2 * b) / 2)
            lo, hi = (d, hi) if lens > want else (lo, d)
        return d
    d = apart(0, 1)
    circles = [(0.0, 0.0, radii[0]), (d, 0.0, radii[1])]
    if n == 2:
        return circles, 0.0
    keys = [k for k in np.ndindex(2, 2, 2) if any(k)]
    keys = [tuple(map(bool, k)) for k in keys]
    if min(radii) <= 0:
        return level(3), None
    # The third below the first two, as far from each as their overlaps ask, or as near to that as a triangle comes
    a, b = apart(0, 2), apart(1, 2)
    u = np.clip((a * a - b * b + d * d) / (2 * d), -a, a) if d > 0 else 0.0
    circles.append((float(u), -math.sqrt(max(a * a - u * u, 0.0)), radii[2]))
    heft = np.sqrt([share.get(k, 0.0) + 0.02 for k in keys])
    def off(p):
        found = regions(spelled := [tuple(p[k:k + 3]) for k in (0, 3, 6)])
        return np.array([area(spelled, found.get(k, [])) - share.get(k, 0.0) for k in keys]) / heft
    # Levenberg and Marquardt's steps from there, as the three overlaps set the seventh area too
    p, weight = np.array(circles, dtype = float).ravel(), 1e-3
    miss = off(p)
    for _ in range(60):
        slope = np.column_stack([(off(p + step) - miss) / 1e-6 for step in np.eye(9) * 1e-6])
        step = np.linalg.solve(slope.T @ slope + weight * np.eye(9), -slope.T @ miss)
        found = off(p + step)
        if found @ found < miss @ miss and (p + step)[2::3].min() > 0:
            done = miss @ miss - found @ found < 1e-14
            p, miss, weight = p + step, found, weight / 4
            if done:
                break
        else:
            weight *= 6
            if weight > 1e6:
                break
    circles = [tuple(map(float, p[k:k + 3])) for k in (0, 3, 6)]
    found = regions(circles)
    if any(share.get(k, 0.0) > 0 and (k not in found or heart(circles, k)[2] < 0.03 * max(radii)) for k in keys):
        return level(3), None
    # Turned so that the first two lie level and the third below them
    turn = -math.atan2(circles[1][1] - circles[0][1], circles[1][0] - circles[0][0])
    side = -1.0 if (circles[2][1] - circles[0][1]) * math.cos(turn) + (circles[2][0] - circles[0][0]) * math.sin(
        turn) > 0 else 1.0
    return [(x * math.cos(turn) - y * math.sin(turn), side * (x * math.sin(turn) + y * math.cos(turn)), r)
            for x, y, r in circles], float(np.abs(miss * heft).max())


def heart(circles, key):
    """The middle of the largest circle that fits in a region, where its number goes, and that circle's radius."""
    held = [c for c, k in zip(circles, key) if k]
    # Within the smallest circle that holds it, on ever finer grids around the best place so far
    x, y, r = min(held, key = lambda c: c[2])
    best = (x, y, -math.inf)
    for _ in range(8):
        u, v = np.meshgrid(np.linspace(x - r, x + r, 41), np.linspace(y - r, y + r, 41))
        room = np.min([(q - np.hypot(u - a, v - b)) * (1 if k else -1) for (a, b, q), k in zip(circles, key)
                       if q > 0], axis = 0)
        k = int(np.argmax(room))
        if room.flat[k] > best[2]:
            best = (float(u.flat[k]), float(v.flat[k]), float(room.flat[k]))
        x, y, r = best[0], best[1], r / 5
    return best


def layered(spans, edges, apart, lane):
    """Where the nodes of a directed network go in layers, as Sugiyama, Tagawa, and Toda (1981) laid them out: each in
    the layer after the last one it comes from, in an order in which few edges cross, and as near to its neighbors as
    its span across the flow and the gap `apart` to the next one allow. An edge that passes a layer holds a `lane` of
    its own there, so that no edge runs through a node. Returns each node's layer, its middle across, and for each edge
    its places across in the layers it passes, from its upper end to its lower one, with whether it runs upward."""
    n = len(spans)
    upward = _backward(n, edges)
    down = [(v, u) if back else (u, v) for (u, v), back in zip(edges, upward)]
    rank = _ranks(n, down)
    # Each edge as a chain through the layers, with a stand-in in every layer it passes
    width, chains = [float(v) for v in spans], []
    above, below, row_of = [[] for _ in range(n)], [[] for _ in range(n)], list(rank)
    for u, v in down:
        chain = [u]
        for r in range(rank[u] + 1, rank[v]):
            chain.append(len(width))
            width.append(lane)
            above.append([])
            below.append([])
            row_of.append(r)
        chain.append(v)
        for a, b in zip(chain, chain[1:]) if u != v else ():
            below[a].append(b)
            above[b].append(a)
        chains.append(chain)
    gap = lambda a, b: (width[a] + width[b]) / 2 + (apart if min(a, b) < n else apart / 2)
    place, edge_of_row = [0.0] * len(width), {}
    parts = _parts(len(width), [(a, b) for a in range(len(width)) for b in below[a]])
    for part in sorted(parts, key = len, reverse = True):
        if len(part) == 1:
            continue
        rows = _untangled(part, row_of, above, below)
        at = _aligned(rows, above, below, gap, n)
        # Beside the parts so far, as near as every layer allows
        first = min(row_of[v] for v in part)
        shift = max([edge_of_row[first + r][0] + gap(edge_of_row[first + r][1], row[0]) - at[row[0]]
                     for r, row in enumerate(rows) if first + r in edge_of_row], default = 0.0)
        for r, row in enumerate(rows):
            for v in row:
                place[v] = at[v] + shift
            edge_of_row[first + r] = (place[row[-1]], row[-1])
    # Nodes without edges fill the layers that end first
    layers = range(max(rank) + 1 if len(parts) > sum(len(p) == 1 for p in parts) else max(1, round(math.sqrt(n / 3))))
    for v in (p[0] for p in parts if len(p) == 1):
        ends = {r: edge_of_row[r][0] + gap(edge_of_row[r][1], v) if r in edge_of_row else 0.0 for r in layers}
        rank[v] = min(layers, key = lambda r: (round(ends[r], 6), r))
        place[v] = ends[rank[v]]
        edge_of_row[rank[v]] = (place[v], v)
    return rank, place[:n], [([place[v] for v in chain[1:-1]], back) for chain, back in zip(chains, upward)]


def _backward(n, edges):
    """Which edges run against the rest, those that close a cycle as a walk along the edges meets them."""
    out = [[] for _ in range(n)]
    for k, (u, v) in enumerate(edges):
        out[u].append((k, v))
    state, back = [0] * n, [False] * len(edges)
    held = {v for u, v in edges if u != v}
    for root in sorted(range(n), key = lambda v: v in held):
        if state[root]:
            continue
        state[root], stack = 1, [(root, iter(out[root]))]
        while stack:
            u, rest = stack[-1]
            for k, v in rest:
                if state[v] == 1:
                    back[k] = u != v
                elif not state[v]:
                    state[v] = 1
                    stack.append((v, iter(out[v])))
                    break
            else:
                state[u] = 2
                stack.pop()
    return back


def _ranks(n, edges):
    """Each node's layer: the one after the last node it comes from, while a node that comes from none moves up to the
    layer before the first one it leads to."""
    out, waiting = [[] for _ in range(n)], [0] * n
    for u, v in edges:
        if u != v:
            out[u].append(v)
            waiting[v] += 1
    rank, ready = [0] * n, [v for v in range(n) if not waiting[v]]
    starts = list(ready)
    while ready:
        u = ready.pop()
        for v in out[u]:
            rank[v] = max(rank[v], rank[u] + 1)
            waiting[v] -= 1
            if not waiting[v]:
                ready.append(v)
    for u in starts:
        if out[u]:
            rank[u] = min(rank[v] for v in out[u]) - 1
    return rank


def _parts(n, edges):
    """The nodes of each part of a network that no edge joins to the rest, in order of their first."""
    group = list(range(n))
    def root(v):
        while group[v] != v:
            group[v] = group[group[v]]
            v = group[v]
        return v
    for u, v in edges:
        a, b = root(u), root(v)
        group[max(a, b)] = min(a, b)
    found = {}
    for v in range(n):
        found.setdefault(root(v), []).append(v)
    return list(found.values())


def _untangled(part, row_of, above, below):
    """One part's nodes by layer, in an order in which few edges cross: that of a walk along the edges, sorted by the
    mean place of each node's neighbors, down and up in turn, and then neighbors swapped wherever that helps."""
    first = min(row_of[v] for v in part)
    count = max(row_of[v] for v in part) - first + 1
    best = None
    for near, start in ((below, 0), (above, count - 1)):
        rows, seen = [[] for _ in range(count)], set()
        for root in sorted(part, key = lambda v: (abs(row_of[v] - first - start), v)):
            stack = [root]
            while stack:
                v = stack.pop()
                if v not in seen:
                    seen.add(v)
                    rows[row_of[v] - first].append(v)
                    stack += [u for u in reversed(near[v]) if u not in seen]
        for turn in range(24):
            onward = turn % 2 == (0 if near is below else 1)
            sources, order = (above, range(1, count)) if onward else (below, range(count - 2, -1, -1))
            for r in order:
                at = {v: i for i, v in enumerate(rows[r - 1 if onward else r + 1])}
                # Nodes without neighbors there keep their places, and the others share the rest
                mean = {v: sum(at[u] for u in sources[v]) / len(sources[v]) for v in rows[r] if sources[v]}
                moved = iter(sorted(mean, key = mean.get))
                rows[r] = [next(moved) if v in mean else v for v in rows[r]]
            crossed = _crossings(rows, below)
            if best is None or crossed < best[0]:
                best = crossed, [list(row) for row in rows]
            if not crossed:
                break
    rows, helped = best[1], best[0] > 0
    while helped:
        helped = False
        for r, row in enumerate(rows):
            spots = [({v: i for i, v in enumerate(rows[q])}, near) for q, near in ((r - 1, above), (r + 1, below))
                     if 0 <= q < count]
            for i in range(len(row) - 1):
                a, b = row[i], row[i + 1]
                pairs = [(at[u], at[v]) for at, near in spots for u in near[a] for v in near[b]]
                if sum(u > v for u, v in pairs) > sum(u < v for u, v in pairs):
                    row[i], row[i + 1], helped = b, a, True
    return rows


def _crossings(rows, below):
    """How often the edges between neighboring layers cross."""
    total = 0
    for row, following in zip(rows, rows[1:]):
        at, seen = {v: i for i, v in enumerate(following)}, []
        for v in row:
            ends = sorted(at[u] for u in below[v])
            total += sum(len(seen) - bisect.bisect_right(seen, e) for e in ends)
            for e in ends:
                bisect.insort(seen, e)
    return total


def _aligned(rows, above, below, gap, n):
    """Places across for nodes in layers whose order stands: those that leave all edges shortest by the sum of their
    squared lengths, under the least gaps, with edges that pass layers held straight. Layer by layer, each node goes as
    near as its room allows to the mean of its neighbors."""
    at = {}
    for row in rows:
        spots = np.cumsum([0.0] + [gap(a, b) for a, b in zip(row, row[1:])])
        at.update(zip(row, (spots - spots[-1] / 2).tolist()))
    heft = lambda a, b: (1.0, 3.0, 9.0)[(a >= n) + (b >= n)]
    # For each layer, whose place among its nodes each neighbor pulls at, who that is, and how hard
    pulls = [np.array([(i, u, heft(u, v)) for i, v in enumerate(row) for u in above[v] + below[v]]) for row in rows]
    pulls = [(v[:, 0].astype(int), v[:, 1].astype(int), v[:, 2]) for v in pulls]
    weights = [np.bincount(i, w, len(row)).tolist() for row, (i, _, w) in zip(rows, pulls)]
    across = np.zeros(max(at) + 1)
    across[list(at)] = list(at.values())
    shifts = [np.cumsum([0.0] + [gap(a, b) for a, b in zip(row, row[1:])]).tolist() for row in rows]
    order = [*range(len(rows)), *range(len(rows) - 2, 0, -1)]
    for turn in range(80):
        moved = 0.0
        for r in order:
            i, u, w = pulls[r]
            wants = (np.bincount(i, across[u] * w, len(rows[r])) / weights[r]).tolist()
            new = np.array(in_row(wants, shifts[r], weights[r]))
            moved = max(moved, float(np.abs(across[rows[r]] - new).max()))
            across[rows[r]] = new
        if moved < 0.05:
            break
    return dict(zip(at, (across[list(at)] - across[list(at)].min()).tolist()))


def in_row(wants, shifts, weights = None, low = -math.inf, high = math.inf):
    """Places for things in a row, as near to where each wants to stand, by weighted least squares, as their order and
    the gaps between them allow, which `shifts` holds summed up, and within `low` and `high` where the row has room:
    shifted back by those gaps, the places only have to rise, which pooling adjacent violators solves exactly."""
    blocks = []
    for want, shift, weight in zip(wants, shifts, weights or [1.0] * len(wants)):
        total, count = (want - shift) * weight, 1
        while blocks and blocks[-1][0] / blocks[-1][1] >= total / weight:
            before = blocks.pop()
            total, weight, count = total + before[0], weight + before[1], count + before[2]
        blocks.append((total, weight, count))
    # The bounds hold for all alike, as the first and last can only be nearer to them than the rest
    spots = [max(low, min(total / weight, high - shifts[-1])) for total, weight, count in blocks for _ in range(count)]
    return [spot + shift for spot, shift in zip(spots, shifts)]


def _lying(p, values):
    """Points given along their main axes, whose squares add up to `values`, the largest first, along the first two of
    them. Axes that are equally long, as in every ring and star, are free to turn, and each machine's linear algebra
    turns them its own way, so there the first point off the middle stands at the top, as in a circle layout."""
    p = np.where(values > 1e-9 * values[0], p, 0.0)
    for k in (0, 1):
        alike = np.flatnonzero(np.abs(values - values[k]) <= 1e-2 * abs(values[k]))
        if len(alike) > 1 and alike[0] == k:
            rest = p[:, alike]
            for j in range(1, k - 1, -1):
                far = np.sqrt((rest ** 2).sum(1))
                lead = rest[np.argmax(far > 0.3 * far.max())]
                lead = lead / max(math.sqrt(lead @ lead), 1e-12)
                p[:, j] = rest @ lead
                rest = rest - np.outer(p[:, j], lead)
    # The side an axis points to is free too, so its largest place, the first of several, lies at its high end
    p, size = p[:, :2], np.abs(p[:, :2])
    return p * np.where(p[np.argmax(size >= 0.99 * size.max(0), axis = 0), [0, 1]] < 0, -1.0, 1.0)


def sprung(n, edges):
    """Places for the nodes of a network at distances that follow how many edges lie between them, by stress
    majorization (Gansner, Koren, and North 2004) from classical scaling, each part of the network in turn beside the
    ones before it, in units of an edge's length."""
    spots = np.zeros((n, 2))
    near = [set() for _ in range(n)]
    for u, v in edges:
        if u != v:
            near[u].add(v)
            near[v].add(u)
    found = []
    for part in _parts(n, edges):
        at, m = {v: i for i, v in enumerate(part)}, len(part)
        far = np.full((m, m), 0.0)
        for v in part:
            seen, front = {v}, [v]
            steps = 0
            while front:
                steps += 1
                front = [u for u in dict.fromkeys(u for w in front for u in sorted(near[w])) if u not in seen]
                seen.update(front)
                far[at[v], [at[u] for u in front]] = steps
        p = np.zeros((m, 2))
        if m > 1:
            square = far ** 2
            inner = -(square - square.mean(0) - square.mean(1)[:, None] + square.mean()) / 2
            values, vectors = np.linalg.eigh(inner)
            p = _lying(vectors[:, ::-1] * np.sqrt(np.maximum(values[::-1], 0.0)), values[::-1])
            # Nodes that fall in one place part a little, each its own way
            turn = np.arange(m) * 2.399963
            p += 0.01 * np.column_stack([np.cos(turn), np.sin(turn)])
            weight = np.where(far > 0, 1.0 / np.maximum(far, 1.0) ** 2, 0.0)
            pull = np.diag(weight.sum(1)) - weight
            solve, pulled = np.linalg.inv(pull + 1.0 / m), weight * far
            for _ in range(300):
                gaps = np.sqrt(sum(np.subtract.outer(v, v) ** 2 for v in p.T))
                ratio = np.where(gaps > 1e-9, pulled / np.maximum(gaps, 1e-9), 0.0)
                new = solve @ (ratio.sum(1)[:, None] * p - ratio @ p)
                done, p = float(np.abs(new - p).max()) < 1e-4, new
                if done:
                    break
            # Lying down, as pages are wider than tall
            values, axes = np.linalg.eigh(p.T @ p)
            p = _lying(p @ axes[:, ::-1], values[::-1])
        found.append((part, p))
    # Parts in rows, the largest first, in as wide a page as shows them largest, which is taken to be wider than tall
    boxes = [(np.ptp(p, axis = 0) + 1.0).tolist() for _, p in found]
    order = sorted(range(len(found)), key = lambda k: -boxes[k][0] * boxes[k][1])
    def packed(page):
        """Each part's left end and top, and how wide and tall they all are."""
        x = y = tall = most = 0.0
        out = {}
        for k in order:
            if x and x + boxes[k][0] > page + 1e-9:
                x, y, tall = 0.0, y + tall, 0.0
            out[k] = x, y
            x, tall = x + boxes[k][0], max(tall, boxes[k][1])
            most = max(most, x)
        return out, most, y + tall
    widest = max(b[0] for b in boxes)
    pages = [widest] + [v for v in np.cumsum([boxes[k][0] for k in order]).tolist() if v > widest]
    out, _, _ = min(map(packed, pages[:60]), key = lambda v: (max(v[1] / 1.5, v[2]), v[1]))
    for k, (part, p) in enumerate(found):
        spots[part] = p + [out[k][0] - p[:, 0].min(), -out[k][1] - p[:, 1].max()]
    return spots


# Distances in a schematic, in type sizes: how long an arrow is at least, how far branches stand apart, what a group's
# ground leaves around its steps and a lane to what it runs along, the room between broken rows, how round a line's
# turns are, how many times its least length an arrow grows to fill a page, and what branches that start a row leave at
# their left for the arrows to them
ARROW, APART, PAD, LANE, RETURN, TURN, GROWTH, INDENT = 2.3, 0.8, 1.05, 1.0, 2.6, 0.55, 2.6, 2.0


class Part:
    """A part of a schematic: a 'step', a 'chain' of parts in order, 'branches' side by side, or a 'group', a chain with
    a name and a ground of its own. Once flow() has placed it, `box` is its (left, top, width, height) in type sizes,
    down the page, and `level` how far down an arrow along the page meets it. `sides` holds the room that arrows take
    before and after each of its `rows`."""
    __slots__ = ('kind', 'name', 'parts', 'above', 'across', 'rows', 'lanes', 'gaps', 'size', 'box', 'level', 'wide',
                 'spare', 'sides')

    def __init__(self, kind, name = '', parts = ()):
        self.kind, self.name, self.parts, self.above = kind, name, list(parts), None
        self.across, self.rows, self.sides, self.lanes, self.gaps = True, [], [], [], []
        self.size = self.box = self.level = self.wide = None
        self.spare = 0.0
        for p in self.parts:
            p.above = self

    def walk(self):
        """This part and all it holds, in reading order."""
        yield self
        for p in self.parts:
            yield from p.walk()

    def line(self):
        """This part and what holds it, from the inside out."""
        p = self
        while p is not None:
            yield p
            p = p.above

    def ends(self, last):
        """What an arrow from this part leaves, or one to it meets: a step, a group's ground, or all its branches."""
        if self.kind in ('step', 'group'):
            return [self]
        return [e for p in self.facing(last) for e in p.ends(last)]

    def facing(self, last):
        """The parts of this one that meet what follows it, or with `last` False what it follows: all its branches, or
        the last or the first of its chain."""
        return self.parts if self.kind == 'branches' else self.parts[-1:] if last else self.parts[:1]

    def faces(self, part, last):
        """Whether `part`, which this one is or holds, lies open to what follows this one, or to what it follows."""
        return part is self or any(p.faces(part, last) for p in self.facing(last))


def _turned(part, ways, default):
    """Set which way every chain in `part` runs: what `ways` says of its group, or `default`, one bool per chain that
    holds groups, for them all. Branches lie across their chain, so a group of branches alone turns the other way."""
    choices = iter(default)
    def turn(chain, across):
        chain.across = across
        groups = [p for p in chain.parts if p.kind == 'group']
        inner = next(choices, not across) if groups else None
        for p in chain.parts:
            if p.kind == 'group':
                way = ways.get(p.name, inner)
                turn(p, not way if len(p.parts) == 1 and p.parts[0].kind == 'branches' else way)
            elif p.kind == 'branches':
                p.across = across
                for q in p.parts:
                    if q.kind != 'step':
                        turn(q, across)
    return turn(part, ways.get('', next(choices, True)))


def _rows(wides, gaps, limit, even):
    """Where a chain breaks so that no row is wider than `limit`, in as few rows as that takes, which come out as `even`
    as they get or fill one after another, as (first, past the last) pairs."""
    def broken(limit):
        rows, first, run = [], 0, wides[0]
        for i in range(1, len(wides)):
            if run + gaps[i - 1] + wides[i] > limit + 1e-9:
                rows.append((first, i))
                first, run = i, wides[i]
            else:
                run += gaps[i - 1] + wides[i]
        return rows + [(first, len(wides))]
    out = broken(limit)
    low = max(wides)
    while even and len(out) > 1 and limit - low > 0.05:
        trial = broken((low + limit) / 2)
        if len(trial) == len(out):
            out, limit = trial, (low + limit) / 2
        else:
            low = (low + limit) / 2
    return out


def _measure(part, sizes, notes, limit, equal):
    """How much room a part takes, as (width, height, how far below its top an arrow along the page meets it)."""
    if part.kind == 'step':
        part.size = sizes[part][:3]
        return part.size
    kids = part.parts
    if part.kind == 'branches' and kids[0].kind == 'chain' and len({(p.kind, len(p.parts)) for p in kids}) == 1:
        # Branches of as many steps each stand in columns
        for p in kids:
            _measure(p, sizes, notes, math.inf, equal)
        for column in zip(*(p.parts for p in kids)):
            if all(p.kind == 'step' and sizes[p][3] for p in column):
                for p in column:
                    p.wide = max(q.size[0] for q in column)
    head = PAD + (sizes[part][1] if part.kind == 'group' else 0.0) if part.kind == 'group' else 0.0
    inside = limit - 2 * PAD * (part.kind == 'group')
    along = part.across if part.kind != 'branches' else not part.across
    found = []
    for i, p in enumerate(kids):
        rest = sum(sizes[q][0] + ARROW for q in kids if q is not p and q.kind == 'step') if along else 0.0
        found.append(list(_measure(p, sizes, notes, max(inside - rest, 1.0), equal)))
        if p.wide:
            found[-1][0] = p.wide
    blocks = [i for i, p in enumerate(kids) if p.kind == 'step' and sizes[p][3]]
    for side in (0, 1):
        # Blocks in a row are as tall as each other, those in a column as wide, and with `equal` both are both
        if blocks and (side == along or equal):
            most = max(found[i][side] for i in blocks)
            for i in blocks:
                found[i][side] = most
                found[i][2] = found[i][1] / 2
    for p, size in zip(kids, found):
        # The label at the right of an arrow down the page to one of several branches takes room at both its sides
        p.spare = 0.0 if part.kind != 'branches' or part.across else max([0.0] + [
            2.0 * notes[e] - size[0] for e in p.ends(False) + p.ends(True) if e in notes])
        size[0] += p.spare
        p.size = tuple(size)
    if part.kind == 'branches':
        # An arrow from one branch to the next takes its room between them
        part.gaps = [max(APART * (1.6 if b.kind == 'chain' else 1.0), notes.get((a, b), (0.0, 0.0))[1 - along])
                     for a, b in zip(kids, kids[1:])]
    else:
        part.gaps = [max(ARROW * (1.3 if len(a.ends(True)) + len(b.ends(False)) > 2 else 1.0), notes.get((a, b), (
            0.0, 0.0))[0 if along else 1]) for a, b in zip(kids, kids[1:])]
    wides, talls, tops = zip(*found)
    part.rows = [(0, len(kids))]
    if along:
        if part.kind != 'branches':
            part.rows = _rows(wides, part.gaps, inside, all(p.kind == 'step' for p in kids))
        # Where a chain breaks beside branches, their arrows run down the page beside them, with their labels
        aside = lambda i, parts: INDENT + notes.get((kids[i - 1], kids[i]), (0.0, 0.0))[0] if len(parts) > 1 else 0.0
        part.sides = [(aside(a, kids[a].ends(False)) if a else 0.0,
                       aside(b, kids[b - 1].ends(True)) if b < len(kids) else 0.0) for a, b in part.rows]
        up = [max(tops[a:b]) for a, b in part.rows]
        down = [max(t - v for t, v in zip(talls[a:b], tops[a:b])) for a, b in part.rows]
        w = max(sum(wides[a:b]) + sum(part.gaps[a:b - 1]) + sum(v) for (a, b), v in zip(part.rows, part.sides))
        h, top = sum(up) + sum(down) + RETURN * (len(part.rows) - 1), up[0] if len(part.rows) == 1 else None
    else:
        w, h, top = max(wides), sum(talls) + sum(part.gaps), None
        # An arrow down the page has its label at its right
        w = max([w] + [2.0 * notes[v][0] for v in zip(kids, kids[1:]) if v in notes])
    top = h / 2 if top is None else top
    # Lanes lie below a chain that runs across the page, and at the right of one that runs down it
    for link, tall, wide in part.lanes:
        w, h = (w, h + tall) if part.across else (w + wide, h)
    if part.kind == 'group':
        w, h, top = max(w, sizes[part][0]) + 2 * PAD, h + head + PAD, top + head
    part.size = w, h, top
    return part.size


def _reach(part, sizes):
    """How much taller than it needs to be a part may get on a page with room: by the arrows that run down it, and by
    its plots, in proportions that suit one."""
    if part.kind == 'step':
        return max(0.8 * part.size[0] - sizes[part][4], 0.0) if sizes[part][4] else 0.0
    inner = [_reach(p, sizes) for p in part.parts]
    if part.across == (part.kind != 'branches'):
        return max(inner)
    return sum(inner) + sum(part.gaps) * (0.8 if part.kind == 'branches' else GROWTH - 1.0)


def _spread(need, room, gaps, growth):
    """What is left over of the room along a chain, spread over its gaps as far as they may grow: how many times its
    own length each has, and what stays free."""
    free, total = max(room - need, 0.0), sum(gaps)
    by = min(free, total * (growth - 1.0))
    return 1.0 + by / total if total else 1.0, free - by


def _place(part, sizes, x, y, w, h, axis = None):
    """Put a part into (x, y, w, h), and all it holds in turn; `axis` is where an arrow along the page meets it."""
    part.box, part.level = (x, y, w, h), y + h / 2 if axis is None else axis
    if part.kind == 'step':
        return
    if part.kind == 'group':
        head = PAD + sizes[part][1]
        x, y, w, h = x + PAD, y + head, w - 2 * PAD, h - head - PAD
    if part.lanes:
        if part.across:
            h -= sum(v[1] for v in part.lanes)
        else:
            w -= sum(v[2] for v in part.lanes)
    kids, along = part.parts, part.across if part.kind != 'branches' else not part.across
    if not along:
        need = sum(p.size[1] for p in kids) + sum(part.gaps)
        most = [_reach(p, sizes) for p in kids]
        k, free = _spread(need, h, part.gaps, GROWTH if part.kind != 'branches' else 1.8)
        more = min(free, sum(most)) / (sum(most) or 1.0)
        free -= more * sum(most)
        blocks = [p.size[0] for p in kids if p.kind == 'step' and sizes[p][3]]
        block = min(w, 1.3 * max(blocks)) if blocks else 0.0
        at = y + free / 2
        for i, p in enumerate(kids):
            wide = w if p.kind in ('group', 'branches', 'chain') else block if sizes[p][3] else p.size[0]
            tall = p.size[1] + more * most[i]
            _place(p, sizes, x + (w - wide) / 2, at, wide, tall, at + p.size[2] + (tall - p.size[1]) / 2)
            at += tall + (part.gaps[i] * k if i < len(part.gaps) else 0.0)
        return
    lows = []
    for a, b in part.rows:
        up = max(p.size[2] for p in kids[a:b])
        lows.append((up, max(p.size[1] - p.size[2] for p in kids[a:b]), max(_reach(p, sizes) for p in kids[a:b])))
    need = sum(u + v for u, v, _ in lows) + RETURN * (len(lows) - 1)
    # Room to spare goes to the rows that can use it, then between them, and stays around them beyond that
    free, most = max(h - need, 0.0), sum(v[2] for v in lows)
    more = min(free, most) / (most or 1.0)
    between = RETURN + min(free - more * most, RETURN * (len(lows) - 1)) / max(len(lows) - 1, 1)
    at = y + (h - need - more * most - (between - RETURN) * (len(lows) - 1)) / 2
    shares = []
    for (a, b), (indent, beyond) in zip(part.rows, part.sides):
        row = kids[a:b]
        need = sum(p.size[0] for p in row) + sum(part.gaps[a:b - 1]) + indent + beyond
        k, left = _spread(need, w, part.gaps[a:b - 1], GROWTH if part.kind != 'branches' else 1.8)
        # What the arrows leave goes to what can be wider, up to half as much again, and, where a chain is broken, the
        # rest to groups, whose grounds end in line
        soft = [p for p in row if p.kind != 'step' or sizes[p][3] or sizes[p][4]]
        shares.append((k, left, soft, min(left / sum(p.size[0] for p in soft), 0.5) if soft else 0.0))
    # Blocks of all rows grow alike, and narrow ones up to the widest where their row has the room
    solid = {p: each for _, _, soft, each in shares for p in soft if p.kind == 'step' and sizes[p][3]}
    alike = min(solid.values(), default = 0.0)
    widest = max([p.size[0] * (1.0 + alike) for p in solid], default = 0.0)
    grows = [{p: max(p.size[0] * alike, min(p.size[0] * each, widest - p.size[0])) if p in solid else p.size[0] * each
              for p in soft} for _, _, soft, each in shares]
    frees = []
    for (a, b), (_, left, _, _), grown in zip(part.rows, shares, grows):
        grounds = [p for p in kids[a:b] if p.kind == 'group'] if len(lows) > 1 else []
        rest = left - sum(grown.values())
        grown.update({p: grown[p] + rest / len(grounds) for p in grounds})
        frees.append(0.0 if grounds else rest)
    # What no row takes stays at both sides of them, and rows start below each other
    spare = min(frees) / 2
    for (a, b), (up, down, reach), (indent, _), (k, *_), grown in zip(part.rows, lows, part.sides, shares, grows):
        row = kids[a:b]
        tall = up + down + more * reach
        level = at + up + (tall - up - down) / 2 if axis is None or len(part.rows) > 1 else axis
        level = min(max(level, at + up), at + tall - down)
        here = x + indent + spare
        for i, p in enumerate(row):
            wide = p.size[0] + grown.get(p, 0.0)
            if p.kind == 'group':
                _place(p, sizes, here, at, wide, tall, level)
            elif p.kind == 'step' and sizes[p][4]:
                # A plot takes the height of what stands beside it, in proportions that suit one
                high = min(tall, max(p.size[1], p.size[1] - sizes[p][4] + 0.8 * wide))
                top = level - p.size[2] - (high - p.size[1]) / 2
                _place(p, sizes, here, min(max(top, at), at + tall - high), wide, high, level)
            elif p.kind == 'step':
                _place(p, sizes, here + p.spare / 2, level - p.size[2], wide - p.spare, p.size[1], level)
            else:
                _place(p, sizes, here, at, wide, tall, level)
            here += wide + (part.gaps[a + i] * k if i < len(row) - 1 else 0.0)
        at += tall + between


def flow(root, sizes, notes, ways, room, trimmed = False, least = 0.0):
    """Lay a schematic out in the (width, height) of `room`, either None for as much as it takes, all in type sizes.
    `sizes` holds each step's (width, height, arrow's place, whether it is a block that can grow, the height of a plot
    in it or 0) and each group's (width, height) of its name; `notes` the room that a label takes on the arrow between
    two parts; `ways` which groups run across the page, '' for the whole. Of the directions left open, it takes those
    at which the schematic is drawn largest, where a scale below `least` makes type too small, and a page that is
    `trimmed` ends up no wider than the schematic. Returns the scale, no more than 1, and the (width, height) it
    needs."""
    chains = [p for p in root.walk() if p.kind in ('chain', 'group') and any(q.kind == 'group' for q in p.parts)]
    best = None
    for default in itertools.product((True, False), *[(False, True)] * min(len(chains), 5)):
        for even in (True, False):
            _turned(root, ways, default)
            for p in root.walk():
                p.wide = None
            for shrink in (1.0, 0.92, 0.84, 0.76, 0.68, 0.6, 0.5, 0.4, 0.3):
                limit = math.inf if room[0] is None else room[0] / shrink
                w, h, _ = _measure(root, sizes, notes, limit, even)
                k = min(1.0, (room[0] or math.inf) / w, (room[1] or math.inf) / h)
                # As large as it gets, where breaking a chain is worth an eighth of that, and a page that may grow
                # stays nearer to a landscape one than to a strip, and then in the least height
                breaks = sum(len(p.rows) - 1 for p in root.walk())
                page = w * k if trimmed or not room[0] else room[0]
                shape = 1.0 if room[1] else min(1.0, 0.8 * page / (h * k)) * (1.0 if root.across else 0.9)
                shape *= min(1.0, k / least) if least else 1.0
                score = (round(k * 0.88 ** breaks * shape, 2), -round(h, 1) * (room[1] is None),
                         round(w * k / room[0], 1) if room[0] else 0.0, even)
                if best is None or score > best[0]:
                    best = score, default, even, limit, k
                # Rows that fit are as large as they get, while on a page that may grow fewer rows may suit it better
                if k >= shrink and (room[1] or not breaks):
                    break
    _, default, even, limit, k = best
    _turned(root, ways, default)
    for p in root.walk():
        p.wide = None
    w, h, _ = _measure(root, sizes, notes, limit, even)
    _place(root, sizes, 0.0, 0.0, max(w, (room[0] or 0.0) / k), max(h, (room[1] or 0.0) / k))
    return k, (w, h)


def meeting(s, t):
    """What holds both of two parts, as the nearest such part and the places in it of what holds each, or None where
    one holds the other."""
    mine = list(s.line())
    for v in t.line():
        if v in mine:
            if v in (s, t):
                return None
            own = lambda p: next(i for i, q in enumerate(v.parts) if any(q is u for u in p.line()))
            return v, own(s), own(t)
    return None


def _flip(points):
    return [(y, x) for x, y in points]


def _sides(part, down):
    """A part's (start, end, middle, low, high) along and across an arrow's way, down the page or along it."""
    x, y, w, h = part.box
    return (y, y + h, x + w / 2, x, x + w) if down else (x, x + w, part.level, y, y + h)


def between(parts, others, down, labeled = False, own = False):
    """The ways of arrows from each of `parts` to each of `others`, which lie after them along the page or, with
    `down`, below them, as lists of points: straight where the two stand level or a group's side is wide enough to
    meet, else with one turn in the gap, which all of them share. It leaves a label room on the run that each has to
    itself, which is the last one with `own`, and where several meet, their last run is long enough for the head."""
    ends, starts = [_sides(p, down) for p in parts], [_sides(p, down) for p in others]
    last, first = max(v[1] for v in ends), min(v[0] for v in starts)
    turn = last + (min(0.9, (first - last) / 2) if labeled and (own or len(starts) > 1) else max(
        (first - last) / 2 if len(ends) == 1 else first - last - 1.55, (first - last) * 0.3))
    out = {}
    for (i, (_, u, a, al, ah)), (j, (v, _, b, bl, bh)) in itertools.product(enumerate(ends), enumerate(starts)):
        if len(ends) == len(starts) == 1 and abs(a - b) > 0.02:
            if others[0].kind == 'group' and bl + 1.0 <= a <= bh - 1.0:
                b = a
            elif parts[0].kind == 'group' and al + 1.0 <= b <= ah - 1.0:
                a = b
        way = [(u, a), (v, b)] if abs(a - b) <= 0.02 else [(u, a), (turn, a), (turn, b), (v, b)]
        out[i, j] = _flip(way) if down else way
    return out


def returning(p, q, low, high, last = None, first = None):
    """The way of an arrow from the last part of one row, whose lowest part ends at `low`, to the first of the next,
    which starts at `high`: from below the one to above the other, or for branches, which stand over each other, down
    the page beside them, at `last` after the row and at `first` before the next."""
    (x, y, w, h), (u, v, s, _) = p.box, q.box
    a, b, middle = x + w / 2 if last is None else last, u + s / 2 if first is None else first, (low + high) / 2
    way = [(a, y + h)] if last is None else [(x + w, p.level), (a, p.level)]
    if first is not None:
        return way + [(a, middle), (b, middle), (b, q.level), (u, q.level)]
    if q.kind == 'group' and u + 1.0 <= a <= u + s - 1.0 or abs(a - b) <= 0.02:
        return way + [(a, v)]
    return way + [(a, middle), (b, middle), (b, v)]


def _hits(points, boxes):
    """How many boxes a way of straight runs along or down the page crosses."""
    n = 0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        for x, y, w, h in boxes:
            n += min(x0, x1) < x + w - 0.05 and max(x0, x1) > x + 0.05 and min(y0, y1) < y + h - 0.05 and max(
                y0, y1) > y + 0.05
    return n


def around(s, t, held, lane, root, shift = (0.0, 0.0)):
    """The way of an arrow from one part to another that does not follow it, on a `lane` of what holds both, `held`: at
    that height below a chain that runs across the page, or so far along at the right of one that runs down it. Each
    end leaves its part toward the lane, or sideways where something stands between, and out of its group where it has
    one, by what crosses the least."""
    down = not held.across
    at = lambda box: (box[1], box[0], box[3], box[2]) if down else box
    boxes = [(p, at(p.box)) for p in root.walk() if p.kind in ('step', 'group')]
    def leg(part, moved):
        x, y, w, h = at(part.box)
        others = [b for p, b in boxes if not any(p is q for q in part.line()) and not any(part is q for q in p.line())]
        level = y + h / 2 if down or part.level is None else part.level
        room = [b for b in others if b[1] < level < b[1] + b[3]]
        ways = [(0, [(x + w / 2 + moved, y + h), (x + w / 2 + moved, lane)])]
        edges = [p for p in itertools.takewhile(lambda p: p is not held, part.line()) if p is part or p.kind == 'group']
        for i, p in enumerate(edges[::-1]):
            u, _, s, _ = at(p.box)
            far = 2 * LANE if p is part else LANE
            right = min([b[0] for b in room if b[0] >= u + s - 0.05], default = u + s + far)
            left = max([b[0] + b[2] for b in room if b[0] + b[2] <= u + 0.05], default = u - far)
            ways += [(1 + i, [(side, level), (mid, level), (mid, lane)]) for side, mid in (
                (x + w, (u + s + right) / 2), (x, (u + left) / 2))]
        return min(ways, key = lambda v: (_hits(v[1], others), v[0], math.dist(v[1][0], v[1][-1])))[1]
    way = leg(s, shift[0]) + leg(t, shift[1])[::-1]
    return _flip(way) if down else way


def rounded(points, r = TURN):
    """Steps, as marks.route takes them, along straight runs whose turns are quarter circles of radius `r`, or less
    where a run is short."""
    points = [p for i, p in enumerate(points) if not i or math.dist(p, points[i - 1]) > 1e-6]
    steps = [points[0]]
    for (a, b), (x, y), (u, v) in zip(points, points[1:], points[2:]):
        n, m = math.hypot(x - a, y - b), math.hypot(u - x, v - y)
        k = min(r, n / 2, m / 2)
        p, q = (x - (x - a) / n * k, y - (y - b) / n * k), (x + (u - x) / m * k, y + (v - y) / m * k)
        mid = lambda s: tuple(w + 0.5523 * (e - w) for w, e in zip(s, (x, y)))
        steps += [p, (*mid(p), *mid(q), *q)]
    return steps + [points[-1]]


def joined(root, links, arrows = True):
    """A schematic's arrows: from each part to the next unless `arrows` is False, and along `links`, (from, to, label)
    each. A link between neighbors labels the arrow there, or takes its place where it names steps within them that lie
    open to each other, and one between branches side by side runs from the one to the other. Each is a dict of the two
    parts it joins (`of`), its `label`, the neighbors it runs between (`joint`), or the part that holds both (`held`)
    and its `lane` there, the shortest way first, and whether it leads `back`."""
    near, out, far = {}, [], []
    for s, t, label in links:
        held, i, j = meeting(s, t)
        if held.kind != 'branches' and j == i + 1 and held.parts[i].faces(s, True) and held.parts[j].faces(t, False):
            near.setdefault((held.parts[i], held.parts[j]), []).append((s, t, label))
        elif held.kind == 'branches' and abs(j - i) == 1:
            out.append(dict(of = (s, t), label = label, joint = (held.parts[min(i, j)], held.parts[max(i, j)]),
                            held = held, lane = None, back = False))
        else:
            far.append((abs(j - i), dict(of = (s, t), label = label, joint = None, held = held, back = j < i)))
    for chain in root.walk():
        for a, b in zip(chain.parts, chain.parts[1:]) if chain.kind in ('chain', 'group') else ():
            usual = dict.fromkeys(itertools.product(a.ends(True), b.ends(False)), '') if arrows else {}
            named = {(s, t): label for s, t, label in near.get((a, b), ())}
            pairs = named if [k for k in named if k not in usual] else {**usual, **named}
            out += [dict(of = k, label = v, joint = (a, b), held = chain, lane = None, back = False)
                    for k, v in pairs.items()]
    counts = {}
    for _, v in sorted(far, key = lambda v: v[0]):
        v['lane'] = counts[v['held']] = counts.get(v['held'], -1) + 1
        out.append(v)
    return out


def ways(links, root, labels):
    """Each arrow of a schematic that flow() has placed, with its way and where its label goes, as ((x, y), ha, va, and
    whether another arrow crosses it there). `labels` holds the (width, height) of those on lanes, by the arrow's id."""
    joints, out = {}, []
    for v in links:
        if v['joint'] and v['held'].kind == 'branches':
            ordered = v['of'] if v['joint'][0] in v['of'][0].line() else v['of'][::-1]
            down = v['held'].across
            way = between(ordered[:1], ordered[1:], down, bool(v['label']), True)[0, 0]
            (x0, y0), (x1, y1) = way[-2:]
            out.append((v, way if ordered == v['of'] else way[::-1], (
                (x1 + 0.5, (y0 + y1) / 2), 'left', 'center', False) if down else (
                ((x0 + x1) / 2, y1 - 0.4), 'center', 'bottom', False)))
        elif v['joint']:
            joints.setdefault(v['joint'], []).append(v)
    for (a, b), found in joints.items():
        chain = found[0]['held']
        i = chain.parts.index(a)
        ends, starts = (list(dict.fromkeys(v['of'][k] for v in found)) for k in (0, 1))
        row = next(r for r in chain.rows if r[0] <= i < r[1])
        if chain.across and i == row[1] - 1:
            low = max(p.box[1] + p.box[3] for p in chain.parts[row[0]:row[1]])
            high = min(p.box[1] for p in chain.parts[row[1]:next(r[1] for r in chain.rows if r[0] == row[1])])
            (_, beyond), (indent, _) = (chain.sides[chain.rows.index(row) + k] for k in (0, 1))
            last = a.box[0] + a.box[2] + beyond - 0.4 * INDENT if beyond else None
            first = b.box[0] - indent + 0.4 * INDENT if indent else None
            for v in found:
                way = returning(*v['of'], low, high, last, first)
                # Over the run beside a branch, which is its own, else at the right of the first down the page
                (x0, y0), (x1, y1) = way[-2:] if indent else way[:2]
                out.append((v, way, (((x0 + x1) / 2, y1 - 0.4), 'center', 'bottom', False) if indent or beyond else (
                    (x0 + 0.5, (y0 + (low + high) / 2) / 2), 'left', 'center', False)))
            continue
        found_ways = between(ends, starts, not chain.across, any(v['label'] for v in found))
        for v in found:
            way = found_ways[ends.index(v['of'][0]), starts.index(v['of'][1])]
            # Over the run that the arrow has to itself: its last where several part, else its first
            (x0, y0), (x1, y1) = way[-2:] if len(starts) > 1 else way[:2]
            out.append((v, way, (((x0 + x1) / 2, y1 - 0.4), 'center', 'bottom', False) if chain.across else (
                (x1 + 0.5, (y0 + y1) / 2), 'left', 'center', False)))
    far, routes = [v for v in links if v['lane'] is not None], []
    for v in far:
        held = v['held']
        side = 1 if held.across else 0
        edge = max(p.box[side] + p.box[side + 2] for p in held.parts)
        lane = edge + LANE * 0.95 + sum(u[2 - side] for u in held.lanes[:v['lane']])
        # Ends that share a part's side stand apart, as far as it is long
        shift = []
        for p in v['of']:
            mates = [(id(u), k) for u in far if u['held'].across == held.across for k in (0, 1) if u['of'][k] is p]
            shift.append((mates.index((id(v), v['of'].index(p))) - (len(mates) - 1) / 2) * min(
                1.2, (p.box[3 - side] - 0.7) / max(len(mates) - 1, 1)))
        routes.append((v, side, lane, around(*v['of'], held, lane, root, shift)))
    runs = [r for _, _, _, way in routes for r in zip(way, way[1:])]
    for v, side, lane, way in routes:
        run = max(zip(way, way[1:]), key = lambda r: math.dist(*r) * (abs(r[0][side] - lane) + abs(
            r[1][side] - lane) < 1e-6))
        low, high = sorted(p[1 - side] for p in run)
        mid, size = (low + high) / 2, labels[id(v)]
        # A label stands by the middle of its lane, or as near to it as it clears the arrows that cross there
        foot = lane + 0.45 + size[side]
        cuts = sorted([low, high] + [r[0][1 - side] for r in runs if abs(r[0][1 - side] - r[1][1 - side]) < 1e-6 and
                                     min(p[side] for p in r) < foot and max(p[side] for p in r) > lane + 0.45 and
                                     low < r[0][1 - side] < high])
        half = size[1 - side] / 2 + 0.35
        free = [min(max(mid, a + half), b - half) for a, b in zip(cuts, cuts[1:]) if b - a >= 2 * half]
        mid = min(free, key = lambda u: abs(u - mid), default = mid)
        out.append((v, way, ((mid, lane + 0.45), 'center', 'top', not free) if side else (
            (lane + 0.5, mid), 'left', 'center', not free)))
    return out
