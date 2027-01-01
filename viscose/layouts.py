"""Where the parts of a diagram go: the circles of a Venn diagram, the nodes of a network, and what stands in a row,
such as the drawings over a protein's sites."""
import bisect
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
            p = vectors[:, ::-1][:, :2] * np.sqrt(np.maximum(values[::-1][:2], 0.0))
            p = np.column_stack([p, np.zeros((m, 2 - p.shape[1]))])
            # The side an axis points to is free, so its largest place is set to lie at its high end
            p *= np.where(p[np.abs(p).argmax(0), [0, 1]] < 0, -1.0, 1.0)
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
            _, axes = np.linalg.eigh(p.T @ p)
            p = p @ axes[:, ::-1]
            p *= np.where(p[np.abs(p).argmax(0), [0, 1]] < 0, -1.0, 1.0)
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
