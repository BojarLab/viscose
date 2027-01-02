"""Finished figures whose data change: Figure.with_data, what edit and drag note for it, and vc.compare."""
import difflib
import importlib
import inspect
import itertools
import math
import numbers
import re
import warnings
import zlib
from collections import Counter
from pathlib import Path
import numpy as np
from . import marks, text
from .axes import (Axes, _days, _floats, _kept, _keyset, _levels, _listed, _numeric, _overlaps, _plain, _tally,
                   _worded)
from .figure import (Element, Figure, _asked, _brought, _css, _is_picture, _lettered, _named_columns, _rebind,
                     _source_in, clustermap, compose, facet, network, open as _open, upset)
from .palettes import _light

# A number that stands by itself in a text, as in 'n = 20' and 'q < 0.05', and no part of a name, as in 'IL6' or 'log2'
NUMBER = re.compile(r'(?<![\w.^])[-+−]?\d(?:[\d,.]*\d)?(?:e[-+−]?\d+)?\s?%?(?![\w^])', re.I)
# The key by which a note names a bracket, with the letter of its panel where it has one
KEYED = re.compile(r"(brackets = \{\()('\w+', )?(?=[^,]+, [^,]+\))")
# What a text beside a group says of a test: stars, ns, or the letters that groups of one kind share
TESTED = re.compile(r'[*†‡]+|[nN]\.?\s?[sS]\.?|[a-f]{1,3}')
# Where a plot method takes the data that it draws
TABLED = ('data', 'sets', 'graph', 'sites', 'image')
# The files that hold a picture, which viscose did not draw unless they carry its source
PICTURED = ('.tif', '.tiff', '.png', '.jpg', '.jpeg', '.svg', '.bmp', '.gif', '.webp')
# What a call may take as a column's name or as one value per point, which a new table cannot give where it is values
VALUED = ('x', 'y', 'hue', 'style', 'size', 'names', 'c', 's', 'xerr', 'yerr', 'annot', 'boxed', 'number', 'width',
          'height', 'bottom', 'left', 'y1', 'y2')
# What lies where it was put by hand, which follows the data
PLACED = ('annotate', 'text', 'bracket', 'arrow', 'set_xticks', 'set_yticks')
# What an artist holds of the data, apart from how it looks
HELD = ('x', 'y', 'h', 'b', 'y1', 'y2', 'x0', 'x1', 'y0', 'values', 'est', 'lo', 'hi', 'groups', 'names', 'm', 'rows',
        'within', 'c', 'columns', 'counts', 'net', 'track', 'ic', 'dc', 'pic')
# The settings that an axes shows, of which vc.compare tells by what they make of it
SHOWN = ('set', 'set_title', 'set_xlabel', 'set_ylabel', 'set_xlim', 'set_ylim', 'set_xscale', 'set_yscale',
         'set_xticks', 'set_yticks')
# The arguments that place a mark or hold its data, of which vc.compare tells by what the mark shows
PLACING = ('self', *TABLED, 'stats', 'shapes', 'xy', 'x0', 'x1', 'y0', 'y1', 'names', 'label', 'xticklabels',
           'yticklabels', 'icoord', 'dcoord')
# What places an annotation beside its point
BESIDE = ('offset', 'ha', 'va', 'spread', 'pin')
# What draws marks of data, rather than a line or a band at a place of its own
DRAWN = ('plot', 'step', 'scatter', 'bar', 'barh', 'stacked_bar', 'hist', 'fill_between', 'fill', 'kdeplot', 'ecdfplot',
         'regplot', 'contour', 'errorbar', 'boxplot', 'stripplot', 'violinplot', 'barplot', 'pointplot', 'lineplot',
         'stem', 'hlines', 'vlines', 'heatmap', 'ridgeline', 'dendrogram', 'venn', 'protein', 'network', 'picture')
# What an edit calls the text that it writes
WORDED = ('text', 'label', 'title', 'subtitle')
# What an edit or a note calls a thing
NAMED = {'note': 'an annotation', 'marks': 'marks', 'step': 'a step', 'text': "the page's text",
         'axes': 'a plot', 'figure': 'the page'}
CALLED = {'text': 'the text', 'annotate': 'the annotation', 'arrow': 'the arrow'}
MAKERS = {'facet': facet, 'upset': upset, 'network': network}


def _given(call):
    """The arguments of a call in a figure's log, by name."""
    ax, name, args, kwargs = call
    return inspect.signature(getattr(Axes, name)).bind_partial(ax, *args, **kwargs).arguments


def _mark(said):
    """A short mark of a text, by which a file knows it again without holding it, as what was edited may be a name that
    was to go; with its numbers left out, the text of another set of data has the same."""
    return ['%08x' % zlib.crc32(v.encode()) for v in (said, NUMBER.sub('#', said))]


def _addresses(fig):
    """For each call in a figure's log, by what the same call is known in the figure drawn again: its axes, its method,
    its texts' marks, exact and without their numbers, its place among the calls of each of the three, and how many its
    axes have of the method."""
    at, seen, found = {id(ax): i for i, ax in enumerate(fig.axes)}, Counter(), []
    for call in fig._calls:
        given = _given(call)
        ends = [repr(given.get(k)) for k in ('x0', 'x1')] if call[1] == 'bracket' else []
        said = [given[k] for k in ('label', 's', 'text', 'axis', 'x', 'y', 'hue') if isinstance(given.get(k), str)]
        exact, loose = _mark(' '.join(ends + said))
        # A bracket is known by its ends, as its text is what new data change
        loose = _mark(' '.join(ends))[1] if ends else loose
        where = (at[id(call[0])], call[1])
        keys = (where, (*where, exact), (*where, 'loose', loose))
        found.append([*where, exact, loose, *(seen[k] for k in keys[::-1]), bool(ends + said)])
        seen.update(keys)
    return [[*v, seen[tuple(v[:2])]] for v in found]


def _spot(address, axes, known):
    """The place in a figure's log of the call at `address`, on the axes `axes`, among the addresses `known` of its
    calls, and whether its texts are the same; None for neither. A call without a text of its own is known by its place
    among those of its method where there are as many, and one that says something only by what it says."""
    _, method, exact, loose, nth_loose, nth_exact, nth, said, n = address
    mates = [k for k, v in enumerate(known) if v[0] == axes and v[1] == method]
    for part, place in (((2, nth_exact), (3, nth_loose)) if said else ()):
        hits = [k for k in mates if known[k][part] == address[part]]
        if len(hits) > place:
            return hits[place], part == 2
    if len(mates) == n and method not in ('annotate', 'text', 'bracket'):
        return mates[nth], False
    return None, False


def _names(fig, e_kind, axes, call):
    """What the parts of a figure are called of which an edit names one: the groups of a plot call, the series of a
    legend, or the labels of an axis."""
    ax = fig.axes[axes]
    if e_kind == 'marks':
        return list(fig._shaded(call))
    if e_kind in ('legend', 'label'):
        return [item[0] for a in (ax, *(ax._served if e_kind == 'legend' else ())) for item in a.legend_items]
    if e_kind == 'step':
        return [p.name for a in ax.artists if a['kind'] == 'steps' and a.get('call') == call for p in (
            *a['flow']['steps'], *a['flow']['groups'])]
    axis = e_kind[0]
    fig.layout()
    return [*(getattr(ax, f'_{axis}tl') or ()), *ax._cats[axis], *ax._full[axis][1]]


def _thing(call, key):
    """What an edit's address and key tell one thing by, whatever else has come or gone around it."""
    return call and (*call[:3], call[5]), key and (key[0], *key[2:3])


def seated(edits, seats):
    """Edits by hand of a figure's plots, for a figure where `seats` gives the place of each axes, or of an axes and a
    kind of thing, without those of axes that are not there."""
    def at(address, i):
        # An entry of a legend that stands for several axes names a call on any of them
        return address and [seats.get(address[0], i), *address[1:]]
    return [{**e, 'axes': i, 'call': at(e['call'], i), 'after': [at(e['after'][0], i), e['after'][1]]} for e in edits if
            (i := seats.get((e['axes'], e['kind']), seats.get(e['axes']))) is not None]


def noted(fig, element, changes, placed = False, now = None):
    """The edits by hand that a figure holds (Figure._edits) after one more, of `element` by `changes`, which made the
    figure `now`. Each is noted as what was asked and of what, rather than how the figure came out, so that the figure
    drawn again from other data can take it over. The palette and the medium are the figure's own, which it keeps.
    Changes to one thing in a row are one edit. A text that gave way to another, or went with its thing, was to go, so
    each text has one edit, and what was noted of the thing since goes by its new text, or goes with it."""
    if element.kind == 'text' and (own := next(_brought(fig._made, fig._texts, element.key), None)):
        # A text that a panel brought to a composed page is the panel's too, which can be drawn again by itself
        stubs = [f._panel_figures()[own[0]] for f in (fig, now)]
        now._made[3][own[0]]['edits'] = noted(stubs[0], Element('text', key = own[2]), changes, placed, stubs[1])
    e, edits = element, list(fig._edits)
    rest, series = {}, e.call is not None and e.kind in ('legend', 'label', 'marks')
    if e.kind in ('suptitle', 'subtitle'):
        # The page's title is the same by a click on it and by the page's own settings
        e, changes = Element('figure'), {'title' if e.kind == 'suptitle' else 'subtitle': changes['text']}
    elif series and ('label' if e.kind == 'marks' else 'text') in changes:
        # So is the name of a series, by its marks, its entry in the legend, and the label beside them
        said = changes['label' if e.kind == 'marks' else 'text']
        rest = {k: v for k, v in changes.items() if k not in ('label', 'text')}
        whole = e.kind == 'marks' or _given(fig._calls[e.call]).get('label') == e.key
        # The entry can be one of a legend that stands for several axes, and the marks on another of them
        e, changes = (Element('marks', fig.axes.index(fig._calls[e.call][0]), e.call), {'label': said}) if whole else (
            Element('legend', e.axes, e.call, e.key), {'text': said})
    if rest:
        edits = noted(fig, element, rest)
    changes = {k: v for k, v in changes.items() if e.kind != 'figure' or k not in ('palette', 'medium')}
    if not changes:
        return edits
    key = None if e.key is None else _mark(str(e.key) if e.kind != 'text' else fig._texts[e.key]['s'])
    if e.kind == 'text':
        # Among the page's texts, where several can say the same
        key = [*key, sum(_mark(t['s'])[0] == key[0] for t in fig._texts[:e.key]), e.key, len(fig._texts)]
    worded, hidden = [v for k, v in changes.items() if k in WORDED], changes.get('shown') is False
    # How each call is known before and after, and the thing itself, where its text is what it is known by
    calls = [_addresses(f) if e.call is not None or worded else [] for f in (fig, now or fig)]
    call = None if e.call is None else calls[0][e.call]
    after = [call, key]
    if worded and not hidden:
        after = [None if e.call is None else calls[1][e.call], key and [*_mark(str(worded[0] or '')), *key[2:]]]
    edit = dict(kind = e.kind, axes = e.axes, call = call, key = key, part = None if e.part is None else list(e.part),
                placed = placed)
    def mine(v):
        return all(v[k] == edit[k] for k in ('kind', 'axes', 'part', 'placed')) and _thing(*v['after']) == _thing(
            call, key)
    at = next((k for k, v in enumerate(edits) if (worded or hidden) and mine(v) and {*v['to']} & {*WORDED}),
              len(edits) - 1 if edits and mine(edits[-1]) else None)
    if at is None:
        if e.kind == 'title':
            # By which the panels of a facet are known, whatever is written over them
            edit['was'] = _mark(str(fig.axes[e.axes]._title_raw or ''))[0]
        return [*edits, {**edit, 'to': changes, 'after': after}]
    to = {'shown': False} if hidden else {**edits[at]['to'], **changes}
    edits[at] = {**edits[at], 'to': to, 'after': after}
    known = {_thing(u, None)[0]: v for u, v in zip(*calls)} if len(calls[0]) == len(calls[1]) else {}
    # By which name other edits know the thing, and which of them do
    names = key, after[1], ('legend', 'label') if series else (e.kind, )
    if e.kind == 'marks' and worded:
        names = *(_mark(str(_given(f._calls[e.call]).get('label'))) for f in (fig, now or fig)), names[2]
    for k, v in list(enumerate(edits))[:at:-1]:
        places = []
        for address, name in ((v['call'], v['key']), v['after']):
            own = names[0] and v['axes'] == e.axes and v['kind'] in names[2] and _thing(None, name) == _thing(
                None, names[0])
            places.append([known.get(_thing(address, None)[0], address), names[1] if own else name])
        if hidden and (own or call is not None and _thing(address, None) == _thing(call, None)):
            del edits[k]
        elif not hidden:
            edits[k] = {**v, 'call': places[0][0], 'key': places[0][1], 'after': places[1]}
    return edits


def _edited(fig, was, across, notes, quiet = False):
    """A figure drawn again, with the edits by hand that the figure `was` holds made to it, each to the same thing, and
    a note for each whose thing it lacks, unless `quiet`. `across` gives each axes' place among the new figure's."""
    whole = [range(len(f._calls)) for f in (was, fig)]
    # A name or a title by hand says what it says of the old data, where the new are others
    moved = {} if quiet else {i: not _alike(_drawn(was.axes[i], whole[0]), _drawn(fig.axes[j], whole[1])) for i, j in
                              across.items()}
    for edit in was._edits:
        kind, to = edit['kind'], dict(edit['to'])
        i, where = edit['axes'], _where(was, edit['axes'])
        j, call, sure, key = None if i is None else across.get((i, kind), across.get(i)), None, True, None
        if i is not None and j is None:
            continue
        said = next((v for k, v in to.items() if k in WORDED and v), None)
        # What it was made to, by the name that has now, where it still has one
        about = said
        if edit['call'] is not None and not said:
            now = _spot(edit['call'], edit['call'][0], _addresses(was))[0]
            about = None if now is None else next((v for k, v in _given(was._calls[now]).items() if k in (
                's', 'label') and v), None)
        lost = (f'{where}an edit by hand of ' + NAMED.get(kind, 'a label') + (f' ({about!r})' if about else '') +
                ' was left out, as the figure drawn again has no such thing')
        if edit['call'] is not None:
            known = _addresses(fig)
            call, sure = _spot(edit['call'], across.get((edit['call'][0], kind), across.get(edit['call'][0], j)), known)
            if call is not None and 'label' in to and edit['call'][7] and known[call][3] != edit['call'][3]:
                # A new name is for the series that had the old, not for whichever stands in its place
                call = None
            if call is None:
                # What was hidden and is not there needs no word
                notes += [] if quiet or to == {'shown': False} else [lost]
                continue
        if kind == 'text':
            exact, loose, nth, at, n = edit['key']
            texts = [_mark(t['s']) for t in fig._texts]
            hits = [k for k, v in enumerate(texts) if v[0] == exact][nth:] or [k for k, v in enumerate(texts) if
                                                                               v[1] == loose]
            key = hits[0] if hits else at if len(texts) == n else None
            sure = bool(hits) and texts[hits[0]][0] == exact
        elif edit['key'] is not None:
            marks_of = [(k, _mark(str(k))) for k in _names(fig, kind, j, call)]
            key = next((k for k, v in marks_of if v[0] == edit['key'][0]), None)
            # A series named with a count, as in 'up (67)', is the same with another
            loose = [k for k, v in marks_of if v[1] == edit['key'][1]] if kind in ('legend', 'label') else []
            if key is None and len({*loose}) == 1:
                key, sure = loose[0], False
        if edit['key'] is not None and key is None:
            notes += [] if quiet else [lost]
            continue
        element = Element(kind, j, call, key, part = None if edit['part'] is None else tuple(edit['part']))
        if said and not sure and call is not None and fig._calls[call][1] == 'bracket':
            # Its text was about the old data, and the code that drew the figure again knows the new
            notes.append(f'{where}the bracket that {said!r} was written on by hand has the text of the new data')
            to.pop('text')
        elif said and NUMBER.search(said) and (not sure or edit['call'] is edit['key'] is None and (
                any(moved.values()) if i is None else moved.get(i))):
            notes.append(f'{where}{said!r} was written by hand for the old data')
        highlit = to.get('highlight') or (list(element.part or ()) if to.get('highlit') else [])
        if j is not None and highlit:
            held = _known(fig.axes[j] if call is None else fig._calls[call][0])
            if gone := [k for k in highlit if str(k) not in held]:
                notes.append(f'{where}the highlight no longer names {_listed(map(repr, gone))}, which the new data do '
                             'not have')
                to = {k: v for k, v in to.items() if k != 'highlit'}
                if 'highlight' in to:
                    to['highlight'] = [k for k in highlit if k not in gone] or None
        if not to:
            continue
        if edit['placed'] and 'size' in to:
            # A drawing dragged from among others kept the size they had, and takes the one they have now
            fig.layout()
            ax = fig.axes[j]
            a = next((a for a in ax.artists if a['kind'] == 'text' and a.get('call') == call), {})
            grown = ax._place_glyphs().get(id(a), (0, 0, 0, 0.0))[3] / text.GLYPH_SYMBOL / to['size']
            if grown and not 0.9 < grown < 1.1:
                to.update(size = to['size'] * grown, offset = tuple(v * grown for v in to['offset']))
        try:
            fig = fig._put(element, **to) if edit['placed'] else fig.edit(element, **to)
        except ValueError as err:
            notes.append(f'{where}an edit by hand of {NAMED.get(kind, "a label")} was left out: {err}')
    return fig


def _known(ax):
    """Every name by which a highlight can find something on an axes: of points, groups, categories, a heatmap's rows
    and columns, and series."""
    found = {str(k) for cats in ax._cats.values() for k in cats} | {str(item[0]) for item in ax.legend_items}
    for a in ax.artists:
        found.update(str(k) for own in ax._own(a) or () for k in own)
        found.update(str(k) for what in ('rows', 'columns') for k in a.get(what) or () if a['kind'] == 'heat')
    return found


def _reseated(texts, old, new, seats):
    """The page's own texts of figure `old` for `new`, where `seats` gives the place of each of its axes, without the
    headings of panels none of whose axes are there."""
    at = {id(ax): i for i, ax in enumerate(old.axes)}
    out = [{**t, **({'panel': [new.axes[seats[i]] for a in t['panel'] if (i := at[id(a)]) in seats]} if 'panel' in t
                    else {})} for t in texts]
    return [t for t in out if t.get('panel', True)]


def _onto(call, seats):
    """A plot call on the axes that `seats` holds by the id of its own, with those a legend stands for among them, or
    None where none is left of them."""
    ax, name, args, kwargs = call
    of = [seats[id(v)] for v in kwargs.get('of') or () if id(v) in seats]
    host = seats.get(id(ax), of[0] if of else None)
    return host and (host, name, args, {**kwargs, **({'of': of} if of else {})})


def _letters(fig):
    """The axes of each panel of a figure, by its letter: as drawn on the page, else in reading order."""
    at = {id(ax): i for i, ax in enumerate(fig.axes)}
    found = {t['s']: [at[id(a)] for a in t['panel']] for t in fig._texts if t.get('lead') and t['s']}
    if fig._made and fig._made[0] == 'compose':
        if found:
            return found
        ends = list(itertools.accumulate([0] + [p['axes'] for p in fig._made[3]]))
        return {_lettered(k): list(range(*v)) for k, v in enumerate(zip(ends, ends[1:]))}
    if fig._made or fig._maker or len(fig.axes) == 1:
        return {}
    if found:
        return {k: own + [i for i, ax in enumerate(fig.axes) if ax._inset and at[id(ax._inset[0])] in own]
                for k, own in found.items()}
    grid = sorted((i for i, ax in enumerate(fig.axes) if not ax._inset), key = lambda i: (
        fig.axes[i]._fixed is not None, fig.axes[i]._cell or (0, 0)))
    return {_lettered(k): [i, *(j for j, ax in enumerate(fig.axes) if ax._inset and ax._inset[0] is fig.axes[i])]
            for k, i in enumerate(grid)}


def _where(fig, i):
    """How a note says on which of several panels something is: 'panel b: ', or by the title of one of a facet's."""
    if i is None:
        return ''
    if fig._maker and len(fig.axes) > 1 and fig.axes[i]._title_raw:
        return f'panel {_plain(fig.axes[i]._title_raw)!r}: '
    return next((f'panel {k}: ' for k, own in _letters(fig).items() if i in own), '')


def _across(was, now):
    """The place of each axes of a figure among those of the figure drawn again: by its title, where each has one of its
    own, as a facet's panels do, which may be others now, else by order, and where there are more or fewer, by what each
    draws."""
    titles = [[ax._title_raw for ax in fig.axes] for fig in (was, now)]
    if was._maker and now._maker:
        # By the titles that the data gave, where others were written since, by hand or by a call
        given = [[v and _mark(str(v))[0] for v in own] for own in titles]
        for fig, own in zip((was, now), given):
            n, hand = fig._maker[2], {e['axes']: e['was'] for e in fig._edits if e['kind'] == 'title'}
            first = {id(c[0]): str(_given(c)['s']) for c in fig._calls[:n] if c[1] == 'set_title'}
            later = {id(c[0]) for c in fig._calls[n:] if c[1] == 'set_title' or c[1] == 'set' and 'title' in c[3]}
            for i, ax in enumerate(fig.axes):
                # An edit changes the last call that set the title, and the first is the data's where there are more
                own[i] = _mark(first[id(ax)])[0] if id(ax) in later and first.get(id(ax)) else hand.get(i, own[i])
        if all(all(v) and len({*v}) == len(v) for v in given):
            return {i: given[1].index(v) for i, v in enumerate(given[0]) if v in given[1]}
    if len(titles[0]) == len(titles[1]):
        return {i: i for i in range(len(titles[0]))}
    drawn = [[(t, ax.ylabel, tuple(c[1] for c in f._calls if c[0] is ax and c[1] in DRAWN)) for t, ax in zip(
        v, f.axes)] for v, f in zip(titles, (was, now))]
    return {m.a + k: m.b + k for m in difflib.SequenceMatcher(None, *drawn, False).get_matching_blocks() for k in
            range(m.size)}


def _alike(u, v):
    """Whether two arguments, or what two marks were drawn from, hold the same, missing values included."""
    if hasattr(u, 'equals') and hasattr(v, 'equals'):
        return bool(u.equals(v))
    if _is_picture(u) and _is_picture(v):
        return u is v or (u.svg, u.crop, u.levels) == (v.svg, v.crop, v.levels) and (
            u.svg is not None or u.key == v.key)
    if isinstance(u, np.ndarray) or isinstance(v, np.ndarray):
        u, v = np.asarray(u), np.asarray(v)
        if u.shape != v.shape or u.dtype.kind in 'biuf' and v.dtype.kind in 'biuf':
            return u.shape == v.shape and bool(np.array_equal(u, v, equal_nan = True))
        return all(map(_alike, u.ravel().tolist(), v.ravel().tolist()))
    if isinstance(u, (list, tuple)) and isinstance(v, (list, tuple)):
        return len(u) == len(v) and all(map(_alike, u, v))
    if isinstance(u, dict) and isinstance(v, dict):
        return list(u) == list(v) and all(_alike(u[k], v[k]) for k in u)
    try:
        return u is v or bool(u == v) or bool(u != u and v != v)
    except (TypeError, ValueError):
        return False


def _same(a, b):
    """Whether two calls drew from one table, of which each may hold only the columns it names, or from one picture, of
    which each may show a part."""
    if _is_picture(a) and _is_picture(b):
        return a is b or a.sha256 is not None and (a.sha256, a.page) == (b.sha256, b.page)
    if hasattr(a, 'columns') and hasattr(b, 'columns'):
        return len(a) == len(b) and a.index.equals(b.index) and all(a[k].equals(b[k]) for k in a.columns if k in
                                                                    b.columns)
    return type(a) is type(b) and _alike(a, b)


def _drawn(ax, calls):
    """What the marks that some calls drew on an axes hold of the data, apart from where a network's drawing put it."""
    known = ('names', 'pairs', 'labels', 'notes', 'area', 'thick', 'directed')
    return [{k: {u: a[k][u] for u in known} if k == 'net' else a[k] for k in HELD if k in a} for a in ax.artists if
            a.get('call') in calls]


def _span(ends):
    """Two ends of a range in words, an open one left out."""
    return ' to '.join('…' if v is None else f'{v:.4g}' for v in ends[:2])


def _shared(t, u):
    """Whether two entries of _tables are one table, of which a facet's panels may hold some rows each."""
    a, b = t['table'], u['table']
    if not (t.get('parted') or u.get('parted')) or not (hasattr(a, 'columns') and hasattr(b, 'columns')):
        return a is not None and b is not None and _same(a, b)
    part, whole = (a, b) if t.get('parted') else (b, a)
    both = [k for k in part.columns if k in whole.columns]
    return bool(both) and part.index.is_unique and whole.index.is_unique and bool(part.index.isin(whole.index).all(
        )) and part[both].equals(whole.loc[part.index, both])


def _tables(fig, within = None):
    """What a figure draws from, in the order in which it does, each as a dict: the `table`, None for that of a figure
    made in one call, other than a facet's, which is `parted` into its panels' rows; the `columns` that the calls name;
    the `uses`, as the place of each call in the log and the parameter that took it; and the `axes` drawn. `within`
    keeps to some of the axes. A picture is such a table only where there is no other, as a plot beside it takes it."""
    found, at = [], {id(ax): i for i, ax in enumerate(fig.axes)}
    if fig._made and fig._made[0] == 'compose':
        start = 0
        for p, stub in zip(fig._made[3], fig._panel_figures()):
            own = [{**t, 'axes': [start + i for i in t['axes']], 'uses': []} for t in _tables(stub)]
            start += p['axes']
            for t in own:
                mate = next((v for v in found if _shared(v, t)), None)
                if mate is None:
                    found.append(t)
                else:
                    if mate.get('parted') and not t.get('parted'):
                        mate.update(table = t['table'], parted = False)
                    mate['columns'] = [*dict.fromkeys(mate['columns'] + t['columns'])]
                    mate['axes'] += t['axes']
        return [t for t in found if not _is_picture(t['table'])] or found
    if fig._made or fig._maker:
        whole, columns = None, []
        if fig._maker and fig._maker[0] == 'facet':
            rows = [next((v for v in _given(call).values() if hasattr(v, 'columns')), None) for call in fig._calls[
                :fig._maker[2]] if call[1] in DRAWN]
            if rows and all(v is not None for v in rows):
                whole = importlib.import_module('pandas').concat({id(v): v for v in rows}.values())
                # As each panel can draw its rows by several calls
                whole = whole[~whole.index.duplicated()]
                columns = [v for v in fig._maker[1].values() if isinstance(v, str) and v in whole.columns]
        return [dict(table = whole, columns = columns, uses = [], axes = list(range(len(fig.axes))), parted = True)]
    for i, call in enumerate(fig._calls):
        if within is not None and at[id(call[0])] not in within:
            continue
        given = _given(call)
        # A stacked bar chart takes its table as x
        what = next((k for k in TABLED if given.get(k) is not None), None)
        what = 'x' if what is None and hasattr(given.get('x'), 'columns') else what
        if what is None or call[1] not in DRAWN:
            continue
        table, columns = given[what], _named_columns(call[1], call[2], call[3])[1]
        if isinstance(table, dict) and not columns and any(isinstance(given.get(k), str) for k in 'xy'):
            columns = [v for k in VALUED if isinstance(v := given.get(k), str) and v in table]
        mate = next((v for v in found if _same(v['table'], table)), None)
        if mate is None:
            found.append(dict(table = table, columns = list(columns), uses = [(i, what)], axes = [at[id(call[0])]]))
            continue
        if hasattr(table, 'columns'):
            # All columns that calls hold of it, as each call read from a file holds its own
            new = [k for k in table.columns if k not in mate['table'].columns]
            mate['table'] = mate['table'].assign(**{k: table[k] for k in new}) if new else mate['table']
        mate['columns'] = [*dict.fromkeys(mate['columns'] + list(columns))]
        mate['uses'].append((i, what))
        mate['axes'].append(at[id(call[0])])
    return [t for t in found if not _is_picture(t['table'])] or found


def _words(table, columns = ()):
    """Every name that a table holds: the text in its columns, or in `columns` alone, and where none is named, those of
    its columns and rows, or of the groups, sets, or nodes of anything else."""
    if isinstance(table, dict) and 'nodes' in table and 'edges' in table:
        return {str(k) for k in table['nodes']} | {str(k) for v in table['edges'] for k in v[:2]}
    if not hasattr(table, 'columns') and not isinstance(table, dict):
        return set()
    found = set() if columns else {str(k) for k in [*table, *(getattr(table, 'index', None) if hasattr(
        table, 'columns') else ())]}
    for k in columns or ():
        values = np.asarray(table[k], dtype = object).ravel()
        # A number names a group where few of them come again and again
        if not _numeric(table[k]) or len(set(values.tolist())) <= 50:
            found.update(map(str, values.tolist()))
    if isinstance(table, dict) and not columns:
        found.update(str(k) for v in table.values() if isinstance(v, dict) for k in v)
    return found


def _groupings(table, given, method):
    """The groups that the columns of a table make in a call of `method`, in order, by the argument that orders them,
    with the argument that names the column and whether they are numbers or dates, which order themselves."""
    takes = inspect.signature(getattr(Axes, method)).parameters
    columns = {'hue_order': 'hue', 'col_order': 'col', 'row_order': 'row'}
    sides = [k for k in 'xy' if isinstance(given.get(k), str)]
    if 'order' in takes and sides:
        named = [k for k in sides if not _numeric(table[given[k]]) and _days(table[given[k]]) is None]
        columns['order'] = named[0] if named else None if method in ('lineplot', 'bar', 'barh') or len(sides) < 2 else (
            'y' if given.get('orient') == 'h' else 'x')
    found = {}
    for order, what in columns.items():
        if what is None or not isinstance(given.get(what), str) or order == 'hue_order' and 'hue_order' not in takes:
            continue
        values = table[given[what]]
        levels, own = _levels(values, None)[1], _numeric(values) or _days(values) is not None
        # Numbers along a scale of colors make no groups, and bars stand in the order of their table
        if not (what == 'hue' and own and 'cmap' in takes and len(levels) > 8) and not (
                order == 'order' and method in ('bar', 'barh') and len(levels) == len(values)):
            found[order] = (what, levels, own)
    return found


def _fitted(given, was, now, words, shade, notes, where):
    """What the arguments of a call that name groups or points become for other data, those alone that change: groups
    keep their order, with new ones after them, and what the data no longer have leaves. `was` and `now` are the
    groupings by the old and the new data, `words` every name in either, and `shade` gives a new group a color."""
    out = {}
    def gone(k):
        parts = re.split(' and | → | – ', str(k))
        return str(k) not in words[1] and (str(k) in words[0] if len(parts) == 1 else any(
            v in words[0] and v not in words[1] for v in parts))
    for order, (what, levels, own) in now.items():
        before, asked = was[order][1] if order in was else levels, given.get(order)
        if order == 'groups':
            continue
        if asked is None:
            kept = [k for k in before if k in levels] + [k for k in levels if k not in before]
            if not own and kept != levels:
                out[order] = kept
            continue
        # An order that names every group is one of them all, and another is a choice of some
        listed = [str(k) for k in asked]
        kept = [k for k in asked if str(k) in levels or str(k) not in before]
        whole = {*before} <= {*listed}
        new = [k for k in levels if k not in listed] if whole else []
        if kept + new != list(asked):
            out[order] = kept + new
        if left := [k for k in asked if k not in kept] if not whole else []:
            notes.append(f'{where}the {order} no longer names {_listed(map(repr, left))}, which the new data do not '
                         'have')
    levels = next((now[k][1] for k in ('hue_order', 'order', 'groups') if k in now), [])
    if isinstance(given.get('colors'), dict) and (new := [k for k in levels if k not in map(str, given['colors'])]):
        out['colors'] = {**given['colors'], **{k: shade(k, given['colors'].values()) for k in new}}
    if isinstance(given.get('markers'), dict) and isinstance(given.get('style'), str):
        new = [k for k in _levels(now['style'][1], None)[1] if k not in map(str, given['markers'])] if (
            'style' in now) else []
        free = [v for v in marks.MARKERS if v not in given['markers'].values()]
        out.update({'markers': {**given['markers'], **dict(zip(new, itertools.cycle(free)))}} if new and free else {})
    for k in ('highlight', 'annotate', 'keys'):
        v = given.get(k)
        if v is None or isinstance(v, (bool, np.bool_)):
            continue
        listed = [v] if isinstance(v, str) or not np.iterable(v) else list(v)
        if left := [u for u in listed if gone(u)]:
            out[k] = ({u: w for u, w in v.items() if u not in left} if isinstance(v, dict) else
                      [u for u in listed if u not in left]) or None
            notes.append(f'{where}the {"labels" if k == "annotate" else "highlight"} no longer name'
                         f'{"s" * (k != "annotate")} {_listed(map(repr, left))}, which the new data do not have')
    return out


def _shades(fig, i):
    """The color of each group that plot call `i` draws, by its name, as Figure._shaded gives it, also where boxes or
    bars take one each; none for a call of one color."""
    if found := fig._shaded(i):
        return found
    asked = {id(target): was for target, key, was in reversed(fig._recolored) if key == 'rgb'}
    # Of bars under points, the points are in the color asked for
    for a in sorted((a for a in fig._calls[i][0].artists if a.get('call') == i and a.get('groups') is not None and
                     a['kind'] in ('box', 'violin', 'bars')), key = lambda a: a['kind'] == 'bars'):
        rgb = asked.get(id(a), a['rgb'])
        if isinstance(rgb, list) and len(rgb) == len(a['groups']):
            found = {str(h if h != '' else c): tuple(v) for (c, h), v in zip(a['groups'], rgb)}
            return found if len({*found.values()}) > 1 else {}
    return {}


def _places(ax, axis):
    """Where each category, or each row or column of a heatmap, lies on an axis, by its name."""
    heat = next((a for a in ax.artists if a['kind'] == 'heat'), None)
    names = heat and heat['rows' if axis == 'y' else 'columns']
    if names:
        return {str(k): float(len(names) - 1 - i if axis == 'y' else i) for i, k in enumerate(names)}
    return {str(k): float(v) for k, v in ax._cats[axis].items()}


def _points(fig, i):
    """What plot call `i` of a figure drew that an annotation can mark: per row of its table, or per bar or estimate,
    its place on the axes, how a call gives that place, and the names that tell it from the others, surest first."""
    ax, given, found = fig._calls[i][0], _given(fig._calls[i]), []
    table, x, y = (given.get(k) for k in ('data', 'x', 'y'))
    if isinstance(x, str) and isinstance(y, str) and (hasattr(table, 'columns') or isinstance(table, dict)):
        sides = []
        for axis, v in (('x', table[x]), ('y', table[y])):
            raw, cats, days = np.asarray(v, dtype = object).ravel().tolist(), ax._cats[axis], _days(v)
            sides.append((raw, [float(cats.get(str(u), math.nan)) for u in raw] if cats else
                          _floats(v if days is None else days).tolist()))
        names = given.get('names')
        names = np.asarray(table[names], dtype = object).ravel().tolist() if isinstance(names, str) else None
        index = getattr(table, 'index', None)
        index = (index.tolist() if index is not None and type(index).__name__ != 'RangeIndex' and index.is_unique else
                 None)
        for k, (rx, ry, px, py) in enumerate(zip(sides[0][0], sides[1][0], sides[0][1], sides[1][1])):
            keys = [(what, v[k]) for what, v in (('name', names), ('row', index)) if v is not None]
            found.append((px, py, (rx, ry), [*keys, ('x', str(rx))]))
    for a in ax.artists:
        if a.get('call') == i and a['kind'] in ('bars', 'interval'):
            tops = (np.asarray(a['b']) + a['h'] if a['kind'] == 'bars' else np.asarray(a['est'])).tolist()
            for own, at, top in zip(ax._own(a), a['x'].tolist(), tops):
                place = (top, at) if a['horizontal'] else (at, top)
                found.append((*place, place, [('group', tuple(own))] if own else []))
    return found


def _tops(ax, axis, calls):
    """How high the marks go that stand on an axis of categories, as each one's place, width, and end, and the lowest
    and highest that any reaches."""
    found, low = [], math.inf
    for a in ax.artists:
        if a['kind'] not in ('bars', 'box', 'violin', 'interval') or a.get('call') not in calls or (
                a['horizontal'] != (axis == 'y')):
            continue
        for i, (at, width) in enumerate(np.broadcast(a['x'], a['w'])):
            ends = a['values'][i] if 'values' in a else [a['b'][i], a['b'][i] + a['h'][i]] if a['kind'] == 'bars' else [
                a['lo'][i], a['hi'][i]]
            ends = [v for v in np.ravel(ends).tolist() if math.isfinite(v)]
            if ends:
                found.append((float(at), float(width), max(ends)))
                low = min(low, *ends)
    return found, low, max((v[2] for v in found), default = -math.inf)


def _renewed(was, image, where, notes):
    """The picture `image` in place of the picture `was`, with its crop, its levels, and, where the file says nothing of
    it, what a pixel measures."""
    from .pictures import read
    own, whole = read(image, page = was.page), tuple(was.crop) == (0, 0, *was.size)
    levels = was.levels if own.levels else None
    if levels and not min(levels) <= min(own.levels) <= max(own.levels) <= max(levels):
        notes.append(f'{where}the new picture holds {_span(own.levels)}, and its shades are drawn as before, from '
                     f'{levels[0]:.4g} in black to {levels[1]:.4g} in white')
    return read(image, None if whole else was.crop, levels, own.pixel_size or was.pixel_size, was.page)


def with_data(fig, data, brackets, panels):
    """Figure.with_data, whose notes on what it could not settle make one warning."""
    if not data and not panels:
        raise ValueError('with_data takes the new data: a table, or the figure drawn again from them')
    if data and panels:
        raise ValueError('with_data takes data for the whole figure or for its panels by their letters, not both')
    def read(v):
        if isinstance(v, (str, Path)):
            # A picture is read once the one that it replaces is known, whose crop and levels it takes
            if Path(v).suffix.lower() in PICTURED and _source_in(Path(v).read_bytes()) is None:
                return Path(v)
            return _open(v)
        return v if isinstance(v, Figure) else _worded(_kept(v), {})[0]
    data = tuple(map(read, data))
    panels = {k: tuple(map(read, v if isinstance(v, tuple) else (v, ))) for k, v in panels.items()}
    if any(len(v) > 1 and any(isinstance(u, Figure) for u in v) for v in (data, *panels.values())):
        raise ValueError('with_data takes a figure drawn again by itself, for the whole figure, or for a panel of a '
                         'composed one by its letter')
    notes, texts = [], {}
    # New texts of brackets, by the call that draws each, in the figure that has them
    held = data[0] if data and isinstance(data[0], Figure) else fig
    letters = _letters(held)
    drawn = [(held.axes.index(held._calls[a['call']][0]), a) for ax in held.axes for a in ax.artists if
             a['kind'] == 'bracket']
    for key, said in (brackets or {}).items():
        if not isinstance(key, tuple) or len(key) not in (2, 3) or len(key) == 3 and key[0] not in letters:
            raise ValueError("brackets goes by the two groups that each joins, as in {('WT', 'KO'): 0.02}, or by a "
                             f"panel's letter and those, got {key!r}")
        hits = []
        for i, a in drawn:
            try:
                ends = sorted(float(held.axes[i]._at(v, 'x')) for v in key[-2:])
            except (TypeError, ValueError):
                continue
            if ends == [a['x0'], a['x1']] and (len(key) == 2 or i in letters[key[0]]):
                hits.append((i, a['call']))
        if not hits:
            raise ValueError(f'No bracket joins {key[-2]!r} and {key[-1]!r}' + f' in panel {key[0]}' * (len(key) == 3))
        if len({i for i, _ in hits}) > 1:
            raise ValueError(f'Several panels have a bracket over {key[-2]!r} and {key[-1]!r}: put the letter of one '
                             f'first, as in {(next(iter(letters), "a"), *key)!r}')
        texts.update((call, said) for _, call in hits)
    new = _revised(fig, data, texts, panels, notes)
    if notes:
        warnings.warn('with_data drew the figure from the new data; look at:\n' + '\n'.join(
            f'* {v[0].upper() + v[1:]}' for v in dict.fromkeys(notes)), stacklevel = 3)
    return new


def _revised(fig, data, texts, panels, notes):
    """A figure drawn again from `data`, or by their letters from those of `panels`, with brackets' new `texts` by their
    calls, and what it cannot settle added to `notes`."""
    pal, letters, made = _asked(fig.pal), _letters(fig), fig._made or fig._maker
    if lost := [k for k in panels if k not in letters]:
        raise ValueError(f'The figure has no panel {lost[0]!r}' + (f', but {_listed(letters)}' if letters else
                                                                 ', but is a single one: give its data alone'))
    again, composed = bool(data) and isinstance(data[0], Figure), bool(made) and made[0] == 'compose'
    names, used = {pal.color(k): k for k in ('a0', 'a1', 'a2', 'a3', 'b0', 'b1', 'b2', 'b3')}, {}
    def shade(k, taken):
        # A group that the figure did not have takes the next color that none of its others has, the same everywhere
        if k not in used:
            taken = {*map(pal.color, taken), *map(pal.color, used.values())}
            n = len(taken) + 1
            used[k] = next((names.get(pal.color(v), v) for v in pal.contrast(n) if pal.color(v) not in taken),
                           pal.contrast(n)[-1])
        return used[k]
    def counted(given, tables):
        if len(given) != len(tables):
            said = '; '.join(f'{k + 1}. ' + (_listed(map(repr, t['columns'])) if t['columns'] else 'its data') + (
                f' of {len(t["table"])} rows' if hasattr(t['table'], 'columns') else '') + (
                    ' in panel ' + _listed(seen) if (seen := [u for u, own in letters.items() if {*own} & {*t['axes']}])
                    else '') for k, t in enumerate(tables))
            raise ValueError(f'This figure draws from {len(tables)} table{"s" * (len(tables) > 1)}, and with_data '
                             f'takes as many, None for one that stays: {said}')
    if composed and not again:
        # Each panel drawn again as the figure it was, and the page composed of them anew
        tables, at = _tables(fig), 0
        if data:
            counted(data, tables)
        ends = list(itertools.accumulate([0] + [p['calls'] for p in made[3]]))
        mosaic, seats, start = [[None] * made[4][1] for _ in range(made[4][0])], {}, 0
        # A legend that stands for several axes of the page or lies somewhere on it is the page's own
        paged = [call for call in fig._calls[made[2]:] if call[1] == 'legend' and (
            _given(call).get('of') is not None or not isinstance(_given(call).get('loc', ''), str))]
        for k, (p, stub) in enumerate(zip(made[3], fig._panel_figures())):
            own = {id(a): ax for a, ax in zip(fig.axes[at:at + p['axes']], stub.axes)}
            said = {i - ends[k]: v for i, v in texts.items() if ends[k] <= i < ends[k + 1]}
            # What was added to the panel on the page goes with it
            for i, (ax, name, args, kwargs) in enumerate(fig._calls[made[2]:], made[2]):
                if id(ax) in own and not any(fig._calls[i] is call for call in paged):
                    said.update({len(stub._calls): texts[i]} if i in texts else {})
                    stub._calls.append((own[id(ax)], name, args, kwargs))
            # A panel that is composed itself goes by its own letters
            inner = [v for v, axes in letters.items() if {*axes} & {*range(at, at + p['axes'])}]
            asked = {v: panels[v] for v in inner if v in panels}
            nested = p['made'] and p['made'][0] == 'compose'
            # Each of the panel's tables among those of the page, which several panels can share
            fresh = (next(iter(asked.values())) if asked else ()) if not data else tuple(
                next((v for v, t in zip(data, tables) if {at + i for i in u['axes']} <= {*t['axes']} and (
                    t['table'] is u['table'] or _shared(t, u))), None) for u in _tables(stub))
            olds = [_given(call)['image'] for call in stub._calls if call[1] == 'picture']
            if data and inner and olds and all(v is None for v in fresh):
                notes.append(f'panel {inner[0]} still shows {olds[0].file or "the old picture"}: {inner[0]} = ... '
                             'takes the new one')
            with _light():
                panel = stub.in_palette(pal)
            # Edits of the panel on the page, for a figure drawn again to take over as well
            panel._edits += seated(fig._edits, {at + i: i for i in range(p['axes'])})
            if any(v is not None for v in fresh) or nested and asked:
                own_notes = []
                panel = _revised(panel, () if nested and asked else fresh, said, {
                    u: asked[v] for u, v in zip(_letters(panel), inner) if v in asked} if nested else {}, own_notes)
                # On the page, a panel goes by its letter there, and so does its bracket
                names_of = dict(zip(_letters(panel), inner)) if nested else {}
                for v in own_notes if inner else ():
                    own = re.match(r'panel (\w+)\b', v)
                    letter = names_of.get(own.group(1), inner[0]) if own else inner[0]
                    v = f'panel {letter}{v[own.end():]}' if own else f'panel {letter}: {v}'
                    notes.append(KEYED.sub(rf'\g<1>{letter!r}, ', v))
                notes += [] if inner else own_notes
            (r0, c0), (rs, cs) = p['cell'], p['span']
            for r in range(r0, r0 + rs):
                mosaic[r][c0:c0 + cs] = [panel] * cs
            seats.update({at + i: start + i for i in range(min(p['axes'], len(panel.axes)))})
            at, start = at + p['axes'], start + len(panel.axes)
        with _light():
            new = compose(mosaic, **made[1], palette = pal)
        new._rescale(fig._base[0] / new._base[0], fig._base[1] / new._base[1])
        new._base, new.width, new.height = fig._base, *fig._base
        new._held, new._zoom, new._medium, new.legible = fig._held, fig._zoom, fig._medium, fig.legible
        new._title, new._subtitle, new._alt = fig._title, fig._subtitle, fig._alt
        # Those of the plots came with the panels
        new._edits += [v for v in fig._edits if v['axes'] is None]
        new._texts += _reseated(fig._texts[made[6]:], fig, new, seats)
        places = {id(ax): new.axes[seats[i]] for i, ax in enumerate(fig.axes) if i in seats}
        for host, _, args, kwargs in filter(None, (_onto(call, places) for call in paged)):
            host.legend(*args, **kwargs)
        notes += [f'{v!r} was written by hand for the old data' for v in (
            fig._title, fig._subtitle, *(t['s'] for t in fig._texts[made[6]:])) if v and NUMBER.search(v)]
        if fig._alt:
            notes.append('the alt text was written by hand for the old data')
        return new
    swapped, follow, across, pairs, old, known = {}, [], {i: i for i in range(len(fig.axes))}, {}, {}, {}
    if again:
        with _light():
            new = data[0].in_palette(pal)
        if fig._medium:
            new = new.for_medium(fig._medium)
        across = _across(fig, new)
        if len(new.axes) != len(fig.axes):
            notes.append(f'the figure drawn again has {len(new.axes)} plots, where this one has {len(fig.axes)}')
        new = _edited(new, fig, across, notes)
        if fig._alt and not new._alt:
            new._alt = fig._alt
            notes.append('the alt text was written by hand for the old data')
    else:
        # The tables that the new ones stand for, in the whole figure or in each panel named
        for own, fresh in [(None, data)] if data else [(letters[k], v) for k, v in panels.items()]:
            tables = _tables(fig, own)
            if isinstance(fresh[0], Figure):
                raise ValueError('Only a composed figure takes one of its panels as a figure drawn again: give '
                                 'with_data the whole figure drawn again')
            if not tables:
                raise ValueError('This figure was drawn from bare values, not from a table and its columns. Draw it '
                                 'again from the new data with the code that drew it, and give with_data that figure, '
                                 'or a file it was saved to: what was changed by hand in this one comes along')
            counted(fresh, tables)
            for t, v in zip(tables, fresh):
                if isinstance(v, Path) and not _is_picture(t['table']):
                    raise ValueError(f'{v.name} is a picture, and the figure draws from a table there')
                lost = [k for k in t['columns'] if not hasattr(v, 'keys') or k not in list(v)] if v is not None else []
                if lost:
                    raise ValueError(f'The figure draws from the column{"s" * (len(lost) > 1)} '
                                     f'{_listed(map(repr, lost))}, and the new data have ' + (
                                         _listed(map(repr, v)) if hasattr(v, 'keys') else 'no columns'))
                if v is not None:
                    old.update((i, t) for i, _ in t['uses'])
                    swapped.update({i: (what, v) for i, what in t['uses']} or {None: v})
        if not swapped:
            with _light():
                return fig.in_palette(pal)
    if made and not again:
        # Made in one call, which the new data make again, before all that came after it
        name, given, n, table = made[0], dict(made[1]), made[2], swapped.pop(None)
        was, now, words = {}, {}, (set().union(*map(_known, fig.axes)), _words(table))
        if name == 'clustermap':
            if linked := [k for k in ('row_linkage', 'col_linkage') if k in given]:
                raise ValueError(f'The clustermap took {linked[0]}, which holds for the old data only: draw it again '
                                 'from the new data, and give with_data that figure')
            for what, side in (('yticklabels', 0), ('xticklabels', 1)):
                if isinstance(given.get(what), (list, tuple, np.ndarray)) and made[3] and hasattr(table, 'columns'):
                    # Labels given by hand go with the rows and columns they name
                    said = dict(zip(made[3][side], given[what]))
                    given[what] = [said.get(k, k) for k in (table.index, table.columns)[side]]
        elif name == 'upset':
            words = words[0], {*map(str, _overlaps(table)[0])}
        elif name == 'facet':
            if lost := [v for k, v in given.items() if k in ('col', 'row', *VALUED) and isinstance(v, str) and
                        v not in list(table) and not callable(given['kind'])]:
                raise ValueError(f'The figure draws from the column {lost[0]!r}, and the new data have '
                                 f'{_listed(map(repr, table))}')
            method = 'plot' if callable(given['kind']) else given['kind']
            part = [_given(call) for call in fig._calls[:n] if call[1] == method]
            now = _groupings(table, given, method)
            # The panels' levels are those facet found, and so are the groups that it passed on to each
            was = {k: (v[0], part[0].get(k) if part else v[1], v[2]) for k, v in now.items()}
            was.update((k, (k[:3], given.pop(k), False)) for k in ('col_order', 'row_order'))
            was = {k: (v[0], list(map(str, v[1])), v[2]) for k, v in was.items() if v[1] is not None}
            columns = [v for v in given.values() if isinstance(v, str) and v in list(table)]
            words = words[0].union(*(v[1] for v in was.values())), _words(table, columns)
        given.update(_fitted(given, was, now, words, shade, notes, ''))
        with _light():
            new = (clustermap if name == 'clustermap' else MAKERS[name])(
                table, palette = pal, **{k: v for k, v in given.items() if v is not None})[0]
        across = _across(fig, new)
        if gone := [fig.axes[i]._title_raw for i in range(len(fig.axes)) if i not in across]:
            notes.append(f'the new data have no {_listed(map(repr, gone))}, whose panel left')
        # The name of an axis stands at the edge, for all panels, and stays there when the panel at the edge leaves
        seats = {**across, **{(i, f'{axis}name'): i for axis in 'xy' for i, ax in enumerate(new.axes) if
                              i not in across and getattr(ax, axis + 'label')}}
        # A page of a size given by hand has it among the edits, and one that the data chose is chosen again
        new = _edited(new, fig, seats, notes, True)
        new._title, new._subtitle, new._alt, new.legible = fig._title, fig._subtitle, fig._alt, fig.legible
        new._texts = _reseated(fig._texts, fig, new, across)
        new._edits = [v for v in fig._edits if v['axes'] is None] + seated(fig._edits, seats)
        if fig._medium:
            new = new.for_medium(fig._medium)
        follow = range(n, len(fig._calls))
    elif not again:
        calls = list(fig._calls)
        for i, (what, table) in swapped.items():
            method, given, where = calls[i][1], _given(calls[i]), _where(fig, fig.axes.index(calls[i][0]))
            if method == 'picture':
                _rebind(calls, i, image = _renewed(given[what], table, where, notes))
                marks_on = [CALLED.get(v[1], 'the ' + v[1].replace('_', ' ')) for v in calls if v[0] is calls[i][0] and
                            v[1] in ('annotate', 'text', 'arrow', 'ladder', 'bands', 'lanes')]
                if marks_on:
                    notes.append(f'{where}{_listed([*dict.fromkeys(marks_on)])} stand where they stood on the old '
                                 'picture')
                continue
            columns = old[i]['columns']
            bare = [k for k in VALUED if k != what and not isinstance(v := given.get(k), (str, type(None))) and (
                isinstance(v, dict) or np.ndim(v) > 0) and not (columns and isinstance(v, list) and {*map(str, v)} <= {
                    *columns})]
            if bare:
                raise ValueError(f'{where}{method} took {bare[0]} as values beside its data, which new data leave as '
                                 'they were: name a column for them, or draw the figure again and give with_data that '
                                 'one')
            if method == 'heatmap':
                labels = {k: given.get(k) for k in ('xticklabels', 'yticklabels')}
                for (k, v), axis in zip(labels.items(), ('columns', 'index')):
                    if isinstance(v, (list, tuple, np.ndarray)) and hasattr(table, axis) and hasattr(given[what], axis):
                        said = dict(zip(getattr(given[what], axis), v))
                        _rebind(calls, i, **{k: [said.get(u, u) for u in getattr(table, axis)]})
            both, bins = (given[what], table), given.get('bins')
            along = next((given[k] for k in 'xy' if isinstance(given.get(k), str)), None)
            # Without columns, the names of a table are its groups, in their own order
            named = [{'groups': (None, list(map(str, v)), True)} if hasattr(v, 'keys') else {} for v in both]
            groups = [_groupings(v, given, method) for v in both] if columns else named
            words = [_words(v, [k for k in columns if k in list(v)]) for v in both]
            _rebind(calls, i, **{what: table}, **_fitted(given, *groups, words, shade, notes, where))
            seen = known.get(id(calls[i][0]), (set(), set()))
            known[id(calls[i][0])] = seen[0] | words[0], seen[1] | words[1]
            if method == 'hist' and np.ndim(bins) == 1 and along:
                cut = [int(((u < bins[0]) | (u > bins[-1])).sum()) for u in (_floats(v[along]) for v in both)]
                notes += [f'{where}the bins given by hand leave out {cut[1]} of the new values'] * (cut[1] > cut[0])
        for i, call in enumerate(calls):
            if call[1] == 'highlight' and id(call[0]) in known:
                _rebind(calls, i, **_fitted(_given(call), {}, {}, known[id(call[0])], shade, notes, _where(
                    fig, fig.axes.index(call[0]))))
        follow = [i for i, call in enumerate(calls) if call[1] in PLACED and id(call[0]) in known]
        kept = [i for i in range(len(calls)) if i not in {*follow}]
        new = fig._rebuilt([calls[i] for i in kept], fig._texts, [fig._title, fig._subtitle], fig.legible, fig._made)
        pairs = {i: j for j, i in enumerate(kept)}
    if made or again:
        at, mine = {id(ax): i for i, ax in enumerate(fig.axes)}, _addresses(fig)
        theirs = _addresses(new)
        for i, call in enumerate(fig._calls[:made[2] if made and not again else None]):
            if at[id(call[0])] in across and call[1] in DRAWN:
                j = _spot(mine[i], across[at[id(call[0])]], theirs)[0]
                pairs.update({i: j} if j is not None else {})
    # A group keeps its color, whichever others came or went
    out = list(new._calls)
    before = {k: v for i in pairs for k, v in _shades(fig, i).items()}
    for i, j in pairs.items():
        own, now = {**before, **_shades(fig, i)}, _shades(new, j)
        if not now or again and ({*now} == {*_shades(fig, i)} or _given(out[j]).get('colors') is not None):
            continue
        held = {k: own[k] for k in now if k in own}
        fresh = [k for k in now if k not in own]
        if any(now[k] != v for k, v in held.items()) or any(now[k] in held.values() for k in fresh):
            given = _given(out[j]).get('colors')
            colors = {**(given if isinstance(given, dict) else {}), **{k: names.get(v, _css(v)) for k, v in
                                                                       held.items()}}
            _rebind(out, j, colors = {**colors, **{k: shade(k, colors.values()) for k in fresh}})
    changed = {i for i, j in across.items() if not _alike(_drawn(fig.axes[i], pairs), _drawn(
        new.axes[j], {*pairs.values()}))}
    # What was placed by hand, each where it belongs now, or left out
    placed, twins, marked = {}, {id(a): new.axes[across[i]] for i, a in enumerate(fig.axes) if i in across}, {}
    for i in follow:
        ax, method, given, call = *fig._calls[i][:2], _given(fig._calls[i]), [_onto(fig._calls[i], twins)]
        if call[0] is None:
            continue
        twin = call[0][0]
        where = _where(fig, fig.axes.index(ax))
        here, there = ({axis: _places(v, axis) for axis in 'xy'} for v in (ax, twin))
        said, moved = repr(str(given.get('s') or given.get('text') or '')), {}
        def along(v, axis):
            # A place on an axis of categories, by name or by number, in the new order, or None where its own is gone
            if isinstance(v, tuple) and tuple(map(str, v)) in ax._dodged:
                return v if tuple(map(str, v)) in twin._dodged else None
            if isinstance(v, str):
                return v if v not in here[axis] or v in there[axis] else None
            # Of boxes side by side within a category, the one it stands at, unless it stands at the category's middle
            side = axis == 'x' and ax._dodged and isinstance(v, numbers.Real) and v not in here[axis].values() and min(
                ax._dodged, key = lambda k: abs(ax._dodged[k] - v))
            if side and abs(ax._dodged[side] - v) < 0.1:
                return twin._dodged[side] + v - ax._dodged[side] if side in twin._dodged else None
            near = next((k for k, u in here[axis].items() if isinstance(v, numbers.Real) and abs(v - u) < 0.5), None)
            return v if near is None else there[axis][near] + (v - here[axis][near]) if near in there[axis] else None
        if method in ('set_xticks', 'set_yticks'):
            axis = method[4]
            if given.get('ticks') is not None and given.get('labels') is not None and here[axis] and (
                    here[axis] != there[axis]):
                ticks = [(along(v, axis), k) for v, k in zip(given['ticks'], given['labels'])]
                # Categories that the labels did not know take their own names, where the labels had one for each
                new_ones = [(v, k) for k, v in there[axis].items() if k not in here[axis]] if len(ticks) >= len(
                    here[axis]) else []
                ticks = sorted((v for v in ticks + new_ones if v[0] is not None), key = lambda v: v[0])
                moved = dict(ticks = [v for v, _ in ticks], labels = [k for _, k in ticks])
        elif method == 'bracket':
            ends = [along(given[k], 'x') for k in ('x0', 'x1')]
            if None in ends or i not in texts and fig.axes.index(ax) in changed:
                names = [next((k for k, u in here['x'].items() if u == v), v) for v in (given['x0'], given['x1'])]
                key = (*(k for k, own in letters.items() if fig.axes.index(ax) in own), *names)
                notes.append(f'{where}the bracket over {names[0]!r} and {names[1]!r} ({said}) was left out, as ' + (
                    'the new data lack a group' if None in ends else 'its text was about the old data: brackets = '
                    f'{{{key!r}: ...}} gives its new one'))
                continue
            moved = {**dict(zip(('x0', 'x1'), ends)), **({'text': texts[i]} if i in texts else {})}
        elif not given.get('axes_fraction'):
            # Every point of the axes that a call marked, and where each name has its point now
            mates = [(u, j) for u, j in pairs.items() if fig._calls[u][0] is ax and fig.axes.index(ax) in changed]
            if id(ax) not in marked:
                spots, now = [v for u, _ in mates for v in _points(fig, u)], {}
                for _, _, place, keys in (v for _, j in mates for v in _points(new, j)):
                    for k in keys:
                        # A name that several have tells none of them
                        now[k] = None if k in now and now[k] != place else place
                marked[id(ax)] = spots, now
            spots, now = marked[id(ax)]
            for names_of in (('xy', ), ('x', 'y'), ('x0', 'y0'), ('x1', 'y1')):
                whole = names_of == ('xy', )
                if any(k not in given for k in names_of) or whole and given.get('y_fraction'):
                    continue
                x, y = given['xy'] if whole else (given[k] for k in names_of)
                try:
                    px, py = float(ax._at(x, 'x')), float(ax._at(y, 'y'))
                except (TypeError, ValueError):
                    continue
                spot = next((v for v in spots if all(math.isclose(u, w, rel_tol = 1e-9, abs_tol = 1e-12) for u, w in
                                                     zip(v, (px, py)))), None)
                if spot:
                    place = next((now[k] for k in spot[3][:-1] if now.get(k) is not None), None)
                    for _, j in mates if place is None else ():
                        # Without names, the text of the annotation itself, where one row of the table has it
                        made_from = _given(new._calls[j])
                        table, sides = made_from.get('data'), [made_from.get(k) for k in 'xy']
                        if hasattr(table, 'columns') and all(isinstance(v, str) for v in sides):
                            rows = [np.flatnonzero(np.asarray(table[k], dtype = object) == given.get('s')) for k in
                                    table.columns if not _numeric(table[k])]
                            rows = {int(v[0]) for v in rows if len(v) == 1}
                            place = tuple(table[k].iloc[min(rows)] for k in sides) if len(rows) == 1 else place
                    place = next((now[k] for k in spot[3][-1:] if now.get(k) is not None), None) if (
                        place is None) else place
                    if place is None and len(spot[3]) > 1:
                        moved = None
                        break
                    if place is None:
                        notes.append(f'{where}{CALLED[method]} {said} stays at ({px:.4g}, {py:.4g}), as '
                                     'nothing names the point that it marked there')
                        place = x, y
                else:
                    place = [along(x, 'x'), along(y, 'y')]
                    for k, axis in enumerate('xy'):
                        # What stands above a group's marks stands above them again, as far as their range is long
                        value, scale = (py, px)[k], getattr(ax, f'_{"yx"[k]}scale')
                        if place[k] is None or not here[axis] or not isinstance((y, x)[k], numbers.Real):
                            continue
                        (was, *reach), (now_at, *new_reach) = (_tops(v, axis, c) for v, c in (
                            (ax, pairs), (twin, {*pairs.values()})))
                        tops = [max((t for at, w, t in v if abs(at - u) <= w / 2), default = None) for v, u in (
                            (was, (px, py)[k]), (now_at, float(twin._at(place[k], axis))))]
                        if None not in tops and value >= tops[0] and reach[1] > reach[0]:
                            place[1 - k] = tops[1] * value / tops[0] if scale == 'log' else tops[1] + (
                                value - tops[0]) * (new_reach[1] - new_reach[0]) / (reach[1] - reach[0])
                    place = tuple(place)
                if None in place:
                    moved = None
                    break
                moved.update({'xy': place} if whole else dict(zip(names_of, place)))
            if moved is None:
                notes.append(f'{where}{CALLED[method]} {said} was left out, as the new data lack what it marked')
                continue
        if moved:
            _rebind(call, 0, **moved)
        placed[i] = call[0]
    if made and not again:
        out += filter(None, (placed[i] if i in placed else _onto(fig._calls[i], twins) for i in follow if
                             i in placed or fig._calls[i][1] not in PLACED))
    elif not again:
        out = [placed[i] if i in placed else out[pairs[i]] for i in range(len(fig._calls)) if i in placed or i in pairs]
    else:
        for i, said in texts.items():
            k = _spot(_addresses(data[0])[i], data[0].axes.index(data[0]._calls[i][0]), _addresses(new))[0]
            if k is not None:
                _rebind(out, k, text = said)
    new = new._rebuilt(out, new._texts, [new._title, new._subtitle], new.legible, new._made)
    # What is left for the eye: limits that now cut values off, and words and numbers of the old data
    for i, j in across.items():
        # An inset that enlarges a part of its axes leaves the rest out on purpose
        for axis in '' if new.axes[j]._inset and new.axes[j]._inset[1] else 'xy':
            limits = getattr(new.axes[j], f'_{axis}lim') or (None, None)
            reach = [v._extent(axis) for v in (fig.axes[i], new.axes[j])]
            if None in reach or limits == (None, None):
                continue
            over = [max([0.0] + [(lo - v[0]) if lo is not None else 0.0, (v[1] - hi) if hi is not None else 0.0])
                    for (lo, hi), v in zip([sorted(limits) if None not in limits else limits] * 2, reach)]
            if over[1] > over[0] + 0.005 * (reach[1][1] - reach[1][0]):
                notes.append(f'{_where(new, j)}the {axis} limits {_span(limits)} cut off new data, which go from '
                             f'{_span(reach[1])}')
    if not again and changed:
        words = set().union(*(v[1] for v in known.values()))
        # A number in a name that the data have, such as the 2 of a column 'Core 2', tells nothing of the old data
        named = re.compile('|'.join(rf'(?<!\w){re.escape(k)}(?!\w)' for k in sorted(
            {str(k) for v in old.values() for k in v['columns']} | words, key = len, reverse = True) if re.search(
                r'[^\W\d_]', k) and re.search(r'\d', k)) or '(?!)')
        dated = lambda v: NUMBER.search(named.sub('', v))
        said = []
        for i in follow if made else range(len(fig._calls)):
            ax, method, _, _ = fig._calls[i]
            given, where = _given(fig._calls[i]), _where(fig, fig.axes.index(ax))
            if fig.axes.index(ax) not in changed or method == 'bracket' or method in PLACED and i not in placed:
                continue
            shown = [v for k, v in [*given.items(), *given.get('settings', {}).items()] if isinstance(v, str) and k in (
                's', 'label', 'title', 'xlabel', 'ylabel')]
            tested = method in ('annotate', 'text') and not given.get('axes_fraction')
            said += [(where, v) for v in shown if dated(v) and v not in words or tested and TESTED.fullmatch(v)]
            if method in DRAWN and i not in swapped and not method.startswith('set'):
                notes.append(f'{where}the {method}' + (f' {given["label"]!r}' if given.get('label') else '') +
                             ' drew values of its own, which stay as they were')
            side = 'y' if method in ('axhspan', 'axhline', 'hlines') else 'x'
            if method in ('axhspan', 'axvspan', 'axhline', 'axvline', 'hlines', 'vlines'):
                here, there = (_places(v, side) for v in (ax, twins[id(ax)]))
                ends = [float(u) for k in (side, side + '0', side + '1') for u in np.ravel(given.get(k, ())) if
                        isinstance(u, numbers.Real)]
                if ends and any(there.get(k) != v for k, v in here.items() if min(ends) - 1 < v < max(ends) + 1):
                    notes.append(f'{where}the {method} stays at {_span(ends)}, where other groups stand now')
            if method in ('axhline', 'axvline') and (v := given.get(side)):
                for u, (what, _) in swapped.items():
                    table = _given(fig._calls[u])[what]
                    for k in old[u]['columns'] if fig._calls[u][0] is ax and isinstance(v, numbers.Real) else ():
                        values = _floats(table[k]) if _numeric(table[k]) else np.zeros(0)
                        for f, told in ((np.nanmean, 'mean'), (np.nanmedian, 'median')):
                            if np.isfinite(values).any() and math.isclose(f(values), v, rel_tol = 1e-9):
                                notes.append(f'{where}the {method} at {v:.4g} is the {told} of the old {k!r}')
        said += [('', v) for v in (fig._title, fig._subtitle, *(t['s'] for t in fig._texts)) if v and dated(v)]
        notes += [f'{where}{v!r} was written by hand for the old data' for where, v in said]
        if fig._alt:
            notes.append('the alt text was written by hand for the old data')
    return new


def _many(n, what, said = ''):
    """'1 point is gone' or '3 points are gone', for vc.compare."""
    return f'{n} {what}{"s" * (n > 1)}' + f' {"are" if n > 1 else "is"} {said}' * bool(said)


def _few(names):
    """Names in a sentence, of many the first 16 and how many more."""
    return _listed([repr(str(k)) for k in names], 16)


def _told(v):
    """A value in the words of vc.compare, a long one cut."""
    if isinstance(v, (float, np.floating)):
        return f'{v:.4g}'
    said = 'none' if v is None or isinstance(v, str) and not v else repr(v.item() if isinstance(v, np.generic) else v)
    return said if len(said) <= 60 else said[:57] + '...'


def _summed(ax, i):
    """What plot call `i` shows of each of its groups by name, as the name of the number, the number, and how many
    values are behind it, None where the marks do not tell."""
    found, series = {}, ax._series()
    for a in ax.artists:
        if a.get('call') != i or a['kind'] not in ('box', 'violin', 'bars', 'interval'):
            continue
        for k, own in enumerate(ax._own(a)):
            if not own:
                continue
            name, n = ', '.join(dict.fromkeys(map(str, own))), a.get('n')
            if a.get('stacked') and id(a) in series:
                name = f'{name}, {series[id(a)]}'
            if ax.figure._maker and ax.figure._maker[0] == 'upset':
                # An overlap is the same whichever of its sets is the largest
                name = ' and '.join(sorted(name.split(' and ')))
            if a.get('given'):
                # Of groups known by their numbers alone, the values are those beyond the whiskers
                if math.isfinite(a['stats'][k][2]):
                    found[name] = 'median', float(a['stats'][k][2]), None
            elif a['kind'] in ('box', 'violin'):
                values = _floats(a['values'][k]) if a.get('values') is not None else np.zeros(0)
                values = values[np.isfinite(values)]
                # Of the points behind a mean, the mean is what the chart is about
                if len(values) and name not in found:
                    found[name] = 'median', float(np.median(values)), len(values)
            else:
                given = _given(ax.figure._calls[i])
                found[name] = (given.get('estimator') or 'mean' if 'est' in a else '', float(
                    a['est'][k] if 'est' in a else a['h'][k]), None if n is None else int(n[k]))
    return found


def _named(ax):
    """Where each named point of an axes is, as its series and its x and y, by its name; none where a name is not one
    point's alone."""
    series = ax._series()
    found = [(str(name), (series.get(id(a), ''), float(x), float(y))) for a in ax.artists if a['kind'] == 'points' and
             a.get('names') is not None for name, x, y in zip(a['names'], a['x'], a['y'])]
    return dict(found) if len({name for name, _ in found}) == len(found) else {}


def _moved(was, now, along, named):
    """What changed in what two matched plot calls drew, in a sentence each. Each call comes as its axes and its place
    in the log, `along` is the name of the x axis, and `named` tells whether points with names are told of already."""
    (ax, i), (twin, j), told = was, now, []
    drawn = [[a for a in v.artists if a.get('call') == k] for v, k in (was, now)]
    shown = [next((a['pic'] for a in v if a['kind'] == 'picture'), None) for v in drawn]
    if None not in shown:
        if not _same(*shown) and not _alike(*shown):
            names = [v.file or 'an array' for v in shown]
            told.append('shows another picture' + (f': {names[1]}, was {names[0]}' if names[0] != names[1] else ''))
        return told + [f'{said}: {_told(b)}, was {_told(a)}' for said, a, b in (
            (k.replace('_', ' '), *(getattr(v, k) for v in shown)) for k in ('crop', 'levels', 'pixel_size', 'page'))
                       if not _alike(a, b)]
    flows = [next((a['flow'] for a in v if a['kind'] == 'steps'), None) for v in drawn]
    if None not in flows:
        given, notes = [_given(v.figure._calls[k]) for v, k in (was, now)], [v['notes'] for v in flows]
        colors = [{str(k): v if isinstance(v, str) else _css(v) for k, v in (u.get('colors') or {}).items()} for u in
                  given]
        names = [[*v['text'], *(p.name for p in v['groups'])] for v in flows]
        arrows = [{f'{v[0]} to {v[1]}': str(v[2]) if len(v) > 2 and v[2] else '' for v in u.get('links') or ()} for u in
                  given]
        for what, sides in (('step', names), ('arrow', [[*v] for v in arrows])):
            for said, a, b in (('gone', *sides), ('new', *sides[::-1])):
                left = [k for k in a if k not in b]
                told += [f'{_many(len(left), what, said)}: {_few(left)}'] if left else []
        if sorted(names[0]) == sorted(names[1]) and given[0]['steps'] != given[1]['steps']:
            told.append('its steps stand in another order or in other groups')
        told += [f'{k!r} says {b.get(k) or "nothing"!r}, and said {a.get(k) or "nothing"!r}' for (a, b), both in (
            (notes, names), (arrows, arrows)) for k in both[1] if k in both[0] and (a.get(k) or '') != (b.get(k) or '')]
        plots = [{k: 'a plot' + ('' if v is None else f' of {v[0]:g} by {v[1]:g}') for k, v in f['rooms'].items()} for
                 f in flows]
        told += [f'{k!r} holds {b.get(k, "no plot")}, and held {a.get(k, "no plot")}' for a, b in (plots, ) for k in
                 names[1] if k in names[0] and a.get(k) != b.get(k)]
        # Glycans by their names, and any other drawing by what it is
        drawings = [{k: ' and '.join(u if kind == 'glycan' else 'a drawing' for kind, u in v) for k, v in
                     f['glyphs'].items()} for f in flows]
        told += [f'{k!r} shows another drawing' if a.get(k) == b.get(k) else f'{k!r} shows {b.get(k, "no drawing")}, '
                 f'and showed {a.get(k, "no drawing")}' for a, b in (drawings, ) for k in names[1] if k in names[0] and
                 flows[0]['glyphs'].get(k) != flows[1]['glyphs'].get(k)]
        a, b = colors
        return told + [f'color of {k!r}: {b.get(k, "none")}, was {a.get(k, "none")}' for k in names[1] if k in names[0]
                       and a.get(k) != b.get(k)]
    groups, twins = _summed(ax, i), _summed(twin, j)
    def words(v, before = ('', )):
        # The kind of number once, where both are the same
        return (v[0] + ' ') * (v[0] not in ('', before[0])) + f'{v[1]:.4g}' + f' (n = {v[2]})' * (v[2] is not None)
    moved = [k for k in twins if k in groups and words(twins[k]) != words(groups[k])]
    told += [f'{k!r} is gone' for k in groups if k not in twins]
    told += [f'{k!r} is new: {words(twins[k])}' for k in twins if k not in groups]
    if len(moved) > 12:
        far = max(moved, key = lambda k: abs(twins[k][1] - groups[k][1]))
        told.append(f'{len(moved)} of {len(twins)} groups changed, {far!r} the most: {words(twins[far])}, was '
                    f'{words(groups[far], twins[far])}')
    else:
        told += [f'{k!r}: {words(twins[k])}, was {words(groups[k], twins[k])}' for k in moved]
    if groups or twins:
        return told
    heats = [next((a for a in v if a['kind'] == 'heat'), None) for v in drawn]
    if None not in heats:
        # Rows and columns by their labels, or by their names in the table, or by their place
        tables = [_given(v.figure._calls[k])['data'] for v, k in (was, now)]
        sides = [[list(map(str, a[k] or getattr(t, other, range(a['m'].shape[n])))) for n, (k, other) in enumerate((
            ('rows', 'index'), ('columns', 'columns')))] for a, t in zip(heats, tables)]
        for what, a, b in zip(('row', 'column'), *sides):
            for said, names in (('gone', [k for k in a if k not in b]), ('new', [k for k in b if k not in a])):
                told += [f'{_many(len(names), what, said)}: {_few(names)}'] if names else []
        cells = [{(r, c): float(a['m'][y][x]) for y, r in enumerate(v[0]) for x, c in enumerate(v[1])} for a, v in zip(
            heats, sides)]
        both = [k for k in cells[1] if k in cells[0]]
        moved = [k for k in both if not _alike(cells[0][k], cells[1][k])]
        if moved:
            far = max(moved, key = lambda k: np.nan_to_num(abs(cells[1][k] - cells[0][k]), nan = math.inf))
            told.append(f'{len(moved)} of {len(both)} cells changed, {far[0]!r} by {far[1]!r} the most: '
                        f'{cells[1][far]:.4g}, was {cells[0][far]:.4g}')
        return told
    bare = [[a for a in v if not named or a.get('names') is None] for v in drawn]
    at = [sorted((float(x), float(y)) for a in v if a['kind'] == 'points' for x, y in zip(a['x'], a['y'])) for v in
          bare]
    if all(at) and len(at[0]) != len(at[1]):
        told.append(f'{len(at[1])} points, were {len(at[0])}')
    elif all(at) and at[0] != at[1]:
        told.append(f'{len({*at[1]} - {*at[0]})} of {len(at[1])} points moved')
    lines = [{', '.join(map(str, a.get('names') or ())) or names.get(id(a), ''): a for a in v if a['kind'] == 'line'}
             for v, names in zip(drawn, (ax._series(), twin._series()))]
    told += [f'the line of {k!r} is gone' for k in lines[0] if k and k not in lines[1]]
    told += [f'the line of {k!r} is new' for k in lines[1] if k and k not in lines[0]]
    for k in [k for k in lines[1] if k in lines[0]]:
        x, y, w, v = (_floats(a[n]) for a in (lines[0][k], lines[1][k]) for n in 'xy')
        said = f'the line of {k!r}' if k else 'the line'
        ends = [_span((np.nanmin(u), np.nanmax(u))) if np.isfinite(u).any() else 'nowhere' for u in (x, w)]
        if not np.array_equal(x, w, equal_nan = True):
            told.append(f'{said} ' + (f'goes from {along} = {ends[1]}, and went from {ends[0]}' if ends[0] != ends[1]
                                      else 'goes through other points'))
        elif not np.array_equal(y, v, equal_nan = True):
            far = int(np.argmax(np.nan_to_num(np.abs(v - y), nan = -1.0)))
            told.append(f'{said} changed, at {along} = {w[far]:.4g} the most: {v[far]:.4g}, was {y[far]:.4g}')
    return told or ['shows other data'] * (bool(bare[1]) and not _alike(_drawn(ax, {i}), _drawn(twin, {j})))


def _looks(old, i, new, j):
    """The arguments that say how a call's marks look, and no data, in which call `i` of one figure differs from call
    `j` of another, each as its name, what it was, and what it is."""
    def plain(v):
        return (all(map(plain, v.values() if isinstance(v, dict) else v)) if isinstance(v, (list, tuple, dict)) else
                v is None or isinstance(v, (str, numbers.Number, np.bool_)))
    found, takes = [], inspect.signature(getattr(Axes, old._calls[i][1])).parameters
    given = [_given(f._calls[k]) for f, k in ((old, i), (new, j))]
    # A dendrogram's n counts its leaves, and of a schematic _moved tells these
    hidden = PLACING + {'dendrogram': ('n', ), 'schematic': (
        'steps', 'links', 'notes', 'colors', 'plots', 'glyphs')}.get(old._calls[i][1], ())
    for what in dict.fromkeys(k for v in given for k in v if k not in hidden):
        a, b = (v.get(what, takes[what].default if what in takes else None) for v in given)
        # Values of the points, one each, are data too, while columns are told by name
        if plain([a, b]) and (what not in VALUED or not np.ndim(a) and not np.ndim(b)) and not _alike(a, b):
            found.append((what, a, b))
    return found


def compare(old, new):
    """What changed from one version of a figure to another, in a sentence each, as a list that is empty where nothing
    did: the page, its texts, palette, and medium, and for each plot its names, limits, and groups, the value and the
    number of each group that changed, points that moved, came, or went, annotations, brackets, and how marks look.
    `old` and `new` are figures, or files that viscose saved."""
    old, new = (v if isinstance(v, Figure) else _open(v) for v in (old, new))
    across, found = _across(old, new), []
    def differ(where, what, was, now, verb = 'was'):
        if _alike(was, now):
            return
        if isinstance(was, str) and isinstance(now, str) and min(len(was), len(now)) > 60:
            # Of two long texts, from shortly before they part
            same = next((k for k, (a, b) in enumerate(zip(was, now)) if a != b), min(len(was), len(now)))
            start = was.rfind(' ', 0, max(same - 12, 0)) + 1
            was, now = ('...' * (start > 0) + v[start:] for v in (was, now))
        found.append(f'{where}{what}: {_told(now)}, {verb} {_told(was)}')
    differ('', 'palette', old.pal.name, new.pal.name)
    differ('', 'medium', *(f._medium and f._medium.name for f in (old, new)))
    sizes = [' × '.join(f'{v / 72.0:.3g}' for v in f._base) + ' in' for f in (old, new)]
    found += [f'page: {sizes[1]}, was {sizes[0]}'] * (sizes[0] != sizes[1])
    for what, key in (('title', '_title'), ('subtitle', '_subtitle'), ('alt text', '_alt')):
        differ('', f"the page's {what}" if what != 'alt text' else what, *(getattr(f, key) or '' for f in (old, new)))
    texts = [[t['s'] for t in f._texts if not t.get('lead')] for f in (old, new)]
    for said, a, b in (('gone', *texts), ('new', *texts[::-1])):
        found += [f'the text {k!r} on the page is {said}' for k in a if k not in b]
    for said in dict.fromkeys(texts[1]):
        # Those that say the same, each with its like
        for a, b in zip(*([t for t in f._texts if not t.get('lead') and t['s'] == said] for f in (old, new))):
            for what in ('title', 'subtitle', 'size', 'color', 'bold', 'rotation'):
                differ(f'the text {said!r} on the page, ', what, a.get(what), b.get(what))
            if old._base == new._base and any(a.get(k) != b.get(k) for k in ('x', 'y', 'unit', 'ha', 'va', 'width')):
                found.append(f'the text {said!r} on the page is placed otherwise')
    heads = [{frozenset(f.axes.index(a) for a in t['panel']): t for t in f._texts if t.get('lead')} for f in (old, new)]
    for own, t in heads[0].items():
        twin = heads[1].get(frozenset(across.get(i) for i in own))
        if twin:
            where = _where(new, min(across[i] for i in own))
            for what, key in (('heading', 'title'), ('subtitle', 'subtitle'), ("letter's size", 'size')):
                differ(where, f'the {what}', *(v.get(key) or '' if key != 'size' else v[key] for v in (t, twin)))
    if not old._made and not new._made and old._grid and new._grid and old._grid[:2] == new._grid[:2]:
        for what, k in (('widths of the columns', 2), ('heights of the rows', 3)):
            differ('', f'the {what}', *([round(float(v) / sum(f._grid[k]), 3) for v in f._grid[k]] for f in (old, new)))
    for said, f, known in (('gone', old, across), ('new', new, across.values())):
        found += [(_where(f, i)[:-2] or f'plot {i + 1}') + f' is {said}' for i in range(len(f.axes)) if i not in known]
    mine, theirs = _addresses(old), _addresses(new)
    order = [j for own in _letters(new).values() for j in own]
    for i, j in sorted(across.items(), key = lambda v: order.index(v[1]) if v[1] in order else v[1]):
        ax, twin, where = old.axes[i], new.axes[j], _where(new, j)
        if where != (before := _where(old, i)) and where and before and not new._maker:
            found.append(f'{where[:-2]} was {before[:-2]}')
        differ(where, 'title', ax._title_raw or '', twin._title_raw or '')
        differ(where, "the title's size", ax._title_fixed, twin._title_fixed)
        differ(where, 'the turn of the x tick labels', ax._xrot, twin._xrot)
        if (ax.grid_on != ax.pal.grid) != (twin.grid_on != twin.pal.grid):
            # Not one that only comes or goes with the palette
            differ(where, 'the grid', ax.grid_on, twin.grid_on)
        differ(where, 'the axis lines set by hand', ax._spine_set, twin._spine_set)
        for axis in 'xy':
            differ(where, f"the {axis} axis's name", *(getattr(v, axis + 'label') or '' for v in (ax, twin)))
            differ(where, f'the {axis} scale', *(getattr(v, f'_{axis}scale') for v in (ax, twin)))
            differ(where, f"the size of the {axis} axis's name", *(v._label_size[axis] for v in (ax, twin)))
            differ(where, f'the size of the {axis} tick labels', *(v._tick_opts[axis].get('labelsize', v._tick_size)
                                                                   for v in (ax, twin)))
            differ(where, f'the bold {axis} tick labels', *(getattr(v, f'_{axis}emph') for v in (ax, twin)))
            # With which of the plots on both figures they share it
            mates = {across.get(old.axes.index(v)) for v in ax._share[axis]}, {*map(new.axes.index, twin._share[axis])}
            mates = [len(v & {*across.values()}) > 1 for v in mates]
            if mates[0] != mates[1]:
                found.append(f'{where}the {axis} axis is {"shared now" if mates[1] else "no longer shared"}')
            # Limits and tick labels given by hand, as a heatmap sets its own
            for what, key, side in (('limits', 'lim', 'lim'), ('tick labels', 'tl', 'ticks')):
                a, b = (getattr(v, f'_{axis}{key}') if any(c[0] is v and c[1] in ('set', f'set_{axis}{side}') for c in
                                                           f._calls) else None for f, v in ((old, ax), (new, twin)))
                if key == 'tl':
                    # Of names and their labels, the labels that are not just the names
                    a, b = ([u for u in v or () if str(u) not in _known(w)] for v, w in ((a, ax), (b, twin)))
                a, b = ('as the data make them' if not v or not any(u is not None for u in v) else _span(
                    v) if key == 'lim' else _few(v) for v in (a, b))
                found += [f'{where}the {axis} {what}: {b}, were {a}'] * (a != b)
        taken, gone = {}, {}
        for k, address in enumerate(mine):
            if address[0] != i or address[1] in SHOWN:
                continue
            spot = _spot(address, j, theirs)[0]
            if spot is None and not address[7]:
                # Where there are more or fewer calls of one method now, the next that looks as this one does
                spot = next((n for n, v in enumerate(theirs) if v[:2] == [j, address[1]] and not v[7] and (
                    n not in taken.values()) and not _looks(old, k, new, n)), None)
            if spot is None or spot in taken.values():
                gone.setdefault(address[1], []).append(k)
            else:
                taken[k] = spot
        fresh = {}
        for k, address in enumerate(theirs):
            if address[0] == j and address[1] not in SHOWN and k not in taken.values():
                fresh.setdefault(address[1], []).append(k)
        for said, f, left in (('gone', old, gone), ('new', new, fresh)):
            for method, calls in left.items():
                given = [_given(f._calls[k]) for k in calls]
                names = [v.get('s' if method in ('annotate', 'text') else 'label') for v in given]
                if method == 'bracket':
                    names = [' – '.join(', '.join(map(str, u)) if isinstance(u, tuple) else str(u) for u in (
                        v['x0'], v['x1'])) for v in given]
                names = [v for v in names if v]
                what = {'annotate': 'annotation'}.get(method, method)
                found.append(f'{where}{_many(len(calls), what, said)}' + (f': {_few(names)}' if names else ''))
        points, before = _named(twin), _named(ax)
        if points and before:
            # Points with names, wherever they went: a gene that became significant went from one series to another
            renamed = {_given(old._calls[k]).get('label'): _given(new._calls[n]).get('label') for k, n in taken.items()}
            was = {k: (renamed.get(v[0], v[0]), *v[1:]) for k, v in before.items()}
            for said, a, b in (('gone', was, points), ('new', points, was)):
                left = [k for k in a if k not in b]
                found += [f'{where}{_many(len(left), "point", said)}: {_few(left)}'] if left else []
            went = {}
            for k in points:
                if k in was and points[k][0] != was[k][0]:
                    went.setdefault((was[k][0], points[k][0]), []).append(k)
            found += [f'{where}{_many(len(v), "point")} went from {a!r} to {b!r}: {_few(v)}' for (a, b), v in
                      went.items()]
            moved = [k for k in points if k in was and not _alike(points[k][1:], was[k][1:])]
            if moved:
                # The farthest by the span of each axis
                span = [max(np.ptp([v[n] for v in was.values()]), 1e-300) for n in (1, 2)]
                far = max(moved, key = lambda k: sum(((points[k][n] - was[k][n]) / span[n - 1]) ** 2 for n in (1, 2)))
                found.append(f'{where}{len(moved)} of {len(points)} points moved, {far!r} the farthest: to '
                             '({:.4g}, {:.4g}), from ({:.4g}, {:.4g})'.format(*points[far][1:], *was[far][1:]))
        for k, spot in taken.items():
            method, given, now = mine[k][1], _given(old._calls[k]), _given(new._calls[spot])
            name = str(now.get('label') or '')
            lead = where + method + (f' {name!r}' if name else '') + ', '
            if method == 'bracket':
                said = [next((a['s'] for a in v.artists if a['kind'] == 'bracket' and a.get('call') == n), '') for
                        v, n in ((ax, k), (twin, spot))]
                differ(where, f'the bracket over {now["x0"]!r} and {now["x1"]!r}', *said)
                continue
            if method in DRAWN or method == 'schematic':
                told = _moved((ax, k), (twin, spot), twin.xlabel or 'x', bool(points and before))
                found += [f'{lead[:-2]} {v}' if v.startswith('shows') else f'{lead}{v}' for v in told]
            elif method in ('annotate', 'text'):
                lead = f'{where}the label {str(now.get("s"))!r}, '
            shades = [_shades(*v) for v in ((old, k), (new, spot))]
            if old.pal.name == new.pal.name:
                for v in shades[1]:
                    differ(lead, f'color of {v!r}', *(_css(u.get(v, shades[1][v])) for u in shades))
            looks = _looks(old, k, new, spot)
            if method == 'annotate' and any(v[0] in BESIDE for v in looks):
                found.append(f'{lead[:-2]} is placed otherwise')
            for what, a, b in looks:
                # The groups themselves tell of their colors and order
                if (not shades[1] or what not in ('colors', 'order', 'hue_order')) and (
                        method != 'annotate' or what not in BESIDE):
                    differ(lead, 'text' if what == 's' and method in ('annotate', 'text') else what, a, b)
            if (given.get('label') or '') != name:
                found.append(f'{where}{method} {name!r} was {_told(given.get("label"))}')
    return [v[0].upper() + v[1:] for v in dict.fromkeys(found)]
