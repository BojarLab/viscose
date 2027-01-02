"""What a journal asks for beside a figure: the numbers behind its panels, which Figure.source_data and vc.source_data
write, and the half of its legend that says what its marks mean, which Figure.legend_text drafts."""
import collections
import csv
import datetime
import io
import itertools
import math
import numbers
import re
import warnings
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr
import numpy as np
from . import text
from .axes import _band_levels, _column, _date, _days, _error_kind, _graph, _listed, _missing, _percents, _plain
from .figure import Figure, _css, open as _open
from .revision import _given, _letters

# A panel's letter as written on a page, and a number as a tick label writes it
LETTER = re.compile(r'\(?([A-Za-z])\)?[.:]?')
NUMERIC = re.compile(r'[-+−]?[\d.,]+\s?(%|[a-zµ]{0,3})?')
# The plots of groups of values along an axis
GROUPED = ('boxplot', 'stripplot', 'violinplot', 'barplot', 'pointplot')
# The plots of how the values along one axis are distributed
DISTRIBUTED = {'hist', 'kdeplot', 'ecdfplot'}
# The p-values that stars stand for, as in vc.stars
STARS = (0.05, 0.01, 0.001)
# How many groups a legend lists the number of values for, one by one
COUNTED = 12
# What a key written by hand shows a color with
SWATCHES = ('●', '■', '▲', '▼', '◆', '•', '▪', '○', '–', '—')
# The rows and columns that Excel takes, and the characters it has no room for in a sheet's name
SHEET = (1048576, 16384)
UNNAMED = re.compile(r'[\[\]:*?/\\]')
UNPRINTED = re.compile('[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]')
# How journals write statistics: the standard deviation, the standard error, and p
WRITTEN = {'nature': ('s.d.', 's.e.m.', 'P'), 'ncomms': ('s.d.', 's.e.m.', 'P'), 'science': ('SD', 'SEM', 'P')}
# The parts of a Word file and of an Excel file that are the same in each
RELATED = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">%s</Relationships>'
RELATION = ('<Relationship Id="rId%d" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/%s" '
            'Target="%s"/>')
TYPES = ('<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" '
         'ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" '
         'ContentType="application/xml"/>%s</Types>')
TYPE = '<Override PartName="/%s" ContentType="application/vnd.openxmlformats-officedocument.%s+xml"/>'
HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
# Cells in bold, dates, and times, in the font that Excel starts a workbook with
STYLES = ('<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><numFmts count="2"><numFmt '
          'numFmtId="164" formatCode="yyyy\\-mm\\-dd"/><numFmt numFmtId="165" formatCode="yyyy\\-mm\\-dd\\ hh:mm:ss"/>'
          '</numFmts><fonts count="2"><font><sz val="11"/><name val="Aptos Narrow"/></font><font><b/><sz val="11"/>'
          '<name val="Aptos Narrow"/></font></fonts><fills count="2"><fill><patternFill patternType="none"/></fill>'
          '<fill><patternFill patternType="gray125"/></fill></fills><borders count="1"><border/></borders>'
          '<cellStyleXfs count="1"><xf/></cellStyleXfs><cellXfs count="4"><xf/><xf fontId="1" applyFont="1"/><xf '
          'numFmtId="164" applyNumberFormat="1"/><xf numFmtId="165" applyNumberFormat="1"/></cellXfs></styleSheet>')


class SourceData(dict):
    """The numbers behind a figure, as {sheet: {table: {column: values}}}, a sheet per panel. `about` holds what each
    sheet says over its tables: the panel's heading and what its marks mean."""
    def __init__(self, sheets = (), about = None):
        super().__init__(sheets)
        self.about = about or {}

    def __repr__(self):
        return '\n'.join(f'{sheet}: ' + '; '.join(
            f'{name} ({max(map(len, cols.values()), default = 0):,} x {len(cols)}: {_listed(cols)})'
            for name, cols in tables.items()) for sheet, tables in self.items())

    def save(self, path):
        """Write the tables as an Excel workbook (.xlsx), a sheet per panel with its tables side by side, or as a .zip
        of CSV files, one per table, which also takes what is too long for Excel. Returns the path."""
        path = Path(path)
        if path.suffix.lower() not in ('.xlsx', '.zip'):
            raise ValueError(f"Source data are written as .xlsx or as a .zip of CSV files, got '{path.name}'")
        if not self:
            raise ValueError('The figure draws nothing that has numbers behind it')
        path.write_bytes(_workbook(self) if path.suffix.lower() == '.xlsx' else _packed({
            _unused(f"{sheet}{', ' + name if len(tables) > 1 else ''}", set(), 120) + '.csv': _as_csv(cols)
            for sheet, tables in self.items() for name, cols in tables.items()}))
        return path


# --- files ---
def _packed(parts):
    """A zip of files by name, the same bytes each time."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in parts.items():
            z.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), data.encode('utf-8'), zipfile.ZIP_DEFLATED)
    return out.getvalue()


def _as_csv(cols):
    """A table as CSV, with the mark at its start by which Excel knows UTF-8."""
    out = io.StringIO()
    rows = csv.writer(out, lineterminator = '\r\n')
    rows.writerow(cols)
    rows.writerows(itertools.zip_longest(*cols.values()))
    return '\ufeff' + out.getvalue()


def _unused(name, taken, most = 31):
    """A sheet's or a file's name without what none takes, cut to `most` characters and apart from those `taken`."""
    name = UNNAMED.sub(' ', name).strip(" '") or 'Figure'
    found, k = name[:most], 1
    while found.lower() in taken:
        k += 1
        found = f'{name[:most - len(str(k)) - 1]} {k}'
    taken.add(found.lower())
    return found


def _workbook(data):
    """An Excel workbook: per sheet the panel's name and heading, what its marks mean, and its tables side by side, each
    under its own name. Text stays text, so that a gene called SEPT2 is no date."""
    taken, sheets, letters = set(), [], {}
    for j in range(SHEET[1]):
        k, letters[j] = j + 1, ''
        while k:
            k, r = divmod(k - 1, 26)
            letters[j] = chr(65 + r) + letters[j]
        if j > sum(len(c) + 1 for t in data.values() for c in t.values()):
            break
    def cell(j, i, v, style = 0):
        at = f'{letters[j]}{i}'
        if isinstance(v, (datetime.date, datetime.datetime)):
            timed = isinstance(v, datetime.datetime)
            since = (v if timed else datetime.datetime(v.year, v.month, v.day)) - datetime.datetime(1899, 12, 30)
            return f'<c r="{at}" s="{3 if timed else 2}"><v>{since / datetime.timedelta(days = 1)!r}</v></c>'
        if isinstance(v, (bool, np.bool_)):
            return f'<c r="{at}" t="b"><v>{int(v)}</v></c>'
        if isinstance(v, numbers.Real):
            # Excel has no cell for what is not a number, and numpy's own write themselves with their type
            v = int(v) if isinstance(v, numbers.Integral) else float(v)
            return f'<c r="{at}"><v>{v!r}</v></c>' if math.isfinite(v) else ''
        kept = ' xml:space="preserve"' if v != v.strip() or '\n' in v else ''
        mark = f' s="{style}"' if style else ''
        return f'<c r="{at}" t="inlineStr"{mark}><is><t{kept}>{escape(UNPRINTED.sub("", v[:32767]))}</t></is></c>'
    for sheet, tables in data.items():
        heading, said = data.about.get(sheet, ('', ''))
        rows, widths, at = {1: [cell(0, 1, sheet + (f' | {heading}' if heading else ''), 1)]}, {}, 0
        if said:
            rows[2] = [cell(0, 2, said)]
        for name, cols in tables.items():
            most = max(map(len, cols.values()), default = 0)
            if most + 5 > SHEET[0] or at + len(cols) > SHEET[1]:
                raise ValueError(f'Excel takes {SHEET[0]:,} rows by {SHEET[1]:,} columns, and {name.lower()} of '
                                 f'{sheet} has {most:,} by {len(cols):,}: save it as .zip, which holds CSV files')
            rows.setdefault(4, []).append(cell(at, 4, name, 1))
            for j, (head, values) in enumerate(cols.items(), at):
                rows.setdefault(5, []).append(cell(j, 5, head, 1))
                for i, v in enumerate(values, 6):
                    if v is not None and v != '':
                        rows.setdefault(i, []).append(cell(j, i, v))
                widths[j + 1] = min(max([len(head) + 2, *(len(str(v)) + 1 for v in values[:200])]), 42)
            at += len(cols) + 1
        columns = ''.join(f'<col min="{j}" max="{j}" width="{w}" customWidth="1"/>' for j, w in widths.items())
        sheets.append((_unused(sheet, taken), (
            f'{HEAD}<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><cols>{columns}</cols>'
            '<sheetData>' + ''.join(f'<row r="{i}">{"".join(v)}</row>' for i, v in sorted(rows.items())) +
            '</sheetData></worksheet>')))
    n = len(sheets)
    return _packed({
        '[Content_Types].xml': HEAD + TYPES % (TYPE % ('xl/workbook.xml', 'spreadsheetml.sheet.main') + TYPE % (
            'xl/styles.xml', 'spreadsheetml.styles') + ''.join(TYPE % (
                f'xl/worksheets/sheet{k}.xml', 'spreadsheetml.worksheet') for k in range(1, n + 1))),
        '_rels/.rels': HEAD + RELATED % (RELATION % (1, 'officeDocument', 'xl/workbook.xml')),
        'xl/workbook.xml': f'{HEAD}<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                           'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>' +
                           ''.join(f'<sheet name={quoteattr(k)} sheetId="{i}" r:id="rId{i}"/>' for i, (k, _) in
                                   enumerate(sheets, 1)) + '</sheets></workbook>',
        'xl/_rels/workbook.xml.rels': HEAD + RELATED % (''.join(
            RELATION % (i, 'worksheet', f'worksheets/sheet{i}.xml') for i in range(1, n + 1)) + RELATION % (
                n + 1, 'styles', 'styles.xml')),
        'xl/styles.xml': HEAD + STYLES,
        **{f'xl/worksheets/sheet{i}.xml': v for i, (_, v) in enumerate(sheets, 1)}})


def _document(title, panels):
    """A Word file of a legend, in Aptos: its title and its letters in bold, p and n in italics, and sub- and
    superscripts as the figure has them."""
    def run(said, bold = False, italic = False):
        out = []
        for piece, rise, _ in text.runs(said):
            look = '<w:b/>' * bold + '<w:i/>' * italic + (
                f'<w:vertAlign w:val="{"subscript" if rise < 0 else "superscript"}"/>' if rise else '')
            out.append(f'<w:r><w:rPr>{look}</w:rPr><w:t xml:space="preserve">{escape(piece)}</w:t></w:r>')
        return ''.join(out)
    parts = [run(title + ' ', True)] if title else []
    for letter, said in panels:
        parts += [run(letter + ' ', True)] if letter else []
        for k, piece in enumerate(re.split(r'\b([nNpP])(?= [=<≥])', said + ' ')):
            parts += [run(piece, italic = bool(k % 2))] if piece else []
    return _packed({
        '[Content_Types].xml': HEAD + TYPES % (TYPE % ('word/document.xml', 'wordprocessingml.document.main') +
                                               TYPE % ('word/styles.xml', 'wordprocessingml.styles')),
        '_rels/.rels': HEAD + RELATED % (RELATION % (1, 'officeDocument', 'word/document.xml')),
        'word/_rels/document.xml.rels': HEAD + RELATED % (RELATION % (1, 'styles', 'styles.xml')),
        'word/styles.xml': f'{HEAD}<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                           '<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Aptos" w:hAnsi="Aptos" '
                           'w:eastAsia="Aptos" w:cs="Aptos"/><w:sz w:val="22"/></w:rPr></w:rPrDefault></w:docDefaults>'
                           '</w:styles>',
        'word/document.xml': f'{HEAD}<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/'
                             f'main"><w:body><w:p>{"".join(parts)}</w:p></w:body></w:document>'})


# --- panels ---
def _panels(fig):
    """A figure's panels in the order they read, as (letter, heading, places of its axes): by the letters on its page,
    those of a composed figure and those written there or as titles by hand alike, and by with_data's where it has
    none."""
    composed, n = any(t.get('lead') for t in fig._texts) or bool(fig._made) and fig._made[0] == 'compose', len(fig.axes)
    letter = lambda said: (found := LETTER.fullmatch(str(said or '').strip())) and found[1]
    spot = lambda t: ((t['x'] * 72 / 25.4, fig.height - t['y'] * 72 / 25.4) if t['unit'] == 'mm' else
                      (t['x'] * fig.width, t['y'] * fig.height))
    # A run of the alphabet, as single letters can also name groups
    run = lambda held: held and sorted(map(ord, held)) == list(range(ord(min(held)), ord(min(held)) + len(held)))
    written = {} if composed else {letter(t['s']): t for t in fig._texts if letter(t.get('s'))}
    written, heads = written if run(written) else {}, {}
    titled = [letter(ax._title_raw) for ax in fig.axes if not ax._inset]
    if written:
        found = {k: [] for k in written}
        spots = [spot(t) for t in written.values()]
        for i, ax in enumerate(fig.axes):
            # Under and right of its letter, of which the one nearest to its row counts more than the one beside it, as
            # long names of categories can lie between
            x, y, w, h = ax.rect
            away = [abs(v - y - h) + 0.45 * abs(x - u) + 1e4 * (u > x + w / 2.0) + 1e4 * (v < y + h / 2.0)
                    for u, v in spots]
            found[list(written)[int(np.argmin(away))]].append(i)
        for k, (u, v) in zip(written, spots):
            # A heading written by hand stands right of its letter, on its line
            beside = [t['s'] for t in fig._texts if len(str(t['s'] or '')) > 2 and 0.0 < spot(t)[0] - u < 40.0
                      and abs(spot(t)[1] - v) < 4.0]
            heads[k] = written[k].get('title') or ''.join(beside[:1])
    elif all(titled) and len(titled) > 1 and run(titled) and not composed and not fig._maker:
        found = {k: [fig.axes.index(ax)] for k, ax in zip(titled, [ax for ax in fig.axes if not ax._inset])}
    else:
        found = {letter(k) or k: list(v) for k, v in _letters(fig).items()} or {'': list(range(n))}
        heads = {letter(t['s']) or t['s']: t.get('title') for t in fig._texts if t.get('lead')}
        for k in list(found) if len(found) > 1 and not composed else ():
            # What shows the spread of a plot along its side is part of it
            ax = fig.axes[found[k][0]]
            mates = [fig.axes.index(b) for axis, other in (('x', ax._yticks), ('y', ax._xticks)) if other == [] and
                     not ax._title_raw for b in ax._share[axis] if b is not ax]
            host = next((h for h, own in found.items() if h != k and mates and mates[0] in own), None)
            if host is not None:
                found[host] += found.pop(k)
        if len(found) < n and not composed:
            found = dict(zip([chr(97 + k) for k in range(len(found))] if len(found) > 1 else [''], found.values()))
    for own in found.values():
        own += [i for i, ax in enumerate(fig.axes) if ax._inset and not any(i in v for v in found.values()) and any(
            ax._inset[0] is fig.axes[j] for j in own)]
    found.update({f'Plot {i + 1}': [i] for i in range(n) if not any(i in own for own in found.values())})
    out = []
    for k, own in sorted(found.items()) if written else found.items():
        titles = [ax._title_raw for ax in map(fig.axes.__getitem__, own) if ax._title_raw and not letter(ax._title_raw)]
        # A figure of one panel has its title over the legend
        head = heads.get(k) or (titles[0] if len(titles) == 1 and (k or not fig._title) else '')
        if own:
            out.append((k, str(head).replace('\n', ' '), own))
    return out


def _origins(made, maker, axes, start = 0):
    """For each place among a figure's axes that one call made with others, a facet, an UpSet plot, or a clustermap:
    the call's name, its arguments, and the place among its own."""
    if made and made[0] == 'compose':
        out = {}
        for p in made[3]:
            out.update(_origins(p['made'], p.get('maker'), p['axes'], start))
            start += p['axes']
        return out
    name, given = (made[0], made[1]) if made else (maker[0], maker[1]) if maker else ('', {})
    return {start + k: (name, given, k) for k in range(axes)} if name else {}


# --- what a plot call drew, as tables ---
def _raw(values):
    """A column's values as they came: numbers, text, and dates, None where one is missing."""
    days = _days(values)
    if days is not None:
        return _dated(days)
    return [None if _missing(u) else str(u) if not isinstance(u, numbers.Real) else u.item() if isinstance(
        u, np.generic) else u for u in np.asarray(values, dtype = object).ravel().tolist()]


def _dated(days):
    """Day numbers as dates, or as times where any has one."""
    found = [_date(u) if math.isfinite(u) else None for u in np.ravel(days).tolist()]
    timed = any(u is not None and u.time() != datetime.time() for u in found)
    return [u if u is None or timed else u.date() for u in found]


def _numbers(values):
    return [u if math.isfinite(u) else None for u in np.ravel(np.asarray(values, dtype = float)).tolist()]


def _categories(ax, axis):
    """The categories of an axis by their places, each by the name that a tick written by hand gives it, or else by its
    own."""
    ticks, labels = (ax._xticks, ax._xtl) if axis == 'x' else (ax._yticks, ax._ytl)
    named = {p: s for s, p in ax._cats[axis].items()}
    given = zip(ticks, labels) if named and labels and ticks is not None else ()
    return {**named, **{u: v for u, v in given if u in named and _plain(v)}}


def _cells(ax, axis, values):
    """Places along an axis as a reader reads them: a category by its name, a date as one, and any other number as it
    is."""
    if ax._dated(axis):
        return _dated(np.atleast_1d(values))
    cats = _categories(ax, axis)
    values = np.atleast_1d(np.asarray(values, dtype = float))
    return [_plain(cats[u]) if u in cats else u if math.isfinite(u) else None for u in values.tolist()]


def _again(names):
    """What tells groups of one name apart: a number in order after each name that comes more than once."""
    many, seen = collections.Counter(names), collections.Counter()
    return [f' ({seen[v]})' if many[v] > 1 and not seen.update([v]) else '' for v in names]


def _near(ax, axis, values, line = False):
    """The name of the category nearest to each place along an axis, where its categories were named by hand or points
    are strewn about them, and how far any stands from its own, as a share of their distance; None for an axis of
    numbers, as one with a few names on it still is where marks lie between them, or a `line` passes."""
    values = np.atleast_1d(np.asarray(values, dtype = float))
    ticks, labels = (ax._xticks, ax._xtl) if axis == 'x' else (ax._yticks, ax._ytl)
    named, most = _categories(ax, axis), 0.5
    if not named and labels and ticks is not None and not ax._dated(axis):
        most = 0.4
        said = list(map(_plain, labels))
        named = {float(u): v + again * bool(v) for u, v, again in zip(ticks, said, _again(said))}
    known = values[np.isfinite(values)]
    plain = sum(bool(NUMERIC.fullmatch(v) or not v) for v in named.values())
    if not named or not known.size or 2 * plain > len(named):
        return None
    spots = np.sort(np.array([*named], dtype = float))
    gap = np.diff(spots).min() if len(spots) > 1 else 1.0
    near = [spots[int(np.argmin(np.abs(spots - u)))] if math.isfinite(u) else None for u in values.tolist()]
    off = np.array([abs(u - v) for u, v in zip(values.tolist(), near) if v is not None])
    passed = collections.Counter(v for u, v in {*zip(values.tolist(), near)} if v is not None).most_common(1)[0][1]
    return None if off.max() > most * gap or line and most < 0.5 and passed > 2 else (
        [v if v is None else _plain(named[v]) for v in near], off.max() / gap if off.max() > 1e-9 else 0.0)


def _head(ax, axis, given = None, other = None):
    """What a column of values along an axis is called: the axis's name as the figure has it, or the table's column, or
    `other`."""
    label = next((v for b in (ax, *ax._share[axis]) if (v := _plain(getattr(b, axis + 'label')))), '')
    return label or (given if isinstance(given, str) else other or axis)


def _placed(ax, axis, values, given = None, strewn = False, line = False):
    """The columns that say where marks stand along an axis: its value, or the name of its group, with the place where
    marks stand side by side in one, unless they are `strewn` about it as points are. `line` is as in _near."""
    found = _near(ax, axis, values, line)
    if found is None:
        return {_head(ax, axis, given): _cells(ax, axis, values)}
    places = np.round(np.asarray(values, dtype = float), 6)
    aside = found[1] and not (strewn and found[1] <= 0.4 and 2 * len(np.unique(places)) > len(places))
    return {_head(ax, axis, given, 'Group'): found[0],
            **({f'Position along {axis}': _numbers(values)} if aside else {})}


def _series(ax):
    """What the legend calls each artist."""
    return {id(a): ax.legend_items[k][0] for found in (ax._sources, ax._members) for k, own in found.items()
            for a in own if k < len(ax.legend_items)}


def _keyed(ax, chosen):
    """The names that a figure's keys give the colors of one of its axes: those of its own legend or of one for several
    axes, those of any panel's for a color that was `chosen` by hand, as the next one in turn says nothing, and those
    written by hand as a dot and the name beside it; a color with two names has none."""
    fig = ax.figure
    found = [(_css(v[1]), _plain(v[0])) for b in fig.axes if chosen or any(u is ax for u in b._served)
             for v in [*b.legend_items, *(b._legend_given or ())] if v[1] is not None]
    dots = [t for t in fig._texts if t.get('s') in SWATCHES and t.get('color') is not None]
    for dot in dots:
        wide = 20.0 * 25.4 / 72.0 if dot['unit'] == 'mm' else 20.0 / fig.width
        beside = [(t['x'], t['s']) for t in fig._texts if t['unit'] == dot['unit'] and 0.0 < t['x'] - dot['x'] < wide
                  and abs(t['y'] - dot['y']) < 0.1 * wide]
        found += [(_css(fig.pal.color(dot['color'])), _plain(min(beside)[1]))] if beside else []
    names = {}
    for rgb, name in found:
        names.setdefault(rgb, set()).add(name)
    return {rgb: v.pop() for rgb, v in names.items() if len(v) == 1}


def _told(ax, a, n, what = None):
    """The columns that tell one call's marks from another's: what the legend calls them, their color, and, for marks
    that take several rows each, such as a 'Line', which of them it is."""
    rgb = a.get('rgb')
    shades = ([None if v is None else _css(v) for v in rgb] if isinstance(rgb, list) else
              [_css(rgb or a['edge'][0]) if rgb or a.get('edge') else None] * n)
    given = _given(ax.figure._calls[a['call']]) if 'call' in a else {}
    label, keyed = _series(ax).get(id(a)), _keyed(ax, given.get('color') is not None)
    return {**({what: [a['order']] * n} if what else {}),
            'Series': [_plain(label) if label else keyed.get(v) for v in shades], 'Color': shades}


def _long(ax, given, keys, other = None, grouped = False):
    """The columns of long-form data that a call draws, row by row, without the rows that it leaves out, as those of no
    group where it draws by group alone (`grouped`), and under its label where no hue tells its groups apart."""
    data, cols, kept = given.get('data'), {}, None
    called = {'hue': 'Group', 'style': 'Shape', 'size': 'Size', 'names': 'Name', 'c': 'Color scale'}
    for k in keys:
        v = given.get(k)
        if v is None:
            continue
        raw = _raw(_column(data, v))
        on = np.array([u is not None and not (isinstance(u, float) and not math.isfinite(u)) for u in raw], bool)
        chosen = given.get({'hue': 'hue_order', 'x': 'order'}.get(k))
        if chosen is not None:
            on &= np.isin(np.array([str(u) for u in raw], dtype = object), [str(u) for u in chosen])
        if k in 'xy' or chosen is not None or k == 'hue' and grouped:
            kept = on if kept is None else kept & on
        head = (_head(ax, k, v, other) if k in 'xy' else v if isinstance(v, str) else
                given.get(k + '_label') or called[k])
        while head in cols:
            head += ' '
        cols[head] = raw
    if cols and grouped and given.get('label') and given.get('hue') is None:
        cols = {'Series': [_plain(given['label'])] * len(raw), **cols}
    return {k: [u for u, on in zip(v, kept) if on] for k, v in cols.items()}


def _groups_of(ax, a, along):
    """The groups of a plot as a reader reads them, as (category, hue level), also where ticks named them by hand."""
    groups, cats, shown = [(str(c), str(h)) for c, h in a['groups']], ax._cats[along], _categories(ax, along)
    if any(h for _, h in groups) or {c for c, _ in groups} <= {*cats}:
        return [(_plain(shown[cats[c]] if c in cats else c) + again, _plain(h)) for (c, h), again in zip(
            groups, _again(groups))]
    named = (_near(ax, along, a['x']) or [_cells(ax, along, a['x'])])[0]
    if len(set(named)) < len(named) and [c for c, _ in groups] != list(map(str, range(len(groups)))):
        # Several groups at one tick go by their labels, where they have any but their number
        return groups
    return [(v if isinstance(v, str) else '' if len(named) == 1 else f'{v:g}', '') for v in named]


def _samples_of(ax, method, given, own):
    """Every value of a plot of groups, by group and sample, and what the plot makes of them."""
    a = next((a for a in own if 'values' in a), None)
    if a is None:
        # Bars or estimates alone keep no values, which the same call with points has
        again = Figure(palette = ax.pal).add_subplot()
        asked = {k: v for k, v in given.items() if k not in ('self', 'joined')}
        getattr(again, method)(**{**asked, 'points': True, 'legend': False})
        a = next(a for a in again.artists if 'values' in a)
    along, up = 'yx' if a['horizontal'] else 'xy'
    hue = given.get('hue')
    groups = _groups_of(ax, a, along)
    group, value = _head(ax, along, given.get(along), 'Group'), _head(ax, up, given.get(up), 'Value')
    level = hue if isinstance(hue, str) and hue != group else 'Hue' if group != 'Hue' else 'Level'
    def cut(values, each):
        named = {head: [groups[i][j] for i, n in enumerate(each) for _ in range(n)]
                 for j, head in enumerate((group, level))}
        return {k: v for k, v in (named | values).items() if k == value or any(u not in (None, '') for u in v)}
    each = list(map(len, a['values']))
    tags = a.get('names') or [None] * len(each)
    if a.get('units') is not None and all(t is None for t in tags):
        tags = [[f'{u + 1}' for u in v.tolist()] for v in a['units']]
    name = given['names'] if isinstance(given.get('names'), str) else 'Sample'
    # Of groups given by their numbers, only the values beyond the whiskers are known, and not how many there are
    told = a.get('given')
    called = [None if t is None or _missing(t[j]) else str(t[j]) for t, n in zip(tags, each) for j in range(n)]
    yield 'Values beyond the whiskers' if told else 'Values', cut({name: called, value: [
        u for v in a['values'] for u in v.tolist()]}, each)
    held = [i for i, n in enumerate(each) if n or told]
    ones = [int(i in held) for i in range(len(each))]
    est = next((b for b in own if b['kind'] == 'interval'), None)
    if est is not None:
        found = _estimates(est['words'], *(np.asarray(est[k])[held] for k in ('est', 'lo', 'hi')))
        yield found[0], cut({'n': [each[i] for i in held], **found[1]}, ones)
    if told and method == 'violinplot':
        outlines = a['shapes']
        yield 'Outlines', cut({value: [u for at, _ in outlines for u in at.tolist()], 'Half width': [
            u for _, half in outlines for u in half.tolist()]}, [len(at) for at, _ in outlines])
    if est is None and (method == 'boxplot' or method == 'violinplot' and a['inner'] == 'box'):
        stats = [a['stats'][i] for i in held]
        picked = ((0, 'Lower whisker'), (1, 'First quartile'), (2, 'Median'), (3, 'Third quartile'),
                  (4, 'Upper whisker'))[slice(1, 4) if method == 'violinplot' else slice(None)]
        counts = {} if told else {'n': [each[i] for i in held]}
        yield 'Quartiles', cut({**counts, **{k: [float(s[j]) for s in stats] for j, k in picked}},
                               ones)


def _estimates(words, est, lo, hi):
    """A table's name and columns for estimates and what lies around them, if anything does."""
    what, around = words
    around = around if np.isfinite(np.asarray(lo, dtype = float)).any() else None
    cols = {what.capitalize(): _numbers(est)}
    if around in ('SD', 'SEM'):
        cols[around] = _numbers(np.asarray(hi) - est)
    elif around:
        ends = ('First quartile', 'Third quartile') if around == 'quartiles' else (f'{around}, lower',
                                                                                   f'{around}, upper')
        cols.update(zip(ends, map(_numbers, (lo, hi))))
    return what.capitalize() + (f' and {around}' if around else ''), cols


def _steps(band, levels):
    """The ends of the steps within a confidence band, as columns."""
    return {f'{v:g}% CI, {end}': _numbers(u) for v, ends in zip(levels, band['within'] if band else ())
            for end, u in zip(('lower', 'upper'), ends)}


def _of_lineplot(ax, method, given, own):
    """Every value along x, and the line through them with its interval."""
    data, y, hue = given.get('data'), given.get('y'), given.get('hue')
    tables = {'': y} if data is None and np.ndim(y) == 2 else data if isinstance(data, dict) and y is None else None
    head, value = _head(ax, 'x', given.get('x')), _head(ax, 'y', y)
    level = hue if isinstance(hue, str) else 'Series'
    if tables is None:
        found = _long(ax, given, ('hue', 'x', 'names', 'y'), grouped = True)
        yield 'Values', {level if k == 'Group' else k: v for k, v in found.items()}
    else:
        rows = []
        for k, v in tables.items():
            v = np.asarray(v, dtype = float)
            v = v[:, None] if v.ndim == 1 else v
            at = _raw(np.arange(len(v)) if given.get('x') is None else given['x'])
            rows += [(str(k) or None, at[i], str(j + 1), float(v[i, j])) for i, j in np.argwhere(np.isfinite(v))]
        yield 'Values', dict(zip((level, head, 'Replicate', value), map(list, zip(*rows))))
    kind, percent, steps = _band_levels(given.get('estimator', 'mean'), given.get('errorbar', 'ci'))
    around = {'sd': 'SD', 'sem': 'SEM', 'ci': f'{percent:g}% CI', 'iqr': 'quartiles'}.get(kind)
    named = _series(ax)
    # The line of each sample, where they are paired, lies under the one through the means
    for line in (a for a in own if a['kind'] == 'line' and a['z'] == given.get('z', 4)):
        mates = [a for k, v in ax._members.items() if any(b is line for b in v) for a in v] or own
        lo, hi = np.full((2, len(line['x'])), np.nan)
        for a in mates:
            if a['kind'] in ('band', 'interval'):
                low, high = (a['y1'], a['y2']) if a['kind'] == 'band' else (a['lo'], a['hi'])
                lo, hi = np.where(np.isfinite(low), low, lo), np.where(np.isfinite(high), high, hi)
        said, cols = _estimates((given.get('estimator', 'mean'), around), line['y'], lo, hi)
        cols.update(_steps(next((a for a in mates if a['kind'] == 'band'), None), steps))
        label = named.get(id(line))
        yield said, {level: [label] * len(line['x']), head: _cells(ax, 'x', line['x']), **cols}


def _of_scatter(ax, method, given, own):
    cols = _long(ax, given, ('names', 'hue', 'style', 'size', 'c', 'x', 'y'))
    a = next((a for a in own if a['kind'] == 'points'), None)
    if a is None or not cols:
        return
    n = len(next(iter(cols.values())))
    if given.get('c') is not None:
        # By what the color bar calls it
        bar = _scaled(ax)
        cols = {bar if bar and k == 'Color scale' else k: v for k, v in cols.items()}
    for axis in 'xy':
        head = _head(ax, axis, given.get(axis))
        found = cols.get(head)
        if found and all(isinstance(v, numbers.Real) for v in found) and _near(ax, axis, found):
            place = _placed(ax, axis, found, given.get(axis), strewn = True)
            cols = {u: w for k, v in cols.items() for u, w in (place.items() if k == head else [(k, v)])}
    told = {} if any(given.get(k) is not None for k in ('hue', 'c')) else _told(ax, a, n)
    several = [b for b in own if b['kind'] == 'points']
    if told and len(several) > 1:
        # A color for each point
        shades = {(u, v): _css(b['rgb'] or b['edge'][0]) for b in several for u, v in zip(
            np.atleast_1d(b['x']).tolist(), np.atleast_1d(b['y']).tolist())}
        at = zip(*(np.atleast_1d(ax._at(_column(given.get('data'), given[k]), k)).tolist() for k in 'xy'))
        told['Color'] = [shades.get(v) for v in at if all(map(math.isfinite, v))]
    joined = given.get('joined')
    if joined:
        at = zip(*(np.round(np.atleast_1d(ax._at(_column(given.get('data'), given[k]), k)), 9).tolist() for k in 'xy'))
        told['Joined by line'] = [joined.get(v) for v in at if all(map(math.isfinite, v))]
    yield 'Points', {**told, **cols}


def _scaled(ax):
    """What the color bar of an axes' scale calls it, '' without one."""
    return next((_plain(b._cbar['label']) for b in ax.figure.axes if b._cbar and b._cbar['source'] is ax), '')


def _of_lines(ax, method, given, own):
    for a in own:
        if a['kind'] != 'line' or a['frac']:
            continue
        n, name = len(a['x']), a['names']
        named = {'Name': [' and '.join(map(_plain, name))] * n} if name else {}
        if method == 'step':
            x, y = (np.atleast_1d(ax._at(_column(given.get('data'), given[k]), k)) for k in 'xy')
            yield 'Steps', {**_told(ax, a, len(x), 'Line'), **named, _head(ax, 'x', given['x']): _cells(ax, 'x', x),
                            _head(ax, 'y', given['y']): _cells(ax, 'y', y)}
            continue
        told = _told(ax, a, n, 'Line')
        if given.get('c') is not None:
            # Along its way it takes the colors of a scale, whose values stand for them, by what the color bar calls it
            told['Color'] = [None] * n
            named[_scaled(ax) or (given['c'] if isinstance(given['c'], str) else 'Color scale')] = _raw(
                _column(given.get('data'), given['c']))
        yield 'Lines', {**told, **named, **_placed(ax, 'x', a['x'], given.get('x'), line = True),
                        **_placed(ax, 'y', a['y'], given.get('y'), line = True)}


def _of_bars(ax, method, given, own):
    hue = given.get('hue')
    for k, a in enumerate(own):
        if a['kind'] != 'bars':
            continue
        along, up = 'yx' if a['horizontal'] else 'xy'
        n, value = len(a['x']), _head(ax, up, given.get('width' if a['horizontal'] else 'height'), 'Value')
        if a.get('groups'):
            cols = {_head(ax, along, given.get(along), 'Group'): [c for c, _ in a['groups']],
                    hue if isinstance(hue, str) else 'Hue': [h for _, h in a['groups']]}
        else:
            cols = {**_told(ax, a, n), **_placed(ax, along, a['x'], given.get(along))}
            if isinstance(hue, str) and a['stacked']:
                cols = {hue: cols.pop('Series'), **{u: v for u, v in cols.items() if u != 'Color'}}
        if np.any(a['b']) and not a['stacked'] or ax._dated(up):
            cols.update({'From': _cells(ax, up, a['b']), 'To': _cells(ax, up, a['b'] + a['h'])})
        else:
            cols[value] = _numbers(a['h'])
        around = next((b for b in own[k + 1:k + 2] if b['kind'] == 'interval'), None)
        if around is not None:
            cols.update({'Error bar, lower': _numbers(around['lo']), 'Error bar, upper': _numbers(around['hi'])})
        on = [i for i, v in enumerate(a['h']) if math.isfinite(v)]
        yield 'Bars', {u: [v[i] for i in on] for u, v in cols.items()}


def _of_hist(ax, method, given, own):
    axis = 'x' if given.get('x') is not None else 'y'
    head, hue = _head(ax, axis, given[axis], 'Value'), given.get('hue')
    yield 'Values', _long(ax, given, ('hue', axis), 'Value', True)
    counted = _head(ax, 'y' if axis == 'x' else 'x', None, 'Density' if given.get('density') else
                    'Count per unit' if given.get('frequency') else 'Count')
    for a in own:
        if a['kind'] == 'bars':
            half = np.asarray(a['w']) / 0.94 / 2
            told = _told(ax, a, len(a['x']))
            told = {hue: told['Series']} if isinstance(hue, str) else told
            yield 'Bins', {**told, f'{head}, from': _cells(ax, axis, np.round(
                a['x'] - half, 12)), 'to': _cells(ax, axis, np.round(a['x'] + half, 12)), counted: _numbers(a['h'])}


def _of_density(ax, method, given, own):
    data, x, y, hue = (given.get(k) for k in ('data', 'x', 'y', 'hue'))
    if x is not None and y is not None:
        yield 'Values', _long(ax, given, ('hue', 'x', 'y'), grouped = True)
        return
    names, samples, upright = ax._samples(method, data, x, y, hue, given.get('hue_order'))
    axis = 'y' if upright else 'x'
    head, level = _head(ax, axis, y if upright else x, 'Value'), hue if isinstance(hue, str) else 'Series'
    label = given.get('label')
    yield 'Values', {level: [k or label for k, v in zip(names, samples) for _ in range(len(v))],
                     head: [u for v in samples for u in _cells(ax, axis, v)]}
    for a in own if method == 'kdeplot' else ():
        if a['kind'] == 'line':
            at, tall = (a['y'], a['x']) if upright else (a['x'], a['y'])
            yield 'Density curves', {level: [_series(ax).get(id(a))] * len(at), head: _cells(ax, axis, at),
                                     'Density': _numbers(tall)}


def _of_fit(ax, method, given, own):
    yield 'Points', _long(ax, given, ('names', 'hue', 'x', 'y'), grouped = True)
    hue, x, y = given.get('hue'), _head(ax, 'x', given['x']), _head(ax, 'y', given['y'])
    for k, a in enumerate(own):
        if a['kind'] == 'line':
            band = own[k - 1] if k and own[k - 1]['kind'] == 'band' else None
            _, percent, steps = _band_levels('mean', given.get('errorbar', 'ci'))
            yield 'Fit', {hue if isinstance(hue, str) else 'Series': [_series(ax).get(id(a))] * len(a['x']),
                          x: _cells(ax, 'x', a['x']), y: _cells(ax, 'y', a['y']), **({} if band is None else {
                              f'{percent:g}% CI, lower': _numbers(band['y1']),
                              f'{percent:g}% CI, upper': _numbers(band['y2']), **_steps(band, steps)})}


def _of_heatmap(ax, method, given, own):
    a = next(a for a in own if a['kind'] == 'heat')
    rows, columns = (list(map(_plain, a[k] or getattr(given['data'], of, range(1, n + 1))))
                     for k, of, n in zip(('rows', 'columns'), ('index', 'columns'), a['m'].shape))
    taken = {''}
    columns = [_unused(v, taken, 300) if v.strip() else _unused('Column', taken, 300) for v in columns]
    corner = _plain(ax.ylabel) or 'Row'
    bar = next((_plain(b._cbar['label']) for b in ax.figure.axes if b._cbar and b._cbar['source'] is ax and
                b._cbar['label']), 'Heatmap')
    yield bar, {corner: rows, **{k: _numbers(v) for k, v in zip(columns, a['m'].T)}}
    for what, name in (('annot', 'Written in the cells'), ('boxed', 'Outlined')):
        v = given.get(what)
        if v is not None and not isinstance(v, (bool, np.bool_)):
            yield name, {corner: rows, **{k: _raw(u) for k, u in zip(columns, np.asarray(v, dtype = object).T)}}


def _of_venn(ax, method, given, own):
    sets, a = given['sets'], own[0]
    yield 'Regions', {**{_plain(k): [bool(h[i]) for h in a['counts']] for i, k in enumerate(a['sets'])},
                      'Members': _numbers([*a['counts'].values()])}
    if isinstance(sets, dict) and not all(isinstance(v, numbers.Real) for v in sets.values()):
        yield 'Members', _members(sets)


def _members(sets):
    """Which of several sets each member is in."""
    held = {str(k): {str(u) for u in v} for k, v in sets.items()}
    found = list(dict.fromkeys(str(u) for v in sets.values() for u in v))
    return {'Member': found, **{_plain(k): [u in v for u in found] for k, v in held.items()}}


def _of_network(ax, method, given, own):
    """Nodes and edges with their attributes, and with what the call gave for each besides."""
    names, pairs, about, edges, known = _graph(given['graph'])
    both = [(names[u], names[v]) for u, v in pairs]
    directed = given.get('directed')
    directed = known or given.get('layout') == 'layered' if directed is None else directed
    for what, ends, keys, rows, asked in (
            ('Nodes', ('Node',), [(k,) for k in names], about, {'labels': 'Label', 'size': 'Size', 'hue': 'Group'}),
            ('Edges', ('From', 'To'), both, edges, {f'edge_{k}': v for k, v in (
                ('labels', 'Label'), ('width', 'Width'), ('hue', 'Group'))})):
        cols = {k: _raw(v) for k, v in zip(ends, zip(*keys))}
        cols.update({str(k): _raw([v.get(k) for v in rows]) for k in dict.fromkeys(k for v in rows for k in v)})
        for k, head in asked.items():
            v = given.get(k)
            if isinstance(v, dict):
                v = {u if isinstance(u, tuple) and what == 'Edges' else (u,): n for u, n in v.items()}
                v = [v.get(u, None if directed or what == 'Nodes' else v.get(u[::-1])) for u in keys]
            if np.ndim(v) and len(v) == len(keys):
                cols.setdefault(head, _raw(v))
        if keys:
            yield what, cols


def _of_protein(ax, method, given, own):
    t = own[0]['track']
    chain = lambda rows: {'Protein': [t['names'][v[0]] for v in rows]} if len(t['names']) > 1 else {}
    for name, kind in (('blocks', 'Domain'), ('spans', 'Span')):
        rows = t[name]
        if rows:
            yield kind + 's', {**chain(rows), kind: [_plain(v[3]) for v in rows], 'First': [v[1] for v in rows],
                               'Last': [v[2] for v in rows]}
    if t['pins']:
        yield 'Sites', {**chain(t['pins']), 'Residue': [int(v[1]) for v in t['pins']],
                        'Site': [_plain(v[2]) or v[3] for v in t['pins']], 'Group': _raw([v[0] for v in t['about']]),
                        'Size': _raw([v[1] for v in t['about']])}
    marked = [(i, k, r) for i, k, found in t['marked'] for r in found]
    if marked:
        yield 'Motifs', {**chain(marked), 'Motif': [v[1] for v in marked], 'Residue': [int(v[2]) for v in marked]}


def _of_others(ax, method, given, own):
    """Bands, error bars, sticks, and lines across, each as what it holds."""
    errors = [a for a in own if a['kind'] == 'errors']
    if len(errors) > 1:
        at = {k: ax._at(_column(given.get('data'), given[k]), k) for k in 'xy'}
        cols = {_head(ax, k, given.get(k)): _cells(ax, k, at[k]) for k in 'xy'}
        for a in errors:
            k = 'x' if a['across'] else 'y'
            cols.update({f'{_head(ax, k, given.get(k))}, {end}er': _cells(ax, k, a[v]) for end, v in (('low', 'lo'), (
                'upp', 'hi'))})
        yield 'Error bars', cols
    for a in own:
        k = a['kind']
        if k == 'shape':
            yield 'Outlines', {**_told(ax, a, len(a['x']), 'Outline'), _head(ax, 'x', given.get('x')): _cells(
                ax, 'x', a['x']), _head(ax, 'y', given.get('y')): _cells(ax, 'y', a['y'])}
        elif k == 'band':
            yield 'Bands', {**_told(ax, a, len(a['x']), 'Band'),
                            _head(ax, 'x', given.get('x')): _cells(ax, 'x', a['x']),
                            **{end + (f', step {i + 1}' if i else ''): _numbers(pick(*ends)) for i, ends in enumerate([
                                (a['y1'], a['y2']), *a['within']]) for end, pick in (('Lower', np.minimum), (
                                    'Upper', np.maximum))}}
        elif k == 'errors' and len(errors) == 1:
            along, up = 'yx' if a['across'] else 'xy'
            middle = ax._at(_column(given.get('data'), given[up]), up)
            yield 'Error bars', {**_placed(ax, along, a['x'], given.get(along)), _head(ax, up, given.get(up)): _cells(
                ax, up, middle), 'Lower': _cells(ax, up, a['lo']), 'Upper': _cells(ax, up, a['hi'])}
        elif k == 'stems':
            yield 'Stems', {**_told(ax, a, len(a['x'])), **_called(a), **_placed(ax, 'x', a['x'], given.get('x')),
                            _head(ax, 'y', given.get('y')): _numbers(a['y'])}
        elif k in ('vsegs', 'hsegs'):
            along, up = 'xy' if k == 'vsegs' else 'yx'
            lo, hi = (np.broadcast_to(a[up + v], np.shape(a[along])) for v in '01')
            head = _head(ax, up)
            yield 'Sticks', {**_told(ax, a, len(a[along])), **_called(a), **_placed(ax, along, a[along]), **(
                {head: _cells(ax, up, hi)} if not np.any(lo) else {'From': _cells(ax, up, lo), 'To': _cells(
                    ax, up, hi)})}


def _called(a):
    names = a.get('names')
    return {} if names is None else {'Name': [None if _missing(v) else _plain(v) for v in names]}


def _of_grid(ax, method, given, own):
    x, y = (_cells(ax, k, own[0][k]) for k in 'xy')
    yield 'Values', {f"{_head(ax, 'y')} by {_head(ax, 'x')}": y, **{
        str(k): _numbers(v) for k, v in zip(x, np.asarray(given['values'], dtype = float).T)}}


def _of_ridges(ax, method, given, own):
    labels = given.get('labels') or [f'Curve {k + 1}' for k in range(len(own[0]['curves']))]
    yield 'Curves', {_head(ax, 'x'): _cells(ax, 'x', own[0]['x']), **{
        _plain(k): _numbers(v) for k, v in zip(labels, given['curves'])}}


def _of_picture(ax, method, given, own):
    pic = own[0]['pic']
    yield 'Picture', {
        'Picture': [pic.file or 'pixels from memory'],
        **{k: [v] for k, v in zip(('Width (pixels)', 'Height (pixels)'), pic.size)},
        **{k: [v] for k, v in zip(('Shown from x', 'from y', 'Shown width', 'Shown height'), pic.crop)},
        **({} if pic.levels is None else {k: [float(v)] for k, v in zip(('Black at', 'White at'), pic.levels)}),
        **({} if pic.pixel_size is None else {f'Pixel size ({pic.pixel_size[1]})': [float(pic.pixel_size[0])]}),
        'SHA-256 of the file': [pic.sha256]}


DRAWN = {**dict.fromkeys(GROUPED, _samples_of), 'lineplot': _of_lineplot, 'scatter': _of_scatter, 'plot': _of_lines,
         'step': _of_lines, **dict.fromkeys(('bar', 'barh', 'stacked_bar'), _of_bars), 'hist': _of_hist,
         'kdeplot': _of_density, 'ecdfplot': _of_density, 'regplot': _of_fit, 'heatmap': _of_heatmap,
         'venn': _of_venn, 'network': _of_network, 'protein': _of_protein, 'contour': _of_grid,
         'ridgeline': _of_ridges, 'picture': _of_picture,
         # A schematic shows no data, which its plots bring along
         'schematic': lambda *_: (),
         **dict.fromkeys(('fill_between', 'fill', 'errorbar', 'stem', 'vlines', 'hlines'), _of_others)}


def _compared(ax, given):
    """Who a bracket compares, and what it says of them."""
    def end(v):
        if isinstance(v, tuple):
            return ', '.join(map(_plain, v))
        at = ax._at(v, 'x')
        return _plain(str((_near(ax, 'x', at) or [_cells(ax, 'x', at)])[0][0]))
    said = given.get('text', '')
    return {'Group 1': [end(given['x0'])], 'Group 2': [end(given['x1'])],
            'p': [float(said) if isinstance(said, numbers.Real) else None],
            'Written': [None if isinstance(said, numbers.Real) else _plain(said)]}


def _joined(found, name, cols):
    """One call's table with those before it of its name, where the one has every column of the other."""
    n = max(map(len, cols.values()), default = 0)
    if not n:
        return
    mate = next((v for k, v in found if k == name and (cols.keys() <= v.keys() or v.keys() <= cols.keys())), None)
    if mate is None:
        found.append((name, {k: list(v) for k, v in cols.items()}))
        return
    was = len(next(iter(mate.values())))
    for k in cols:
        mate.setdefault(k, [None] * was)
    for k, v in mate.items():
        v += cols.get(k, [None] * n)


def _settled(tables):
    """A panel's tables without what says nothing: columns that are empty, a color where there is but one or another
    column says what has it, and values that another table lists with more about them."""
    out, kept = {}, []
    for name, cols in tables:
        mark = next((k for k in ('Line', 'Band', 'Outline') if k in cols), None)
        if mark:
            # Each by its number, where neither its name nor its color tells it
            looks = [dict(zip(cols[mark], cols[k])) for k in ('Series', 'Color')]
            number = {v: i + 1 for i, v in enumerate(looks[0])}
            alone = any(len({*v.values()}) == len(v) for v in looks)
            cols = {**cols, mark: [None if alone else number[v] for v in cols[mark]]}
        if 'Color' in cols and (len({*cols['Color']}) < 2 or any(
                len({*zip(v, cols['Color'])}) == len({*v}) and all(isinstance(u, str) for u in v)
                for k, v in cols.items() if k != 'Color')):
            cols = {k: v for k, v in cols.items() if k != 'Color'}
        cols = {k.strip(): v for k, v in cols.items() if any(u is not None and u != '' for u in v)}
        kept += [(name, cols)] if cols else []
    for name, cols in kept:
        last = sorted(map(str, [*cols.values()][-1]))
        if name == 'Values' and len(cols) <= 2 and any(
                k in ('Points', 'Values') and len(w) > len(cols) and last in [sorted(map(str, v)) for v in w.values()]
                for k, w in kept):
            continue
        k = name
        while k in out:
            k = f'{name} {int(k[len(name):] or 1) + 1}'
        out[k] = cols
    return out


def tables(fig, name = ''):
    """The numbers behind a figure, a sheet per panel (see Figure.source_data)."""
    fig._layout()
    origins, out, about, taken = _origins(fig._made, fig._maker, len(fig.axes)), {}, {}, set()
    said = {k: (_plain(heading or told.rstrip('.')), _plain(' '.join(filter(None, (v, (
        marks := _cutoffs(fig, stars)) and marks + '.'))))) for k, heading, told, v, stars in _definitions(fig)[0]}
    for letter, _, own in _panels(fig):
        found, compared = [], []
        for i in own:
            ax = fig.axes[i]
            maker, given, k = origins.get(i, ('', {}, 0))
            # Lines without a name that only join points drawn anyway, such as a sample's before and after, are told
            # with the points
            at = {a['order']: list(zip(*(np.round(np.atleast_1d(np.asarray(a[u], dtype = float)), 9).tolist()
                                         for u in 'xy'))) for a in ax.artists if a['kind'] in ('points', 'line')}
            spots, named = {v for a in ax.artists if a['kind'] == 'points' and 'call' in a and
                            fig._calls[a['call']][1] == 'scatter' for v in at[a['order']]}, _series(ax)
            joins = [a['order'] for a in ax.artists if a['kind'] == 'line' and not (a['frac'] or a['names'] or id(
                a) in named) and {*at[a['order']]} <= spots]
            joined, listed = {v: n for n, o in enumerate(joins, 1) for v in at[o]}, []
            for c, (b, method, args, kwargs) in enumerate(fig._calls):
                if b is not ax:
                    continue
                held = {**_given((b, method, args, kwargs)), 'joined': joined}
                if method == 'bracket':
                    compared.append(_compared(ax, held))
                drawn = [a for a in ax.artists if a.get('call') == c and a['order'] not in joins]
                if method not in DRAWN or not drawn or maker == 'upset' and (k == 1 or method not in ('bar', 'barh')):
                    continue
                for what, cols in DRAWN[method](ax, method, held, drawn):
                    rows = collections.Counter(zip(*cols.values()))
                    if what == 'Values' and any(m != method and heads == {*cols} and rows <= v
                                                for m, heads, v in listed):
                        # Another plot of the same values, such as the points over boxes
                        continue
                    listed += [(method, {*cols}, rows)] if what == 'Values' else []
                    parted = _part(fig, own, i, maker, given, k)
                    if parted and cols:
                        n = max(map(len, cols.values()))
                        cols = {**{u: [v] * n for u, v in parted.items()}, **cols}
                    elif maker == 'upset':
                        # How many members each combination of sets has, or each set
                        sets, sizes = [*cols.values()][-2:]
                        what, cols = ('Combinations', {'Sets': sets, 'Members': sizes}) if k == 0 else (
                            'Sets', {'Set': sets, 'Members': sizes})
                    head = ax._inset and (ax._inset[2] if ax._inset[2:] else 'Inset')
                    _joined(found, f'{head}, {what[0].lower()}{what[1:]}' if head else what, cols)
        for cols in compared:
            _joined(found, 'Comparisons', cols)
        found = _settled(found)
        if found:
            sheet = _unused(f'{name}{letter}' or 'Figure', taken)
            out[sheet], about[sheet] = found, said[letter]
    return SourceData(out, about)


def _part(fig, own, i, maker, given, k):
    """What tells one of a panel's axes, at the place `i`, from its others, as {column: value}: the part of a table that
    a facet shows there, by the columns that split it, or the title of each where all have one."""
    titles = {j: _plain(fig.axes[j]._title_raw) for j in own if not fig.axes[j]._inset}
    if maker != 'facet':
        return {'Plot': titles[i]} if i in titles and len({*titles.values()} - {''}) == len(titles) > 1 else {}
    sides = [(given.get(v), given[v + '_order']) for v in ('row', 'col')]
    levels = list(itertools.product(*(order for _, order in sides)))[k]
    return {str(of): level for (of, _), level in zip(sides, levels) if of is not None}


def source_data(figures, path = None):
    """The numbers behind all figures of a paper as the one file that a journal takes them in: `figures` holds each by
    its name, as {'Fig. 1': fig, 'Fig. 2': 'figure_2.pdf'}, as a figure or as a file that viscose saved, and each panel
    has a sheet of its own, such as 'Fig. 2b'. With a `path`, .xlsx or .zip, they are written there. Returns them as
    {sheet: {table: {column: values}}} (see Figure.source_data)."""
    if not isinstance(figures, dict) or not figures:
        raise ValueError("source_data takes figures by their names, as {'Fig. 1': fig, 'Fig. 2': 'figure_2.pdf'}")
    out = SourceData()
    for name, fig in figures.items():
        found = tables(fig if isinstance(fig, Figure) else _open(fig), str(name))
        if twice := [k for k in found if k in out]:
            raise ValueError(f'Two figures have a panel {twice[0]}: name each by its own number')
        out.update(found)
        out.about.update(found.about)
    if path is not None:
        out.save(path)
    return out


# --- the legend ---
def _by_group(counts, unit, added):
    """How many values each group has, as a journal wants them: exactly, once where all have as many, and one by one
    up to COUNTED groups. `counts` holds them as (group, n, axes), of which those of one group are `added` up where
    they are points of one plot, and are a range where its n differs from place to place."""
    groups = {}
    for name, n, i in counts:
        held = groups.setdefault(_plain(name), {})
        held.setdefault(i, []).append(n)
    groups = {k: [u for v in held.values() for u in ([sum(v)] if added else v) if u] for k, held in groups.items()}
    groups = {k: (min(v), max(v)) for k, v in groups.items() if v}
    unit, several = f' {unit}' if unit else '', len(groups) > 1
    said = lambda lo, hi: f'{lo:,}' if lo == hi else f'{lo:,}–{hi:,}'
    if len(groups) == 1 and '' not in groups:
        (name, ends), = groups.items()
        return f"n = {said(*ends)}{unit} {'[%s]' if '(' in name else '(%s)'}" % name
    if several and (len({*groups.values()}) == 1 or len(groups) > COUNTED):
        ends = said(min(lo for lo, _ in groups.values()), max(hi for _, hi in groups.values()))
        return f'n = {ends}{unit} per group' + ', listed in the source data' * (len({*groups.values()}) > 1)
    # Brackets around names that hold parentheses, such as the second of two groups called alike
    left, right = '[]' if any('(' in k for k in groups) else '()'
    each = [said(*v) + f' {left}{k}{right}' * bool(k) for k, v in groups.items()]
    return f'n = {_listed(each, COUNTED)}{unit}' if each else ''


def _averages(ax, a):
    """What bars, or level lines, drawn at given heights are of the points that lie over each, as their 'mean' or
    'median', what error bars on them are of these, as 'sd' or 'sem', how many points each has, as (group, n), and the
    artists that hold them; None where they are neither."""
    if a['kind'] == 'bars':
        along, up = 'yx' if a['horizontal'] else 'xy'
        at, half, level = (np.atleast_1d(np.asarray(a[k], dtype = float)) for k in 'xwh')
        half = np.broadcast_to(half, at.shape) / 2.0
    elif a['kind'] in ('hsegs', 'vsegs'):
        along, up = 'xy' if a['kind'] == 'hsegs' else 'yx'
        level, lo, hi = (np.atleast_1d(np.asarray(a[k], dtype = float)) for k in (up, along + '0', along + '1'))
        at, half = np.broadcast_arrays((lo + hi) / 2.0, np.abs(hi - lo) / 2.0)
    dots = [b for b in ax.artists if b['kind'] == 'points'] if a['kind'] in ('bars', 'hsegs', 'vsegs') else []
    if not dots or a['kind'] == 'bars' and (a['stacked'] or np.any(a['b'])):
        return None
    # Of all points over a bar or of those of one call, as others can mark something else
    drawn, pools = [i for i, v in enumerate(level) if math.isfinite(v)], [dots, *([b] for b in dots)]
    def over(i, pool):
        u, v = (np.concatenate([np.atleast_1d(np.asarray(b[k], dtype = float)) for b in pool]) for k in (along, up))
        return v[(np.abs(u - at[i]) <= half[i]) & np.isfinite(v)]
    same = lambda u, v: bool(np.isclose(u, v, rtol = 1e-5, atol = 1e-9))
    held = {(i, k): over(i, pool) for i in drawn for k, pool in enumerate(pools)}
    for what, f in (('mean', np.mean), ('median', np.median)):
        fits = [next((k for k in range(len(pools)) if len(held[i, k]) > 1 and same(f(held[i, k]), level[i])), None)
                for i in drawn]
        if drawn and None not in fits:
            break
    else:
        return None
    after = next((b for b in ax.artists if b['kind'] == 'interval' and b.get('call') == a.get('call')), None)
    around = after and next((k for k, g in (('sd', lambda v: np.std(v, ddof = 1)), (
        'sem', lambda v: np.std(v, ddof = 1) / math.sqrt(len(v)))) if all(
            same(after['hi'][i] - level[i], g(held[i, k2])) for i, k2 in zip(drawn, fits))), None)
    names = (_near(ax, along, at) or [_told(ax, a, len(at))['Series']])[0]
    on = lambda b: any(np.any(np.abs(np.atleast_1d(b[along]) - at[i]) <= half[i]) for i in drawn)
    return what, around, [(names[i] or '', len(held[i, k])) for i, k in zip(drawn, fits)], [
        b for k in fits for b in pools[k] if on(b)]


def _overlaid(ax):
    """Whether the points drawn over boxes, by hand or by stripplot, are all the values that the boxes are of."""
    boxes = [a for a in ax.artists if a['kind'] == 'box' and a['box']]
    along = 'x' if boxes and boxes[0]['horizontal'] else 'y'
    dots = [np.ravel(a[along]) for a in ax.artists if a['kind'] == 'points']
    dots += [v for a in ax.artists if a['kind'] == 'box' and not a['box'] for v in a['values']]
    held = [v for a in boxes for v in a['values']]
    return bool(held and dots) and np.array_equal(*(np.sort(np.round(np.concatenate(v).astype(float), 9)) for v in (
        held, dots)))


def _kernel(given):
    bw = given.get('bw_adjust', 1.0)
    return "Gaussian kernel density, Scott's bandwidth" + ('' if bw == 1 else f' times {bw:g}')


# What each kind of plot says of its marks, as (marks, [their parts], [(group, n)], what n counts where that is plain).
# `words` holds how the journal writes SD, SEM, and what error bars drawn by hand were said to be
def _on_groups(ax, method, given, own, words):
    found = next(a for a in own if 'values' in a or 'n' in a)
    sizes = list(map(len, found['values'])) if 'values' in found else found['n']
    counts = [(', '.join(filter(None, k)), n) for k, n in zip(
        _groups_of(ax, found, 'y' if found.get('horizontal') else 'x'), sizes) if not found.get('given')]
    dots = ['points, every value'] * bool(given.get('points', True))
    dots += ['lines join the values of one sample'] * bool(given.get('paired'))
    estimator = given.get('estimator', 'mean')
    if method == 'boxplot' and found.get('given'):
        yield 'Box plots', ['center line, median', 'box, first and third quartiles', *(
            ['points, values beyond the whiskers'] * any(sizes))], counts, None
    elif method == 'boxplot':
        dots = dots or (['points, every value'] if _overlaid(ax) else ['points, values beyond the whiskers'] * bool(
            given.get('fliers', True)))
        whis = given.get('whis', 1.5)
        yield 'Box plots', ['center line, median', 'box, first and third quartiles', 'whiskers, ' + (
            'lowest and highest values' if math.isinf(whis) else f'farthest values within {whis:g} times the '
            'interquartile range'), *dots], counts, None
    elif method == 'stripplot':
        if dots[1:] or not _overlaid(ax):
            yield 'Points', ['every value', *dots[1:]], counts, None
    elif method == 'violinplot':
        wide = {'area': 'all of the same area', 'count': 'areas in proportion to n', 'width': 'all of the same width'}
        # Densities worked out elsewhere say nothing of how
        told = found.get('given')
        inner = {'box': ['inside, median and first and third quartiles'], None: []}.get(found['inner'], [
            'points, every value'])
        drawn = ['density of the values'] if told else [_kernel(given), wide[given.get('density_norm', 'area')]]
        yield 'Violins', drawn + inner, counts, None
    else:
        what = 'Bars' if method == 'barplot' else 'Dots' if not given.get('points', True) else (
            'Vertical lines' if found.get('horizontal') else 'Horizontal lines')
        yield what, [estimator, *_bounds(own, given, words, 'error bars'), *dots], counts, None


def _bounds(own, given, words, what):
    """What lies around an estimate, as a part of what its marks mean, unless no group has the values for it."""
    levels = _band_levels if any(a['kind'] == 'band' for a in own) else _error_kind
    kind, percent, *steps = levels(given.get('estimator', 'mean'), given.get('errorbar', 'ci'))
    around = [a['lo'] if a['kind'] == 'interval' else a['y1'] for a in own if a['kind'] in ('interval', 'band')]
    if kind is None or not any(np.isfinite(v).any() for v in around):
        return []
    if any(steps):
        return [f'{what}, {_percents(percent, *steps)} confidence intervals']
    return [f"{what}, {words.get(kind) or f'{percent:g}% confidence interval'}"]


def _on_lineplot(ax, method, given, own, words):
    found, head = next(iter(_of_lineplot(ax, method, given, own)))[1], _head(ax, 'x', given.get('x'))
    level = given['hue'] if isinstance(given.get('hue'), str) else 'Series'
    spots = list(zip(*(found[k] for k in (level, head) if k in found)))
    if len({*spots}) == len(spots):
        # A single value at each place, which the line joins
        return
    around = 'shaded bands' if any(a['kind'] == 'band' for a in own) else 'error bars'
    yield 'Lines', [given.get('estimator', 'mean'), *_bounds(own, given, words, around), *[
        'points, every value'] * bool(given.get('points', True))], [
            (k[0] or '' if len(k) > 1 else '', spots.count(k)) for k in dict.fromkeys(spots)], None


def _on_lines(ax, method, given, own, words):
    bar = _scaled(ax)
    if bar and given.get('c') is not None:
        yield f'Color, {bar}', [], (), None


def _on_scatter(ax, method, given, own, words):
    taken = {id(b) for a in ax.artists for b in (_averages(ax, a) or [()])[-1]}
    hue, cols = given.get('hue'), _long(ax, given, ('hue', 'x', 'y'))
    groups = cols.get(hue if isinstance(hue, str) else 'Group') if hue is not None else None
    if groups and not all(isinstance(v, numbers.Real) for v in groups if v is not None):
        counts = [(k, groups.count(k)) for k in dict.fromkeys(groups) if k is not None]
    else:
        counts = [(given.get('label') or '', len(next(iter(cols.values()), ())))]
    if not any(id(a) in taken for a in own) and not _overlaid(ax):
        yield 'Points', [], counts, 'points'
    yield from _on_lines(ax, method, given, own, words)
    if isinstance(given.get('size'), str) or given.get('size_label'):
        yield f"Point size, {given.get('size_label') or given['size']}", [], (), None
    if any(ax.hidden(a).any() for a in own):
        yield 'Shading, the density of points where they overlap', [], (), None


def _on_bars(ax, method, given, own, words):
    found = next(filter(None, (_averages(ax, a) for a in own)), None)
    around = words.get('drawn') or (found[1] and words[found[1]] if found else None)
    bars = [f"error bars, {around or ''}"] if any(a['kind'] in ('interval', 'errors') for a in own) else []
    if found:
        yield 'Bars' if own[0]['kind'] == 'bars' else 'Lines', [found[0], *bars, 'points, every value'], found[2], None
    elif bars:
        yield 'Error bars', [around or ''], (), None


def _on_hist(ax, method, given, own, words):
    axis = 'x' if given.get('x') is not None else 'y'
    held = list(_long(ax, given, ('hue', axis), grouped = True).values())
    groups = held[0] if len(held) > 1 else [''] * len(held[0])
    yield 'Histogram', [f"{len(own[0]['x'])} bins", *['scaled to an area of one'] * bool(given.get('density'))], [
        (k, groups.count(k)) for k in dict.fromkeys(groups) if k is not None], 'values'


def _on_density(ax, method, given, own, words):
    if given.get('x') is not None and given.get('y') is not None:
        yield 'Shading', [f'density of the points ({_kernel(given)})'], [
            (', '.join(a['names'] or ()), a['n']) for a in own if a['kind'] == 'field'], 'points'
        return
    names, samples, _ = ax._samples(method, *(given.get(k) for k in ('data', 'x', 'y', 'hue', 'hue_order')))
    counts = [(k or given.get('label') or '', len(v)) for k, v in zip(names, samples)]
    share = {'proportion': 'share', 'percent': 'percentage', 'count': 'number'}[given.get('stat', 'proportion')]
    shared = ['areas in proportion to n'] * (len(names) > 1 and bool(given.get('common_norm', True)))
    yield ('Curves', [_kernel(given), *shared]) + (counts, 'values') if method == 'kdeplot' else (
        'Lines', [f'{share} of values above each' if given.get('complementary') else f'cumulative {share} of values'],
        counts, 'values')


def _on_fit(ax, method, given, own, words):
    *groups, x, _ = _long(ax, given, ('hue', 'x', 'y'), grouped = True).values()
    groups = groups[0] if groups else [''] * len(x)
    shape = 'linear' if given.get('degree', 1) == 1 else f"polynomial (degree {given['degree']})"
    logs = ' of the logarithms' * ('log' in (ax._xscale, ax._yscale))
    band = _bounds(own, given, words, 'shaded band')
    yield 'Lines' if len({*groups}) > 1 else 'Line', [f'{shape} least-squares fit{logs}', *band], [
        (k, groups.count(k)) for k in dict.fromkeys(groups) if k is not None], 'points'


def _on_heatmap(ax, method, given, own, words):
    bar = next((b._cbar['label'] for b in ax.figure.axes if b._cbar and b._cbar['source'] is ax), '')
    yield 'Heatmap', [f'color, {bar}'] * bool(bar) + ['numbers, the value of each cell'] * (
        given.get('annot') is True) + ['outlines, cells picked out'] * (given.get('boxed') is not None), (), None


def _on_venn(ax, method, given, own, words):
    sized = given.get('scale', True) and 'not to' not in own[0]['told']
    yield 'Circles', ['areas in proportion to the members of each set' if sized else 'one size for all sets',
                      'numbers, members of each region'], (), None


def _on_network(ax, method, given, own, words):
    layout = given.get('layout') or ('layered' if own[-1]['net']['directed'] else 'spring')
    placed = {'layered': 'nodes in layers after those they come from', 'circle': 'nodes around a circle',
              'spring': 'force-directed layout'}.get(layout if isinstance(layout, str) else '')
    yield 'Network', [v for v in (placed, *(f'{said}, {given[k]}' for k, said in (
        ('size', 'node size'), ('hue', 'node color'), ('edge_width', 'edge width'), ('edge_hue', 'edge color'))
        if isinstance(given.get(k), str))) if v], (), None


def _on_schematic(ax, method, given, own, words):
    flow = own[-1]['flow']
    back = ['', 'dashed arrow, return to an earlier step', 'dashed arrows, returns to earlier steps']
    yield 'Schematic', ['numbers, the order of the steps'] * flow['number'] + [v for v in (back[min(
        sum(v['back'] for v in flow['links']), 2)], ) if v], (), None


def _on_protein(ax, method, given, own, words):
    track = own[0]['track']
    yield 'Protein' + 's' * (len(track['names']) > 1), [said for k, said in (
        ('blocks', 'boxes, domains'), ('pins', 'pins, sites'), ('spans', 'bars beneath, spans'),
        ('marked', ('ticks, ' if len(track['kinds']) < 2 else 'marks, ') + _listed(track['kinds']))) if track[k]], (
            ), None


MEANT = {**dict.fromkeys(GROUPED, _on_groups), 'lineplot': _on_lineplot, 'plot': _on_lines, 'scatter': _on_scatter,
         'hist': _on_hist, **dict.fromkeys(('bar', 'barh', 'hlines', 'vlines', 'errorbar'), _on_bars),
         'regplot': _on_fit, **dict.fromkeys(('kdeplot', 'ecdfplot'), _on_density), 'heatmap': _on_heatmap,
         'venn': _on_venn, 'network': _on_network, 'protein': _on_protein, 'schematic': _on_schematic}


def _written(fig):
    """How the journal that a figure is laid out for writes SD, SEM, and p."""
    return next((v for k, v in WRITTEN.items() if fig._medium and fig._medium.name.startswith(k)), ('SD', 'SEM', 'p'))


def _cutoffs(fig, stars, levels = STARS):
    """What the stars that a figure shows mean, and its words for a difference that is not significant."""
    return ', '.join([f'{"*" * (k + 1)}{_written(fig)[2]} < {v:g}' for k, v in enumerate(levels) if
                      '*' * (k + 1) in stars] + [f'{v}, not significant' for v in sorted(stars) if '*' not in v])


def _definitions(fig, test = None, unit = None, drawn = None):
    """What each panel shows and what its marks mean, as (letter, heading, what it shows, what its marks mean, its
    stars), and what a journal asks for that the figure does not hold, as {what: letters}; `test`, `unit`, and `drawn`
    hold by letter, or for all by None, the test behind p-values, what n counts, and what error bars drawn by hand
    are."""
    words = {**dict(zip(('sd', 'sem'), _written(fig))), 'iqr': 'first and third quartiles'}
    origins, out, known, missing = _origins(fig._made, fig._maker, len(fig.axes)), [], {}, {}
    for letter, heading, own in _panels(fig):
        tested, meant = ((v or {}).get(letter, (v or {}).get(None)) for v in (test, drawn))
        own_unit, units = (unit or {}).get(letter), (unit or {}).get(None)
        words['drawn'] = meant and words.get(str(meant).lower(), str(meant))
        clauses, lines, last, stars, tests, kinds, columns, turned = {}, {}, [], set(), False, set(), {}, False
        for i in own:
            ax = fig.axes[i]
            maker, call, k = origins.get(i, ('', {}, 0))
            part = ', '.join(map(str, _part(fig, own, i, maker, call, k).values()))
            if maker == 'upset' and k == 0:
                clauses['Bars', ('top, members that only the marked sets share', 'left, members of each set')] = [
                    [], None]
            for c, (b, method, args, kwargs) in enumerate(fig._calls):
                a = [a for a in ax.artists if a.get('call') == c]
                if b is not ax or not a or maker == 'upset':
                    continue
                given = _given((b, method, args, kwargs))
                kinds |= {method} & DRAWN.keys()
                columns = {k: given[k] for k in 'xy' if i == own[0] and isinstance(given.get(k), str)} | columns
                turned |= method in DISTRIBUTED and given.get('x') is None and given.get('y') is not None
                for what, parts, counts, of in MEANT[method](ax, method, given, a, words) if method in MEANT else ():
                    if maker == 'clustermap' and method == 'heatmap':
                        parts = [*parts, *_clustering(call)]
                    found = clauses.setdefault((what, tuple(parts)), [[], of])
                    found[0] += [(', '.join(filter(None, (part, str(u)))), n, i) for u, n in counts]
                if method == 'scale_bar':
                    with text.family(ax.pal.font, *fig._type_range()):
                        lines.setdefault('Scale bar', []).append(ax._bar(a[0])[5] + ' (inset)' * bool(ax._inset))
                elif method == 'ladder':
                    last.append(f"Marker sizes in {given.get('unit', 'kDa')}")
                elif method in ('axhline', 'axvline', 'axline') and 'ticks' not in ax._hidden:
                    dash, v = a[0].get('dash'), a[0].get('v')
                    said = _plain(given.get('label') or '')
                    if not said and method == 'axline':
                        said = 'identity' * (a[0]['x0'] == a[0]['y0'] and a[0]['x1'] == a[0]['y1'])
                    elif not said and (v != 0 or dash):
                        said = f'{"yx"[method == "axvline"]} = {ax._number(v)}'
                    if said:
                        lines.setdefault('Line' if dash is None else 'Dotted line' if dash[0] <= 1.5 else
                                         'Dashed line', []).append(said)
            said = [str(a['s']) for a in ax.artists if a['kind'] in ('bracket', 'text')] + [heading]
            stars |= {v for s in said for v in re.findall(r'(?<![*\w])\*{1,4}(?![*\w])', s)}
            stars |= {s.strip() for s in said if re.fullmatch(r'[nN]\.?\s?[sS]\.?', s.strip())}
            tests |= bool(stars) or any(a['kind'] == 'bracket' for a in ax.artists)
        parts = []
        for (what, said), (counts, of) in clauses.items():
            # What n counts in every panel is its samples, while points and values can be of anything
            counted = own_unit or of or units
            n = f'n = {counted}' if re.match(r'\d', str(counted)) and (counts or said) else _by_group(
                counts, counted, of == 'points')
            if n and not counted:
                missing.setdefault("what n counts{}: n = 'mice'", []).append(letter)
            if not n and any(v.lower().startswith('error bars') for v in (what, *said)):
                missing.setdefault("what n the error bars{} stand for: n = '5 mice per group'", []).append(letter)
            if 'error bars, ' in said or said == ('', ):
                missing.setdefault("what the error bars{} are: errorbar = 'sem'", []).append(letter)
                said = tuple(v for v in said if v not in ('', 'error bars, '))
            first = known.setdefault((what, said), letter) if said else letter
            if what == 'Points' and not said:
                parts.append(n)
            elif said and first != letter:
                parts.append('; '.join(filter(None, (f'{what} as in {first}', n))))
            elif said or ', ' in what:
                mark = ': ' if len(said) > 1 or ', ' in ''.join(said) else ', '
                parts.append('; '.join(filter(None, (mark.join(filter(None, (what, '; '.join(said)))), n))))
        for look, values in lines.items():
            values = list(dict.fromkeys(values))
            parts.append(f"{look}{'s' * (len(values) > 1)}, {_listed(values)}")
        parts += dict.fromkeys(last)
        if tests and tested:
            first = known.setdefault(str(tested), letter)
            parts.append(str(tested) if first == letter else f'P-values as in {first}')
        elif tests:
            missing.setdefault('the test behind the p-values{}: test = "two-sided Welch\'s t-test"', []).append(letter)
        ax = fig.axes[own[0]]
        # As the axes write them, with their scripts
        x, y = (next((v for b in (ax, *ax._share[k]) if (v := getattr(b, k + 'label'))), columns.get(k, ''))
                for k in 'xy')
        grouped = kinds & {*GROUPED, 'bar', 'barh', 'stacked_bar'}
        if grouped and any(a.get('horizontal') for a in ax.artists):
            x, y = y, x
        told = re.sub(r'\s*\*+$', '', heading)
        under = next((t['subtitle'] for t in fig._texts if t.get('subtitle') and letter and (
            found := LETTER.fullmatch(t['s'].strip())) and found[1] == letter), '')
        if not told and (y if turned else x) and kinds & DISTRIBUTED and not (
                kinds & {'scatter', 'regplot'} or {'x', 'y'} <= {*columns}):
            told = f'Distribution of {y if turned else x}'
        elif not told and x and y and kinds and not kinds & {'heatmap', 'network'}:
            told = f"{y} {'by' if grouped else 'against'} {x}"
        split = [str(call[k]) for k in ('col', 'row') if maker == 'facet' and call.get(k) is not None]
        told += f' for each {" and ".join(split)}' * bool(told and split and not heading)
        # A name such as mRNA keeps its small letter, and so does n
        big = lambda v: v[0].upper() + v[1:] if re.match(r'[a-z]+\b(?! =)', v) else v
        out.append((letter, heading, *(' '.join(big(v) + '.' * (v[-1] not in '.?!') for v in held if v) for held in (
            [told, under.replace('\n', ' ')], parts)), stars))
    return out, missing


def _clustering(given):
    """How a clustermap ordered its rows and columns."""
    sides = [k for k, v in (('rows', 'row'), ('columns', 'col')) if given.get(v + '_cluster', True)]
    metric = given.get('metric', 'euclidean')
    own = given.get('row_linkage') is not None or given.get('col_linkage') is not None
    how = '' if own or callable(metric) else ' ({} linkage, {} distance)'.format(given.get('method', 'average'), {
        'euclidean': 'Euclidean', 'sqeuclidean': 'squared Euclidean', 'cityblock': 'Manhattan'}.get(metric, metric))
    return [f"{' and '.join(sides)} in the order of hierarchical clustering{how}"] * bool(sides)


def legend(fig, path = None, name = '', test = None, n = None, errorbar = None, stars = STARS):
    """The technical half of a figure's legend (see Figure.legend_text)."""
    if path is not None and Path(path).suffix.lower() != '.docx':
        raise ValueError(f"A legend is written as .docx, got '{Path(path).name}'")
    fig._layout()
    letters, held = [k for k, _, _ in _panels(fig)], []
    for what, given in (('test', test), ('n', n), ('errorbar', errorbar)):
        held.append(given if isinstance(given, dict) else {None: given})
        if wrong := [k for k in held[-1] if k is not None and k not in letters]:
            raise ValueError(f'{what} names panel {wrong[0]!r}, but the figure has ' + (
                f"panel{'s' * (len(letters) > 1)} {_listed(letters)}" if any(letters) else 'no letters'))
    # Four stars, where a figure has them, go one step on
    found, missing = _definitions(fig, *held)
    marks = _cutoffs(fig, {v for *_, own in found for v in own}, (*stars, *[0.0001] * (tuple(stars) == STARS)))
    other = fig._medium and not fig._medium.name.startswith(('nature', 'ncomms'))
    title = ('. ' if other else ' | ').join(filter(None, (name, fig._title)))
    title += '.' * bool(title and title[-1] not in '.?!')
    panels = [((f'({k})' if k.isupper() else f'{k},') if k else '', f'{told} {v}'.strip()) for k, _, told, v, _ in
              found if told or v] + [('', marks + '.')] * bool(marks)
    if path is not None:
        Path(path).write_bytes(_document(title, panels))
    if missing:
        warnings.warn('The legend still needs what the figure does not hold:\n' + '\n'.join('* ' + (
            k[0].upper() + k[1:]).format(f" in panel{'s' * (len({*v}) > 1)} {_listed(v)}" if any(v) else '')
            for k, v in missing.items()), stacklevel = 3)
    return _plain(' '.join(filter(None, (title, *(f'{k} {v}'.strip() for k, v in panels)))))
