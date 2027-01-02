"""Fonts and text: Century Gothic where installed, sub- and superscripts, spaced capitals and halos."""
import contextlib
import functools
import math
import os
import re
import threading
import unicodedata
import warnings
from io import BytesIO
from glycorender import pdfwrite
from glycorender.pdfwrite import TTFont, italic_of, pdfmetrics


CAP_HEIGHT = 0.72
# A run in the line, a raised or lowered one, which can hold one of its own, or a bare mark
_RUN = re.compile(r'[_^]\{(?:[^{}]|[_^]\{[^{}]*\})*\}|[^_^]+|[_^]')
# Sub- and superscript characters, which fonts mostly lack, as runs of their own
_SCRIPTS = str.maketrans({**{c: f'_{{{v}}}' for c, v in zip('₀₁₂₃₄₅₆₇₈₉₊₋', '0123456789+-')},
                          **{c: f'^{{{v}}}' for c, v in zip('⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻', '0123456789+-')}})


# The family a figure is laid out and drawn in, per thread, as figures can be drawn on worker threads side by side
_family = threading.local()
# Families whose files this machine lacks, so that each is looked for once, and characters a font was found to lack
_missing, _blank = set(), set()
# What XML cannot hold, control characters among them, which text pasted from elsewhere can bring along
_UNFIT = re.compile('[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]')


@contextlib.contextmanager
def family(font, top = None, bottom = None):
    """Text measured and drawn in a palette's (name, regular file, bold file[, italic file, bold italic file]) family
    while inside, or in the default family for an empty one; lines at most `top` points large and no run of them, sub-
    and superscripts included, under `bottom`, as a medium's type asks (see Figure.for_medium)."""
    before = getattr(_family, 'font', ()), getattr(_family, 'top', None), getattr(_family, 'bottom', None)
    _family.font, _family.top, _family.bottom = tuple(font), top, bottom
    try:
        yield
    finally:
        _family.font, _family.top, _family.bottom = before


def fonts():
    """Regular and bold font names, registered once: the current palette's family where this machine has it, else
    glycorender's house family, Century Gothic or its bundled Pyranova, which has Century Gothic's metrics, the same
    family GlycoDraw sets its labels in, whichever is drawn first. Each comes with its own italic faces where they
    are there ('X-Italic' and 'X-BoldItalic', which italic_of finds), so that italic never brings in another family;
    a family without them leans its upright faces by SLANT."""
    font = getattr(_family, 'font', ())
    if font and font not in _missing:
        name, regular, bold, *italics = font
        if name + '-Bold' not in pdfmetrics.fonts:
            try:
                pdfmetrics.registerFont(TTFont(name, regular))
                pdfmetrics.registerFont(TTFont(name + '-Bold', bold))
            except FileNotFoundError:
                _missing.add(font)
                warnings.warn(f"The palette's font {name} ({regular}, {bold}) is not on this machine, so its text is "
                              'set in the house font', stacklevel = 2)
            if font not in _missing and len(italics) == 2:
                try:
                    faces = TTFont(name + '-Italic', italics[0]), TTFont(name + '-BoldItalic', italics[1])
                    pdfmetrics.registerFont(faces[0])
                    pdfmetrics.registerFont(faces[1])
                except FileNotFoundError:
                    pass
        if font not in _missing:
            return name, name + '-Bold'
    # The house family, which glycorender registers once for GlycoDraw and viscose alike
    name = pdfwrite.register_bundled_fonts()
    return name, name + '-Bold'


# glycorender's Pyranova SNFG: monosaccharides by name or by private-use character, and linkages, set as SNFG symbols
# and bonds in color, inline in any text through $\snfg{...}$ or those characters
_SYMBOL_CHARS = re.compile('[\ue000-\ue2ff]+')


def snfg():
    """The SNFG font's TrueType reader, registered once as 'PyranovaSNFG'."""
    if 'PyranovaSNFG' not in pdfmetrics.fonts:
        pdfmetrics.registerFont(TTFont('PyranovaSNFG', os.path.join(os.path.dirname(pdfwrite.__file__), 'fonts',
                                                                    'PyranovaSNFG-Regular.ttf')))
    return pdfmetrics.fonts['PyranovaSNFG'].ttf


@functools.lru_cache(1)
def _spellings():
    """Each of the SNFG font's private-use characters as the name or linkage that sets it, the plainest where several
    do (a bond's (a1-4) before its (α1-4))."""
    ttf = snfg()
    chars = {g: chr(c) for c, g in ttf.cmap.items()}
    spelled = {}
    for lig, parts in ttf.ligatures().items():
        text = ''.join(chars.get(g, '') for g in parts)
        if lig not in spelled or (not text.isascii(), len(text), text) < (not spelled[lig].isascii(),
                                                                         len(spelled[lig]), spelled[lig]):
            spelled[lig] = text
    return {chr(c): spelled.get(g, chr(c)) for c, g in ttf.cmap.items() if 0xE000 <= c < 0xE300}


@functools.lru_cache(4096)
def _symbol(g):
    """An SNFG glyph's ink box (x0, y0, x1, y1) and advance, per point of type, over all its layers."""
    ttf = snfg()
    points = [(a[i], a[i + 1]) for layer, _ in ttf.layers(g) or [(g, None)] for _, a in ttf.outline(layer)
              for i in range(0, len(a), 2)]
    em, xs, ys = ttf.units_per_em, [p[0] for p in points], [p[1] for p in points]
    return ((min(xs) / em, min(ys) / em, max(xs) / em, max(ys) / em) if points else (0.0, 0.0, 0.0, 0.0),
            ttf.width(g) / 1000.0)


def runs(text):
    """Split 'log_{2} x' or 'log₂ x' into (text, rise, scale) pieces, with math between dollar signs as its plain
    reading: '$\\frac{a}{b}$' as 'a/b', which alt text, hover text, and names take."""
    out = []
    text = str(text)
    if _SYMBOL_CHARS.search(text):
        text = _SYMBOL_CHARS.sub(lambda m: ''.join(_spellings().get(ch, ch) for ch in m.group()), text)
    if '$' in text:
        text = ''.join(_reading(_parse(_tokens(v))) if i % 2 else v.replace('\\$', '$')
                       for i, v in enumerate(_MATH.split(text)))
    if '{' in text or not text.isascii():
        # A script character within a script, as in H_{x²}, reads as its plain digit there
        text = ''.join(_flat(v) if v[0] in '_^' and len(v) > 2 else v.translate(_SCRIPTS) for v in _RUN.findall(text))
    for piece in _RUN.findall(text):
        if piece[0] in '_^' and len(piece) > 2:
            out.append((piece[2:-1], -0.22 if piece[0] == '_' else 0.38, 0.7))
        else:
            out.append((piece, 0.0, 1.0))
    return out


def _flat(script):
    """A _{} or ^{} run without scripts of its own, whose characters stay in line."""
    inner = re.sub(r'[_^]\{([^{}]*)\}', r'\1', script[2:-1].translate(_SCRIPTS))
    return script[:2] + inner + '}'


def clean(text):
    """Text as an XML file can hold it: a control character, which some copied text brings along, is left out."""
    return _UNFIT.sub('', text)


def reading(text):
    """Text with its math, sub- and superscripts, and SNFG symbols as they read, as in runs, for shape names and hover
    text; anything else as given, so that names without them stay as they were."""
    text = str(text)
    if not any(mark in text for mark in ('$', '_{', '^{')) and not _SYMBOL_CHARS.search(text):
        return text
    return ''.join(t for t, _, _ in runs(text))


# Math between unescaped dollar signs, a TeX subset: Greek, symbols, sub- and superscripts, fractions, roots, accents,
# upright function names and text, and spaces, so that '$\log_2$ FC' and '$\Delta G$' set as a typesetter would
_MATH = re.compile(r'(?<!\\)\$(.+?)(?<!\\)\$')
_TOKEN = re.compile(r'\\[A-Za-z]+|\\.|[{}^_]|\s+|.')
_GREEK = dict(zip(
    ('alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi omicron pi rho '
     'sigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega').split(),
    'αβγδεεζηθθικλμνξοπρστυφφχψωΓΔΘΛΞΠΣΥΦΨΩ'))
_SYMBOLS = {**_GREEK, 'cdot': '·', 'times': '×', 'pm': '±', 'leq': '≤', 'le': '≤', 'geq': '≥', 'ge': '≥', 'neq': '≠',
            'ne': '≠', 'approx': '≈', 'sim': '~', 'infty': '∞', 'partial': '∂', 'to': '→', 'rightarrow': '→',
            'leftarrow': '←', 'gets': '←', 'leftrightarrow': '↔', 'uparrow': '↑', 'downarrow': '↓',
            'updownarrow': '↕', 'equiv': '≡', 'div': '÷', 'bullet': '•', 'surd': '√', 'dagger': '†', 'ddagger': '‡',
            'S': '§', 'P': '¶', 'circ': '°', 'degree': '°', 'prime': '′', 'ldots': '…',
            'dots': '…', 'cdots': '···', 'sum': '∑', 'prod': '∏', 'int': '∫', 'AA': 'Å', 'ell': 'ℓ', 'hbar': 'ħ',
            'cap': '∩', 'neg': '¬', 'lnot': '¬', '%': '%', '$': '$', '#': '#', '&': '&', '_': '_', '{': '{', '}': '}',
            '|': '||', 'langle': '<', 'rangle': '>', 'backslash': '\\'}
_FUNCTIONS = set('log ln lg exp sin cos tan sec csc cot sinh cosh tanh arcsin arccos arctan max min sup inf lim det '
                 'deg arg gcd Pr mod dim ker'.split())
# What each space takes, in ems
_SPACES = {',': 0.17, ':': 0.22, '>': 0.22, ';': 0.28, ' ': 0.25, 'quad': 1.0, 'qquad': 2.0, '!': -0.17}
# What an accent puts over its base: a rule, or a mark set small over it, and how it reads in plain text
_ACCENTS = {'bar': ('rule', '̄'), 'overline': ('rule', '̅'), 'hat': ('ˆ', '̂'),
            'widehat': ('ˆ', '̂'), 'tilde': ('˜', '̃'), 'widetilde': ('˜', '̃'), 'dot': ('˙', '̇'),
            'ddot': ('¨', '̈'), 'vec': ('→', '⃗')}
# How far italic slants where a family has no italic face, as a share of the height: Century Gothic Italic's angle,
# at which glycorender leans every
# italic too, as Century Gothic's italic is its upright leaning so
SLANT = math.tan(math.radians(7.6))
# Signs that TeX sets as relations and as binary operators
_RELATIONS = '=<>≤≥≠≈≡~→←↔'
_OPERATORS = '+−±×÷·•∩'


def _styled(nodes, italic):
    """Math nodes with all their text upright, or all italic."""
    out = []
    for node in nodes:
        if node[0] == 't':
            out.append(('t', node[1], italic))
        elif node[0] in ('group', 'accent'):
            out.append(node[:-1] + (_styled(node[-1], italic), ))
        elif node[0] == 'script':
            out.append(('script', _styled([node[1]], italic)[0], *(None if v is None else _styled(v, italic)
                                                                   for v in node[2:])))
        elif node[0] == 'frac':
            out.append(('frac', _styled(node[1], italic), _styled(node[2], italic)))
        elif node[0] == 'sqrt':
            out.append(('sqrt', _styled(node[1], italic), _styled(node[2], italic)))
        else:
            out.append(node)
    return out


def _tokens(tex):
    return _TOKEN.findall(tex)


def _parse(tokens, stop = None, one = False):
    """Math as nodes: ('t', text, italic), ('script', base, sub, sup), ('frac', num, den), ('sqrt', index, radicand),
    ('accent', name, base), ('snfg', glycan), and ('space', ems), from tokens, which it takes from the front, up to
    `stop`, or the first node alone with `one`."""
    out = []
    def ahead():
        # The next token past any space, which TeX skips before an argument
        while tokens and tokens[0].isspace():
            tokens.pop(0)
        return tokens[0] if tokens else '}'
    def group():
        # One argument: a braced group, or else the next piece whole, such as a command with arguments of its own
        if ahead() == '}':
            return []
        if tokens[0] == '{':
            tokens.pop(0)
            return _parse(tokens, '}')
        return _parse(tokens, one = True)
    def words():
        # Text as written, spaces and all, with symbols named by their commands
        if ahead() != '{':
            return tokens.pop(0) if tokens else ''
        tokens.pop(0)
        depth, got = 1, []
        while tokens:
            t = tokens.pop(0)
            depth += (t == '{') - (t == '}')
            if not depth:
                break
            got.append(_SYMBOLS.get(t[1:], t[1:] if len(t) == 2 else t) if t[0] == '\\' else t)
        return ''.join(got)
    while tokens:
        t = tokens.pop(0)
        if t == stop:
            break
        if t == '{':
            node = ('group', _parse(tokens, '}'))
        elif t in '^_':
            base = out.pop() if out else ('t', '', False)
            sub, sup = (base[2], base[3]) if base[0] == 'script' else (None, None)
            base = base[1] if base[0] == 'script' else base
            arg = group()
            sub, sup = (arg, sup) if t == '_' else (sub, arg)
            node = ('script', base, sub, sup)
        elif t[0] == '\\':
            name = t[1:]
            if name in _SPACES:
                node = ('space', _SPACES[name])
            elif name in ('frac', 'dfrac', 'tfrac'):
                num = group()
                node = ('frac', num, group())
            elif name == 'sqrt':
                index = []
                if ahead() == '[':
                    tokens.pop(0)
                    index = _parse(tokens, ']')
                node = ('sqrt', index, group())
            elif name in _ACCENTS:
                node = ('accent', name, group())
            elif name in ('text', 'textrm', 'textbf', 'mbox'):
                node = ('t', words(), False)
            elif name == 'snfg':
                node = ('snfg', words())
            elif name in ('mathrm', 'operatorname', 'mathbf', 'mathsf', 'mathit'):
                # Math in one style throughout: upright, as units and names, or italic
                node = ('group', _styled(group(), name == 'mathit'))
            elif name in ('left', 'right', 'big', 'Big', 'bigl', 'bigr', 'displaystyle', 'textstyle', 'limits'):
                continue
            elif name in _FUNCTIONS:
                node = ('t', name, False)
            else:
                node = ('t', _SYMBOLS.get(name, t), False)
        elif t.isspace():
            continue
        else:
            # Letters are variables, set in italic; a hyphen is a minus
            node = ('t', '−' if t == '-' else t, t.isascii() and t.isalpha())
        out.append(node)
        if one:
            break
    # A relation takes a thick space on either side and an operator between two operands a medium one, as TeX sets
    # them, while a sign that leads, such as a minus, takes none
    spaced = []
    for node in out:
        sign = node[1] if node[0] == 't' and len(node[1]) == 1 else ''
        lead = not spaced or spaced[-1][0] == 'space' or (spaced[-1][0] == 't' and spaced[-1][1][-1:] in
                                                         _RELATIONS + _OPERATORS + '([{')
        gap = 0.0 if not sign else 0.28 if sign in _RELATIONS else 0.22 if sign in _OPERATORS and not lead else 0.0
        spaced += [('space', gap), node, ('space', gap)] if gap else [node]
    merged = []
    for node in spaced:
        if node[0] == 't' and merged and merged[-1][0] == 't' and merged[-1][2] == node[2]:
            merged[-1] = ('t', merged[-1][1] + node[1], node[2])
        else:
            merged.append(node)
    return merged


def _reading(nodes):
    """Math nodes as plain text, with scripts as _{} and ^{} runs, a fraction as 'a/b', and a root as '√x'."""
    out = []
    wrap = lambda v: v if len(v) < 2 or v[0] + v[-1] == '()' else '(%s)' % v
    for node in nodes:
        kind = node[0]
        if kind == 't':
            out.append(node[1])
        elif kind == 'group':
            out.append(_reading(node[1]))
        elif kind == 'script':
            out.append(_reading([node[1]]) + ''.join(_flat('%s{%s}' % (mark, _reading(part))) for mark, part in
                                                     (('_', node[2]), ('^', node[3])) if part))
        elif kind == 'frac':
            out.append('%s/%s' % (wrap(_reading(node[1])), wrap(_reading(node[2]))))
        elif kind == 'sqrt':
            out.append('√' + wrap(_reading(node[2])))
        elif kind == 'accent':
            out.append(_reading(node[2]) + _ACCENTS[node[1]][1])
        elif kind == 'snfg':
            out.append(''.join(_spellings().get(ch, ch) for ch in node[1]))
        else:
            out.append(' ' if node[1] > 0.1 else '')
    return ''.join(out)


@functools.lru_cache(4096)
def _ink(name, ch):
    """A character's lowest and highest ink in a font, per point of type."""
    ttf = pdfmetrics.fonts[name].ttf
    ys = [a[i] for _, a in ttf.outline(ttf.gid(ch)) for i in range(1, len(a), 2)]
    return (min(ys) / ttf.units_per_em, max(ys) / ttf.units_per_em) if ys else (0.0, 0.0)


def _set(nodes, name, size, x, rise, k, fit):
    """Math nodes laid out from x: (text, x, rise, scale, slant) pieces, SNFG glyphs as (glyph id, x, rise, scale, 0),
    and rules (None, points, thickness), with rise and points' heights in sizes of type and x in points, and how far it
    advances, its ink's top, and its bottom. `fit` is the least scale a run takes and the tracking its letters take,
    as draw spaces them."""
    (least, tracking), pieces, top, bottom = fit, [], 0.0, 0.0
    for node in nodes:
        kind = node[0]
        if kind == 't':
            if not node[1]:
                continue
            k_ = max(k, least)
            face = italic_of(name) or name if node[2] else name
            pieces.append((node[1], x, rise, k_, SLANT if node[2] else 0.0))
            x += pdfmetrics.stringWidth(node[1], face, size * k_) + tracking * len(node[1])
            top = max([top] + [rise + k_ * _ink(face, ch)[1] for ch in node[1]])
            bottom = min([bottom] + [rise + k_ * _ink(face, ch)[0] for ch in node[1]])
            # An italic run leans past its advance, which upright text after it gives back
            x += 0.04 * size * k_ if node[2] else 0.0
        elif kind == 'snfg':
            # As a shaper sets the SNFG font: names and linkages become symbols and bonds, which join, and a
            # modification its label, centered over its symbol by the font's positioning (glycorender 0.7.1 places
            # glyphs; an older one sets each at its own advance)
            k_, ttf = max(k, least), snfg()
            em = ttf.units_per_em
            placed = (ttf.place(node[1]) if hasattr(ttf, 'place') else
                      [(g, 0, ttf.advances[g]) for g in ttf.shape(node[1])])
            for g, shift, advance in placed:
                (_, y0, _, y1), _ = _symbol(g)
                pieces.append((g, x + shift / em * size * k_, rise, k_, 0.0))
                top, bottom = max(top, rise + k_ * y1), min(bottom, rise + k_ * y0)
                x += advance / em * size * k_
        elif kind == 'group':
            found, x, t, b = _set(node[1], name, size, x, rise, k, fit)
            pieces += found
            top, bottom = max(top, t), min(bottom, b)
        elif kind == 'space':
            x += node[1] * size * k
        elif kind == 'script':
            found, x, t, b = _set([node[1]], name, size, x, rise, k, fit)
            pieces += found
            ends = x
            for part, lift in ((node[2], -0.22 if node[3] is None else -0.28), (node[3], max(0.38, t - rise - 0.35))):
                if part:
                    got, end, t2, b2 = _set(part, name, size, x, rise + lift * k, k * 0.7, fit)
                    pieces += got
                    ends, top, bottom = max(ends, end), max(top, t2), min(bottom, b2)
            x = ends
            top, bottom = max(top, t), min(bottom, b)
        elif kind == 'frac':
            small = max(0.5, k * 0.75)
            num = _set(node[1], name, size, 0.0, 0.0, small, fit)
            den = _set(node[2], name, size, 0.0, 0.0, small, fit)
            pad, wide = 0.12 * size * k, max(num[1], den[1])
            # The bar on the math axis, half the height of a lowercase letter, with each part clear of it
            axis = rise + 0.27 * k
            up, down = axis + 0.1 * k - num[3], axis - 0.1 * k - den[2]
            for got, end, lift in ((num[0], num[1], up), (den[0], den[1], down)):
                shift = x + pad + (wide - end) / 2
                for p in got:
                    pieces.append((p[0], p[1] + shift, p[2] + lift, p[3], p[4]) if p[0] is not None else
                                  (None, [(px + shift, py + lift) for px, py in p[1]], p[2]))
            pieces.append((None, [(x + pad * 0.5, axis), (x + 1.5 * pad + wide, axis)], 0.06 * k))
            top, bottom = max(top, up + num[2]), min(bottom, down + den[3])
            x += 2 * pad + wide
        elif kind == 'sqrt':
            got, end, t, b = _set(node[2], name, size, x + 0.5 * size * k, rise, k, fit)
            t, b = max(t, rise + 0.5 * k), min(b, rise)
            over = t + 0.1 * k
            em = size * k
            pieces.append((None, [(x + 0.02 * em, rise + 0.3 * k), (x + 0.1 * em, rise + 0.36 * k),
                                  (x + 0.24 * em, b - 0.04 * k), (x + 0.42 * em, over), (end + 0.06 * em, over)],
                           0.06 * k))
            if node[1]:
                index = _set(node[1], name, size, x, rise + 0.45 * k, k * 0.5, fit)
                pieces += index[0]
            pieces += got
            top, bottom, x = max(top, over + 0.03 * k), min(bottom, b - 0.04 * k), end + 0.12 * em
        elif kind == 'accent':
            got, end, t, b = _set(node[2], name, size, x, rise, k, fit)
            pieces += got
            mark = _ACCENTS[node[1]][0]
            if mark == 'rule':
                pieces.append((None, [(x + 0.02 * size * k, t + 0.1 * k), (end - 0.02 * size * k, t + 0.1 * k)],
                               0.05 * k))
                t += 0.13 * k
            else:
                small = k * (0.6 if mark == '→' else 0.9)
                low = _ink(name, mark)[0]
                # Over the middle of its base, leaning with it where the base is italic
                lean = SLANT * (t - rise) * size * 0.5 if any(p[0] is not None and p[4] for p in got) else 0.0
                w = pdfmetrics.stringWidth(mark, name, size * small)
                pieces.append((mark, (x + end - w) / 2 + lean, t + 0.06 * k - low * small, small, 0.0))
                t += 0.06 * k + (_ink(name, mark)[1] - low) * small
            top, bottom, x = max(top, t), min(bottom, b), end
    return pieces, x, top, bottom


# A unit, alone or in a product or ratio: mM, µm, mg/mL, cm^{-1}, °C, a.u.
_UNIT = r'(?:[fpnµμmcdkMGT]?(?:mol|Hz|Da|Pa|eV|cal|bar|bp|[mgshLlMVAWJNKBU])|°[CF]|min|[dbhu]|ppm|ppb|rpm|a\.u\.)' \
    r'(?:\^(?:\{[-−]?\d+\}|\d))?'
# What capitals would turn into something else: Greek letters, glycans and their linkages, words with a capital inside,
# such as pH, mRNA, or GlcNAc, and units, which stand in brackets or after a number
_KEPT = re.compile('([\u00b5\u0370-\u03ff]+|\\S*(?<![A-Za-z0-9])[ab?][12?]-[\\d/?]+\\S*|\\w*[a-z]\\w*[A-Z]\\w*|'
                   rf'(?<!\w)\({_UNIT}(?:[ /·*]{_UNIT})*\)|(?<=\d)[ \u00a0]?{_UNIT}(?:[/·]{_UNIT})*(?![\w(-]))')


def spaced(pal, text, caps = None):
    """A palette's treatment of axis names, or with `caps` of another line: capitals, where the palette asks for them,
    but never where they would say something else: in math, in Greek letters, as a capital alpha or mu reads as an A or
    an M, in units, as mm is not MM, and in names such as pH or Gal(b1-3)."""
    if not (pal.caps if caps is None else caps):
        return str(text)
    return ''.join('$%s$' % part if i % 2 else ''.join(s if j % 2 else s.upper() for j, s in enumerate(
        _KEPT.split(part))) for i, part in enumerate(_MATH.split(str(text))))


# Characters set in a tabular figure's cell, and those of numbers whose kerning a tabular column leaves out
FIGURES = '0123456789'
NUMERIC = FIGURES + '.,-+−'
# What a column of tick labels lines up on its decimal point: a sign, digits, and an optional fraction, with anything
# after them, such as a unit
_DECIMAL = re.compile(r'[-+−]?(?:\d[\d,]*)?(?:\.\d*)?')


@functools.lru_cache(64)
def _figures(name):
    """The cell a tabular figure takes in a font, per point of type, or None where its figures are tabular already: all
    of one width and never kerned, as Century Gothic's are."""
    ttf = pdfmetrics.fonts[name].ttf
    widths = {ttf.width(ttf.gid(ch)) for ch in FIGURES}
    kerned = any(ttf.kern(ttf.gid(a), ttf.gid(b)) for a in NUMERIC for b in NUMERIC)
    return max(widths) / 1000.0 if len(widths) > 1 or kerned else None


@functools.lru_cache(4096)
def _bearings(name, ch):
    """A character's left and right side bearings in a font, per point of type: how far its ink stands in from the
    edges of its advance. A character without ink, such as a space, has none."""
    ttf = pdfmetrics.fonts[name].ttf
    g = ttf.gid(ch)
    xs = [a[i] for _, a in ttf.outline(g) for i in range(0, len(a), 2)]
    if not xs:
        return 0.0, 0.0
    return min(xs) / ttf.units_per_em, ttf.width(g) / 1000.0 - max(xs) / ttf.units_per_em


def _spaced(line, name):
    """A line with the spaces its font lacks, such as a tab or a narrow one between thousands, as ordinary ones, and
    without characters that only steer a layout, such as a zero-width space or a soft hyphen: both would draw as the
    font's empty box or as a hyphen where none belongs."""
    if line.isprintable():
        return line
    ttf = pdfmetrics.fonts[name].ttf
    return ''.join(' ' if ch.isspace() and not ttf.gid(ch) else '' if unicodedata.category(ch) in ('Cc', 'Cf') else ch
                   for ch in line)


def _pieces(line, name, size, tracking, tabular):
    """One line as (text, x, rise, scale) pieces from its start, its width, and how far its ink stands in from either
    end. Tabular figures each take the same cell, centered in it and never kerned, which takes a piece per character
    in a font whose figures differ."""
    least = (getattr(_family, 'bottom', None) or 0.0) / size if size else 0.0
    if _SYMBOL_CHARS.search(line):
        # SNFG characters become symbols, as math of their own in text and as a command within math
        line = ''.join('$%s$' % _SYMBOL_CHARS.sub(lambda m: '\\snfg{%s}' % m.group(), part) if i % 2 else
                       _SYMBOL_CHARS.sub(lambda m: '$\\snfg{%s}$' % m.group(), part)
                       for i, part in enumerate(_MATH.split(line)))
    if _MATH.search(line):
        # Text and math in turn, math as its layout sets it, with rules (None, points, thickness) among the pieces
        pieces, pen = [], 0.0
        for i, part in enumerate(_MATH.split(line)):
            if i % 2:
                found, pen, _, _ = _set(_parse(_tokens(part)), name, size, pen, 0.0, 1.0, (least, tracking))
                pieces += found
            elif part:
                found, w, _ = _pieces(part, name, size, tracking, tabular)
                pieces += [(p[0], p[1] + pen, *p[2:]) for p in found]
                pen += w
        inked = [p for p in pieces if isinstance(p[0], int) or p[0] is not None and p[0].strip()]
        if not inked:
            return pieces, pen, (0.0, 0.0)
        face = lambda p: italic_of(name) or name if p[4] else name
        starts = [p[1] + (_symbol(p[0])[0][0] if isinstance(p[0], int) else
                          _bearings(face(p), p[0][0])[0]) * size * p[3] for p in inked]
        ends = [p[1] + (_symbol(p[0])[0][2] * size * p[3] if isinstance(p[0], int) else
                        pdfmetrics.stringWidth(p[0], face(p), size * p[3]) + tracking * (len(p[0]) - 1) -
                        _bearings(face(p), p[0][-1])[1] * size * p[3]) for p in inked]
        return pieces, pen, (min(starts), pen - max(ends))
    cell = _figures(name) if tabular else None
    pieces, pen, ends = [], 0.0, []
    for t, rise, k in runs(line):
        k = max(k, least)
        if not t:
            continue
        if cell is None:
            pieces.append((t, pen, rise, k, 0.0))
            start = pen + _bearings(name, t[0])[0] * size * k
            pen += pdfmetrics.stringWidth(t, name, size * k) + tracking * len(t)
            ends.append((start, pen - tracking - _bearings(name, t[-1])[1] * size * k))
            continue
        for ch in t:
            adv = pdfmetrics.stringWidth(ch, name, size * k)
            shift = (cell * size * k - adv) / 2 if ch in FIGURES else 0.0
            pieces.append((ch, pen + shift, rise, k, 0.0))
            lsb, rsb = _bearings(name, ch)
            ends.append((pen + shift + lsb * size * k, pen + shift + adv - rsb * size * k))
            pen += (cell * size * k if ch in FIGURES else adv) + tracking
    return pieces, pen, (ends[0][0], pen - ends[-1][1]) if ends else (0.0, 0.0)


def width(text, size, bold = False, tracking = 0.0, tabular = False):
    """How far a text runs, its longest line for several; `tabular` sets figures in cells of one width."""
    size = min(size, getattr(_family, 'top', None) or size)
    if '\n' in str(text):
        return max(width(line, size, bold, tracking, tabular) for line in str(text).split('\n'))
    name = fonts()[1 if bold else 0]
    text = _spaced(str(text), name)
    if tabular and _figures(name) is not None or _MATH.search(text) or _SYMBOL_CHARS.search(text):
        return _pieces(text, name, size, tracking, tabular)[1]
    least = (getattr(_family, 'bottom', None) or 0.0) / size if size else 0.0
    return sum(pdfmetrics.stringWidth(t, name, size * max(k, least)) + tracking * len(t) for t, _, k in runs(text))


def decimal(labels):
    """Each label's part before its decimal point, or before what follows its digits, and from there on, for a column
    of numbers that lines up on its decimal points; None for labels with a power of ten, or that are no numbers."""
    found = [_DECIMAL.match(str(s)).group() for s in labels]
    if not labels or any('^{' in str(s) or not any(ch.isdigit() for ch in m) for s, m in zip(labels, found)):
        return None
    return [(m.split('.')[0], str(s)[len(m.split('.')[0]):]) for s, m in zip(labels, found)]


def outline(c, ttf, text, x, y, size, tracking = 0.0):
    """A string's glyph outlines as one path, so that it can be stroked into a halo, or filled, as an SNFG symbol's
    layers are; `text` may also be glyph ids."""
    p, pen, gids = c.beginPath(), x, [ttf.gid(ch) for ch in text] if isinstance(text, str) else text
    k = size / ttf.units_per_em
    for n, g in enumerate(gids):
        cur = (0.0, 0.0)
        for cmd, a in ttf.outline(g):
            if cmd == 'M':
                p.moveTo(a[0] * k + pen, a[1] * k + y)
                cur = (a[0] * k + pen, a[1] * k + y)
            elif cmd == 'L':
                p.lineTo(a[0] * k + pen, a[1] * k + y)
                cur = (a[0] * k + pen, a[1] * k + y)
            elif cmd == 'Q':
                qx, qy, ex, ey = a[0] * k + pen, a[1] * k + y, a[2] * k + pen, a[3] * k + y
                p.curveTo(cur[0] + 2 * (qx - cur[0]) / 3, cur[1] + 2 * (qy - cur[1]) / 3, ex + 2 * (qx - ex) / 3,
                          ey + 2 * (qy - ey) / 3, ex, ey)
                cur = (ex, ey)
            elif cmd == 'Z':
                p.close()
        pen += ttf.width(g) * size / 1000.0 + tracking
        if n + 1 < len(gids):
            pen += ttf.kern(g, gids[n + 1]) * k
    return p


def spans(text, names):
    """Where names stand in a text, for each of its lines, as (start, end, name) in the characters that it draws: whole
    words in any case, in the plural too, with a hyphen or a new line for a space, and the longest name first."""
    plain = lambda s: ''.join(p[0] for p in _pieces(_spaced(s, fonts()[0]), fonts()[0], 10.0, 0.0, False)[0]
                              if isinstance(p[0], str))
    lines, taken = [plain(v) for v in str(text).split('\n')], []
    whole = '\n'.join(lines)
    for name in sorted(names, key = lambda v: -len(str(v))):
        words = [re.escape(v) for v in re.split(r'[\s-]+', plain(str(name).replace('\n', ' '))) if v]
        # A number is no name within another one, as 5 in 1.5
        for m in re.finditer(r'(?<![\w-])(?<!\d[.,](?=\d))%s(?:e?s)?(?![\w-])(?!(?<=\d)[.,]\d)' % r'[\s-]+'.join(
                words), whole, re.I) if words else ():
            if all(m.end() <= a or m.start() >= b for a, b, _ in taken):
                taken.append((*m.span(), name))
    starts = [sum(len(v) + 1 for v in lines[:i]) for i in range(len(lines))]
    return [[(max(a - at, 0), min(b - at, len(v)), name) for a, b, name in sorted(taken, key = lambda t: t[:2])
             if a < at + len(v) and b > at] for at, v in zip(starts, lines)]


def draw(c, x, y, text, size, color, bold = False, ha = 'left', va = 'baseline', rotation = 0.0, tracking = 0.0,
         halo = 0.0, halo_color = (1.0, 1.0, 1.0), linespacing = 1.25, tabular = False, named = None):
    """Draw text at (x, y) in page points; several lines, `linespacing` sizes apart, run downward as one block that
    `va` places. A line's ink, not its advance, lines up on x, by optical margin alignment, so that labels in a column
    and a title over an axis line up by eye; `tabular` sets numbers in figures of one width, which line up by their
    cells, as a table's columns do. `named` gives names that stand in the text a color of their own, by name."""
    text = str(text)
    if not text:
        return
    size = min(size, getattr(_family, 'top', None) or size)
    if '\n' in text:
        parts = text.split('\n')
        lift = {'center': 0.5, 'bottom': 1.0}.get(va, 0.0) * (len(parts) - 1)
        found = spans(text, named) if named else [()] * len(parts)
        for i, part in enumerate(parts):
            drop = (i - lift) * size * linespacing
            draw(c, x + drop * math.sin(math.radians(rotation)), y - drop * math.cos(math.radians(rotation)), part,
                 size, color, bold, ha, va, rotation, tracking, halo, halo_color, tabular = tabular,
                 named = [(a, b, name, named[name]) for a, b, name in found[i]])
        return
    if isinstance(named, dict):
        named = [(a, b, name, named[name]) for a, b, name in spans(text, named)[0]]
    name = fonts()[1 if bold else 0]
    italic = italic_of(name)
    text = _spaced(text, name)
    if not text:
        return
    pieces, w, (lead, tail) = _pieces(text, name, size, tracking, tabular)
    if tabular:
        lead = tail = 0.0
    dx = {'left': -lead, 'center': (tail - lead - w) / 2, 'right': tail - w}[ha]
    dy = {'baseline': 0.0, 'center': -CAP_HEIGHT * size / 2, 'top': -CAP_HEIGHT * size, 'bottom': 0.22 * size}[va]
    n = len(c.ops)
    c.saveState()
    c.translate(x, y)
    if rotation:
        c.rotate(rotation)
    texts, rules = [p for p in pieces if isinstance(p[0], str)], [p for p in pieces if p[0] is None]
    inks = [None] * len(texts)
    if named:
        # Cut where a name starts or ends, each part where it stands in the whole, kerning and all
        whole, texts, inks, at = texts, [], [], 0
        for t, left, rise, k, slant in whole:
            cuts = sorted({0, len(t)} | {v - at for a, b, _, _ in named for v in (a, b) if 0 < v - at < len(t)})
            for a, b in zip(cuts[:-1], cuts[1:]):
                wide = lambda s: pdfmetrics.stringWidth(s, italic if slant and italic else name, size * k)
                texts.append((t[a:b], left + wide(t[:a + 1]) - wide(t[a]) + tracking * a, rise, k, slant))
                inks.append(next((v for v in named if v[0] <= at + a < v[1]), None))
            at += len(t)
    symbols = [p for p in pieces if isinstance(p[0], int)]
    # Said once for each character, as it draws as the font's empty box
    ttf = pdfmetrics.fonts[name].ttf
    lacking = {ch for p in texts for ch in p[0] if not ttf.gid(ch) and (name, ch) not in _blank and ch.isprintable()}
    if lacking:
        _blank.update((name, ch) for ch in lacking)
        warnings.warn(f"The font {name} has no {', '.join(map(repr, sorted(lacking)))}, which draws as an empty box")
    def ruled(width, rgb):
        # A fraction's bar, a root's sign, and an accent's rule, as strokes in the text's color
        for _, points, thick in rules:
            c.setStrokeColorRGB(*rgb, alpha = 1.0)
            c.setLineWidth(thick * size + width)
            c.setLineCap(1)
            c.setLineJoin(1)
            p = c.beginPath()
            p.moveTo(dx + points[0][0], dy + points[0][1] * size)
            for px, py in points[1:]:
                p.lineTo(dx + px, dy + py * size)
            c.drawPath(p, fill = 0, stroke = 1)
    if halo:
        c.saveState()
        c.setStrokeColorRGB(*halo_color, alpha = 1.0)
        c.setLineWidth(halo)
        c.setLineCap(1)
        c.setLineJoin(1)
        for t, at, rise, k, slant in texts:
            c.saveState()
            if slant and not italic:
                # Italic without an italic face leans about its own baseline, which keeps its place in the line
                c.transform(1.0, 0.0, slant, 1.0, -slant * (dy + rise * size), 0.0)
            c.drawPath(outline(c, pdfmetrics.fonts[italic if slant and italic else name].ttf, t, dx + at,
                               dy + rise * size, size * k, tracking), fill = 0, stroke = 1)
            c.restoreState()
        for g, at, rise, k, _ in symbols:
            for layer, _ in snfg().layers(g) or [(g, None)]:
                c.drawPath(outline(c, snfg(), [layer], dx + at, dy + rise * size, size * k), fill = 0, stroke = 1)
        ruled(halo, halo_color)
        c.restoreState()
    for (t, at, rise, k, slant), own in zip(texts, inks):
        c.setFillColorRGB(*(own[3] if own else color), alpha = 1.0)
        c.setFont(italic if slant and italic else name, size * k)
        if slant and not italic:
            c.saveState()
            c.transform(1.0, 0.0, slant, 1.0, -slant * (dy + rise * size), 0.0)
            c.drawString(dx + at, dy + rise * size, t, charSpace = tracking)
            c.restoreState()
            # Which PowerPoint undoes for the box and sets as italic
            c.ops[-1]['slant'] = (slant, dy + rise * size)
        else:
            c.drawString(dx + at, dy + rise * size, t, charSpace = tracking)
        if own:
            # In an interactive SVG, a name lights up what it names
            c.ops[-1].update(series = own[2], hover = ((), ()))
    # An SNFG symbol's layers as filled outlines, in the SNFG's colors, its outline and bonds in the text's
    for g, at, rise, k, _ in symbols:
        for layer, rgb in snfg().layers(g) or [(g, None)]:
            c.setFillColorRGB(*(rgb or color), alpha = 1.0)
            c.drawPath(outline(c, snfg(), [layer], dx + at, dy + rise * size, size * k), fill = 1, stroke = 0)
            # SNFG's own colors, which a theme in PowerPoint keeps and a highlight recedes as a glyph's
            if rgb:
                c.ops[-1]['snfg'] = True
    ruled(0.0, color)
    c.restoreState()
    # PowerPoint sets the line's runs as one text box, aligned as asked, with its halo as a glow, where they follow one
    # another along it; a fraction, a root, or an accent sets each run in a box of its own, and draws its rules
    if getattr(c, 'shapes', False) and not rules and not symbols and all(b[1] >= a[1]
                                                                         for a, b in zip(texts, texts[1:])):
        for op in c.ops[n:]:
            op['line'] = (n, ha, dy, ''.join(t for t, _, _ in runs(text)), halo, tuple(halo_color))


# Points a glyph's median symbol, such as a monosaccharide, takes per point of type, and the least share of that which
# tick labels shrink to, to fit between their neighbors, before every other one is left out
GLYPH_SYMBOL = 1.0
GLYPH_MIN = 0.45
# How far a die-cut layer reaches past the ink, in symbols, as GlycoDraw's own stickers do
GLYPH_CUT = 0.18


def _glycan(label, vertical):
    """A glycan's SNFG drawing from glycowork, or None for a label that names none. Imported here, as glycowork itself
    imports viscose."""
    from glycowork.motif.draw import GlycoDraw
    try:
        return GlycoDraw(label, vertical = vertical, suppress = True, restrict_vocab = True)
    except Exception:
        return None


# What can stand in for a label, by name: a function of (label, vertical) that returns a drawing as SVG, or an object
# with as_svg(), such as a GlycoDraw drawing, or None for a label it cannot draw, which then stays text
GLYPHS = {'glycan': _glycan, 'svg': lambda label, vertical: label}


def register_glyphs(name, maker):
    """Makes `name` usable wherever labels take glyphs, such as tick_params(glyphs = name): `maker(label, vertical)`
    returns the label's drawing, as SVG or an object with as_svg(), or None to keep the label as text. `vertical` asks
    for a drawing that runs up the page, as under a crowded x axis. Shapes that are both filled and outlined are its
    symbols, which all drawings show at one size; one without any takes the size of a symbol as a whole. The built-in
    'glycan' draws with glycowork, whose import makes Aura the palette of later figures unless set_palette has chosen
    one."""
    GLYPHS[name] = maker
    glyph.cache_clear()


def check_glyphs(maker):
    """A glyph maker as given, after checking that it names one or is one."""
    if maker and not callable(maker) and maker not in GLYPHS:
        raise ValueError(f"Glyphs come from a function or one of {', '.join(map(repr, GLYPHS))}, got {maker!r}")
    return maker


def _apply(m, x, y):
    return m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]


def _mul(m, n):
    """The transform `m` followed by `n`."""
    return (m[0] * n[0] + m[1] * n[2], m[0] * n[1] + m[1] * n[3], m[2] * n[0] + m[3] * n[2],
            m[2] * n[1] + m[3] * n[3], m[4] * n[0] + m[5] * n[2] + n[4], m[4] * n[1] + m[5] * n[3] + n[5])


def _det(m):
    return math.sqrt(abs(m[0] * m[3] - m[1] * m[2]))


class Glyph:
    """A drawing that stands in for a label: its display-list ops in units of its median symbol around its anchor, the
    middle of its root symbol (the rightmost, or the lowest in a vertical drawing, as a glycan's reducing end), with y
    up; `box` is the ink's (left, bottom, right, top), `cut` the ops of a die-cut layer under it, colored when drawn,
    `fonts` the glyphs of each font its text uses, `symbols` each symbol's (x, y, radius), where a leader may end,
    and `label` what it draws, which names its shapes in PowerPoint."""
    __slots__ = ('ops', 'cut', 'box', 'fonts', 'symbols', 'label')

    def __init__(self, ops, cut, box, fonts, symbols, label = ''):
        self.ops, self.cut, self.box, self.fonts, self.symbols, self.label = ops, cut, box, fonts, symbols, label

    def extent(self, scale, cut = False):
        """(left, bottom, right, top) around the anchor at `scale` points per symbol, with the cut's reach if drawn."""
        grow = GLYPH_CUT if cut else 0.0
        return tuple((v + grow * s) * scale for v, s in zip(self.box, (-1, -1, 1, 1)))


def smallest(g):
    """The size of a drawing's smallest text, per point of its symbols' size."""
    return min((op['size'] * _det(op['ctm']) for op in g.ops if op['kind'] == 'text'), default = math.inf)


@functools.lru_cache(4096)
def glyph(maker, label, vertical = False):
    """The Glyph that `maker`, a name in GLYPHS or a function, draws for `label`, or None where it draws none. Each is
    made once."""
    label = str(label)
    drawing = (GLYPHS[maker] if isinstance(maker, str) else maker)(label, vertical) if label.strip() else None
    if drawing is None:
        return None
    from glycorender import convert_svg_to_pdf
    ops = convert_svg_to_pdf(drawing if isinstance(drawing, str) else drawing.as_svg(), BytesIO(),
                             return_canvas = True).ops
    # Each op's ink box on the drawing's page. Symbols are what is both filled and outlined, and their middles find the
    # root; a text's box is what the cut runs around
    symbols, kept, boxes, cut, boxed, width = [], [], [], [], [], 0.0
    for op in ops:
        m = op['ctm']
        if op['kind'] == 'text':
            w = pdfmetrics.stringWidth(op['text'], op['font'], op['size']) + op['char_space'] * len(op['text'])
            pts = [_apply(m, op['x'] + u, op['y'] + v * op['size'])
                   for u, v in ((0.0, -0.22), (w, -0.22), (w, CAP_HEIGHT), (0.0, CAP_HEIGHT))]
            reach = 0.0
            boxed += [('m', *pts[0]), ('l', *pts[1]), ('l', *pts[2]), ('l', *pts[3]), ('h', )]
        elif op['kind'] == 'path' and (op['fill'] or op['stroke']):
            pts = [_apply(m, seg[i], seg[i + 1]) for seg in op['path'] for i in range(1, len(seg), 2)]
            reach = op['line_width'] * _det(m) / 2 if op['stroke'] else 0.0
            cut += [(seg[0], *[v for i in range(1, len(seg), 2) for v in _apply(m, seg[i], seg[i + 1])])
                    for seg in op['path']]
            width = max(width, 2 * reach)
        else:
            continue
        if not pts:
            continue
        px, py = [p[0] for p in pts], [p[1] for p in pts]
        kept.append(op)
        boxes.append((min(px) - reach, min(py) - reach, max(px) + reach, max(py) + reach))
        if op['kind'] == 'path' and op['fill'] and op['stroke']:
            symbols.append((max(max(px) - min(px), max(py) - min(py)), (min(px) + max(px)) / 2,
                            (min(py) + max(py)) / 2))
    if not kept:
        return None
    xs, ys = [v for b in boxes for v in (b[0], b[2])], [v for b in boxes for v in (b[1], b[3])]
    unit = sorted(s[0] for s in symbols)[len(symbols) // 2] if symbols else max(max(xs) - min(xs), max(ys) - min(ys))
    if not symbols:
        root = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
    else:
        # The rightmost symbol, or the lowest of a vertical drawing, on the main chain: a fucose hung beside a reducing
        # end shares its place across the chain, so of those, the root is the one whose line runs on unbroken longest
        # (an antenna may share the fucose's line beyond the gap where the core stands), then the one with the most
        # symbols in its line
        along, across = (2, 1) if vertical else (1, 2)
        end = min(s[along] for s in symbols) if vertical else max(s[along] for s in symbols)
        ends = [s for s in symbols if abs(s[along] - end) < 0.1 * unit]
        inward = 1.0 if vertical else -1.0
        def chain(s):
            n = 1
            while True:
                s = next((t for t in symbols if abs(t[across] - s[across]) < 0.1 * unit and
                          0.1 * unit < (t[along] - s[along]) * inward < 3.0 * unit), None)
                if s is None:
                    return n
                n += 1
        root = max(ends, key = lambda s: (chain(s), sum(abs(t[across] - s[across]) < 0.1 * unit for t in symbols)))[1:]
    to_unit = (1.0 / unit, 0.0, 0.0, 1.0 / unit, -root[0] / unit, -root[1] / unit)
    # Shapes of one paint and transform become one path, each joining the latest such path that nothing drawn since
    # overlaps, so that what lies above stays above: a drawing's bonds, its symbols of each kind, and so on. It writes
    # each paint once, which keeps SVG and PDF light, and the rasterizer covers one path where it covered many
    groups, fonts = [], {}
    for op, b in zip(kept, boxes):
        key = None if op['kind'] != 'path' or op.get('fill_grad') else tuple(
            op[k] if k != 'dash' else op[k] and (tuple(op[k][0]), op[k][1]) for k in
            ('ctm', 'fill', 'stroke', 'fill_rgb', 'fill_alpha', 'stroke_rgb', 'stroke_alpha', 'line_width', 'cap',
             'join', 'dash', 'even_odd'))
        k = next((i for i in range(len(groups) - 1, -1, -1) if groups[i][0] == key), None) if key else None
        if k is not None and not any(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
                                     for g in groups[k + 1:] for a in g[2]):
            groups[k][1]['path'] = groups[k][1]['path'] + op['path']
            groups[k][2].append(b)
        else:
            groups.append([key, dict(op), [b]])
        if op['kind'] == 'text':
            fonts.setdefault(op['font'], set()).update(op['ttf'].gid(ch) for ch in op['text'])
    ink = tuple(dict(g[1], ctm = _mul(g[1]['ctm'], to_unit), clip = None) for g in groups)
    # The cut is a path on the drawing's page around every shape and another around the boxes of its text, which goes
    # where the text does, each filled and fattened by a round stroke `GLYPH_CUT` symbols past the widest line, as
    # glycorender cuts its stickers
    cut = tuple(dict(kept[0], kind = 'path', path = path, ctm = to_unit, clip = None, fill = True, stroke = True,
                     line_width = width + 2 * GLYPH_CUT * unit, cap = 1, join = 1, dash = None, fill_grad = None,
                     even_odd = False, glyph_text = bool(i)) for i, path in enumerate((cut, boxed)) if path)
    box = tuple((v - o) / unit for v, o in zip((min(xs), min(ys), max(xs), max(ys)), root * 2))
    marks = tuple(((x - root[0]) / unit, (y - root[1]) / unit, size / 2 / unit) for size, x, y in symbols)
    return Glyph(ink, cut, box, fonts, marks, label)


def draw_glyph(c, g, x, y, scale, cut = None):
    """A glyph with its anchor at (x, y) in page points and `scale` points per symbol, over a die-cut layer in the color
    `cut`, such as a sticker's white on a dark page, or the page's own color as a halo over marks. Its ops keep the
    drawing's own round numbers under one shared transform, which compress better than page points: a glycan takes
    what GlycoDraw's own PDF of it does."""
    m = _mul((scale, 0.0, 0.0, scale, x, y), c.state['ctm'])
    n = len(c.ops)
    # Every op is drawn, text too: a glycan's linkages and substituents are part of its structure, at any size
    legible = g.ops
    lettered = any(op['kind'] == 'text' for op in legible)
    for op in g.cut if cut is not None else ():
        if lettered or not op['glyph_text']:
            c.ops.append(dict(op, ctm = _mul(op['ctm'], m), clip = c.state['clip'], fill_rgb = tuple(cut),
                              stroke_rgb = tuple(cut), fill_alpha = 1.0, stroke_alpha = 1.0))
    for op in legible:
        c.ops.append(dict(op, ctm = _mul(op['ctm'], m), clip = c.state['clip']))
    if getattr(c, 'shapes', False):
        for op in c.ops[n:]:
            op['glyph'] = g.label
    # The page embeds the glyphs of every font its text uses
    for name, gids in g.fonts.items() if lettered else ():
        c.used[name] = pdfmetrics.fonts[name]
        c.glyphs.setdefault(name, set()).update(gids)
