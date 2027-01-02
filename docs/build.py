"""Builds the documentation into a folder that any web server can show: python docs/build.py [folder]
Needs `pip install '.[dev,docs]'` and glycowork for the glycan drawings. --only charts/boxplot builds just the pages
whose names start so, for a quick look, and --quick draws in Lumen alone, which tells whether all of it works. Every
example on every page runs here, each in all six palettes, and a page whose example fails or warns fails the build, so
what the docs show is what the code does."""
import argparse
import html
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import MISSING, fields
from pathlib import Path
from string import Template
from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer, get_lexer_by_name
import viscose as vc
from viscose.palettes import LC_TEXT, legible

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
SITE = 'https://bojarlab.github.io/viscose/'
VERSION = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding = 'utf-8'))['project']['version']
# The Python that runs in the reader's browser, for the examples and the playground
PYODIDE = 'v314.0.8'
# A page with the class `dark` on its root turns its figures dark with it
DARK = 'html.dark'
# The page that overviews' small pictures and the figures on a phone are laid out for, with type that reads there
CARD = vc.Medium('card', 155, 11, min_type = 9)
# The palette that the examples name, which the page swaps for the reader's choice
WRITTEN = "palette = 'lumen'"
GROUPS = {'charts': ['Points and lines', 'Bars', 'Distributions', 'Matrices', 'Sets and networks', 'From the lab',
                     'Arrangements'], 'guides': ['Start here', 'Figures', 'Where they go']}
# The API's pages: a title, what they cover, and their entries, in groups
METHODS = {
    'Plots of values': 'scatter plot step lineplot regplot errorbar fill_between stem hlines vlines',
    'Bars': 'bar barh stacked_bar barplot',
    'Distributions': 'hist boxplot violinplot stripplot pointplot kdeplot ecdfplot ridgeline',
    'Matrices': 'heatmap contour dendrogram colorbar image',
    'Sets, networks, and workflows': 'venn network protein schematic',
    'Pictures': 'picture scale_bar lanes ladder bands',
    'Names and notes': 'legend annotate text bracket arrow highlight',
    'Guides and shapes': 'axhline axvline axline axhspan axvspan rectangle fill',
    'Axes': 'set set_title set_xlabel set_ylabel set_xlim set_ylim set_xscale set_yscale set_xticks set_yticks '
            'tick_params set_tick_size set_spines set_aspect set_polar invert_xaxis invert_yaxis margins grid off '
            'inset',
    'Positions': 'page data boxes hidden get_xlim get_ylim'}
FIGURE = {
    'Saving and showing': 'save show to_png to_svg to_pdf to_eps to_tiff to_pptx to_rgba display_list widget',
    'The page': 'suptitle panel letter legend text add_subplot add_axes set_size layout',
    'For where it is seen': 'in_palette for_medium check build alt_text',
    'For the journal': 'source_data legend_text pictures',
    'Changing a finished figure': 'with_data edit drag find elements properties moves to_code'}
FUNCTIONS = {
    'A page to draw on': 'subplots subplot_mosaic',
    'A figure in one call': 'clustermap facet jointplot upset network schematic picture from_matplotlib',
    'Finished figures': 'open compose compare source_data deck animate',
    'Palettes and media': 'set_palette get_palette default_palette register_palette dark_mode register_medium',
    'Helpers': 'stars linkage register_glyphs show_png'}


def page(text):
    """A page's settings, `key: value` lines above a line of dashes, and its text."""
    head, _, body = text.partition('\n---\n')
    return dict(line.split(': ', 1) for line in head.strip().splitlines()), body.strip()


def markup(md):
    return MarkdownIt('commonmark', {'html': True, 'typographer': False}).enable('table').render(md)


def slug(s):
    return re.sub(r'[^a-z0-9]+', '-', re.sub(r'<[^>]+>|&\w+;', '', s).lower()).strip('-')


def colored(code, language = 'python'):
    """Code as highlighted HTML, in which each palette's name can be swapped."""
    lexer = PythonLexer() if language == 'python' else get_lexer_by_name(language)
    out = highlight(code, lexer, HtmlFormatter(nowrap = True)).rstrip('\n')
    return re.sub(r'(<span class="n">palette</span> <span class="o">=</span> (?:<span class="s1">)?(?:&#39;|\')+'
                  r'(?:</span><span class="s1">)?)lumen', r'\1<b class="word">lumen</b>', out)


def block(code, full = None, live = False, language = 'python'):
    """A block of code with a button that copies it, and where it draws a figure, one that opens it as an editor. `full`
    is the code with what an earlier block of the page prepared for it."""
    tools = '<button class="copy">Copy</button>'
    if live:
        tools += '<button class="edit">Edit and run</button>'
    return (f'<div class="code"{" data-live" if live else ""} data-code="{html.escape(full or code)}"><pre><code>'
            f'{colored(code, language)}</code></pre><div class="tools">{tools}</div></div>')


def local(code):
    """An example's code with its tables read from the repository."""
    return code.replace(SITE + 'data/', (DOCS / 'data').as_posix() + '/')


def drawn(fig, name, out, palettes, thumb = False, own = False, small = True):
    """Writes a figure in all `palettes`, or with `own` in its own for each of them, each as one interactive SVG of both
    themes, with `small` once more as laid out for a phone, and with `thumb` as the small pictures that overviews show.
    Returns what the page needs to hold its place: each palette's width and height, and those of the small one."""
    from PIL import Image
    sizes = {}
    for palette in palettes:
        twin, sizes[palette] = fig if own else fig.in_palette(palette), []
        tall = CARD.width * max(twin.height / twin.width, 0.62)
        for page, kind in ((twin, ''), *([(twin.for_medium(CARD, tall), '-small')] if small else [])):
            svg = page.to_svg(themes = True, interactive = True, dark_when = DARK)
            (out / f'{name}-{palette}{kind}.svg').write_text(svg, encoding = 'utf-8', newline = '\n')
            sizes[palette] += [round(float(v), 1) for v in re.search(r'width="([\d.]+)" height="([\d.]+)"',
                                                                     svg).groups()]
        for dark in (False, True) if thumb else ():
            shown = (twin.in_palette(twin.pal.dark()) if dark else twin).for_medium(CARD, 116)
            Image.open(io.BytesIO(shown.to_png(round(72 * 640 / shown.width)))).convert('RGB').save(
                out / f'{name}-{palette}{"-dark" if dark else ""}.webp', quality = 86, method = 4)
    return sizes


def figure(name, sizes, alt, up):
    """Where a figure goes: the page's script fetches the drawing in the reader's palette."""
    w, h = sizes['lumen'][:2]
    return (f'<figure class="vc" data-figure="{up}figures/{name}" data-sizes="{html.escape(json.dumps(sizes))}" '
            f'style="--w:{w};--h:{h}" role="img" aria-label="{html.escape(alt)}"><noscript><img src="{up}figures/{name}'
            f'-lumen.svg" alt="{html.escape(alt)}"></noscript></figure>')


def played(code, file, name, out, palettes):
    """Runs code that writes a file which plays by itself, in each palette and its dark version, and keeps each."""
    for palette in palettes:
        for dark in ('', '-dark'):
            exec(compile(local(code).replace(WRITTEN, f"palette = '{palette}{dark}'"), name, 'exec'), {})
            shutil.move(file, out / f'{name}-{palette}{dark}{Path(file).suffix}')


def compiled(job):
    """One page with its examples run: its settings, its HTML, its text for readers and assistants, and its examples."""
    source, out, palettes, work = job
    name = source.relative_to(DOCS / 'pages').with_suffix('').as_posix()
    up = '../' * name.count('/')
    settings, text = page(source.read_text(encoding = 'utf-8'))
    figures, examples, told, count, space, before = out / 'figures', [], [text], 0, {}, ''
    # Every example runs in a folder of its own, where it finds the pictures and may save files
    os.chdir(tempfile.mkdtemp(dir = work))
    for picture in (DOCS / 'data').glob('*.png'):
        shutil.copy(picture, '.')
    warnings.simplefilter('error')
    # Other packages' own plans are not the reader's concern
    warnings.filterwarnings('ignore', category = DeprecationWarning)
    warnings.filterwarnings('ignore', category = FutureWarning)
    warnings.filterwarnings('ignore', category = PendingDeprecationWarning)
    def fence(found):
        nonlocal count, space, before
        language, *flags = found[1].split()
        code = found[2].rstrip('\n')
        if language != 'python' or not flags:
            return '\n' + block(code, language = language) + '\n'
        count += 1
        key = f'{name.replace("/", "-")}-{count}'
        kept = {k: v for k, _, v in (f.partition('=') for f in flags)}
        full = code
        if 'run' in kept:
            full = f'{before}\n\n{code}' if before else code
        else:
            space = {}
        try:
            if 'file' in kept:
                played(full, kept['file'], key, figures, palettes)
                alt = html.escape(kept.get('alt', settings['title']).replace('_', ' '))
                shown = (f'<figure class="vc played"><img data-played="{up}figures/{key}" data-suffix="'
                         f'{Path(kept["file"]).suffix}" alt="{alt}"></figure>')
                return f'\n{shown}\n{block(code, full)}\n'
            exec(compile(local(code), key, 'exec'), space)
        except Exception as e:
            raise RuntimeError(f'{source.name}, example {count}: {traceback.format_exc()}') from e
        before = full
        if 'run' in kept:
            return '\n' + block(code, full) + '\n'
        fig = space['fig']
        sizes = drawn(fig, key, figures, palettes, count == 1, 'own' in kept, 'matplotlib' not in kept)
        # The heading that it stands under names it among its page's examples
        part = re.findall(r'^## (.+)$', found.string[:found.start()], re.M)[-1:]
        examples.append({'id': key, 'title': settings['title'], 'part': ''.join(part), 'page': name, 'code': full})
        told[0] = told[0].replace(found[0], f'{found[0]}\n\nThe figure: {fig.alt_text}', 1)
        shown = figure(key, sizes, fig.alt_text, up)
        if 'matplotlib' in kept:
            # The figure that the code starts from, as matplotlib draws it
            space['plot'].savefig(figures / f'{key}.png', dpi = 200)
            shown = (f'<div class="wipe" style="--w:{sizes["lumen"][0]};--h:{sizes["lumen"][1]}">{shown}<img src="{up}'
                     f'figures/{key}.png" alt="The same figure as matplotlib draws it"><input type="range" min="0" '
                     f'max="100" value="50" aria-label="From matplotlib to viscose"></div>')
        # Blocks that start with less than this many spaces are code to Markdown
        return f'\n{shown}\n' + ('' if 'hidden' in kept else block(code, full, live = 'matplotlib' not in kept)) + '\n'
    # A fence's HTML holds blank lines, which would end a block of raw HTML, so it comes in once the text is HTML
    held = []
    text = re.sub(r'^```(\w+[^\n]*)\n(.*?)^```$', lambda m: (
        held.append(fence(m)) or f'<!--held{len(held) - 1}-->'), text, flags = re.S | re.M)
    body = re.sub(r'<!--held(\d+)-->', lambda m: held[int(m[1])], markup(text))
    return name, settings, body, told[0], examples


def linked(text, known, up):
    """A docstring's text as HTML: names in backticks as code, and functions and methods linked to their entries."""
    out = html.escape(text, quote = False)
    out = re.sub(r'`([^`]+)`', r'<code>\1</code>', out)
    def link(m):
        owner = {'fig': 'Figure', 'ax': 'Axes', 'pal': 'Palette', 'viscose': 'vc'}.get(m[1], m[1])
        target = known.get((owner, m[2]))
        return f'<a href="{up}{target}">{m[0]}</a>' if target else m[0]
    return re.sub(r'\b(Axes|Figure|Palette|Press|vc|fig|ax|pal)\.(\w+)', link, out)


def paragraphs(doc, known, up):
    """A docstring in paragraphs of a few sentences each, as it comes in one piece from the source."""
    out = []
    for part in re.split(r'\n\s*\n', inspect.cleandoc(doc)):
        held = ''
        for sentence in re.split(r'(?<=[a-z0-9\)`\'][.:]) (?=[A-Z`])', ' '.join(part.split())):
            held += (' ' if held else '') + sentence
            if len(held) > 330:
                out.append(held)
                held = ''
        if held:
            # A short last sentence stays with the paragraph before it
            if out and len(held) < 90:
                out[-1] += ' ' + held
            else:
                out.append(held)
    return ''.join(f'<p>{linked(p, known, up)}</p>' for p in out)


def signature(f, call):
    """A call with its arguments and their defaults, an argument to a line's piece, so that none breaks within."""
    try:
        params = [p for p in inspect.signature(f).parameters.values() if p.name != 'self']
    except (TypeError, ValueError):
        return f'<code class="call"><b>{call}</b></code>'
    shown = []
    for p in params:
        star = {p.VAR_POSITIONAL: '*', p.VAR_KEYWORD: '**'}.get(p.kind, '')
        value = round(p.default, 4) if isinstance(p.default, float) else p.default
        default = '' if p.default is p.empty else html.escape(f' = {value!r}')
        shown.append(f'<span>{star}{p.name}<i>{default}</i></span>')
    return f'<code class="call"><b>{call}</b>({", ".join(shown)})</code>'


def table(heads, rows):
    line = lambda cells, tag: '<tr>' + ''.join(f'<{tag}>{v}</{tag}>' for v in cells) + '</tr>'
    return f'<table>{line(heads, "th")}{"".join(line(cells, "td") for cells in rows)}</table>'


def reference(examples):
    """The API's pages from the docstrings, each entry with the chart pages whose code calls it: (name, settings, HTML,
    text) per page."""
    shelves = {'axes': ('Axes', 'Every plot, and everything around it: names, guides, ticks, and limits. `ax` is what '
                        'vc.subplots gives you.', METHODS, vc.Axes, 'ax.'),
               'figure': ('Figure', 'The page: saving it, laying it out for a journal, a slide, or a phone, and '
                          'changing it once it is finished.', FIGURE, vc.Figure, 'fig.'),
               'functions': ('Functions', 'What `import viscose as vc` brings: pages to draw on, whole figures in one '
                             'call, and tools for figures that are finished.', FUNCTIONS, vc, 'vc.')}
    known = {}
    for key, (_, _, groups, owner, _) in shelves.items():
        for entry in ' '.join(groups.values()).split():
            known[('vc' if owner is vc else owner.__name__, entry)] = f'api/{key}.html#{entry}'
    shades = [n for n, m in inspect.getmembers(vc.Palette, inspect.isfunction) if not n.startswith('_') and m.__doc__]
    known |= {('Palette', n): f'api/palettes.html#{n}' for n in shades}
    for key, (_, _, groups, owner, _) in shelves.items():
        public = {n for n in (vc.__all__ if owner is vc else vars(owner)) if not n.startswith('_') and (
            callable(getattr(owner, n)) or isinstance(getattr(owner, n), property))}
        missing = public - {'Axes', 'Figure', 'Medium', 'Palette', 'Picture', 'Press', 'palette'} - set(
            ' '.join(groups.values()).split())
        if missing:
            raise RuntimeError(f'The API page {key} leaves out {sorted(missing)}: name each in a group of '
                               'docs/build.py')
    seen = {}
    for e in examples:
        for entry in set(re.findall(r'\.(\w+)\(', e['code'])):
            seen.setdefault(entry, {})[e['page']] = e['title']
    def entry(f, name, call):
        doc = (f.fget if isinstance(f, property) else f).__doc__ or ''
        uses = [f'<a href="../{p}.html">{html.escape(t)}</a>' for p, t in list(seen.get(name, {}).items())[:8]
                if p.startswith('charts/')]
        return (f'<section class="entry" id="{name}"><h3><a href="#{name}">{name}</a></h3>' + signature(f, call) +
                paragraphs(doc, known, '../') + (f'<p class="uses">At work in {", ".join(uses)}</p>' if uses else '') +
                '</section>', f'### {call}{inspect.signature(f) if callable(f) else ""}\n\n{inspect.cleandoc(doc)}\n')
    out = []
    for key, (title, lead, groups, owner, prefix) in shelves.items():
        body, told = '', ''
        for group, names in groups.items():
            made = [entry(getattr(owner, n), n, prefix + n) for n in names.split()]
            body += f'<h2 id="{slug(group)}">{group}</h2>' + ''.join(m[0] for m in made)
            told += f'## {group}\n\n' + '\n'.join(m[1] for m in made)
        out.append((f'api/{key}', {'title': title, 'lead': lead}, body, told))
    classes = [(vc.Palette, 'Palette'), (vc.Press, 'Press'), (vc.Medium, 'Medium'), (vc.Picture, 'Picture')]
    body, told = '', ''
    for owner, name in classes:
        body += f'<h2 id="{slug(name)}">{name}</h2>' + paragraphs(owner.__doc__, known, '../')
        told += f'## {name}\n\n{inspect.cleandoc(owner.__doc__)}\n\n'
        if name in ('Palette', 'Medium'):
            settings = table(('Setting', 'Default'), [(f'<code>{f.name}</code>', '' if f.default is MISSING else
                                                       f'<code>{html.escape(repr(f.default))}</code>')
                                                      for f in fields(owner) if not f.name.startswith('_')])
            body += f'<details><summary>Every setting and its default</summary>{settings}</details>'
        for n, m in inspect.getmembers(owner, inspect.isfunction):
            if not n.startswith('_') and m.__doc__:
                made = entry(m, n, {'Palette': 'pal.', 'Press': 'press.', 'Picture': 'picture.'}.get(name, '') + n)
                body, told = body + made[0], told + made[1] + '\n'
    media = [(f'<code>{k}</code>', f'{m.width:g} mm', f'{m.min_type:g} to {m.max_type:g} pt' if m.max_type else
              f'from {m.min_type:g} pt') for k, m in vc.media.items()]
    body += ('<h2 id="media">Media</h2><p>What <code>medium</code> and <a href="figure.html#for_medium">'
             f'Figure.for_medium</a> take by name.</p>{table(("Name", "Width", "Type"), media)}')
    out.append(('api/palettes', {'title': 'Palettes and media', 'lead': 'The colors and effects of a figure, the press '
                                 'it is printed on, and the page it is seen on.'}, body, told))
    return out


def stylesheet():
    """The site's CSS with every palette's colors and manner, which the page's root picks by name: the site wears what
    its figures wear. Shape, type, and depth come from the palette's own settings."""
    out = []
    for name, pal in vc.palettes.items():
        for p, where in ((pal, f'html[data-palette="{name}"]'), (pal.dark(), f'html.dark[data-palette="{name}"]')):
            rules = re.search(r'\{(.*)\}', p.stylesheet(dark = False))[1]
            page_color = p.color('paper')
            for hue in ('a1', 'b1', 'b0', 'muted'):
                # Text in a shade that reads, in the shade's own hue
                rules += '--text-%s:%s;' % (hue, p.css(legible(p.color(hue), page_color, LC_TEXT + 8)))
            rules += '--on-a1:%s;' % p.css(p.text_on(p.color('a1')))
            soft, slab, small = p.shadow, 1.6 * p.lip, p.extra.get('subtitle_caps')
            # Boxes stand on the page as its marks do: on a soft shadow, on a slab, or flat
            depth = (f'0 {4 + 10 * soft:.0f}px {18 + 30 * soft:.0f}px color-mix(in srgb, var(--vc-a1) '
                     f'{14 + 22 * soft:.0f}%, transparent)' if soft else
                     f'{slab:.1f}px {slab:.1f}px 0 var(--vc-{"a3" if p.is_dark else "a2"})' if slab else 'none')
            rules += ''.join(f'--{k}:{v};' for k, v in {
                'radius': f'{16 * p.corner:.0f}px', 'line': f'{max(1, 0.8 * p.spine_width):.1f}px', 'depth': depth,
                'title-weight': 700 if p.title_bold else 400, 'title-size': f'{p.title_size / 25:.3f}',
                'label-weight': 700 if p.label_bold or p.subtitle_bold else 400,
                'label-size': '.74rem' if small else '.86rem', 'label-case': 'uppercase' if small else 'none',
                'label-track': '.14em' if small else '0'}.items())
            out.append(f'{where}{{{rules}}}')
    return '\n'.join(out) + '\n' + (DOCS / 'site.css').read_text(encoding = 'utf-8')


def webfonts(out):
    """Pyranova, which has Century Gothic's metrics, for readers without Century Gothic, as the figures do."""
    import glycorender
    from fontTools.ttLib import TTFont
    out.mkdir()
    source = Path(glycorender.__file__).parent / 'fonts'
    shutil.copy(source / 'LICENSE.txt', out)
    for style in ('Regular', 'Bold', 'Italic'):
        font = TTFont(source / f'Pyranova-{style}.ttf')
        font.flavor = 'woff2'
        font.save(out / f'Pyranova-{style}.woff2')


def shell(name, title, body, lead = '', side = '', wide = False):
    """A page of the site around its content."""
    up = '../' * name.count('/')
    here = name.split('/')[0]
    nav = ''.join(f'<a href="{up}{to}"{" aria-current=page" if here == key else ""}>{label}</a>' for key, to, label in (
        ('charts', 'charts/index.html', 'Charts'), ('guides', 'guides/start.html', 'Guides'),
        ('api', 'api/axes.html', 'API'), ('playground', 'playground.html', 'Playground')))
    words = ''.join(f'<button role="radio" aria-checked="false" data-set="{p}" title="{p}" '
                    f'style="--one:{pal.css("a1")};--two:{pal.css("b1")}"><span>{p}</span></button>'
                    for p, pal in vc.palettes.items())
    about = re.sub(r'[`*]|<[^>]+>', '', lead) or 'Scientific plots that are pieces of art.'
    full = 'viscose: scientific plots that are pieces of art' if name == 'index' else f'{title} · viscose'
    top = f'<h1>{html.escape(title)}</h1>' + (f'<p class="lead">{markup(lead)[3:-5]}</p>' if lead else '')
    return Template((DOCS / 'page.html').read_text(encoding = 'utf-8')).substitute(
        up = up, site = SITE, address = '' if name == 'index' else name + '.html', full = html.escape(full),
        about = html.escape(about), palettes = json.dumps(list(vc.palettes)), nav = nav,
        kind = 'home' if name == 'index' else here, words = words, wide = ' wide' if wide else '', side = side,
        top = '' if name == 'index' else top, body = body, version = VERSION)


def sidebar(here, entries):
    """The list of a part's pages, (group, [(name, title)]) each, with the page shown marked."""
    line = lambda n, t: (f'<li><a href="../{n}{"" if "#" in n else ".html"}"'
                         f'{" aria-current=page" if n == here else ""}>{html.escape(t)}</a></li>')
    parts = ''.join(f'<h2>{group}</h2><ul>{"".join(line(n, t) for n, t in names)}</ul>' for group, names in entries
                    if names)
    return f'<aside><details open><summary>Contents</summary>{parts}</details></aside>'


def card(name, title, up):
    """A chart's picture and name, which lead to its page."""
    return (f'<a class="card" href="{up}{name}.html"><img data-thumb="{up}figures/{name.replace("/", "-")}-1" alt="" '
            f'loading="lazy"><span>{html.escape(title)}</span></a>')


def anchored(body):
    """Headings with an id each, so that others can link to them."""
    return re.sub(r'<h([23])>(.*?)</h\1>', lambda m: (
        f'<h{m[1]} id="{slug(m[2])}"><a href="#{slug(m[2])}">{m[2]}</a></h{m[1]}>'), body)


def main():
    parser = argparse.ArgumentParser(description = 'Builds the documentation')
    parser.add_argument('out', nargs = '?', default = str(DOCS / '_site'), help = 'folder to build into (replaced)')
    parser.add_argument('--only', default = '', help = 'build only pages whose names start so, over an earlier build')
    parser.add_argument('--quick', action = 'store_true', help = 'draw in Lumen alone')
    parser.add_argument('--jobs', type = int, default = min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    out = Path(args.out).resolve()
    # Replaced only if it is empty or an earlier build: a slip such as . would delete everything in it
    if out.exists() and any(out.iterdir()) and not (out / 'search.json').exists():
        sys.exit(f'{out} is neither empty nor an earlier build; give a new folder')
    cache = out / '.pages.json'
    done = json.loads(cache.read_text(encoding = 'utf-8')) if args.only and cache.exists() else {}
    if not args.only:
        shutil.rmtree(out, ignore_errors = True)
    for folder in ('figures', 'charts', 'guides', 'api'):
        (out / folder).mkdir(parents = True, exist_ok = True)
    # Marks the folder as a build from the start, as one that fails halfway is replaced by the next
    if not (out / 'search.json').exists():
        (out / 'search.json').write_text('[]')
    sources = sorted((DOCS / 'pages').rglob('*.md'))
    palettes = ['lumen'] if args.quick else list(vc.palettes)
    asked = [s for s in sources if s.relative_to(DOCS / 'pages').as_posix().startswith(args.only)]
    # The processes end before the folder they work in goes
    with tempfile.TemporaryDirectory(prefix = 'viscose-docs-') as work, ProcessPoolExecutor(args.jobs) as pool:
        for name, *rest in pool.map(compiled, [(s, out, palettes, work) for s in asked]):
            done[name] = rest
            print(name, flush = True)
    pages = {s.relative_to(DOCS / 'pages').with_suffix('').as_posix(): None for s in sources}
    pages = {name: done[name] for name in pages if name in done}
    examples = [e for *_, found in pages.values() for e in found]
    lists = {part: [(group, [(n, s['title']) for n, (s, *_) in sorted(pages.items(), key = lambda p: int(p[1][0].get(
        'order', 99))) if n.startswith(part + '/') and s['group'] == group]) for group in groups]
        for part, groups in GROUPS.items()}
    made, texts = {}, {}
    for name, (settings, body, told, _) in pages.items():
        part = name.split('/')[0]
        if settings.get('api'):
            where = {'vc': 'functions', 'ax': 'axes', 'fig': 'figure'}
            links = [f'<a href="../api/{where[k.split(".")[0]]}.html#{k.split(".")[1]}"><code>{k}</code></a>' for k in
                     settings['api'].split(', ')]
            body += f'<p class="uses">Every argument: {", ".join(links)}</p>'
        if settings.get('instead'):
            body += f'<p class="uses">Instead of: {markup(settings["instead"])[3:-5]}</p>'
        side = sidebar(name, lists[part]) if part in lists else ''
        made[name] = shell(name, settings['title'], anchored(body), settings.get('lead', ''), side, name == 'index')
        texts[name] = (settings, told)
    shelves = reference(examples)
    for name, settings, body, told in shelves:
        contents = [('API', [(n, s['title']) for n, s, *_ in shelves])]
        for group, entry in re.findall(r'<h2 id="[^"]+">(.*?)</h2>|<section class="entry" id="(\w+)">', body):
            if group:
                contents.append((group, []))
            else:
                contents[-1][1].append((f'{name}.html#{entry}', entry))
        made[name] = shell(name, settings['title'], body, settings['lead'], sidebar(name, contents))
        texts[name] = (settings, told)
    cards = ''.join(f'<h2 id="{slug(group)}">{group}</h2><div class="wall">' + ''.join(
        card(n, t, '../') for n, t in names) + '</div>' for group, names in lists['charts'] if names)
    lead = 'Every chart with its code, live: point at a mark, change the palette, or edit the code and run it here.'
    made['charts/index'] = shell('charts/index', 'Charts', cards, lead, wide = True)
    made['playground'] = shell('playground', 'Playground', '<div class="play"></div>',
                               'viscose in your browser: edit, run, and save. Nothing to install, and your data stay '
                               'on your machine.', wide = True)
    # The home page shows some charts too, and each palette's name in its own manner
    words = ''.join(f'<button role="radio" aria-checked="false" data-set="{p}" style="--one:{pal.css("a1")};--two:'
                    f'{pal.css("b1")};--night:{pal.dark().css("a1")};font-weight:{700 if pal.title_bold else 400}">{p}'
                    '</button>' for p, pal in vc.palettes.items())
    made['index'] = made.get('index', '').replace('<!--words-->', words).replace('<!--wall-->', ''.join(
        card(n, t, '') for group, names in lists['charts'] for n, t in names[:2]))
    for name, text in made.items():
        (out / f'{name}.html').write_text(text, encoding = 'utf-8', newline = '\n')
    found = []
    for name, (settings, told) in texts.items():
        if name == 'index':
            continue
        whole = f'# {settings["title"]}\n\n{settings.get("lead", "")}\n\n{told}\n'
        (out / f'{name}.md').write_text(whole, encoding = 'utf-8', newline = '\n')
        about = {'t': settings['title'], 'u': f'{name}.html', 'g': settings.get('group', 'API'), 'h': [], 'x': ''}
        if name.startswith('api/'):
            # An entry for each function, found by its name and by the first lines about it
            found += [about, *({'t': m[1], 'u': f'{name}.html#{m[1].split(".")[1]}', 'g': settings['title'], 'h': [],
                                'x': ' '.join(m[2].split())[:400]} for m in re.finditer(
                                    r'^### (\w+\.\w+)[^\n]*\n\n(.*?)(?=\n\n|\Z)', told, re.S | re.M))]
            continue
        prose = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', re.sub(r'```.*?```', ' ', told, flags = re.S))
        found.append(about | {'h': [settings['title'], *re.findall(r'^##+ (.+)$', told, re.M)][:40],
                              'x': ' '.join(re.sub(r'[`*#|]', '', prose).split())[:6000]})
    (out / 'search.json').write_text(json.dumps(found, ensure_ascii = False), encoding = 'utf-8')
    (out / 'examples.json').write_text(json.dumps(examples, ensure_ascii = False), encoding = 'utf-8')
    cache.write_text(json.dumps(done, ensure_ascii = False), encoding = 'utf-8')
    about = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding = 'utf-8'))['project']['description']
    lines = [f'# viscose {VERSION}', '', f'> {about}', '', 'Install with `pip install viscose`, import as `vc`. Charts '
             "are methods of an axes, `fig, ax = vc.subplots(palette = 'aura')`, and `fig.save('figure.pdf')` writes "
             'any format. Each page below is Markdown; llms-full.txt holds all of them.', '']
    for part, title in (('guides', 'Guides'), ('charts', 'Charts'), ('api', 'API')):
        lines += [f'## {title}', ''] + [f'- [{s["title"]}]({SITE}{n}.md): {s.get("lead", "")}' for n, (s, _) in
                                        texts.items() if n.startswith(part + '/')] + ['']
    (out / 'llms.txt').write_text('\n'.join(lines), encoding = 'utf-8', newline = '\n')
    (out / 'llms-full.txt').write_text('\n'.join((out / f'{n}.md').read_text(encoding = 'utf-8') for n in texts if
                                                 n != 'index'), encoding = 'utf-8', newline = '\n')
    places = ''.join(f'<url><loc>{SITE}{"" if n == "index" else n + ".html"}</loc></url>' for n in made)
    (out / 'sitemap.xml').write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/'
                                     f'schemas/sitemap/0.9">{places}</urlset>\n')
    (out / 'site.css').write_text(stylesheet(), encoding = 'utf-8', newline = '\n')
    shutil.copy(DOCS / 'site.js', out)
    shutil.copytree(DOCS / 'data', out / 'data', dirs_exist_ok = True)
    # What a link to the docs shows where it is shared
    shutil.copy(ROOT / 'examples' / 'readme' / 'hero.png', out)
    if not (out / 'fonts').exists():
        webfonts(out / 'fonts')
    # The reader's Python installs the viscose that these docs describe, from the site itself
    shutil.rmtree(out / 'wheels', ignore_errors = True)
    with tempfile.TemporaryDirectory() as tmp:
        # From a copy, as setuptools would leave its build folders in the checkout
        for part in ('pyproject.toml', 'README.md', 'LICENSE'):
            shutil.copy(ROOT / part, tmp)
        shutil.copytree(ROOT / 'viscose', Path(tmp) / 'viscose', ignore = shutil.ignore_patterns('__pycache__'))
        subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--quiet', '--no-deps', '--wheel-dir',
                        str(out / 'wheels'), tmp], check = True)
    wheel = next((out / 'wheels').glob('*.whl')).name
    worker = (DOCS / 'worker.js').read_text(encoding = 'utf-8')
    (out / 'worker.js').write_text(worker.replace('PYODIDE', PYODIDE).replace('WHEEL', wheel), encoding = 'utf-8',
                                   newline = '\n')
    print(f'{len(made)} pages and {len(examples)} examples in {out}')


if __name__ == '__main__':
    main()
