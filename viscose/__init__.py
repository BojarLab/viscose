"""viscose: scientific plots that are pieces of art. Palettes bring their own special effects."""
from . import marks, text
from .figure import (Figure, Medium, clustermap, compose, facet, jointplot, linkage, media, network, picture,
                     register_medium, schematic, show_png, subplot_mosaic, subplots, upset)
# vc.open, which stays out of __all__, so that `from viscose import *` never hides Python's own open
from .figure import open
# pandas' plotting backend, which pandas finds here by the entry point pandas_plotting_backends, out of __all__ too
from .figure import boxplot_frame, boxplot_frame_groupby, hist_frame, hist_series, plot
from .axes import Axes, stars
from .palettes import (Palette, Press, dark_mode, default_palette, palette, palettes, register_palette, set_palette,
                       get_palette)
from .text import register_glyphs


def __getattr__(name):
    # Loaded when first asked for: importlib.metadata, and drawingml and motion with the xml and urllib modules they
    # pull in, cost more than half of importing viscose, and revision is for figures that are finished
    if name == '__version__':
        from importlib.metadata import version, PackageNotFoundError
        try:
            return version('viscose')
        except PackageNotFoundError:
            return '0.0.0'
    if name in ('deck', 'animate'):
        from .drawingml import deck
        from .motion import animate
        globals().update(deck = deck, animate = animate)
        return globals()[name]
    if name == 'compare':
        from .revision import compare
        globals().update(compare = compare)
        return compare
    if name == 'from_matplotlib':
        from .mpl import from_matplotlib
        globals().update(from_matplotlib = from_matplotlib)
        return from_matplotlib
    if name == 'source_data':
        from .journal import source_data
        globals().update(source_data = source_data)
        return source_data
    if name == 'Picture':
        from .pictures import Picture
        globals().update(Picture = Picture)
        return Picture
    # Qt loads only once vc.qt is asked for, and only where it is installed
    if name in ('drawingml', 'journal', 'motion', 'mpl', 'qt', 'revision'):
        from importlib import import_module
        return import_module('.' + name, __name__)
    raise AttributeError(f"module 'viscose' has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *__all__})


__all__ = ['Axes', 'Figure', 'Medium', 'Palette', 'Picture', 'Press', 'animate', 'clustermap', 'compare', 'compose',
           'dark_mode', 'deck', 'default_palette', 'facet', 'from_matplotlib', 'get_palette', 'jointplot', 'linkage',
           'media', 'network', 'palette', 'palettes', 'picture', 'register_glyphs', 'register_medium',
           'register_palette', 'schematic', 'set_palette', 'show_png', 'source_data', 'stars', 'subplot_mosaic',
           'subplots', 'upset']
