"""viscose: scientific plots that are pieces of art. Palettes bring their own special effects."""
from importlib.metadata import version, PackageNotFoundError
from . import marks, text
from .figure import (Figure, Medium, clustermap, compose, linkage, media, register_medium, show_png, subplot_mosaic,
                     subplots)
from .drawingml import deck
from .motion import animate
# vc.open, which stays out of __all__, so that `from viscose import *` never hides Python's own open
from .figure import open
from .axes import Axes
from .palettes import (Palette, Press, dark_mode, default_palette, palette, palettes, register_palette, set_palette,
                       get_palette)
from .text import register_glyphs
try:
    __version__ = version('viscose')
except PackageNotFoundError:
    __version__ = '0.0.0'
__all__ = ['Axes', 'Figure', 'Medium', 'Palette', 'Press', 'animate', 'clustermap', 'compose', 'dark_mode', 'deck',
           'default_palette', 'get_palette', 'linkage', 'media', 'palette', 'palettes', 'register_glyphs',
           'register_medium', 'register_palette', 'set_palette', 'show_png', 'subplot_mosaic', 'subplots']
