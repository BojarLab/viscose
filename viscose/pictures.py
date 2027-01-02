"""Pictures that viscose did not draw: reading photographs, scans, and SVG drawings, and what a figure shows of them."""
import copy
import functools
import hashlib
import math
import re
import struct
import warnings
import zlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import numpy as np
from glycorender import pdfwrite, raster
from .palettes import CSS


# How the files that hold a pixel's size write its unit
LENGTHS = {'um': 'µm', 'μm': 'µm', 'micron': 'µm', 'microns': 'µm', 'micrometer': 'µm',
           'Â\xb5m': 'µm', '\xb5m': 'µm', 'nanometer': 'nm', 'angstrom': 'Å', 'millimeter': 'mm', 'centimeter': 'cm'}
METRIC = ('pm', 'Å', 'nm', 'µm', 'mm', 'cm', 'm')
# What a TIFF's numbers are, by the type of an entry: how many bytes, and as struct reads them
TIFF_TYPES = {1: (1, 'B'), 2: (1, 's'), 3: (2, 'H'), 4: (4, 'I'), 5: (8, 'II'), 6: (1, 'b'), 7: (1, 's'), 8: (2, 'h'),
              9: (4, 'i'), 10: (8, 'ii'), 11: (4, 'f'), 12: (8, 'd'), 13: (4, 'I'), 16: (8, 'Q'), 17: (8, 'q'),
              18: (8, 'Q')}
# Points per unit of a length in an SVG, whose own unit is taken as a point, as glycorender and viscose write it
SVG_UNITS = {'pt': 1.0, 'px': 0.75, 'in': 72.0, 'mm': 72.0 / 25.4, 'cm': 72.0 / 2.54, 'pc': 12.0}
# The names that mean another shade in a palette, or that it has no need of, as CSS has them
PLAIN = {'white': '#FFFFFF', 'black': '#000000', 'gray': '#808080', 'grey': '#808080'}
# What no reading of a drawing takes, as its warning names it
SVG_MISSING = {'foreignObject': 'text in HTML (foreignObject)', 'textPath': 'text along a path',
               'animate': 'an animation', 'animateTransform': 'an animation'}
# How wide the fonts that drawings are set in run beside the palettes' own, which their text takes at a size as much
# smaller, so that it fills the room it had: of a name's text, the first found here
SVG_FONTS = (('century gothic', 1.0), ('pyranova', 1.0), ('times', 0.84), ('calibri', 0.84), ('carlito', 0.84),
             ('cambria', 0.88), ('myriad', 0.86), ('aptos', 0.9), ('arial', 0.91), ('helvetica', 0.91),
             ('liberation sans', 0.91), ('segoe', 0.91), ('tahoma', 0.91), ('open sans', 0.95), ('roboto', 0.91),
             ('inter', 0.95), ('georgia', 0.92), ('trebuchet', 0.92), ('dejavu', 1.0), ('verdana', 1.0),
             ('sans-serif', 0.91), ('serif', 0.84))
SVG_LENGTHS = ('x', 'y', 'width', 'height', 'cx', 'cy', 'r', 'rx', 'ry', 'x1', 'y1', 'x2', 'y2', 'dx', 'dy')
NUMBER = re.compile(r'[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?')


@dataclass(frozen = True, eq = False)
class Picture:
    """A picture as a figure holds it: `pixels`, the rows and columns shown, 8-bit and gray, RGB, or RGBA, first row at
    the top, or `svg`, the text of a drawing. `size` is the (width, height) of the whole picture in pixels, or in a
    drawing's own units, and `crop` the part of it shown, as (x, y, width, height) from its top left. `levels` are the
    file's values drawn black and white where they are not its own 8-bit shades, `pixel_size` what a pixel measures, as
    (0.108, 'µm'), and `file` and `sha256` the name and the checksum of the file it was read from, by which the original
    of a panel can be found and checked, with the `page` of a stack."""
    pixels: object = None
    svg: str = None
    size: tuple = None
    crop: tuple = None
    levels: tuple = None
    pixel_size: tuple = None
    file: str = None
    sha256: str = None
    page: int = None

    def __repr__(self):
        x, y, w, h = (f'{v:g}' for v in self.crop)
        whole = ' x '.join(f'{v:g}' for v in self.size)
        return f"Picture({self.file or 'an array'}, {w} x {h} from ({x}, {y}) of {whole})"

    def __post_init__(self):
        if (self.pixels is None) == (self.svg is None):
            raise ValueError('A Picture holds pixels or an SVG, and only one of them')
        if self.pixels is not None:
            px = np.asarray(self.pixels)
            if px.dtype != np.uint8 or px.ndim not in (2, 3) or px.ndim == 3 and px.shape[2] not in (3, 4) or not (
                    px.size):
                raise ValueError("A Picture's pixels are 8-bit, in rows and columns of gray, RGB, or RGBA; "
                                 'ax.picture and vc.picture take any others')
            h, w = px.shape[:2]
            object.__setattr__(self, 'pixels', px)
            object.__setattr__(self, 'size', (w, h) if self.size is None else tuple(self.size))
            object.__setattr__(self, 'crop', (0, 0, w, h) if self.crop is None else tuple(self.crop))
            if self.crop[2:] != (w, h):
                raise ValueError(f"This Picture's pixels are {w} by {h} and its crop {self.crop[2]} by {self.crop[3]}")
        elif self.size is None or self.crop is None:
            size = _tidied(self.svg)[1]
            object.__setattr__(self, 'size', size)
            object.__setattr__(self, 'crop', (0.0, 0.0, *size) if self.crop is None else tuple(self.crop))

    @functools.cached_property
    def rgb(self):
        """The bytes of its RGB, as an image op takes them, and those of its alpha or None."""
        px = self.pixels
        if px.ndim == 2:
            return np.repeat(px[:, :, None], 3, axis = 2).tobytes(), None
        return px[:, :, :3].tobytes(), px[:, :, 3].tobytes() if px.shape[2] == 4 else None

    @functools.cached_property
    def key(self):
        """By which its pixels are known in the file that shows them."""
        rgb, alpha = self.rgb
        return pixel_key(rgb, alpha)

    def under(self, box):
        """The colors of its part `box`, (left, top, right, bottom) in the whole picture's pixels, over white, as an
        array of rows by columns by RGB."""
        x, y = self.crop[:2]
        h, w = self.pixels.shape[:2]
        left, top = (min(max(int(v), 0), n - 1) for v, n in ((box[0] - x, w), (box[1] - y, h)))
        right, bottom = max(left + 1, math.ceil(box[2] - x)), max(top + 1, math.ceil(box[3] - y))
        px = self.pixels[top:bottom, left:right].astype(float) / 255.0
        if px.ndim == 2:
            return np.repeat(px[:, :, None], 3, axis = 2)
        cover = px[:, :, 3:] if px.shape[2] == 4 else 1.0
        return px[:, :, :3] * cover + 1.0 - cover

    def part(self, left, top, right, bottom):
        """The bytes of RGB and of alpha or None of some of its columns and rows."""
        h, w = self.pixels.shape[:2]
        if (left, top, right, bottom) == (0, 0, w, h):
            return self.rgb
        return Picture(np.ascontiguousarray(self.pixels[top:bottom, left:right])).rgb


def pixel_key(rgb, alpha):
    """The checksum of an image's pixels, whose alpha counts where anything is transparent."""
    found = hashlib.sha256(rgb)
    if alpha is not None and alpha.count(255) < len(alpha):
        found.update(alpha)
    return found.hexdigest()


def read(image, crop = None, levels = None, pixel_size = None, page = None):
    """A Picture from a file, its bytes, an array, or a Picture, as Axes.picture describes."""
    if pixel_size is not None:
        value, unit = pixel_size if isinstance(pixel_size, (tuple, list)) else (pixel_size, 'µm')
        unit = LENGTHS.get(str(unit), str(unit))
        if not (math.isfinite(value) and value > 0) or unit not in METRIC:
            raise ValueError(f'pixel_size is what a pixel measures in µm, or with its unit, such as (0.4, "nm"), got '
                             f'{pixel_size!r}')
        pixel_size = float(value), unit
    if isinstance(image, Picture):
        if crop is pixel_size is levels is None:
            return image
        if levels is not None:
            raise ValueError('levels are of the values in the file, which a Picture has drawn already: read the file '
                             'again')
        found, held = image, image.crop
        file, digest, size, levels, page = found.file, found.sha256, found.size, found.levels, found.page
        px, svg, pixel_size = found.pixels, found.svg, pixel_size or found.pixel_size
    else:
        file = digest = svg = None
        if isinstance(image, (str, Path)) and not str(image).lstrip()[:5].lower() in ('<svg ', '<?xml'):
            path = Path(image)
            file, data = path.name, path.read_bytes()
        elif isinstance(image, str):
            data = image.encode('utf-8')
        else:
            data = bytes(image) if isinstance(image, (bytes, bytearray, memoryview)) else None
        if data is not None:
            digest = hashlib.sha256(data).hexdigest()
            name = file or 'this picture'
            try:
                px, own, svg = _opened(data, name, page)
            except (ValueError, LookupError, TypeError, OSError, EOFError, SyntaxError, ArithmeticError, struct.error,
                    zlib.error) as err:
                # What is wrong with a picture is told by its name, and anything else comes of a file that broke off
                if str(err).startswith(name):
                    raise
                raise ValueError(f'{name} is damaged or cut short, so it could not be read ({err})') from None
            pixel_size = pixel_size or own
        else:
            px = np.asarray(image)
            digest = hashlib.sha256(px.tobytes()).hexdigest()
        if svg is None:
            px, levels = _shaded(px, levels)
            size = px.shape[1], px.shape[0]
        elif levels is not None:
            raise ValueError('levels are for pixels, and an SVG has none')
        else:
            size, missing = _tidied(svg)[1:]
            if missing:
                warnings.warn(f"{file or 'This SVG'}: left out what viscose does not draw, which is "
                              f"{' and '.join(filter(None, [', '.join(missing[:-1]), missing[-1]]))}", stacklevel = 4)
        held = (0, 0, *size)
    if crop is not None:
        if np.shape(crop) != (4, ) or not np.isfinite(np.asarray(crop, dtype = float)).all():
            raise ValueError(f'crop is (x, y, width, height) from the top left of the picture, got {crop!r}')
        crop = tuple(float(v) if svg else int(round(v)) for v in crop)
        x, y, w, h = crop
        if w <= 0 or h <= 0 or x < held[0] or y < held[1] or x + w > held[0] + held[2] or y + h > held[1] + held[3]:
            raise ValueError(f'The crop {crop} reaches past the picture, which spans {held[0]:g} to '
                             f'{held[0] + held[2]:g} across and {held[1]:g} to {held[1] + held[3]:g} down')
        if svg is None:
            px = px[y - held[1]:y - held[1] + h, x - held[0]:x - held[0] + w]
    # A copy of its own, as a view would hold all that the crop left out, and the caller may change the array
    px = None if px is None else np.array(px, order = 'C')
    return Picture(px, svg, tuple(size), crop or tuple(held), levels, pixel_size, file, digest, page)


def _shaded(values, levels):
    """Pixels in 8 bits, and the values in the file that those draw black and white, None where they are its own."""
    px = np.asarray(values)
    if px.ndim == 3 and px.shape[2] == 1:
        px = px[:, :, 0]
    if px.ndim not in (2, 3) or px.ndim == 3 and px.shape[2] not in (3, 4) or not px.size or (
            px.dtype.kind not in 'buif'):
        raise ValueError('A picture is an array of rows and columns, gray or with 3 or 4 channels, RGB or RGBA, got '
                         f'one of {px.dtype} and shape {px.shape}')
    if levels is not None and (np.shape(levels) != (2, ) or not np.isfinite(levels).all() or levels[0] == levels[1]):
        raise ValueError(f'levels are the values drawn black and white, such as (200, 4000), got {levels!r}')
    if px.dtype == bool:
        px = px.astype(np.uint8) * np.uint8(255)
    # Whole numbers of a wider type that all fit 8 bits are 8-bit shades, but for a 16-bit file's
    if px.dtype.kind in 'ui' and px.dtype != np.uint16 and px.min() >= 0 and px.max() <= 255:
        px = px.astype(np.uint8)
    if px.dtype == np.uint8 and levels is None:
        return px, None
    if px.ndim == 3 and levels is None and px.dtype != np.uint16:
        lo, hi = (float(f(px[np.isfinite(px)], initial = 0.0)) for f in (np.min, np.max))
        if px.dtype.kind != 'f' or lo < -1e-3 or hi > 1.001:
            raise ValueError('A picture in color holds whole numbers from 0 to 255 or of 16 bits, or shares from 0 to '
                             f'1, got {lo:g} to {hi:g}: give the values drawn black and white as levels')
    full = float(np.iinfo(px.dtype).max) if px.dtype.kind in 'ui' else 1.0
    color, alpha = (px[:, :, :3], px[:, :, 3]) if px.ndim == 3 and px.shape[2] == 4 else (px, None)
    known = np.isfinite(color) if px.dtype.kind == 'f' else None
    if levels is None:
        # Of the whole picture, so that no crop changes a shade: a gray one from its darkest pixel to its brightest, as
        # a camera's 16 bits hold less than their range, and a colored one as it was mixed
        lo, hi = (float(color.min()), float(color.max())) if known is None else (
            (float(color[known].min()), float(color[known].max())) if known.any() else (0.0, 1.0))
        if px.ndim == 3 or px.dtype.kind == 'f' and lo >= 0.0 and hi <= 1.0:
            lo, hi = 0.0, full
        levels = lo, hi if hi > lo else lo + 1.0
    lo, hi = (float(v) for v in levels)
    def shade(v):
        return (np.clip((v - lo) / (hi - lo), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if px.dtype.kind == 'u' and px.dtype.itemsize < 3:
        out = shade(np.arange(int(full) + 1, dtype = float))[color]
    else:
        out = shade(np.where(known, color, lo) if known is not None else color.astype(float))
    if alpha is not None:
        alpha = (np.clip(alpha / full, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    elif known is not None and not known.all():
        # What was not measured shows the page
        alpha = np.where(known if known.ndim == 2 else known.all(axis = 2), 255, 0).astype(np.uint8)
    if alpha is not None:
        out = np.dstack([np.repeat(out[:, :, None], 3, axis = 2) if out.ndim == 2 else out, alpha])
    return out, (lo, hi)


def _opened(data, name, page):
    """(pixels, what one measures, None) of a file's bytes, or (None, None, the text of an SVG)."""
    if data[:4] in (b'II*\x00', b'MM\x00*', b'II+\x00', b'MM\x00+'):
        return *_tiff(data, name, page), None
    if page:
        raise ValueError(f'{name} holds one picture, and page is for a TIFF that holds several')
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        px = _png(data)
        return _converted(data, name) if px is None else px, None, None
    if data[:4] == b'%PDF':
        raise ValueError(f'{name} is a PDF that viscose did not draw: export it as an SVG, or as a PNG or a TIFF at '
                         "the journal's resolution")
    head = data[:1000].lstrip(b'\xef\xbb\xbf \t\r\n')
    if head[:1] == b'<' and b'<svg' in data:
        return None, None, data.decode('utf-8-sig', errors = 'replace')
    return _converted(data, name), None, None


def _converted(data, name, page = 0):
    """The pixels of a file, or of one `page` of it, that Pillow reads, such as a JPEG, the right way up."""
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError:
        raise ImportError(f'Reading {name} takes Pillow (pip install pillow); viscose reads a TIFF, a common PNG, and '
                          'an SVG by itself, and takes any picture as an array') from None
    try:
        found = Image.open(BytesIO(data))
        if page:
            found.seek(page)
        found = ImageOps.exif_transpose(found)
    except UnidentifiedImageError:
        raise ValueError(f'{name} is no picture that viscose or Pillow can read') from None
    # A color that stands for what is clear, which a PNG of no more than gray or RGB can name, needs an alpha too
    if found.mode not in ('L', 'RGB', 'RGBA', 'F') and not found.mode.startswith('I') or (
            'transparency' in found.info and found.mode in ('L', 'RGB')):
        found = found.convert('RGBA' if found.mode in ('LA', 'PA') or 'transparency' in found.info else 'L' if
                              found.mode == '1' else 'RGB')
    px = np.asarray(found)
    return px.astype(np.uint16) if found.mode.startswith('I') and px.min() >= 0 and px.max() < 1 << 16 else px


def _rows(w, h, kind, stream):
    """The RGB and alpha of an 8-bit image whose rows are filtered as a PNG's, from its deflated `stream`, as arrays:
    through glycorender's reader, or for a large one through Pillow, where it is installed, which reads the same pixels
    many times faster."""
    chunk = lambda tag, body: struct.pack('>I', len(body)) + tag + body + struct.pack('>I', zlib.crc32(tag + body))
    data = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, kind, 0, 0, 0)) +
            chunk(b'IDAT', stream) + chunk(b'IEND', b''))
    if 1e6 < w * h < 8e7:
        try:
            from PIL import Image
            px = np.asarray(Image.open(BytesIO(data)))
            return (np.repeat(px.reshape(h, w, -1)[:, :, :1], 3, axis = 2) if kind in (0, 4) else px[:, :, :3],
                    px[:, :, -1] if kind > 3 else None)
        except (ImportError, OSError):
            # Without Pillow, or a stream that only the more lenient reader takes
            pass
    c = pdfwrite.Canvas(BytesIO(), pagesize = (1, 1))
    c.drawImage(data)
    op = c.ops[-1]
    return (np.frombuffer(op['rgb'], np.uint8).reshape(h, w, 3),
            None if op['alpha'] is None else np.frombuffer(op['alpha'], np.uint8).reshape(h, w))


def _png(data):
    """The pixels of a PNG as the file holds them, or None for one that only Pillow reads: with its rows interlaced, or
    in fewer than 8 bits or 16-bit colors."""
    at, body, found = 8, [], {}
    while at + 8 <= len(data):
        n, tag = struct.unpack('>I4s', data[at:at + 8])
        if tag == b'IDAT':
            body.append(data[at + 8:at + 8 + n])
        else:
            found.setdefault(tag, data[at + 8:at + 8 + n])
        at += 12 + n
    w, h, depth, kind, _, _, laced = struct.unpack('>IIBBBBB', found[b'IHDR'])
    stream = b''.join(body)
    if laced or depth != 8 and (depth, kind) != (16, 0) or b'tRNS' in found and kind != 3:
        return None
    if depth == 16:
        # Two bytes a pixel, which the filters take as they take gray with alpha
        high, low = _rows(w, h, 4, stream)
        return high[:, :, 0].astype(np.uint16) << 8 | low
    if kind == 3:
        shades = np.frombuffer(found[b'PLTE'], np.uint8).reshape(-1, 3)
        places = _rows(w, h, 0, stream)[0][:, :, 0]
        if b'tRNS' not in found:
            return shades[places]
        alpha = np.full(256, 255, np.uint8)
        alpha[:len(found[b'tRNS'])] = np.frombuffer(found[b'tRNS'], np.uint8)
        return np.dstack([shades[places], alpha[places]])
    rgb, alpha = _rows(w, h, kind, stream)
    return rgb[:, :, 0] if kind == 0 else rgb if alpha is None else np.dstack([rgb, alpha])


def _lzw(data):
    """A strip of a TIFF packed by LZW, whose codes run from the high bit and widen one code early."""
    raw = np.frombuffer(data + bytes(4), np.uint8).astype(np.uint32)
    window, end = raw[:-3] << 16 | raw[1:-2] << 8 | raw[2:-1], 8 * len(data)
    # How wide each code is depends only on how many came since the table was last cleared, so they are read at once
    wide = np.repeat([9, 10, 11, 12], [254, 512, 1024, 2400])
    steps, out, at = np.cumsum(wide) - wide, bytearray(), 0
    while at + 9 <= end:
        spots = at + steps
        n = int(np.searchsorted(spots + wide, end, side = 'right'))
        spots, width = spots[:n], wide[:n]
        codes = window[spots >> 3] >> (24 - width - (spots & 7)).astype(np.uint32) & (1 << width) - 1
        stops = np.flatnonzero(codes >> 1 == 128)
        if not len(stops):
            last, codes, at = 257, codes.tolist(), end
        else:
            last, at = int(codes[stops[0]]), int(spots[stops[0]] + width[stops[0]])
            codes = codes[:stops[0]].tolist()
        # An entry of the table is what an earlier code stood for and the byte that followed it in the output
        starts, sizes = [], []
        for code in codes:
            starts.append(len(out))
            if code < 256:
                out.append(code)
                sizes.append(2)
            else:
                start, size = starts[code - 258], sizes[code - 258]
                said = out[start:start + size]
                # An entry used as soon as it is made ends in its own first byte
                out += said if len(said) == size else said + said[:1]
                sizes.append(size + 1)
        if last == 257:
            break
    return bytes(out)


def _packbits(data):
    """A strip of a TIFF packed by PackBits: runs of bytes as they are, and bytes repeated."""
    out, at = [], 0
    while at < len(data):
        n = data[at]
        if n < 128:
            out.append(data[at + 1:at + 2 + n])
            at += n + 2
        else:
            out.append(data[at + 1:at + 2] * (257 - n) if n > 128 else b'')
            at += 2 if n > 128 else 1
    return b''.join(out)


def _tiff(data, name, page):
    """The pixels of a TIFF, as a microscope, a gel imager, ImageJ, or an editor writes it, and what one measures where
    ImageJ or OME says so; the resolution that other files give is that of a print."""
    order = '<' if data[:2] == b'II' else '>'
    big = struct.unpack(order + 'H', data[2:4])[0] == 43
    # A BigTIFF counts and places its entries in 8 bytes
    at, head, entry, word = (struct.unpack(order + 'Q', data[8:16])[0], 8, 20, 'Q') if big else (
        struct.unpack(order + 'I', data[4:8])[0], 2, 12, 'I')
    pages = []
    while at and len(pages) < 10000:
        tags = {}
        n = struct.unpack(order + ('Q' if big else 'H'), data[at:at + head])[0]
        for k in range(n):
            start = at + head + k * entry
            tag, kind, count = struct.unpack(order + 'HH' + word, data[start:start + entry - struct.calcsize(word)])
            size, form = TIFF_TYPES.get(kind, (1, 's'))
            spot = start + entry - struct.calcsize(word)
            if size * count > struct.calcsize(word):
                spot = struct.unpack(order + word, data[spot:spot + struct.calcsize(word)])[0]
            raw = data[spot:spot + size * count]
            tags[tag] = raw if form == 's' else struct.unpack(order + form * count, raw)
        pages.append(tags)
        end = at + head + n * entry
        at = struct.unpack(order + word, data[end:end + struct.calcsize(word)])[0]
    # Smaller copies that a program keeps beside the picture are none of its pages
    whole = [t for t in pages if not t.get(254, (0, ))[0] & 1] or pages
    said = whole[0].get(270, b'').split(b'\0')[0].decode('utf-8', errors = 'replace')
    # ImageJ writes a large stack behind its first page alone
    count = max(len(whole), *(int(v) for v in re.findall(r'^images=(\d+)', said, re.M)), 1)
    if page is None and count > 1:
        raise ValueError(f'{name} is a stack of {count} pictures: choose one with page = 0 to {count - 1}, or merge '
                         'its channels into an RGB picture')
    if page and not 0 <= page < count:
        raise ValueError(f'{name} holds {count} picture{"s" * (count > 1)}, and page counts them from 0, got {page}')
    tags = whole[min(page or 0, len(whole) - 1)]
    get = lambda tag, default: tags.get(tag, (default, ))[0]
    w, h, n, pack, tone = get(256, 0), get(257, 0), get(277, 1), get(259, 1), get(262, 1)
    depth, form, planar = get(258, 1), get(339, 1), get(284, 1)
    if pack not in (1, 5, 8, 32946, 32773) or depth not in (8, 16, 32, 64) or tone not in (0, 1, 2, 3) or get(
            266, 1) != 1 or form not in (1, 2, 3) or form == 3 and depth < 32:
        return (_converted(data, name, next(i for i, t in enumerate(pages) if t is tags)),
                _pixel_size(said, get(282, 0), tags.get(282, (0, 1))[1:]))
    kind = np.dtype(order + {1: 'u', 2: 'i', 3: 'f'}[form] + str(depth // 8))
    tiled = 322 in tags
    tw, th = (get(322, w), get(323, h)) if tiled else (w, min(get(278, h), h))
    places, sizes = tags[324 if tiled else 273], tags.get(325 if tiled else 279)
    if page and len(whole) == 1:
        # The pages of such a stack follow each other, unpacked
        places = (places[0] + page * w * h * n * kind.itemsize, )
    sizes = sizes if sizes and len(sizes) == len(places) and len(places) > 1 or pack != 1 else (
        (w * h * n * kind.itemsize, ) if not tiled and len(places) == 1 else sizes)
    each = 1 if planar == 2 else n
    out, across = np.zeros((h, w, n), kind.newbyteorder('=')), -(-w // tw)
    layer = across * -(-h // th)
    for k, (spot, size) in enumerate(zip(places, sizes)):
        if spot + size > len(data):
            raise ValueError('its pixels run past its end')
        raw = data[spot:spot + size]
        raw = (raw if pack == 1 else _lzw(raw) if pack == 5 else _packbits(raw) if pack == 32773 else
               zlib.decompressobj().decompress(raw))
        row, col = divmod(k % layer, across)
        tall = th if tiled else min(th, h - row * th)
        block = np.frombuffer(raw[:tall * tw * each * kind.itemsize], np.uint8)
        full = tall * tw * each * kind.itemsize
        # A strip that holds less than it should leaves the rest black, as readers do
        block = block if len(block) == full else np.r_[block, np.zeros(full - len(block), np.uint8)]
        if get(317, 1) == 3:
            # Floats with their bytes sorted by significance, each row summed up
            rows = np.cumsum(block.reshape(tall, -1, each), axis = 1, dtype = np.uint8).reshape(tall, kind.itemsize, -1)
            px = np.ascontiguousarray(rows.transpose(0, 2, 1)).view(f'>f{kind.itemsize}').reshape(tall, tw, each)
        else:
            px = block.view(kind).reshape(tall, tw, each)
            if get(317, 1) == 2:
                px = np.cumsum(px, axis = 1, dtype = kind.newbyteorder('='))
        y, x = row * th, col * tw
        part = out[y:y + th, x:x + tw, k // layer if planar == 2 else slice(None)]
        part[...] = px[:part.shape[0], :part.shape[1], 0 if planar == 2 else slice(None)]
    if tone == 0:
        out = -out if form == 3 else np.iinfo(out.dtype).max - out
    if tone == 3:
        shades = np.array(tags[320], np.uint16).reshape(3, -1).T
        out = (shades[out[:, :, 0]] >> 8).astype(np.uint8)
    elif n == 1:
        out = out[:, :, 0]
    elif n == 2 or n > 4 or tone != 2:
        # Gray with more beside it, such as alpha
        out = out[:, :, 0] if tone != 2 else out[:, :, :3]
    elif n == 4:
        extra = get(338, 0)
        if extra == 0:
            out = out[:, :, :3]
        elif extra == 1 and out.dtype.kind == 'u':
            # Colors already multiplied by their alpha, which counts where they are neither whole nor gone
            full = np.iinfo(out.dtype).max
            part = out[:, :, 3] < full
            a = out[part][:, 3:].astype(float)
            out[part, :3] = np.where(a > 0, np.minimum(out[part][:, :3] * (full / np.maximum(a, 1.0)) + 0.5, full), 0)
    turn = get(274, 1)
    out = out.transpose(1, 0, *range(2, out.ndim)) if turn > 4 else out
    out = out[::-1] if turn in (3, 4, 7, 8) else out
    out = out[:, ::-1] if turn in (2, 3, 6, 7) else out
    return out, _pixel_size(said, get(282, 0), tags.get(282, (0, 1))[1:])


def _pixel_size(said, across, below):
    """What a pixel measures by a TIFF's description: OME's, or ImageJ's, which gives the pixels per unit as the
    resolution `across` / `below`. None where neither says so."""
    found = re.search(r'PhysicalSizeX="([^"]+)"', said)
    if found:
        unit = re.search(r'PhysicalSizeXUnit="([^"]+)"', said)
        unit = unit.group(1) if unit else 'µm'
        value = float(found.group(1))
    elif said.startswith('ImageJ') and across:
        unit = re.search(r'^unit=(.+)$', said, re.M)
        # ImageJ writes what is no ASCII as \u00B5
        unit = re.sub(r'\\u([0-9a-fA-F]{4})', lambda m: chr(int(m.group(1), 16)), unit.group(1).strip() if unit else '')
        value = below[0] / across
    else:
        return None
    unit = LENGTHS.get(unit, unit)
    return (value, unit) if unit in METRIC and value > 0 and math.isfinite(value) else None


def reduced(px, left, right, top, bottom, nx, ny):
    """The part of `px` from column `left` to `right` and row `top` to `bottom`, which can end within a pixel, on nx by
    ny pixels: each the mean of all that it covers, so that a fine pattern turns to its shade where picking single
    pixels would draw another pattern. Gives RGB or RGBA as uint8."""
    def along(plane, lo, hi, n):
        # What lies between the edges: whole pixels from the one an edge lies in to the next edge's, and the shares of
        # those two
        edges = lo + (hi - lo) * np.arange(n + 1) / n
        at = np.minimum(edges.astype(np.intp), len(plane) - 1)
        share = (edges - at).astype(np.float32)[:, None]
        sums = np.add.reduceat(plane[:at[-1] + 1], at, axis = 0, dtype = np.float32)[:-1]
        sums[at[1:] == at[:-1]] = 0.0
        sums += share[1:] * plane[at[1:]]
        sums -= share[:-1] * plane[at[:-1]]
        return sums * np.float32(n / (hi - lo))
    def shrunk(plane):
        return along(along(plane, top, bottom, ny).T, left, right, nx).T
    planes = [px] if px.ndim == 2 else [px[:, :, k] for k in range(px.shape[2])]
    cover = None
    if len(planes) == 4:
        alpha = planes.pop().astype(np.float32) / np.float32(255.0)
        cover = shrunk(alpha)
        planes = [p * alpha for p in planes]
    out = [shrunk(p) for p in planes]
    if cover is not None:
        out = [v / np.maximum(cover, 1e-6) for v in out] + [cover * 255.0]
    out = [(np.clip(v, 0.0, 255.0) + 0.5).astype(np.uint8) for v in out]
    return np.dstack(out * 3 if len(out) == 1 else out)


@functools.lru_cache(8)
def _averaged(rgb, alpha, w, h, box, nx, ny):
    """The bytes of an image's part on nx by ny pixels (see reduced), kept for the next time its page is drawn."""
    px = np.frombuffer(rgb, np.uint8).reshape(h, w, 3)
    if alpha is not None:
        px = np.dstack([px, np.frombuffer(alpha, np.uint8).reshape(h, w)])
    px = reduced(px, *box, nx, ny)
    return px[:, :, :3].tobytes(), None if alpha is None else px[:, :, 3].tobytes()


def settled(op, dpi):
    """An image op on the pixels of an output at `dpi`, each the mean of all it covers, and cut to its clip. One that is
    turned stays as it is."""
    a, b, c, d, e, f = op['ctm']
    if b or c or not a or not d:
        return op
    xs, ys = sorted((e, e + a)), sorted((f, f + d))
    for (x, y, w, h), m in op.get('clip') or ():
        if m[1] or m[2]:
            return op
        xs = np.clip(xs, *sorted((m[0] * x + m[4], m[0] * (x + w) + m[4]))).tolist()
        ys = np.clip(ys, *sorted((m[3] * y + m[5], m[3] * (y + h) + m[5]))).tolist()
    k = dpi / 72.0
    (x0, x1), (y0, y1) = ([round(v * k) for v in ends] for ends in (xs, ys))
    if xs[1] <= xs[0] or ys[1] <= ys[0]:
        return dict(op, fill_alpha = 0.0)
    nx, ny = max(1, x1 - x0), max(1, y1 - y0)
    # Columns from the left and rows from the top, of an image that lies as the page does
    across = sorted((v - e) / a * op['w'] for v in xs)
    down = sorted((1.0 - (v - f) / d) * op['h'] for v in ys)
    rgb, alpha = _averaged(op['rgb'], op['alpha'], op['w'], op['h'], (*across, *down), nx, ny)
    flip = -1.0 if a < 0 else 1.0, -1.0 if d < 0 else 1.0
    return dict(op, w = nx, h = ny, rgb = rgb, alpha = alpha, clip = None, ctm = (
        flip[0] * nx / k, 0.0, 0.0, flip[1] * ny / k, (x0 if a > 0 else x0 + nx) / k, (y0 if d > 0 else y0 + ny) / k))


def held(data):
    """The images that a PDF or an SVG shows, as the bytes of their RGB and alpha, by pixel_key."""
    found = {}
    if data[:4] == b'%PDF':
        objects = {}
        for m in re.finditer(rb'(\d+) 0 obj\s*(<<.*?>>)\s*stream\r?\n', data, re.S):
            said = m.group(2)
            if b'/Image' in said and b'/FlateDecode' in said:
                size = [int(re.search(key + rb'\s+(\d+)', said).group(1)) for key in (b'/Width', b'/Height',
                                                                                      b'/Length')]
                objects[int(m.group(1))] = said, *size, m.end()
        masks = {}
        for said, w, h, n, at in objects.values():
            space = re.search(rb'/Device(RGB|Gray)', said)
            if not space or not re.search(rb'/Predictor\s+1[0-5]', said) or b'/BitsPerComponent 8' not in said:
                continue
            mask = re.search(rb'/SMask\s+(\d+)', said)
            if space.group(1) == b'Gray':
                continue
            rgb, alpha = _rows(w, h, 2, data[at:at + n])[0].tobytes(), None
            if mask:
                _, _, _, m, spot = objects[int(mask.group(1))]
                key = int(mask.group(1))
                if key not in masks:
                    masks[key] = _rows(w, h, 0, data[spot:spot + m])[0][:, :, 0].tobytes()
                alpha = masks[key]
            found[pixel_key(rgb, alpha)] = rgb, alpha
    else:
        import base64
        for m in re.finditer(rb'href="data:image/png;base64,([A-Za-z0-9+/=\s]+)"', data):
            px = _png(base64.b64decode(m.group(1)))
            if px is not None and px.ndim == 3 and px.dtype == np.uint8:
                rgb, alpha = px[:, :, :3].tobytes(), px[:, :, 3].tobytes() if px.shape[2] == 4 else None
                found[pixel_key(rgb, alpha)] = rgb, alpha
    return found


# --- drawings ---
@functools.lru_cache(32)
def drawing(svg, regular, bold):
    """The display list of an SVG, in its own units with y up, its text in the fonts given, and the glyphs of each font
    that it uses."""
    from glycorender import svgin
    c = svgin.build(_tidied(svg)[0], BytesIO(), (regular, bold))
    return c.ops, {name: (font, c.glyphs.get(name, set())) for name, font in c.used.items()}


def sticker(ops, size, reach):
    """A drawing's ops as a sticker for a dark page: without the white page that it may be drawn on, over the silhouette
    of its ink in white, which reaches `reach` of its units further."""
    from .text import _apply, _det, CAP_HEIGHT, pdfmetrics
    filled, lines, wide = [], {}, 0.0
    while ops and ops[0]['kind'] == 'path' and ops[0]['fill'] and min(ops[0]['fill_rgb']) > 0.98:
        ends = np.array([_apply(ops[0]['ctm'], *seg[-2:]) for seg in ops[0]['path'] if len(seg) > 1])
        if (ends.max(axis = 0) - ends.min(axis = 0) < 0.98 * np.array(size)).any():
            break
        ops = ops[1:]
    for op in ops:
        m = op['ctm']
        if op['kind'] == 'image':
            if op['alpha'] is not None and op['alpha'].count(255) < len(op['alpha']) / 2:
                # A soft shadow, which a sticker leaves behind
                continue
            corners = [_apply(m, *v) for v in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))]
        elif op['kind'] == 'text':
            w = pdfmetrics.stringWidth(op['text'], op['font'], op['size']) + op['char_space'] * len(op['text'])
            corners = [_apply(m, op['x'] + u, op['y'] + v * op['size']) for u, v in (
                (0.0, -0.22), (w, -0.22), (w, CAP_HEIGHT), (0.0, CAP_HEIGHT))]
        elif op['fill'] and op['fill_alpha'] > 0 or op['stroke'] and op['stroke_alpha'] > 0:
            path = [(seg[0], *[v for i in range(1, len(seg), 2) for v in _apply(m, seg[i], seg[i + 1])]) for seg in
                    op['path']]
            width = op['line_width'] * _det(m) if op['stroke'] else 0.0
            if op['fill']:
                filled += path
                wide = max(wide, width)
            else:
                lines.setdefault(round(width, 2), []).extend(path)
            continue
        else:
            continue
        filled += [('m' if i == 0 else 'l', *v) for i, v in enumerate(corners)] + [('h', )]
    base = next((op for op in ops if op['kind'] == 'path'), None) or {**pdfwrite.Canvas(BytesIO(), pagesize = (
        1, 1)).state, 'even_odd': False}
    under = [dict(base, kind = 'path', path = path, ctm = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), clip = None, fill = fill,
                 stroke = True, line_width = width + 2 * reach, cap = 1, join = 1, dash = None, fill_grad = None,
                 even_odd = False, fill_rgb = (1.0, 1.0, 1.0), stroke_rgb = (1.0, 1.0, 1.0), fill_alpha = 1.0,
                 stroke_alpha = 1.0) for path, fill, width in [(filled, True, wide), *(
                     (path, False, width) for width, path in lines.items())] if path]
    return under + ops


@functools.lru_cache(32)
def _tidied(svg):
    """An SVG rewritten in the plainer one that glycorender reads, its (width, height) in its own units, and what it
    holds that is left out: the rules of its stylesheets go onto the elements they are for, its colors become hex, and
    rounded corners, arrowheads, symbols, and lengths in units or percent become paths, groups, and numbers."""
    import xml.etree.ElementTree as ET
    from glycorender import svgin
    root = svgin.parse_xml(svg)
    if svgin._tag(root) != 'svg':
        raise ValueError('This is no SVG: its outermost element is ' + svgin._tag(root))
    box = [float(v) for v in NUMBER.findall(root.get('viewBox', ''))]
    size = [_length(root.get(k), 0.0, 100.0) for k in ('width', 'height')]
    if len(box) != 4 or min(box[2:]) <= 0:
        box = [0.0, 0.0, *(v or 100.0 for v in size)]
    root.set('viewBox', ' '.join(map(repr, box)))
    root.set('width', repr(box[2]))
    root.set('height', repr(box[3]))
    missing = []
    _dress(root, svgin._tag, missing)
    ids = {el.get('id'): el for el in root.iter() if el.get('id')}
    _simplify(root, {'color': 'black', 'stroke-width': '1', 'font-size': '12', 'stroke': 'none', 'fill': 'black',
                     'font-family': ''}, ids, tuple(box[2:]), missing, svgin)
    # What the outermost element says of all within it, which glycorender reads of a group
    group = ET.Element(root.tag.replace('svg', 'g'), {'style': root.get('style') or ''})
    group.extend(root)
    root[:] = [group]
    return ET.tostring(root, encoding = 'unicode'), tuple(box[2:]), list(dict.fromkeys(missing))


def natural(svg):
    """The (width, height) in points that an SVG is drawn to be shown at."""
    found = re.search(r'<svg\b[^>]*>', svg, re.S).group()
    sides = [re.search(r'\s%s\s*=\s*["\']([^"\']+)' % k, found) for k in ('width', 'height')]
    w, h = _tidied(svg)[1]
    asked = [None if m is None or '%' in m.group(1) else _points(m.group(1)) for m in sides]
    return ((asked[0], asked[0] * h / w) if asked[0] else (asked[1] * w / h, asked[1]) if asked[1] else (w, h))


def _points(said):
    """A length on the page, in points."""
    found = NUMBER.search(said)
    unit = said.strip()[-2:].lower()
    return float(found.group()) * SVG_UNITS.get(unit, 1.0) if found else None


def _length(said, default, whole, em = 12.0):
    """A length within a drawing, in its own units, of which a percentage is a share of `whole`."""
    found = NUMBER.match((said or '').strip())
    if not found:
        return default
    value, unit = float(found.group()), said.strip()[found.end():].strip().lower()
    return value * (whole / 100.0 if unit == '%' else em if unit == 'em' else em / 2 if unit == 'ex' else
                    SVG_UNITS[unit] / SVG_UNITS['px'] if unit in SVG_UNITS else 1.0)


def _declared(text):
    """The declarations of a style, by property, those of a font in one as its size, family, and weight."""
    found = {}
    for item in re.sub(r'/\*.*?\*/', '', text or '', flags = re.S).split(';'):
        if ':' in item:
            k, v = item.split(':', 1)
            k, v = k.strip().lower(), re.sub(r'\s*!important\s*$', '', v.strip())
            font = k == 'font' and re.match(
                r'(.*?)(?<![\w.])([\d.]+(?:[a-z]+|%))(?:\s*/\s*[\w.%]+)?\s+(.+)', v) or None
            found.update({k: v} if font is None else {
                'font-size': font[2], 'font-family': font[3],
                'font-weight': next((w for w in font[1].split() if w[:4] == 'bold' or w.isdigit()), 'normal')})
    return found


def _dress(root, tag, missing):
    """Writes the rules of a drawing's stylesheets into the style of each element that they are for."""
    rules = []
    for el in root.iter():
        if tag(el) != 'style':
            continue
        sheet = re.sub(r'/\*.*?\*/', '', el.text or '', flags = re.S)
        # What holds only on some screens, as in the dark, and fonts are no part of the drawing as it stands
        sheet = re.sub(r'@[\w-]+[^{;]*(?:\{(?:[^{}]|\{[^{}]*\})*\}|;)', '', sheet)
        for heads, body in re.findall(r'([^{}]+)\{([^{}]*)\}', sheet):
            for head in heads.split(','):
                steps = re.sub(r'\s*>\s*', ' ', head.strip()).split()
                if steps and ':' not in head and '[' not in head and '+' not in head and '~' not in head:
                    names = [(re.match(r'[\w-]*|\*', s).group(), {*re.findall(r'\.([\w-]+)', s)}, re.findall(
                        r'#([\w-]+)', s)) for s in steps]
                    weight = (sum(len(n[2]) for n in names), sum(len(n[1]) for n in names), sum(bool(n[0]) for n in
                                                                                               names), len(rules))
                    rules.append((weight, names, _declared(body)))
    rules.sort(key = lambda r: r[0])
    if not rules:
        return
    def fits(el, name):
        kind, classes, ids = name
        return (not kind or kind == tag(el)) and classes <= {*el.get('class', '').split()} and all(
            v == el.get('id') for v in ids)
    def visit(el, above):
        own = {}
        for _, names, declared in rules:
            if fits(el, names[-1]):
                # Each step before the last is for something around it, in their order
                rest = list(above)
                if all(any(fits(rest.pop(), name) for _ in range(len(rest))) for name in reversed(names[:-1])):
                    own.update(declared)
        if own:
            own.update(_declared(el.get('style')))
            el.set('style', ';'.join(f'{k}:{v}' for k, v in own.items()))
        for child in el:
            visit(child, [*above, el])
    visit(root, [])


def _hued(said, current, missing):
    """A paint as the hex or 'none' that glycorender reads, and its alpha."""
    v = said.strip()
    low = v.lower()
    found = re.fullmatch(r'(light-dark|var)\((.*)\)', v, re.S | re.I)
    if found:
        # The light side of a pair, and what stands in for a variable
        parts = re.split(r',(?![^(]*\))', found.group(2))
        v = (parts[0] if found.group(1).lower() == 'light-dark' else parts[1] if len(parts) > 1 else 'black').strip()
        return _hued(v, current, missing)
    if low in ('none', 'transparent'):
        return 'none', 1.0
    if low == 'currentcolor':
        return _hued(current, 'black', missing)
    if low in CSS or low in PLAIN:
        return CSS.get(low) or PLAIN[low], 1.0
    if re.fullmatch(r'#(?:[0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})', low):
        digits = low[1:] if len(low) > 5 else ''.join(c * 2 for c in low[1:])
        return '#' + digits[:6], int(digits[6:] or 'ff', 16) / 255.0
    found = re.fullmatch(r'(rgb|hsl)a?\((.*)\)', low, re.S)
    if found:
        parts = re.findall(r'([-+\d.e]+)\s*(%|deg)?', found.group(2))
        nums = [float(n) for n, _ in parts]
        alpha = nums[3] / (100.0 if parts[3][1] == '%' else 1.0) if len(nums) > 3 else 1.0
        if found.group(1) == 'rgb' and len(nums) > 2:
            rgb = [n / (100.0 if u == '%' else 255.0) for n, (_, u) in zip(nums[:3], parts)]
        elif len(nums) > 2:
            h, s, l = nums[0] / 30.0, nums[1] / 100.0, nums[2] / 100.0
            rgb = [l - s * min(l, 1.0 - l) * max(-1.0, min(k - 3.0, 9.0 - k, 1.0)) for k in (
                (n + h) % 12.0 for n in (0.0, 8.0, 4.0))]
        else:
            return 'none', 1.0
        return '#%02x%02x%02x' % tuple(round(min(max(c, 0.0), 1.0) * 255) for c in rgb), min(max(alpha, 0.0), 1.0)
    missing.append(f'the color {v!r}, drawn black')
    return '#000000', 1.0


def _vertices(el, kind, svgin):
    """The points of a shape's outline, each with the angle it is reached and left at, in degrees."""
    if kind == 'line':
        path = [('m', *(float(el.get(k) or 0) for k in ('x1', 'y1'))), ('l', *(float(el.get(k) or 0) for k in
                                                                            ('x2', 'y2')))]
    elif kind == 'path':
        path = svgin.parse_path(el.get('d'))
    else:
        v = [float(n) for n in NUMBER.findall(el.get('points', ''))]
        path = [('l' if i else 'm', *v[i:i + 2]) for i in range(0, len(v) - 1, 2)] + [('h', )] * (kind == 'polygon')
    points, start = [], None
    for seg in path:
        if seg[0] == 'm':
            points.append([seg[1:3], None, None])
            start = seg[1:3]
            continue
        # Each corner and control point on the way, as a curve leaves and arrives along its own
        trail = [points[-1][0], *([start] if seg[0] == 'h' else zip(seg[1::2], seg[2::2]))]
        turns = [math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) for a, b in zip(trail, trail[1:]) if a != b]
        if turns:
            points[-1][2] = turns[0]
            points.append([tuple(trail[-1]), turns[-1], None])
    return points


def _heads(el, kind, style, ids, svgin):
    """What a shape's markers draw, such as the head of an arrow, as groups at its first, inner, and last points."""
    out, points = [], None
    for where in ('marker-start', 'marker-mid', 'marker-end'):
        said = style.get(where) or style.get('marker') or ''
        node = ids.get((re.match(r'url\(["\']?#([^"\')]+)', said) or ['', ''])[1])
        if node is None or svgin._tag(node) != 'marker':
            continue
        points = _vertices(el, kind, svgin) if points is None else points
        box = [float(v) for v in NUMBER.findall(node.get('viewBox', ''))]
        side = [_length(node.get(k), 3.0, 1.0) for k in ('markerWidth', 'markerHeight')]
        k = min(side[0] / box[2], side[1] / box[3]) if len(box) == 4 and min(box[2:]) > 0 else 1.0
        k *= 1.0 if node.get('markerUnits') == 'userSpaceOnUse' else _length(style['stroke-width'], 1.0, 1.0)
        ref, turned = [_length(node.get(v), 0.0, 1.0) for v in ('refX', 'refY')], node.get('orient', '0')
        for (x, y), came, goes in (points[:1] if where == 'marker-start' else points[-1:] if where == 'marker-end' else
                                   points[1:-1]):
            ways = [v for v in (came, goes) if v is not None] or [0.0]
            way = math.degrees(math.atan2(*(sum(f(math.radians(v)) for v in ways) for f in (math.sin, math.cos))))
            angle = way if turned.startswith('auto') else _length(turned, 0.0, 1.0)
            angle += 180.0 if turned == 'auto-start-reverse' and where == 'marker-start' else 0.0
            # It takes its paint from its own place in the file, and only what it names as such from the line
            group = node.makeelement(node.tag.replace('marker', 'g'), {
                'transform': f'translate({x} {y}) rotate({angle}) scale({k}) translate({-ref[0]} {-ref[1]})',
                'style': 'fill:#000000;stroke:none;stroke-width:1;stroke-dasharray:none;' + node.get('style', '')})
            for name in ('fill', 'stroke', 'stroke-width'):
                if node.get(name):
                    group.set('style', f"{group.get('style')};{name}:{node.get(name)}")
            for child in node:
                child = copy.deepcopy(child)
                for part in child.iter():
                    for name in ('fill', 'stroke', 'style'):
                        if 'context-' in part.get(name, ''):
                            part.set(name, part.get(name).replace('context-stroke', style['stroke']).replace(
                                'context-fill', style['fill']))
                group.append(child)
            out.append(group)
    return out


def _simplify(el, above, ids, whole, missing, svgin, depth = 0):
    """Rewrites an element and all within it in what glycorender reads; gives what follows it, such as arrowheads."""
    kind, tag = svgin._tag(el), el.tag
    if not isinstance(tag, str) or depth > 60:
        return []
    own = {k: v for k, v in el.attrib.items() if k in above or k in (
        'display', 'visibility', 'opacity', 'fill-opacity', 'stroke-opacity', 'font-weight', 'filter', 'mask',
        'clip-path', 'stop-color', 'stop-opacity', 'marker', 'marker-start', 'marker-mid', 'marker-end',
        'dominant-baseline', 'alignment-baseline')}
    declared = _declared(el.get('style'))
    own.update(declared)
    for k in [k for k, v in own.items() if v == 'inherit']:
        # What is around it says so, which its own attribute would hide
        declared.pop(k, None)
        own[k] = above.get(k, '')
        if not own[k]:
            own.pop(k)
            el.attrib.pop(k, None)
    if own.get('display') == 'none' or own.get('visibility') in ('hidden', 'collapse'):
        # Nothing of it shows, while what refers to it still finds it
        el.tag = tag.replace(kind, 'desc') if kind not in ('defs', 'clipPath') else tag
        return []
    if kind in SVG_MISSING:
        missing.append(SVG_MISSING[kind])
        return []
    em = _length(above['font-size'], 12.0, 12.0)
    size = _length(own['font-size'], em, em, em) if 'font-size' in own else em
    style = {**above, **{k: v for k, v in own.items() if k in above}, 'font-size': repr(size)}
    for name in ('opacity', 'fill-opacity', 'stroke-opacity', 'stop-opacity'):
        if '%' in own.get(name, ''):
            own[name] = repr(_length(own[name], 1.0, 1.0))
    for name in ('color', 'fill', 'stroke', 'stop-color'):
        said = own.get(name)
        if said is None:
            continue
        alpha = 1.0
        if said.startswith('url('):
            node = ids.get((re.match(r'url\(["\']?#([^"\')]+)', said) or ['', ''])[1])
            what = None if node is None else svgin._tag(node)
            fallback = said[said.index(')') + 1:].strip()
            if what in ('linearGradient', 'radialGradient') and name == 'fill':
                own[name] = f"url(#{node.get('id')})"
            elif what in ('linearGradient', 'radialGradient'):
                stops = [_declared(s.get('style')).get('stop-color', s.get('stop-color', 'black')) for s in _stops(
                    node, ids, svgin)]
                own[name] = _hued(stops[len(stops) // 2] if stops else 'none', style['color'], missing)[0]
            else:
                missing.append('a pattern' if what == 'pattern' else 'a paint that the file lacks')
                own[name], alpha = _hued(fallback or 'none', style['color'], missing)
        elif 'context-' not in said:
            own[name], alpha = _hued(said, style['color'] if name != 'color' else above['color'], missing)
        if name in style:
            style[name] = own[name]
        if alpha < 1.0:
            kept = {'fill': 'fill-opacity', 'stroke': 'stroke-opacity', 'stop-color': 'stop-opacity'}.get(name)
            if kept:
                own[kept] = repr(alpha * _length(own.get(kept), 1.0, 1.0))
    if kind in ('text', 'tspan'):
        family = style['font-family'].lower()
        own['font-size'] = repr(size * next((v for name, v in SVG_FONTS if name in family), 1.0))
    if 'stroke-width' in own:
        own['stroke-width'] = style['stroke-width'] = repr(_length(own['stroke-width'], 1.0, whole[0], size))
    if not len(el) and _length(style['stroke-width'], 1.0, whole[0]) == 0.0:
        # Nothing, where a PDF draws the thinnest line there is
        own['stroke'] = 'none'
    if NUMBER.fullmatch(own.get('font-weight', '')) and float(own['font-weight']) >= 600 or own.get(
            'font-weight') == 'bolder':
        own['font-weight'] = 'bold'
    for name, what in (('filter', 'a filter, such as a shadow or a blur'), ('mask', 'a mask')):
        if own.get(name, 'none') != 'none':
            missing.append(what)
    if 'clip-path' in own:
        el.set('clip-path', own['clip-path'])
        node = ids.get((re.match(r'url\(["\']?#([^"\')]+)', own['clip-path']) or ['', ''])[1])
        if node is not None and not _boxed(node, svgin):
            missing.append('the outline of a clip that is no rectangle')
    shown = {k: v for k, v in {**declared, **own}.items() if k not in ('clip-path', 'color')}
    if shown:
        el.set('style', ';'.join(f'{k}:{v}' for k, v in shown.items()))
    for k, name in enumerate(SVG_LENGTHS):
        # In percent of the drawing's own sides, and in numbers
        said = el.get(name)
        if said and not re.fullmatch(r'[-+\d.eE]+', said.strip()) and 'radient' not in kind and (
                kind not in ('text', 'tspan') and name not in ('dx', 'dy') or '%' in said) and (
                    el.get('gradientUnits') is None):
            el.set(name, repr(_length(said, 0.0, whole[name in ('y', 'height', 'cy', 'ry', 'y1', 'y2', 'dy')], size)))
    _reshape(el, kind, ids, style, missing, svgin)
    kind = svgin._tag(el)
    follow = _heads(el, kind, {**style, **own}, ids, svgin) if kind in ('path', 'line', 'polyline', 'polygon') else []
    for group in follow:
        for child in group:
            _simplify(child, {**above, 'fill': 'black', 'stroke': 'none', 'stroke-width': '1'}, {}, whole, missing,
                      svgin, depth + 1)
    for child in list(el):
        found = _simplify(child, style, ids, whole, missing, svgin, depth + 1)
        for k, group in enumerate(found):
            el.insert(list(el).index(child) + 1 + k, group)
    return follow


def _stops(node, ids, svgin, depth = 0):
    """The stops of a gradient, which may be another's that it refers to."""
    own = [s for s in node if svgin._tag(s) == 'stop']
    other = ids.get((svgin._href(node) or '').lstrip('#'))
    return own or ([] if other is None or depth > 9 else _stops(other, ids, svgin, depth + 1))


def _boxed(node, svgin):
    """Whether a clip is one rectangle along the page."""
    shapes = [v for v in node if svgin._tag(v) not in ('title', 'desc', 'metadata')]
    if len(shapes) != 1:
        return False
    kind = svgin._tag(shapes[0])
    if kind == 'rect':
        return not (_length(shapes[0].get('rx'), 0.0, 1.0) or _length(shapes[0].get('ry'), 0.0, 1.0))
    path = svgin.parse_path(shapes[0].get('d')) if kind == 'path' else []
    points = {(round(s[-2], 3), round(s[-1], 3)) for s in path if s[0] != 'h'}
    return bool(path) and all(s[0] != 'c' for s in path) and len(points) == 4 and all(
        len({p[k] for p in points}) == 2 for k in (0, 1))


def _reshape(el, kind, ids, style, missing, svgin):
    """The parts of one element that glycorender reads otherwise or not at all, as those it reads."""
    if kind == 'path' and re.search('[aA]', el.get('d', '')):
        # The two flags of an arc, which may stand without a space after them
        one, flag = r'\s*,?\s*(%s)' % NUMBER.pattern, r'\s*,?\s*([01])'
        arc = re.compile(one * 3 + flag * 2 + one * 2)
        el.set('d', re.sub(r'([aA])([^a-zA-Z]*(?:[eE][-+]?\d[^a-zA-Z]*)*)', lambda m: m.group(1) + ' ' + ' '.join(
            ' '.join(v) for v in arc.findall(m.group(2))), el.get('d')))
    elif kind == 'rect' and (el.get('rx') or el.get('ry')):
        x, y, w, h = (_length(el.get(k), 0.0, 1.0) for k in ('x', 'y', 'width', 'height'))
        rx, ry = (_length(el.get(k), None, 1.0) for k in ('rx', 'ry'))
        rx, ry = min(rx if rx is not None else ry, w / 2), min(ry if ry is not None else rx, h / 2)
        el.tag = el.tag.replace('rect', 'path')
        el.set('d', f'M{x + rx} {y}H{x + w - rx}A{rx} {ry} 0 0 1 {x + w} {y + ry}V{y + h - ry}A{rx} {ry} 0 0 1 '
                    f'{x + w - rx} {y + h}H{x + rx}A{rx} {ry} 0 0 1 {x} {y + h - ry}V{y + ry}A{rx} {ry} 0 0 1 {x + rx} '
                    f'{y}Z')
    elif kind == 'switch':
        # The first version that no other program has to draw
        kept = next((v for v in el if svgin._tag(v) != 'foreignObject' and not v.get('requiredExtensions')), None)
        for child in list(el):
            if child is not kept:
                el.remove(child)
        el.tag = el.tag.replace('switch', 'g')
    elif kind == 'svg' and (el.get('x') or el.get('y')):
        el.set('transform', f"translate({_length(el.get('x'), 0.0, 1.0)} {_length(el.get('y'), 0.0, 1.0)})")
    elif kind == 'use':
        target = ids.get((svgin._href(el) or '').lstrip('#'))
        if target is not None and svgin._tag(target) == 'symbol':
            box = [float(v) for v in NUMBER.findall(target.get('viewBox', ''))]
            shift = f"translate({_length(el.get('x'), 0.0, 1.0)} {_length(el.get('y'), 0.0, 1.0)})"
            if len(box) == 4 and min(box[2:]) > 0 and el.get('width') and el.get('height'):
                w, h = (_length(el.get(k), 0.0, 1.0) for k in ('width', 'height'))
                k = min(w / box[2], h / box[3])
                shift += (f' translate({(w - k * box[2]) / 2} {(h - k * box[3]) / 2}) scale({k}) '
                          f'translate({-box[0]} {-box[1]})')
            el.tag = el.tag.replace('use', 'g')
            el.set('transform', f"{el.get('transform', '')} {shift}")
            el.extend(copy.deepcopy(list(target)))
    elif kind in ('linearGradient', 'radialGradient'):
        stops = _stops(el, ids, svgin)
        if stops and stops[0] not in list(el):
            # A gradient that takes its stops from another, as Inkscape writes them
            el.extend(copy.deepcopy(stops))
            other = ids.get((svgin._href(el) or '').lstrip('#'))
            if el.get('gradientUnits') is None and other.get('gradientUnits'):
                el.set('gradientUnits', other.get('gradientUnits'))
        for stop in (s for s in el if svgin._tag(s) == 'stop' and '%' in s.get('offset', '')):
            stop.set('offset', repr(_length(stop.get('offset'), 0.0, 1.0)))
        for name in ('x1', 'y1', 'x2', 'y2', 'cx', 'cy', 'r'):
            if '%' in el.get(name, ''):
                el.set(name, repr(_length(el.get(name), 0.0, 1.0)))
        if el.get('gradientTransform') and el.get('gradientUnits') == 'userSpaceOnUse':
            m = svgin._transform(el.get('gradientTransform'))
            for a, b in (('x1', 'y1'), ('x2', 'y2')) if kind == 'linearGradient' else (('cx', 'cy'), ):
                x, y = (_length(el.get(k), 0.0, 1.0) for k in (a, b))
                el.set(a, repr(m[0] * x + m[2] * y + m[4]))
                el.set(b, repr(m[1] * x + m[3] * y + m[5]))
            if kind == 'radialGradient':
                el.set('r', repr(_length(el.get('r'), 0.0, 1.0) * math.sqrt(abs(m[0] * m[3] - m[1] * m[2]))))
    elif kind in ('text', 'tspan'):
        own = _declared(el.get('style'))
        line = own.get('dominant-baseline') or own.get('alignment-baseline') or el.get('dominant-baseline')
        drop = {'middle': 0.3, 'central': 0.36, 'hanging': 0.72, 'text-before-edge': 0.9, 'before-edge': 0.9,
                'text-top': 0.9}.get(line, 0.0)
        if drop:
            size = float(style['font-size'])
            el.set('dy', repr(_length(el.get('dy'), 0.0, 1.0, size) + drop * size))
        # In numbers, as glycorender reads no unit but em, of a size that is the palette font's own
        for name in ('x', 'y', 'dx', 'dy'):
            said = el.get(name)
            if said and re.search('[a-z%]', said):
                el.set(name, repr(_length(said, 0.0, 1.0, float(style['font-size']))))
    elif kind == 'image':
        _picture_in(el, missing, svgin)


def _picture_in(el, missing, svgin):
    """An image within a drawing as the PNG that glycorender reads, in its own proportions within its box."""
    import base64
    found = re.match(r'\s*data:image/([\w+.-]+);base64,(.*)', svgin._href(el) or '', re.S)
    if not found:
        missing.append('an image that is not in the file')
        return
    data = base64.b64decode(re.sub(r'\s+', '', found.group(2)))
    if found.group(1).startswith('svg'):
        missing.append('a drawing within it')
        return
    # Written anew, since glycorender reads few kinds of PNG, and one with the filters of a photo slowly
    px = _shaded(_opened(data, 'an image in the drawing', None)[0], None)[0]
    px = np.repeat(px[:, :, None], 3, axis = 2) if px.ndim == 2 else px
    (h, w), data = px.shape[:2], raster.encode_png(np.ascontiguousarray(px))
    wide, tall = (_length(el.get(k), None, 1.0) for k in ('width', 'height'))
    wide, tall = wide or (tall * w / h if tall else w), tall or (wide * h / w if wide else h)
    x, y = (_length(el.get(k), 0.0, 1.0) for k in ('x', 'y'))
    if not el.get('preserveAspectRatio', '').startswith('none'):
        k = min(wide / w, tall / h)
        x, y, wide, tall = x + (wide - k * w) / 2, y + (tall - k * h) / 2, k * w, k * h
    for name in [name for name in el.attrib if name.endswith('href')]:
        del el.attrib[name]
    for name, v in (('x', x), ('y', y), ('width', wide), ('height', tall)):
        el.set(name, repr(float(v)))
    el.set('href', 'data:image/png;base64,' + base64.b64encode(data).decode('ascii'))
