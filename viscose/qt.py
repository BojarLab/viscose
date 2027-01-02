"""Viscose figures in Qt widgets, with the mouse handling that plotting itself leaves to whoever shows a figure. Needs
the qt extra and is imported on its own, so that `import viscose` never loads Qt."""
import math
import os
import re
from functools import lru_cache
from inspect import signature
from typing import NamedTuple
import numpy as np
from glycorender import pdfwrite
try:
    from PySide6.QtCore import QEvent, QObject, QRect, QRectF, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
    from PySide6.QtGui import (QAction, QBrush, QColor, QIcon, QImage, QKeySequence, QLinearGradient, QPainter,
                               QCursor, QPainterPath, QPalette, QPen, QPixmap, QRadialGradient, QShortcut,
                               QTransform)
    from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QColorDialog, QComboBox, QDialog,
                                   QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout,
                                   QLabel, QLineEdit, QMenu, QMessageBox, QProxyStyle, QPushButton, QScrollArea,
                                   QSpinBox, QSplitter, QStyle, QToolBar, QToolButton, QToolTip, QTreeWidget,
                                   QTreeWidgetItem, QVBoxLayout, QWidget)
except ImportError as error:
    raise ImportError('viscose.qt needs PySide6, which comes with: pip install "viscose[qt]"') from error
from . import text
from .axes import Axes, LEGEND_SIDES, LEGEND_SPOTS, _date
from .figure import SIZES, Element, Figure, _asked, _smoothed, compose, media, open as open_figure
from .palettes import _darks, palettes


# Widget pixels per inch of a figure, as figures follow their widget's size in inches
DPI = 100
RING_RADIUS, RING_WIDTH = 6.0, 1.4
# How long a zoom, pan, or resize must pause before spread glyphs are placed in full again
SETTLE_MS = 200
# The figure editor: how far a press moves before it drags and the ground around the page, in widget pixels, how near
# a click finds what is drawn, in screen pixels, and the inspector's least width
DRAG_START, SHEET_MARGIN, PICK_PIXELS, INSPECTOR_WIDTH = 4, 16, 4, 260
# The figure builder: how long its settings must rest before the page is built again, in milliseconds, and the most
# columns it offers
BUILD_MS, BUILD_COLUMNS = 150, 6
# What the inspector calls each property, the shades it offers as swatches, and the scales an axis takes
CAPTIONS = {'xlim': 'x limits', 'ylim': 'y limits', 'xscale': 'x scale', 'yscale': 'y scale', 'legible': 'Legible',
            'spines': 'Axis lines', 'highlit': 'Highlighted'}
SHADES = ('a0', 'a1', 'a2', 'a3', 'ink', 'b0', 'b1', 'b2', 'b3', 'muted')
SCALES = ('linear', 'log', 'sqrt', 'asinh')
# The arrow keys' nudges, a point at a time, ten with Shift
NUDGES = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, 1), Qt.Key_Down: (0, -1)}
# Every format a figure saves as, for save dialogs: the file type and what save takes for it, the first the default,
# PowerPoint as a slide of named shapes that Morph carries into the next, and an SVG with hover text and linked
# highlighting for web pages and notebooks
SAVE_FORMATS = (('PDF (*.pdf)', {}), ('PNG (*.png)', {}), ('SVG (*.svg)', {}),
                ('SVG with hover text (*.svg)', {'interactive': True}), ('TIFF (*.tif)', {}), ('EPS (*.eps)', {}),
                ('PowerPoint (*.pptx)', {}))
SAVE_FILTER = ';;'.join(kind for kind, _ in SAVE_FORMATS)


class _DropDown(QProxyStyle):
    """A combo box's list drops down below it (above, where the screen has no room), at most its maxVisibleItems
    tall and with a scrollbar, as on Windows: Fusion opens a long list as a popup as tall as the screen with the current
    item on the box, which put the first items above the screen's top edge with no scrollbar to reach them"""

    def styleHint(self, hint, option = None, widget = None, data = None):
        return 0 if hint == QStyle.SH_ComboBox_Popup else super().styleHint(hint, option, widget, data)


def _combo_box():
    """A QComboBox whose list drops down within the screen in any style, drawn exactly as the application's own"""
    box = QComboBox()
    style = _DropDown()
    style.setParent(box)
    box.setStyle(style)
    return box


def save_dialog(parent, title, path):
    """Asks where to save a figure, in any format it saves as (SAVE_FORMATS), starting at `path`, whose suffix picks
    the file type offered first. Gives the path and what save takes for the file type chosen, so that
    figure.save(path, **how) writes it: an SVG with hover text gives {'interactive': True}, a name typed without a
    suffix, such as volcano_p0.05, takes the file type's, and one typed with another suffix is saved as that suffix
    says; (None, None) when cancelled."""
    path = str(path)
    first = next((k for k, _ in SAVE_FORMATS if k.endswith(f'(*{os.path.splitext(path)[1].lower()})')),
                 SAVE_FORMATS[0][0])
    path, chosen = QFileDialog.getSaveFileName(parent, title, path, SAVE_FILTER, first)
    if not path:
        return None, None
    suffix, typed = chosen[chosen.rfind('*') + 1:-1], os.path.splitext(path)[1].lower()
    # What follows a dot is a suffix where it reads as one, a letter first
    if not re.fullmatch(r'\.[a-z][a-z0-9]{1,4}', typed):
        path, typed = path + suffix, suffix
    return path, dict(SAVE_FORMATS).get(chosen, {}) if typed == suffix else {}


def _path(ops):
    path = QPainterPath()
    for op in ops:
        if op[0] == 'm':
            path.moveTo(op[1], op[2])
        elif op[0] == 'l':
            path.lineTo(op[1], op[2])
        elif op[0] == 'c':
            path.cubicTo(*op[1:])
        else:
            path.closeSubpath()
    return path


@lru_cache(4096)
def _glyphs(ttf, string, tracking = 0.0):
    """A string's outlines at 1000 units per em, with `tracking` after each letter in those units, as spaced capitals
    and a glycan's linkages carry, cached, as the same few characters come back with every redraw; filled by the
    nonzero rule, as strokes of a glyph may overlap."""
    path = _path(text.outline(pdfwrite.Canvas(None, (1.0, 1.0)), ttf, string, 0.0, 0.0, 1000.0, tracking).ops)
    path.setFillRule(Qt.WindingFill)
    return path


@lru_cache(256)
def _bitmap(rgb, alpha, w, h):
    opaque = np.full((h, w), 255, np.uint8) if alpha is None else np.frombuffer(alpha, np.uint8).reshape(h, w)
    px = np.dstack([np.frombuffer(rgb, np.uint8).reshape(h, w, 3), opaque])
    return QImage(px.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()


def _color(rgb, alpha = 1.0):
    return QColor.fromRgbF(rgb[0], rgb[1], rgb[2], alpha)


def paint_page(figure, dpi, layout = True):
    """The page as a QImage, painted by Qt from the figure's display list: about ten times as fast as the numpy
    rasterizer that saved images go through, whatever the resolution, which makes zooming and panning smooth. For
    palettes without a soft shadow, which the display list leaves out."""
    ops = _smoothed(figure.display_list(layout), dpi)
    scale = dpi / 72
    image = QImage(round(figure.width * scale), round(figure.height * scale), QImage.Format_RGBA8888_Premultiplied)
    image.fill(QColor(figure.pal.css('paper')))
    # Page points, from the lower left, to the image's pixels
    page = QTransform(scale, 0.0, 0.0, -scale, 0.0, image.height())
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    clip = None
    for op in ops:
        if op['clip'] is not clip:
            clip = op['clip']
            painter.setClipping(False)
            for k, (box, ctm) in enumerate(clip or ()):
                painter.setTransform(QTransform(*ctm) * page)
                painter.setClipRect(QRectF(*box), Qt.ReplaceClip if k == 0 else Qt.IntersectClip)
        painter.setTransform(QTransform(*op['ctm']) * page)
        if op['kind'] == 'text':
            size = op['size'] / 1000
            painter.save()
            painter.translate(op['x'], op['y'])
            painter.scale(size, size)
            painter.fillPath(_glyphs(op['ttf'], op['text'], op.get('char_space', 0.0) / size),
                             _color(op['fill_rgb'], op['fill_alpha']))
            painter.restore()
        elif op['kind'] == 'image':
            # The unit square, first row at its top
            painter.setTransform(QTransform(1 / op['w'], 0.0, 0.0, -1 / op['h'], 0.0, 1.0) * QTransform(*op['ctm'])
                                 * page)
            painter.setOpacity(op['fill_alpha'])
            painter.drawImage(0, 0, _bitmap(op['rgb'], op['alpha'], op['w'], op['h']))
            painter.setOpacity(1.0)
        else:
            path = _path(op['path'])
            path.setFillRule(Qt.OddEvenFill if op['even_odd'] else Qt.WindingFill)
            if op['fill']:
                grad = op.get('fill_grad')
                brush = QBrush(_color(op['fill_rgb'], op['fill_alpha']))
                if grad:
                    fill = (QLinearGradient(*grad[1]) if grad[0] == 'linear'
                            else QRadialGradient(grad[1][0], grad[1][1], grad[1][2]))
                    for offset, stop in grad[2]:
                        fill.setColorAt(offset, _color(stop[:3], stop[3] * op['fill_alpha']))
                    brush = QBrush(fill)
                painter.fillPath(path, brush)
            if op['stroke']:
                pen = QPen(_color(op['stroke_rgb'], op['stroke_alpha']), op['line_width'])
                pen.setCapStyle((Qt.FlatCap, Qt.RoundCap, Qt.SquareCap)[op['cap']])
                pen.setJoinStyle((Qt.MiterJoin, Qt.RoundJoin, Qt.BevelJoin)[op['join']])
                if op['dash']:
                    # Qt counts a dash in line widths
                    pen.setDashPattern([v / op['line_width'] for v in op['dash'][0]])
                    pen.setDashOffset(op['dash'][1] / op['line_width'])
                painter.strokePath(path, pen)
    painter.end()
    return image


def _typed(s):
    """Text as typed in a field of one line, where \\n is a line break, but not within math, where a command such as
    \\nu starts so."""
    return ''.join('$%s$' % v if i % 2 else v.replace('\\n', '\n') for i, v in enumerate(text._MATH.split(s)))


def _limit_text(v, dated):
    """An axis limit as a field shows it: a number, or on an axis of dates its date, with its time where it has one."""
    if not dated:
        return '%.12g' % v
    d = _date(v)
    return d.strftime('%Y-%m-%d %H:%M:%S.%f' if d.microsecond else '%Y-%m-%d %H:%M:%S' if d.second else
                      '%Y-%m-%d %H:%M' if d.hour or d.minute else '%Y-%m-%d')


class ChartEvent(NamedTuple):
    """The mouse in page points, from the page's lower left."""
    x: float
    y: float
    button: int = 1
    step: float = 0.0


class Target:
    """Points in data coordinates that answer the mouse, or with stick the sticks from zero up to them; contains gives
    the nearest first."""

    def __init__(self, ax, x, y, radius = 5.0, stick = False):
        self.ax, self.radius, self.stick = ax, radius, stick
        self.x, self.y = np.asarray(x, dtype = float), np.asarray(y, dtype = float)

    def contains(self, event):
        x0, y0, w, h = self.ax.rect
        r = self.radius
        px, py = self.ax.page(self.x, self.y)
        inside = (px >= x0 - r) & (px <= x0 + w + r) & (py >= y0 - r) & (py <= y0 + h + r)
        if self.stick:
            near = (np.abs(px - event.x) <= r) & (event.y >= self.ax.page(0.0, 0.0)[1] - r) & (event.y <= py + r)
        else:
            near = np.hypot(px - event.x, py - event.y) <= r
        found = np.flatnonzero(inside & near)
        order = np.argsort(np.hypot(px[found] - event.x, py[found] - event.y), kind = 'stable')
        return bool(len(found)), {'ind': found[order].tolist()}


class Canvas(QWidget):
    """Shows a viscose figure at the widget's size. Its page is kept as an image, so the mouse, a selection ring (rings:
    (axes, x, y)), and a dragged range cost no new drawing, and draw_idle draws it again at the next paint. With span,
    a function, dragging across the first axes calls it with the range in data coordinates, while a click there still
    picks (pressed, on release)."""
    moved = Signal(object)
    pressed = Signal(object)
    scrolled = Signal(object)
    resized = Signal()
    left = Signal()

    def __init__(self, figure):
        super().__init__()
        self.figure, self.toolbar, self.span, self.rings = figure, None, None, []
        self.image, self.band, self.start, self.pan_from = None, None, None, None
        self.setMouseTracking(True)
        # While redraws come quickly, spread glyphs move with their points, and once they pause they are placed in full
        self.drafting = False
        self.settle = QTimer(self)
        self.settle.setSingleShot(True)
        self.settle.setInterval(SETTLE_MS)
        self.settle.timeout.connect(self.settled)
        figure.layout()

    def sizeHint(self):
        return QSize(round(self.figure.width * DPI / 72), round(self.figure.height * DPI / 72))

    def minimumSizeHint(self):
        return QSize(10, 10)

    def draw_idle(self):
        self.drafting = True
        self.settle.start()
        self.lay_out()

    def settled(self):
        self.drafting = False
        self.lay_out()

    def lay_out(self):
        # The figure drafts only within the canvas's own layout and painting, so a file saved meanwhile is drawn in full
        self.figure._draft = self.drafting
        try:
            self.figure.layout()
        finally:
            self.figure._draft = False
        self.image = None
        self.update()

    def event_at(self, event, step = 0.0):
        position = event.position()
        # A press or release is its own button's, a move whichever is held
        button = event.button()
        left = button == Qt.LeftButton or button == Qt.NoButton and bool(event.buttons() & Qt.LeftButton)
        return ChartEvent(position.x() * 72 / DPI, self.figure.height - position.y() * 72 / DPI, 1 if left else 3, step)

    def to_widget(self, x, y):
        return x * DPI / 72, (self.figure.height - y) * DPI / 72

    def paintEvent(self, event):
        ratio = self.devicePixelRatioF()
        if self.image is None or self.image.devicePixelRatio() != ratio:
            # Laid out by draw_idle or, for a figure just shown, by __init__
            self.figure._draft = self.drafting
            try:
                self.image = paint_page(self.figure, DPI * ratio, False)
            finally:
                self.figure._draft = False
            self.image.setDevicePixelRatio(ratio)
        painter = QPainter(self)
        painter.drawImage(0, 0, self.image)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor(self.figure.pal.css('ink')), RING_WIDTH * DPI / 72))
        for ax, x, y in self.rings:
            cx, cy = self.to_widget(*ax.page(x, y))
            r = RING_RADIUS * DPI / 72
            painter.drawEllipse(round(cx - r), round(cy - r), round(2 * r), round(2 * r))
        if self.band is not None:
            color = QColor(self.figure.pal.css('a1'))
            color.setAlpha(50)
            painter.fillRect(self.band, color)
        painter.end()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        width, height = max(self.width(), 10) / DPI, max(self.height(), 10) / DPI
        if (self.figure.width, self.figure.height) != (width * 72.0, height * 72.0):
            self.figure.set_size(width, height)
            self.draw_idle()
            self.resized.emit()

    def mousePressEvent(self, event):
        at = self.event_at(event)
        mode = self.toolbar.mode if self.toolbar is not None else ''
        if at.button == 1 and (mode or self.span is not None) and self.figure.axes:
            ax = self.figure.axes[0]
            x0, y0, w, h = ax.rect
            if ax._polar or not (x0 <= at.x <= x0 + w and y0 <= at.y <= y0 + h):
                # Outside the axes that a span or the toolbar drags across, and on polar ones, which show a whole turn,
                # a press picks as on any canvas: a tick label, a legend entry, or another panel
                if not mode:
                    self.pressed.emit(at)
                return
            self.start = event.position().toPoint()
            if mode == 'pan':
                self.toolbar.begin()
                self.pan_from = at, ax.xlim, ax.ylim
            return
        # The left button picks; the right one opens the view's menu (ChartView) or an app's own
        if not mode and at.button == 1:
            self.pressed.emit(at)

    def mouseDoubleClickEvent(self, event):
        # Qt's default sends a second press, which undid whatever the first one toggled
        event.accept()

    def leaveEvent(self, event):
        self.left.emit()

    def mouseMoveEvent(self, event):
        if self.start is None:
            self.moved.emit(self.event_at(event))
            return
        position, mode = event.position().toPoint(), self.toolbar.mode if self.toolbar is not None else ''
        if mode == 'pan':
            at, xlim, ylim = self.pan_from
            now = self.event_at(event)
            ax = self.figure.axes[0]
            x0, y0, w, h = ax.rect
            # Moved in each axis's own scale, so that a log axis follows the mouse too
            for moved, size, (lo, hi), (forward, back), setter in (
                    (now.x - at.x, w, xlim, ax._xwarp, ax.set_xlim), (now.y - at.y, h, ylim, ax._ywarp, ax.set_ylim)):
                lo, hi = (float(forward(np.float64(v))) for v in (lo, hi))
                setter(*(float(back(v - moved / size * (hi - lo))) for v in (lo, hi)))
            self.draw_idle()
            return
        x0, y0, w, h = self.figure.axes[0].rect
        left, top = self.to_widget(x0, y0 + h)
        bottom = self.to_widget(x0, y0)[1]
        right = self.to_widget(x0 + w, y0)[0]
        lo, hi = sorted((min(max(self.start.x(), left), right), min(max(position.x(), left), right)))
        if mode == 'zoom':
            up, down = sorted((min(max(self.start.y(), top), bottom), min(max(position.y(), top), bottom)))
        else:
            up, down = top, bottom
        self.band = QRect(round(lo), round(up), round(hi - lo), round(down - up))
        self.update()

    def mouseReleaseEvent(self, event):
        band, start, self.band, self.start = self.band, self.start, None, None
        mode = self.toolbar.mode if self.toolbar is not None else ''
        if start is None:
            return
        if mode == 'pan':
            self.toolbar.push_current()
        elif band is not None and band.width() >= 3:
            ax = self.figure.axes[0]
            x_lo, y_lo = ax.data(band.x() * 72 / DPI, self.figure.height - (band.y() + band.height()) * 72 / DPI)
            x_hi, y_hi = ax.data((band.x() + band.width()) * 72 / DPI, self.figure.height - band.y() * 72 / DPI)
            if mode == 'zoom' and band.height() >= 3:
                self.toolbar.begin()
                ax.set_xlim(x_lo, x_hi)
                ax.set_ylim(y_lo, y_hi)
                self.toolbar.push_current()
                self.draw_idle()
            elif not mode:
                self.span(x_lo, x_hi)
        elif not mode:
            # A click without a drag picks, as on a canvas without a span (the press only began a possible drag)
            self.pressed.emit(self.event_at(event))
        self.update()

    def wheelEvent(self, event):
        self.scrolled.emit(self.event_at(event, event.angleDelta().y() / 120))


class Toolbar(QToolBar):
    """Home, back, and forward through the views of a canvas's first axes, and dragging to pan it or to zoom into a
    rectangle."""

    def __init__(self, canvas, parent = None):
        super().__init__(parent)
        self.canvas, self.mode, self.views, self.position = canvas, '', [], -1
        canvas.toolbar = self
        self.setIconSize(QSize(16, 16))
        self.addAction('Home', self.home).setToolTip('Show the whole plot')
        self.arrows = []
        for icon, label, tip, action in ((QStyle.SP_ArrowBack, 'Back', 'The view before this one',
                                          lambda: self.move_by(-1)),
                                         (QStyle.SP_ArrowForward, 'Forward', 'The view after this one',
                                          lambda: self.move_by(1))):
            self.arrows.append((icon, self.addAction(label, action)))
            self.arrows[-1][1].setToolTip(tip)
        self.tint()
        self.pan = QAction('Pan', self, checkable = True, toolTip = 'Drag to move the plot')
        self.zoom = QAction('Zoom', self, checkable = True, toolTip = 'Drag a rectangle to zoom into it')
        self.pan.toggled.connect(lambda on: self.set_mode('pan', on))
        self.zoom.toggled.connect(lambda on: self.set_mode('zoom', on))
        self.addAction(self.pan)
        self.addAction(self.zoom)

    def tint(self):
        """The arrows in the palette's button text color, as the style's own are black whatever the palette, which
        vanishes in a dark theme."""
        color = self.palette().color(QPalette.ButtonText)
        for icon, action in self.arrows:
            pixmap = self.style().standardIcon(icon).pixmap(self.iconSize(), self.devicePixelRatioF())
            painter = QPainter(pixmap)
            painter.setCompositionMode(QPainter.CompositionMode_SourceIn)
            painter.fillRect(pixmap.rect(), color)
            painter.end()
            action.setIcon(QIcon(pixmap))

    def event(self, event):
        done = super().event(event)
        # A theme switched while the window is open, or the window moved to a screen of another pixel ratio, which
        # reaches event but not changeEvent
        if event.type() in (QEvent.PaletteChange, QEvent.ApplicationPaletteChange, QEvent.StyleChange,
                            QEvent.DevicePixelRatioChange):
            self.tint()
        return done

    def set_mode(self, mode, on):
        if on:
            self.mode = mode
            (self.zoom if mode == 'pan' else self.pan).setChecked(False)
            self.canvas.setCursor(Qt.SizeAllCursor if mode == 'pan' else Qt.CrossCursor)
        elif self.mode == mode:
            self.mode = ''
            self.canvas.setCursor(Qt.ArrowCursor)

    def begin(self):
        """The view before the first zoom is the one Home returns to."""
        if not self.views:
            self.push_current()

    def push_current(self):
        ax = self.canvas.figure.axes[0]
        self.views[self.position + 1:] = [(ax.get_xlim(), ax.get_ylim())]
        self.position = len(self.views) - 1

    def apply(self, position):
        self.position = position
        ax = self.canvas.figure.axes[0]
        ax.set_xlim(*self.views[position][0])
        ax.set_ylim(*self.views[position][1])
        self.canvas.draw_idle()

    def home(self):
        if self.views:
            self.apply(0)

    def move_by(self, step):
        if 0 <= self.position + step < len(self.views):
            self.apply(self.position + step)


class ChartView(QWidget):
    """A canvas with a new figure for each thing it shows, of the widget's size, in a palette or the current default.
    A right click offers Save chart… and Edit chart…, which save the chart in any format or open it in the figure
    editor first (see save); `export`, a function giving the figure a file draws, stands in for for_file where an app
    draws its files otherwise than its window, and `file`, a function giving the path the dialog starts at, for
    chart.pdf in the home folder. show_figure shows a finished figure instead, such as one a library drew, which then
    saves as it is, is edited in place (edit_figure, which emits edited), and names what the mouse is over, such as a
    point's sample or glycan, in a tooltip."""
    edited = Signal(object)

    def __init__(self, height = 3.0, palette = None):
        super().__init__()
        self.palette, self.export, self.file, self.finished = palette, None, None, None
        self.canvas = Canvas(Figure(6, height, palette))
        self.canvas.moved.connect(self.name_under)
        self.canvas.left.connect(QToolTip.hideText)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

    def name_under(self, event):
        # Only a finished figure: an app's own charts answer the mouse themselves
        if self.finished is None:
            return
        found = self.figure.find(event.x, event.y, 4.0)
        names = ', '.join(map(str, found.part or ())) if found.kind == 'marks' else ''
        if names:
            QToolTip.showText(QCursor.pos(), names, self.canvas)
        else:
            QToolTip.hideText()

    @property
    def figure(self):
        return self.canvas.figure

    def new_figure(self):
        # Held to the widget's size, as a resize holds it: labels that would widen the page squeeze the plot instead,
        # since a window has no room beyond its edge
        figure = Figure(self.figure.width / 72, self.figure.height / 72, self.palette)
        figure.set_size(figure.width / 72, figure.height / 72)
        self.finished, self.canvas.figure, self.canvas.span, self.canvas.rings = None, figure, None, []
        self.canvas.draw_idle()
        return figure

    def show_figure(self, figure):
        """Shows a finished figure, such as one a library drew or vc.open brought back from its file, drawn again on
        the page the view holds, in the view's palette where one is set, else its own; its files draw it as it is, at
        its own size, unless `export` says otherwise. Gives the figure shown."""
        f = figure
        shown = f._rebuilt(f._calls, f._texts, (f._title, f._subtitle), f.legible, f._made, self.palette,
                           size = (self.figure.width / 72, self.figure.height / 72))
        shown.set_size(shown.width / 72, shown.height / 72)
        self.finished, self.canvas.figure, self.canvas.span, self.canvas.rings = figure, shown, None, []
        # Its toolbar's views were of the figure before
        if self.canvas.toolbar is not None:
            self.canvas.toolbar.views, self.canvas.toolbar.position = [], -1
        self.canvas.draw_idle()
        return shown

    def edit_figure(self):
        """Opens the finished figure shown in the figure editor, and shows what comes back in its place, which edited
        gives; None when the editor is closed, or when the view shows no finished figure."""
        figure = edit(self.finished, self, 'Done') if self.finished is not None else None
        if figure is not None:
            self.show_figure(figure)
            self.edited.emit(figure)
        return figure

    def set_palette(self, palette):
        """Shows the chart in another palette, such as the dark version of its own when an app's window turns dark: the
        figure shown is drawn again in it on the page the view holds, and every figure after it takes it."""
        was = self.figure.axes
        self.palette, self.canvas.figure = palette, self.figure.in_palette(palette)
        # Selection rings on the same axes as drawn again
        self.canvas.rings = [(self.figure.axes[was.index(ax)], x, y) for ax, x, y in self.canvas.rings if ax in was]
        self.canvas.draw_idle()

    def for_file(self):
        """The figure shown, drawn again as a file draws it: in the light palette that a dark window's is the dark
        version of, on a page of the view's size that no window holds, where labels take their room as in any figure
        saved."""
        f = self.figure
        pal = _asked(f.pal)
        light = next((was for was, made in _darks.values() if made is pal), pal) if pal.is_dark else pal
        return f._rebuilt(f._calls, f._texts, (f._title, f._subtitle), f.legible, f._made, light,
                          size = (f.width / 72, f.height / 72))

    def save(self, path = None, editing = False):
        """Saves the chart as a file draws it (export, else for_file) to `path`, or where a save dialog offering every
        format says (save_dialog), first opened in the figure editor with editing = True, which can also save it
        itself; gives the path written, or None when cancelled or failed, which a message box then says."""
        try:
            figure = (self.export or ((lambda: self.finished) if self.finished is not None else self.for_file))()
        except Exception as error:
            QMessageBox.critical(self, 'Save chart', f'Could not draw the chart:\n{error}')
            return None
        figure = edit(figure, self, 'Save…') if editing else figure
        how = {}
        if figure is not None and path is None:
            path, how = save_dialog(self, 'Save chart', self.file() if self.file else os.path.join(
                os.path.expanduser('~'), 'chart.pdf'))
        if figure is None or not path:
            return None
        try:
            figure.save(path, **how)
        except Exception as error:
            QMessageBox.critical(self, 'Save chart', f'Could not write {path}:\n{error}')
            return None
        return path

    def contextMenuEvent(self, event):
        # The canvas leaves its right click to the view, unless an app gives the canvas a menu of its own; a view that
        # only says something, such as that nothing is chosen, has no chart to save
        if not any(a['kind'] != 'text' for ax in self.figure.axes for a in ax.artists):
            return
        menu = QMenu(self)
        menu.addAction('Save chart…', self.save).setToolTip('The chart as PDF, PNG, SVG, TIFF, EPS, or PowerPoint')
        if self.finished is not None:
            menu.addAction('Edit chart…', self.edit_figure).setToolTip(
                'The chart in the figure editor: its text, colors, labels, and palette changed by pointing')
        else:
            menu.addAction('Edit chart…', lambda: self.save(editing = True)).setToolTip(
                'The chart in the figure editor: its text, colors, labels, and palette changed by pointing, then saved')
        menu.setToolTipsVisible(True)
        menu.exec(event.globalPos())


class _Rendered(QObject):
    done = Signal(int, object)


class _Render(QRunnable):
    """A page drawn as it saves, soft shadow and all, on a worker thread, from a copy of the figure that nothing else
    lays out meanwhile."""

    def __init__(self, figure, dpi, generation, sink):
        super().__init__()
        self.figure, self.dpi, self.generation, self.sink = figure, dpi, generation, sink

    def run(self):
        px = self.figure.to_rgba(self.dpi)
        self.sink.done.emit(self.generation, px)


class Sheet(QWidget):
    """A figure's page as it saves, scaled to fit the widget on a neutral ground: drawn at once by Qt, then as the files
    draw it, soft shadow included, from a worker thread. What the mouse is over is outlined, and the selection more
    strongly; a click selects (chosen), dragging what moves shows it moving and gives the move in page points on
    release (moved), and a double click on text opens it for typing in place (retyped)."""
    chosen = Signal(object)
    moved = Signal(object, float, float)
    retyped = Signal(object, str)

    def __init__(self, figure):
        super().__init__()
        self.figure, self.image, self.hover, self.selection = figure, None, None, None
        self.press, self.shift, self.typing, self.generation, self.twin = None, None, None, 0, None
        # One worker, so that renders of one twin never overlap, and a render not started yet gives way to a newer one
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.sink = _Rendered()
        self.sink.done.connect(self.rendered)
        self.again = QTimer(self)
        self.again.setSingleShot(True)
        self.again.setInterval(SETTLE_MS)
        self.again.timeout.connect(self.render)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(240, 180)

    def show_figure(self, figure, selection = None):
        self.figure, self.selection, self.hover, self.twin = figure, selection, None, None
        if self.typing is not None:
            self.typing.hide()
            self.typing.deleteLater()
            self.typing = None
        self.render()

    def scale(self):
        """Widget pixels per page point, and the page's top left in the widget."""
        f = self.figure
        k = min((self.width() - 2 * SHEET_MARGIN) / f.width, (self.height() - 2 * SHEET_MARGIN) / f.height)
        k = max(k, 0.05)
        return k, (self.width() - k * f.width) / 2, (self.height() - k * f.height) / 2

    def to_page(self, position):
        k, ox, oy = self.scale()
        return (position.x() - ox) / k, self.figure.height - (position.y() - oy) / k

    def box(self, element, dx = 0.0, dy = 0.0):
        """An element's box in the widget, moved by (dx, dy) widget pixels."""
        k, ox, oy = self.scale()
        left, bottom, right, top = element.box
        return QRectF(ox + left * k + dx, oy + (self.figure.height - top) * k + dy, (right - left) * k,
                      (top - bottom) * k).adjusted(-2.0, -2.0, 2.0, 2.0)

    def render(self):
        """The page drawn by Qt now, for the size the widget shows it at, and as the files draw it once a worker has;
        nothing while the sheet is hidden, as an editor used from code never shows it, and showing it draws it."""
        if not self.isVisible():
            return
        k, _, _ = self.scale()
        ratio = self.devicePixelRatioF()
        dpi = 72.0 * k * ratio
        self.figure._found()
        self.image = paint_page(self.figure, dpi, False)
        self.generation += 1
        f = self.figure
        self.twin = self.twin or f._rebuilt(f._calls, f._texts, [f._title, f._subtitle], f.legible, f._made)
        self.pool.clear()
        self.pool.start(_Render(self.twin, dpi / self.twin._zoom, self.generation, self.sink))
        self.update()

    def rendered(self, generation, px):
        if generation == self.generation:
            h, w = px.shape[:2]
            self.image = QImage(np.ascontiguousarray(px).data, w, h, 4 * w, QImage.Format_RGBA8888).copy()
            self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.again.start()

    def showEvent(self, event):
        super().showEvent(event)
        self.render()

    def hideEvent(self, event):
        # a render left running as the editor closes would outlive it, and at an app's end the interpreter
        self.again.stop()
        self.pool.clear()
        self.pool.waitForDone()
        super().hideEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().color(QPalette.Window).darker(112))
        k, ox, oy = self.scale()
        page = QRectF(ox, oy, self.figure.width * k, self.figure.height * k)
        if self.image is not None:
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.drawImage(page, self.image)
        painter.setRenderHint(QPainter.Antialiasing)
        accent = self.palette().color(QPalette.Highlight)
        if self.press is not None and self.shift is not None and self.image is not None:
            # What is dragged, lifted off the page as it moves
            source = self.box(self.press[1])
            scale = self.image.width() / page.width()
            painter.setOpacity(0.75)
            painter.drawImage(source.translated(*self.shift), self.image,
                              QRectF((source.x() - ox) * scale, (source.y() - oy) * scale, source.width() * scale,
                                     source.height() * scale))
            painter.setOpacity(1.0)
            painter.setPen(QPen(accent, 1.0, Qt.DashLine))
            painter.drawRect(source.translated(*self.shift))
        for element, width, style in ((self.hover, 1.0, Qt.DashLine), (self.selection, 2.0, Qt.SolidLine)):
            if element is not None and element.kind not in ('figure', ) and element.box is not None:
                painter.setPen(QPen(accent, width, style))
                painter.drawRect(self.box(element))
        painter.end()

    def find(self, position):
        k, _, _ = self.scale()
        return self.figure.find(*self.to_page(position), PICK_PIXELS / k)

    def mouseMoveEvent(self, event):
        position = event.position()
        if self.press is not None:
            start, element = self.press
            shift = (position.x() - start.x(), position.y() - start.y())
            if self.figure.moves(element) and (self.shift is not None or math.hypot(*shift) >= DRAG_START):
                self.shift = shift
                self.update()
            return
        found = self.find(position)
        if found != self.hover:
            self.hover = found
            self.setCursor(Qt.SizeAllCursor if self.figure.moves(found) else Qt.ArrowCursor)
            self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.press, self.shift = (event.position(), self.find(event.position())), None

    def mouseReleaseEvent(self, event):
        press, shift, self.press, self.shift = self.press, self.shift, None, None
        if press is None or event.button() != Qt.LeftButton:
            return
        if shift is None:
            self.chosen.emit(press[1])
        else:
            k, _, _ = self.scale()
            self.moved.emit(press[1], shift[0] / k, -shift[1] / k)
        self.update()

    def mouseDoubleClickEvent(self, event):
        element = self.find(event.position())
        found = self.figure.properties(element)
        if 'text' not in found:
            return
        self.chosen.emit(element)
        typing = QLineEdit(str(found['text'] or '').replace('\n', '\\n'), self)
        rect = self.box(element)
        typing.setGeometry(round(rect.x()), round(rect.y()), max(round(rect.width()) + 40, 120),
                           max(round(rect.height()), typing.sizeHint().height()))
        typing.selectAll()
        typing.show()
        typing.setFocus()
        def done(keep):
            # Return keeps what was typed, and leaving the field any other way leaves the text as it was
            if self.typing is typing and (keep or not typing.hasFocus()):
                self.typing = None
                typing.hide()
                typing.deleteLater()
                if keep:
                    self.retyped.emit(element, _typed(typing.text()))
        typing.returnPressed.connect(lambda: done(True))
        typing.editingFinished.connect(lambda: done(False))
        self.typing = typing

    def leaveEvent(self, event):
        self.hover = None
        self.update()


class FigureEditor(QWidget):
    """Edits a figure by pointing at it: its page as it saves, an inspector for what is selected, and the page's own
    settings, palette and medium among them, when nothing is. A click selects, a double click types text in place,
    dragging moves annotations, labels, legends, and the page's texts, the arrow keys nudge them, and Delete removes
    what can go. Every edit is one to the calls that drew the figure (Figure.edit and Figure.drag), so the figure as
    edited saves, reopens from its file, changes palette, and comes out of Copy as Python as if written that way;
    undo and redo step through the figures before and after. `changed` gives each new figure."""
    changed = Signal(object)

    def __init__(self, figure, parent = None):
        super().__init__(parent)
        self.history, self.at, self.selection = [figure], 0, None
        # The figure's own palette, which no registry may hold, as an app's is not, stays on offer by its name
        own = _asked(figure.pal)
        self.own = {own.name: own}
        self.sheet = Sheet(figure)
        self.sheet.chosen.connect(self.select)
        self.sheet.moved.connect(lambda e, dx, dy: self.apply(lambda f: f.drag(e, dx, dy)))
        self.sheet.retyped.connect(lambda e, s: (self.select(e), self.change('text', s)))
        bar = QToolBar()
        self.undo_action = bar.addAction('Undo', lambda: self.step(-1))
        self.redo_action = bar.addAction('Redo', lambda: self.step(1))
        bar.addSeparator()
        bar.addAction('Save as…', self.save_as).setToolTip('Save the figure as PDF, PNG, SVG, TIFF, EPS, or PowerPoint')
        bar.addAction('Copy as Python', self.copy_code).setToolTip('The code that draws the figure as edited')
        self.form, self.status = QFormLayout(), QLabel()
        self.status.setWordWrap(True)
        panel = QWidget()
        column = QVBoxLayout(panel)
        column.addLayout(self.form)
        column.addStretch(1)
        column.addWidget(self.status)
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(INSPECTOR_WIDTH)
        split = QSplitter()
        split.addWidget(self.sheet)
        split.addWidget(scroll)
        split.setStretchFactor(0, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(bar)
        layout.addWidget(split)
        for keys, action in ((QKeySequence.Undo, lambda: self.step(-1)), (QKeySequence.Redo, lambda: self.step(1)),
                             ('Ctrl+Shift+Z', lambda: self.step(1))):
            QShortcut(QKeySequence(keys), self, action, context = Qt.WidgetWithChildrenShortcut)
        # Keys that the inspector's fields take for themselves act only on the page
        self.sheet.installEventFilter(self)
        self.refresh()

    def eventFilter(self, watched, event):
        if watched is self.sheet and event.type() == QEvent.KeyPress:
            key, k = event.key(), 10 if event.modifiers() & Qt.ShiftModifier else 1
            if key in NUDGES:
                self.nudge(NUDGES[key][0] * k, NUDGES[key][1] * k)
            elif key in (Qt.Key_Delete, Qt.Key_Backspace):
                self.remove()
            elif key == Qt.Key_Escape:
                self.select(None)
            else:
                return False
            return True
        return False

    @property
    def figure(self):
        return self.history[self.at]

    def apply(self, make):
        """A new figure from the current one, which undo returns to; what cannot be done says why below the
        inspector and changes nothing."""
        try:
            figure = make(self.figure)
            figure._found()
        except Exception as error:
            self.status.setText(str(error))
            return
        self.history[self.at + 1:] = [figure]
        self.at += 1
        self.status.setText('')
        self.refresh()
        self.changed.emit(figure)

    def step(self, way):
        if 0 <= self.at + way < len(self.history):
            self.at += way
            self.refresh()
            self.changed.emit(self.figure)

    def refresh(self):
        # The selection follows what it was in the new figure, as long as that is still there
        was, self.selection = self.selection, None
        if was is not None:
            same = [e for e in self.figure.elements() if e[:4] == was[:4]]
            # A mark keeps the point, bar, or box it was chosen by
            self.selection = (same[0]._replace(part = was.part, name = was.name) if same and was.kind == 'marks' and
                              was.part else same[0] if same else None)
        self.sheet.show_figure(self.figure, self.selection)
        self.undo_action.setEnabled(self.at > 0)
        self.redo_action.setEnabled(self.at + 1 < len(self.history))
        self.inspect()

    def select(self, element):
        self.selection = None if element is None or element.kind == 'figure' else element
        self.sheet.selection = self.selection
        self.sheet.update()
        self.inspect()

    def remove(self):
        if self.selection is not None and 'shown' in self.figure.properties(self.selection):
            element, self.selection = self.selection, None
            self.apply(lambda f: f.edit(element, shown = False))

    def nudge(self, dx, dy):
        if self.selection is not None and self.figure.moves(self.selection):
            element = self.selection
            self.apply(lambda f: f.drag(element, dx, dy))

    def change(self, prop, value):
        element = self.selection
        # A property can hold an array, such as a color per point
        if not np.array_equal(self.figure.properties(element or Element('figure')).get(prop), value):
            value = self.own.get(value, value) if prop == 'palette' else value
            self.apply(lambda f: f.edit(element, **{prop: value}))
            # A tick label or a step renamed is found again by its new name
            if element is not None and element.kind in ('xtick', 'ytick', 'step') and prop == 'text':
                self.select(next((e for e in self.figure.elements() if e[:2] == element[:2] and e.key == value), None))

    def inspect(self):
        """The inspector for the selection, or for the page: a field per property, each changing the figure as soon
        as it is done."""
        # A field's own signal often brings us here, so its row is taken out and deleted once that signal is done:
        # removeRow deletes at once, and a widget deleted inside its own signal crashed the interpreter
        while self.form.rowCount():
            row = self.form.takeRow(0)
            for item in (row.labelItem, row.fieldItem):
                if item is not None and item.widget() is not None:
                    item.widget().hide()
                    item.widget().deleteLater()
        element = self.selection or Element('figure', name = 'page')
        found = self.figure.properties(element)
        head = QLabel(element.name[:1].upper() + element.name[1:] if element.name else element.kind)
        head.setWordWrap(True)
        font = head.font()
        font.setBold(True)
        head.setFont(font)
        self.form.addRow(head)
        ax = None if element.axes is None else self.figure.axes[element.axes]
        for prop, value in found.items():
            caption = CAPTIONS.get(prop, prop.capitalize())
            if prop in ('text', 'title', 'subtitle', 'label', 'note'):
                field = QLineEdit(str(value or '').replace('\n', '\\n'))
                # A field left as it was changes nothing
                field.editingFinished.connect(lambda p = prop, w = field, was = field.text(): w.text() == was or
                                              self.change(p, _typed(w.text()) or (None if p == 'label' else '')))
            elif prop == 'color':
                # The palette's shades as swatches, its text colors, any other color, and the palette's own choice
                field = QWidget()
                grid = QGridLayout(field)
                grid.setContentsMargins(0, 0, 0, 0)
                grid.setSpacing(3)
                pal = self.figure.pal
                for i, name in enumerate(SHADES):
                    chip = QToolButton()
                    pixmap = QPixmap(16, 16)
                    pixmap.fill(QColor(pal.css(name)))
                    chip.setIcon(QIcon(pixmap))
                    chip.setToolTip(name)
                    chip.setCheckable(True)
                    chip.setChecked(isinstance(value, str) and value == name)
                    chip.clicked.connect(lambda _, n = name: self.change('color', n))
                    grid.addWidget(chip, i // 5, i % 5)
                other = QToolButton(text = '…', toolTip = 'Any color')
                other.clicked.connect(self.any_color)
                auto = QToolButton(text = 'auto', toolTip = "The palette's choice", checkable = True)
                auto.setChecked(value is None)
                auto.clicked.connect(lambda: self.change('color', None))
                grid.addWidget(other, 2, 0)
                grid.addWidget(auto, 2, 1, 1, 2)
            elif prop == 'size' and element.kind == 'figure':
                field = QWidget()
                row = QHBoxLayout(field)
                row.setContentsMargins(0, 0, 0, 0)
                sides = []
                for side in value:
                    box = QDoubleSpinBox(suffix = ' in', decimals = 2, singleStep = 0.25, keyboardTracking = False)
                    box.setRange(1.0, 60.0)
                    box.setValue(side)
                    row.addWidget(box)
                    sides.append(box)
                for box in sides:
                    box.valueChanged.connect(lambda _, sides = sides: self.change('size', tuple(
                        b.value() for b in sides)))
                caption = 'Page'
            elif prop in ('size', 'alpha', 'rotation') and np.ndim(value):
                # One value per point, from the data, which a single number would replace
                field = QLabel('one per point')
            elif prop in ('size', 'alpha', 'rotation'):
                field = QDoubleSpinBox()
                # A bar or a box is as wide as a share of its place, and all else so many points
                takes = element.kind == 'marks' and signature(getattr(
                    Axes, self.figure._calls[element.call][1])).parameters
                share = takes and next((k for k in SIZES if k in takes), None) == 'width'
                field.setRange(*{'alpha': (0.0, 1.0), 'rotation': (-90.0, 90.0)}.get(prop, (0.0, 1.0 if share else
                                                                                            999.0)))
                field.setSingleStep({'alpha': 0.05, 'rotation': 15.0}.get(prop, 0.05 if share else 0.5))
                field.setDecimals(2)
                if prop == 'size':
                    field.setSpecialValueText('auto')
                field.setValue(0.0 if value is None else float(value))
                field.setKeyboardTracking(False)
                field.valueChanged.connect(lambda v, p = prop: self.change(p, None if p == 'size' and v == 0 else v))
            elif prop == 'spines':
                field = QWidget()
                row = QHBoxLayout(field)
                row.setContentsMargins(0, 0, 0, 0)
                sides = [QCheckBox(side, checked = shown) for side, shown in zip(('left', 'bottom'), value)]
                for box in sides:
                    row.addWidget(box)
                    box.toggled.connect(lambda _, sides = sides: self.change('spines', tuple(
                        b.isChecked() for b in sides)))
            elif prop == 'highlight':
                field = QLineEdit('; '.join(value or ()), placeholderText = 'nothing, names apart by ;')
                field.editingFinished.connect(lambda w = field, was = field.text(): w.text() == was or self.change(
                    'highlight', [k.strip() for k in w.text().split(';') if k.strip()] or None))
            elif prop in ('bold', 'grid', 'legible', 'highlit'):
                field = QCheckBox()
                field.setTristate(prop == 'bold')
                field.setCheckState(Qt.PartiallyChecked if value is None else Qt.Checked if value else Qt.Unchecked)
                field.stateChanged.connect(lambda v, p = prop, w = field: self.change(p, None if w.checkState() ==
                                                                                          Qt.PartiallyChecked else
                                                                                          w.checkState() == Qt.Checked))
            elif prop in ('xlim', 'ylim'):
                field = QWidget()
                row = QHBoxLayout(field)
                row.setContentsMargins(0, 0, 0, 0)
                ends = []
                dated = ax._dated(prop[0])
                for end, now in zip(value or (None, None), (ax.get_xlim() if prop == 'xlim' else ax.get_ylim())):
                    edge = QLineEdit('' if end is None else _limit_text(end, dated))
                    edge.setPlaceholderText(_limit_text(now, dated))
                    row.addWidget(edge)
                    ends.append(edge)
                for edge in ends:
                    edge.editingFinished.connect(lambda w = edge, was = edge.text(), p = prop, ends = ends, d = dated:
                                                 w.text() == was or self.limits(p, ends, d))
            elif prop == 'shown':
                field = QPushButton('Remove')
                field.clicked.connect(self.remove)
                caption = ''
            else:
                field = _combo_box()
                # One that stands for several axes goes beside them
                choices = {'place': LEGEND_SIDES if ax is not None and len(ax._served) > 1 else LEGEND_SPOTS,
                           'xscale': SCALES, 'yscale': SCALES,
                           'palette': list(dict.fromkeys([*self.own, *(n for name in palettes
                                                                       for n in (name, name + '-dark'))])),
                           'medium': list(media)}[prop]
                choices = ([value] if value not in choices else []) + list(choices)
                # A key placed on the page says where
                unit = '{:g}, {:g} mm' if prop == 'place' and ax._legend_asked.get('unit') == 'mm' else '{:g}, {:g}'
                for choice in choices:
                    field.addItem('as drawn' if choice is None else unit.format(*choice) if isinstance(choice, tuple)
                                  else str(choice))
                field.setCurrentIndex(choices.index(value))
                field.activated.connect(lambda i, p = prop, given = choices: self.change(p, given[i]))
            self.form.addRow(caption, field)

    def any_color(self):
        color = QColorDialog.getColor(parent = self)
        if color.isValid():
            self.change('color', color.name())

    def limits(self, prop, ends, dated = False):
        value = []
        for edge in ends:
            said = edge.text().strip()
            try:
                # On an axis of dates, a date, such as 2024, 2024-03-01, or 2024-03-01 06:30, else a number
                value.append(None if not said else np.datetime64(said.replace(' ', 'T')) if dated else float(said))
            except ValueError:
                self.status.setText('Limits are dates, or empty for automatic' if dated else
                                    'Limits are numbers, or empty for automatic')
                return
        value = tuple(value)
        self.change(prop, None if value == (None, None) else value)

    def save_as(self):
        path, how = save_dialog(self, 'Save figure', 'figure.pdf')
        if path:
            try:
                self.figure.save(path, **how)
                self.status.setText(f'Saved {path}')
            except Exception as error:
                self.status.setText(str(error))

    def copy_code(self):
        try:
            QApplication.clipboard().setText(self.figure.to_code())
            self.status.setText('Copied the code that draws this figure')
        except Exception as error:
            self.status.setText(str(error))


def edit(figure, parent = None, done = 'Done'):
    """Opens the figure editor on `figure` in a window of its own and gives the figure as edited once the button named
    `done` is pressed, or None if the window is closed without; the figure passed stays as it was."""
    app = QApplication.instance() or QApplication([])
    dialog = QDialog(parent)
    dialog.setWindowTitle('Edit figure')
    editor = FigureEditor(figure, dialog)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.button(QDialogButtonBox.Ok).setText(done)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout = QVBoxLayout(dialog)
    layout.addWidget(editor)
    layout.addWidget(buttons)
    screen = (parent.screen() if parent is not None else app.primaryScreen()).availableGeometry()
    dialog.resize(min(1200, round(screen.width() * 0.85)), min(800, round(screen.height() * 0.85)))
    # The dialog goes once closed, with all it holds, as its parent would otherwise keep it for good
    try:
        return editor.figure if dialog.exec() == QDialog.Accepted else None
    finally:
        dialog.deleteLater()


class _Drafted(QRunnable):
    """A page laid out and drawn on a worker thread from a copy of the figure that nothing else lays out: painted by Qt
    first, then as the files draw it, soft shadow and all, unless a newer page has been asked for meanwhile."""

    def __init__(self, figure, size, ratio, generation, preview):
        super().__init__()
        self.figure, self.size, self.ratio, self.generation, self.preview = figure, size, ratio, generation, preview

    def run(self):
        f = self.figure
        twin = f._rebuilt(f._calls, f._texts, [f._title, f._subtitle], f.legible, f._made)
        twin.layout()
        k = max(min((self.size[0] - 2 * SHEET_MARGIN) / twin.width, (self.size[1] - 2 * SHEET_MARGIN) / twin.height),
                0.05)
        dpi = 72.0 * k * self.ratio
        for draw in (lambda: paint_page(twin, dpi, False), lambda: twin.to_rgba(dpi / twin._zoom)):
            if self.generation != self.preview.generation:
                return
            image = draw()
            if not isinstance(image, QImage):
                h, w = image.shape[:2]
                image = QImage(np.ascontiguousarray(image).data, w, h, 4 * w, QImage.Format_RGBA8888).copy()
            self.preview.sink.done.emit(self.generation, image)


class _Preview(QWidget):
    """A figure's page as it saves, scaled to fit on a neutral ground, laid out and drawn on a worker thread, so that
    a page whose drawings take seconds to place never holds the window up; the page shown stays until the next is
    drawn."""

    def __init__(self):
        super().__init__()
        self.figure, self.image, self.generation = None, None, 0
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.sink = _Rendered()
        self.sink.done.connect(self.rendered)
        self.again = QTimer(self)
        self.again.setSingleShot(True)
        self.again.setInterval(SETTLE_MS)
        self.again.timeout.connect(lambda: self.figure is not None and self.show_figure(self.figure))
        self.setMinimumSize(240, 180)

    def show_figure(self, figure):
        # Drawn only while shown, as showing it draws it
        self.figure = figure
        self.generation += 1
        self.pool.clear()
        if self.isVisible():
            self.pool.start(_Drafted(figure, (self.width(), self.height()), self.devicePixelRatioF(), self.generation,
                                     self))

    def rendered(self, generation, image):
        if generation == self.generation:
            self.image = image
            self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.again.start()

    def showEvent(self, event):
        super().showEvent(event)
        if self.figure is not None:
            self.show_figure(self.figure)

    def hideEvent(self, event):
        # a page still drawing as the window closes would outlive it, and at an app's end the interpreter
        self.again.stop()
        self.generation += 1
        self.pool.clear()
        self.pool.waitForDone()
        super().hideEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().color(QPalette.Window).darker(112))
        if self.image is not None:
            k = min((self.width() - 2 * SHEET_MARGIN) / self.image.width(),
                    (self.height() - 2 * SHEET_MARGIN) / self.image.height())
            w, h = self.image.width() * k, self.image.height() * k
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.drawImage(QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h), self.image)
        painter.end()


class FigureBuilder(QWidget):
    """Builds one figure of finished ones (compose), such as a paper's figure of the plots an app made: the figures on
    offer are listed by name, and those ticked become its panels in the list's order, row by row in as many columns as
    set, while one marked whole row takes a row of its own; each row's panels span the page's width. The page is laid
    out in one palette, with panel letters, for where it is seen (a journal's column, a slide, a poster) or at the
    panels' own sizes, and shows as it saves. Edit… opens it in the figure editor and Save… saves it in any format. A
    figure on offer is a Figure or a file viscose saved, opened when first ticked; `file`, a function giving the path
    the save dialog starts at, stands in for figure.pdf in the home folder, and `built` gives each figure built or
    edited."""
    built = Signal(object)

    def __init__(self, figures = None, parent = None):
        super().__init__(parent)
        self.offered, self.opened, self.figure, self.file = {}, {}, None, None
        self.panels = QTreeWidget()
        self.panels.setHeaderLabels(['Panel', 'Whole row'])
        self.panels.setRootIsDecorated(False)
        self.panels.setDragDropMode(QAbstractItemView.InternalMove)
        self.panels.itemChanged.connect(self.rebuild)
        self.panels.model().rowsInserted.connect(self.rebuild)
        up, down = QPushButton('Up'), QPushButton('Down')
        up.clicked.connect(lambda: self.move(-1))
        down.clicked.connect(lambda: self.move(1))
        self.columns = QSpinBox()
        self.columns.setRange(1, BUILD_COLUMNS)
        self.columns.setValue(2)
        self.medium = _combo_box()
        self.medium.addItem('The panels\' own size', None)
        for name, medium in media.items():
            self.medium.addItem(f'{name} ({medium.width:g} mm)', name)
        self.colors = _combo_box()
        self.colors.addItem('The first panel\'s', None)
        for name in palettes:
            self.colors.addItem(name, name)
        self.letters, self.title = QCheckBox('Panel letters'), QLineEdit()
        self.letters.setChecked(True)
        self.title.setPlaceholderText('None')
        for signal in (self.columns.valueChanged, self.medium.currentIndexChanged, self.colors.currentIndexChanged,
                       self.letters.toggled, self.title.textChanged):
            signal.connect(self.rebuild)
        form = QFormLayout()
        form.addRow('Columns', self.columns)
        form.addRow('For', self.medium)
        form.addRow('Palette', self.colors)
        form.addRow('Title', self.title)
        form.addRow('', self.letters)
        moves = QHBoxLayout()
        moves.addWidget(up)
        moves.addWidget(down)
        moves.addStretch(1)
        side = QWidget()
        column = QVBoxLayout(side)
        column.addWidget(QLabel('Tick the figures that make its panels, in the order they read'))
        column.addWidget(self.panels, 1)
        column.addLayout(moves)
        column.addLayout(form)
        self.hint = QLabel('Its panels show here once ticked')
        self.hint.setAlignment(Qt.AlignCenter)
        self.sheet = _Preview()
        self.sheet.hide()
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.edit_button, self.save_button = QPushButton('Edit…'), QPushButton('Save…')
        self.edit_button.setToolTip('The figure in the figure editor: its text, colors, labels, and palette changed by '
                                    'pointing; changing the panels or their layout here starts again from them')
        self.save_button.setToolTip('The figure as PDF, PNG, SVG, TIFF, EPS, or PowerPoint')
        self.edit_button.clicked.connect(self.edit_figure)
        self.save_button.clicked.connect(lambda: self.save())
        buttons = QHBoxLayout()
        buttons.addWidget(self.status, 1)
        buttons.addWidget(self.edit_button)
        buttons.addWidget(self.save_button)
        page = QWidget()
        right = QVBoxLayout(page)
        right.addWidget(self.hint, 1)
        right.addWidget(self.sheet, 1)
        right.addLayout(buttons)
        split = QSplitter()
        split.addWidget(side)
        split.addWidget(page)
        # The page takes two thirds, as long names would otherwise widen the list to half the window
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([300, 600])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(split)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(BUILD_MS)
        self.timer.timeout.connect(self.build)
        self.set_figures(figures or {})

    def set_figures(self, figures):
        """Offers `figures` by name: a name still offered keeps its place, tick, and row, and new ones join the list's
        end unticked."""
        items = [self.panels.topLevelItem(i) for i in range(self.panels.topLevelItemCount())]
        was = {item.text(0): (item.checkState(0), item.checkState(1)) for item in items}
        self.offered = dict(figures)
        # A figure stays open while the same one, or a file by the same path, is offered under its name
        self.opened = {k: v for k, v in self.opened.items() if k in self.offered and (
            v[0] is self.offered[k] or not isinstance(v[0], Figure) and str(v[0]) == str(self.offered[k]))}
        self.panels.blockSignals(True)
        self.panels.clear()
        for name in [n for n in was if n in self.offered] + [n for n in self.offered if n not in was]:
            item = QTreeWidgetItem([name, ''])
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable | Qt.ItemIsDragEnabled)
            ticked, whole = was.get(name, (Qt.Unchecked, Qt.Unchecked))
            item.setCheckState(0, ticked)
            item.setCheckState(1, whole)
            self.panels.addTopLevelItem(item)
        self.panels.blockSignals(False)
        self.panels.resizeColumnToContents(0)
        self.rebuild()

    def tick(self, names, whole = ()):
        """Ticks the figures named, and those in `whole` as whole rows, as clicks would, and unticks the rest."""
        for i in range(self.panels.topLevelItemCount()):
            item = self.panels.topLevelItem(i)
            item.setCheckState(0, Qt.Checked if item.text(0) in names else Qt.Unchecked)
            item.setCheckState(1, Qt.Checked if item.text(0) in whole else Qt.Unchecked)

    def move(self, way):
        """Moves the current panel up the list (way -1) or down (1), so that it reads earlier or later."""
        item = self.panels.currentItem()
        at = self.panels.indexOfTopLevelItem(item) if item is not None else -1
        if at >= 0 and 0 <= at + way < self.panels.topLevelItemCount():
            self.panels.insertTopLevelItem(at + way, self.panels.takeTopLevelItem(at))
            self.panels.setCurrentItem(item)

    def rebuild(self):
        self.timer.start()

    def mosaic(self):
        """The ticked panels as compose's mosaic: rows of as many panels as there are columns, a whole row's panel on
        its own, and each row's panels spanning the page's width, over as many columns as every row divides."""
        rows, row = [], []
        for i in range(self.panels.topLevelItemCount()):
            item = self.panels.topLevelItem(i)
            if item.checkState(0) != Qt.Checked:
                continue
            name = item.text(0)
            if name not in self.opened:
                given = self.offered[name]
                self.opened[name] = (given, given if isinstance(given, Figure) else open_figure(given))
            if item.checkState(1) == Qt.Checked:
                rows += [row, [self.opened[name][1]]] if row else [[self.opened[name][1]]]
                row = []
            else:
                row.append(self.opened[name][1])
                if len(row) == self.columns.value():
                    rows.append(row)
                    row = []
        rows += [row] if row else []
        width = math.lcm(*map(len, rows)) if rows else 0
        return [[f for f in r for _ in range(width // len(r))] for r in rows]

    def build(self):
        """The figure of the ticked panels, built again as the settings now say, which drops edits made to the last."""
        try:
            mosaic = self.mosaic()
            figure = compose(mosaic, palette = self.colors.currentData(), letters = self.letters.isChecked(),
                             title = self.title.text(), medium = self.medium.currentData()) if mosaic else None
        except Exception as error:
            self.status.setText(str(error))
            return
        self.status.setText('')
        self.show_built(figure)

    def show_built(self, figure):
        self.figure = figure
        self.hint.setVisible(figure is None)
        self.sheet.setVisible(figure is not None)
        self.edit_button.setEnabled(figure is not None)
        self.save_button.setEnabled(figure is not None)
        if figure is not None:
            self.sheet.show_figure(figure)
            self.built.emit(figure)

    def edit_figure(self):
        edited = edit(self.figure, self, 'Done') if self.figure is not None else None
        if edited is not None:
            self.show_built(edited)

    def save(self, path = None):
        """Saves the figure shown to `path`, or where a save dialog offering every format says; gives the path written,
        or None when cancelled or failed, which the status line then says."""
        how = {}
        if self.figure is not None and path is None:
            path, how = save_dialog(self, 'Save figure', self.file() if self.file else os.path.join(
                os.path.expanduser('~'), 'figure.pdf'))
        if self.figure is None or not path:
            return None
        try:
            self.figure.save(path, **how)
        except Exception as error:
            self.status.setText(f'Could not write {path}: {error}')
            return None
        self.status.setText(f'Saved {path}')
        return path


def build(figures, parent = None, done = 'Done'):
    """Opens the figure builder (FigureBuilder) on `figures`, by name, in a window of its own and gives the figure built
    once the button named `done` is pressed, or None if the window is closed without or nothing was ticked."""
    app = QApplication.instance() or QApplication([])
    dialog = QDialog(parent)
    dialog.setWindowTitle('Build a figure')
    builder = FigureBuilder(figures, dialog)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.button(QDialogButtonBox.Ok).setText(done)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout = QVBoxLayout(dialog)
    layout.addWidget(builder)
    layout.addWidget(buttons)
    screen = (parent.screen() if parent is not None else app.primaryScreen()).availableGeometry()
    dialog.resize(min(1200, round(screen.width() * 0.85)), min(800, round(screen.height() * 0.85)))
    # The dialog goes once closed, with all it holds, as its parent would otherwise keep it for good
    try:
        return builder.figure if dialog.exec() == QDialog.Accepted else None
    finally:
        dialog.deleteLater()
