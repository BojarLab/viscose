import copy
import dataclasses
import itertools
import math
import os
import re
import subprocess
import struct
import sys
import time
import warnings
import zipfile
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree
import numpy as np
import pytest
import viscose as vc
from viscose import marks, pictures
from viscose.axes import TICK_MIN, fmt, nice_ticks, tick_labels
from viscose.figure import SHADOW_DPI
from viscose.palettes import _oklch, apca, get_palette, ramp
from viscose.text import CAP_HEIGHT, fonts, runs, width
from glycorender import pdfwrite, raster
from glycorender.pdfwrite import pdfmetrics


NAMES = list(vc.palettes)


@pytest.fixture(autouse = True)
def _as_imported():
    """Gives the next test the palettes as they were, and the one that figures take by themselves, which some tests and
    importing glycowork change. viscose changes these lists in place, so what they held is what comes back."""
    held = sys.modules['viscose.palettes']
    before, known = [(v, [*v]) for v in (held._default, held._library, held._dark)], dict(held.palettes)
    yield
    for v, was in before:
        v[:] = was
    held.palettes.clear()
    held.palettes.update(known)


def pixels(fig, dpi = 72):
    """The figure as an (h, w, 3) array, with the page white."""
    op = fig._shadow_op(dpi)
    fig_ops = fig._canvas(stamp_dpi = dpi)
    if op is not None:
        fig_ops.ops.insert(0, op)
    return raster.render(fig_ops.ops, fig.width, fig.height, dpi / 72.0, dpi / 72.0, (1.0, 1.0, 1.0))


def all_marks(palette):
    rng = np.random.default_rng(0)
    fig, axes = vc.subplots(2, 3, figsize = (10, 7), palette = palette)
    fig.suptitle('Title', 'Subtitle')
    x = np.linspace(0, 10, 50)
    axes[0][0].plot(x, np.sin(x), label = 'sine', marker = True)
    axes[0][0].fill_between(x, np.sin(x) - .2, np.sin(x) + .2)
    axes[0][0].legend('upper right')
    axes[0][1].scatter(rng.normal(size = 200), rng.normal(size = 200), label = 'cloud', s = 20)
    axes[0][1].scatter(rng.normal(size = 50), rng.normal(size = 50), c = rng.normal(size = 50), s = 30,
                       cmap = 'diverging')
    axes[0][1].legend('below')
    axes[0][2].bar(['a', 'b', 'c'], [1, 2, 3], label = 'bars')
    axes[0][2].errorbar([0, 1, 2], [1, 2, 3], .3)
    axes[0][2].legend('right')
    axes[1][0].hist(rng.normal(size = 500), bins = 15)
    axes[1][0].set_xlabel('value')
    axes[1][0].set_ylabel('count')
    axes[1][1].heatmap(rng.normal(size = (5, 4)), list('wxyz'), list('abcde'))
    axes[1][2].barh(['p', 'q'], [2, 3])
    axes[1][2].axvline(1)
    axes[1][2].axhline(.5)
    axes[1][2].set_title('Panel')
    axes[1][2].text(1, 0, 'note')
    axes[1][2].annotate('point', (2, 1), offset = (3, 3))
    return fig


@pytest.mark.parametrize('name', NAMES)
def test_every_format_for_every_palette(name, tmp_path):
    fig = all_marks(name)
    assert fig.save(tmp_path / 'a.png', dpi = 72).read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
    assert fig.save(tmp_path / 'a.pdf').read_bytes()[:5] == b'%PDF-'
    assert '<svg' in fig.save(tmp_path / 'a.svg').read_text(encoding = 'utf-8')


def test_unknown_format_and_palette_raise(tmp_path):
    with pytest.raises(ValueError, match = 'Unsupported'):
        all_marks('lumen').save(tmp_path / 'a.jpg')
    with pytest.raises(ValueError, match = 'Unknown palette'):
        vc.get_palette('nope')


def test_shadow_is_an_image_only_in_palettes_that_have_one():
    def images(name):
        return all_marks(name).to_pdf().count(b'/Subtype /Image')
    assert images('couture') == 0 and images('poster') == 0
    assert images('lumen') >= 1 and images('aura') >= 1
    assert '<image' in all_marks('aura').to_svg() and '<image' not in all_marks('poster').to_svg()


def test_lumen_bars_are_real_gradients_in_the_pdf():
    fig, ax = vc.subplots(palette = 'lumen')
    ax.bar(['a', 'b'], [1, 2])
    assert b'/ShadingType 2' in fig.to_pdf()
    fig, ax = vc.subplots(palette = 'poster')
    ax.bar(['a', 'b'], [1, 2])
    assert b'/ShadingType' not in fig.to_pdf()


def test_marks_land_where_the_data_says():
    fig, ax = vc.subplots(palette = 'poster', figsize = (4, 4))
    ax.bar([0.0], [1.0], width = 0.5, color = '#FF0000')
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 2)
    img = pixels(fig, 144)
    x0, y0, w, h = ax.rect
    sc = 2.0
    def at(px, py):
        return img[int(img.shape[0] - py * sc), int(px * sc)]
    # Inside the bar: x = 0, y = 0.5 in data
    assert at(x0 + w / 2, y0 + h / 4).tolist() == [255, 0, 0]
    # Right of the bar, and above it
    assert at(x0 + w * 0.9, y0 + h / 4).tolist() == [255, 255, 255]
    assert at(x0 + w / 2, y0 + h * 0.75).tolist() == [255, 255, 255]


def test_heatmap_first_row_is_at_the_top():
    fig, ax = vc.subplots(palette = 'poster', figsize = (4, 4))
    ax.heatmap(np.array([[2.0, 2.0], [-2.0, -2.0]]), vmin = -2, vmax = 2)
    img = pixels(fig, 144)
    x0, y0, w, h = ax.rect
    # At the middle of a cell, as the palette leaves white gaps between cells
    top = img[int(img.shape[0] - (y0 + h * .75) * 2), int((x0 + w / 4) * 2)]
    low = img[int(img.shape[0] - (y0 + h * .25) * 2), int((x0 + w / 4) * 2)]
    assert top.tolist() == [int(round(v * 255)) for v in fig.pal.color('a0')]
    assert low.tolist() == [int(round(v * 255)) for v in fig.pal.color('b0')]


def test_labels_leave_room_inside_the_page():
    fig, ax = vc.subplots(palette = 'poster', figsize = (5, 4))
    ax.bar(['a long category', 'another long one'], [1000000, 2000000])
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    fig._canvas()
    x0, y0, w, h = ax.rect
    assert x0 > 0 and y0 > 0 and x0 + w <= fig.width and y0 + h <= fig.height
    assert w > 100 and h > 100


def test_clustermap_dendrograms_line_up_with_the_matrix():
    m = np.random.default_rng(1).normal(size = (6, 4))
    fig, heat = vc.clustermap(m, list('abcd'), list('uvwxyz'), palette = 'couture', title = 'T')
    fig._layout()
    top, left = fig.axes[1], fig.axes[2]
    assert top.rect[0] == heat.rect[0] and top.rect[2] == heat.rect[2]
    assert left.rect[1] == heat.rect[1] and left.rect[3] == heat.rect[3]
    assert fig.to_png(72)[:4] == b'\x89PNG'


def test_ridgeline_and_stems_and_stack_in_all_palettes():
    x = np.linspace(0, 1, 50)
    for name in NAMES:
        fig, (a, b, s) = vc.subplots(1, 3, figsize = (9, 3), palette = name)
        a.ridgeline(x, [np.exp(-((x - m) / .1) ** 2) for m in (.2, .5, .8)], ['p', 'q', 'r'])
        b.stem([1, 2, 3], [5, -3, 2], cap = True)
        s.stacked_bar(['u', 'v'], [[1, 2, 3], [3, 2, 1]], ['x', 'y', 'z'], colors = fig.pal.groups(2, 1))
        s.legend()
        assert fig.to_png(72)[:4] == b'\x89PNG'


def test_palette_colors_are_few_and_grouped():
    pal = vc.get_palette('aura')
    assert pal.groups(3, 2)[:3] == [pal.color('a0'), pal.color('a1'), pal.color('a2')]
    assert pal.groups(3, 2)[3:] == [pal.color('b1'), pal.color('b2')]
    assert pal.groups(1, 1) == [pal.color('a1'), pal.color('b1')]
    assert len(pal.colors(8)) == 8
    # Past eight categories: still distinct, and still shades of the two hues
    assert len(pal.colors(12)) == 12 and len({tuple(np.round(c, 3)) for c in pal.colors(16)}) == 16
    with pytest.raises(ValueError):
        pal.groups(1, 1, 1)
    with pytest.raises(ValueError):
        pal.groups(5)
    assert pal.color((0.1, 0.2, 0.3)) == (0.1, 0.2, 0.3) and pal.color('none') is None
    assert pal.color('muted') == pal.color(pal.muted)
    assert pal.shades('a1')[1] == pal.color('a1') and len(pal.shades('#123456')) == 3


def test_scales_run_as_documented():
    pal = vc.get_palette('poster')
    assert np.allclose(pal.diverging(0.5), (1, 1, 1))
    assert np.allclose(pal.diverging(1.0), pal.color('a0')) and np.allclose(pal.diverging(0.0), pal.color('b0'))
    assert np.allclose(pal.sequential(1.0), pal.color('a0')) and pal.sequential(np.zeros((2, 3))).shape == (2, 3, 3)
    assert np.allclose(ramp(['#000000', '#FFFFFF'], 0.5), 0.5)


def test_set_and_register_palette():
    custom = vc.Palette('mine', ['#000000', '#111111', '#222222', '#333333'],
                        ['#444444', '#555555', '#666666', '#777777'], '#000000', '#111111', '#222222')
    vc.register_palette(custom)
    assert vc.get_palette('mine') is custom and vc.get_palette(custom) is custom
    vc.set_palette('mine')
    try:
        assert vc.subplots()[0].pal is custom
    finally:
        vc.set_palette('lumen')
        del vc.palettes['mine']


def _seared():
    return vc.Palette('seared', ['#4A1D0A', '#A34E12', '#E2972E', '#F9E2AE'],
                      ['#1B2F3B', '#3C6478', '#7DA8BA', '#D3E4EA'], '#2E1508', '#8C6B55', '#F6EEE2', point = 'crust',
                      bar = 'sear', ridge = 'sear', crust = 1.75)


def _pixel(fig, ax, x, y, dpi = 200):
    fig.layout()
    rgba = fig.to_rgba(dpi)
    px, py = ax.page(x, y)
    return rgba[rgba.shape[0] - 1 - int(py * dpi / 72), int(px * dpi / 72), :3].astype(int)


def test_seared_bars_brown_with_height_on_one_scale():
    fig, axes = vc.subplots(palette = _seared())
    axes.bar([0, 1], [1.0, 3.0], color = 'a1')
    axes.set_ylim(0, 4)
    # Equal heights have equal colors whatever the bar's own height, so the tall bar's tip is the browner one
    assert np.abs(_pixel(fig, axes, 0, 0.5) - _pixel(fig, axes, 1, 0.5)).max() <= 2
    assert _pixel(fig, axes, 1, 2.9).sum() < _pixel(fig, axes, 0, 0.95).sum()


def test_seared_stems_and_bars_brown_away_from_zero_on_both_sides():
    fig, axes = vc.subplots(palette = _seared())
    axes.stem([1.0, 2.0], [3.0, -3.0], color = 'a1', lw = 12.0)
    axes.bar([3], [-3.0], color = 'a1')
    axes.set_ylim(-4, 4)
    for x, tip, near in ((1.0, 2.9, 0.2), (2.0, -2.9, -0.2), (3, -2.9, -0.2)):
        assert _pixel(fig, axes, x, tip).sum() < _pixel(fig, axes, x, near).sum()


def test_a_crust_rims_points_and_lies_under_lines():
    pal = _seared()
    fig, axes = vc.subplots(palette = pal)
    axes.scatter([1.0], [1.0], s = 900, color = 'a2')
    axes.set_xlim(0, 2)
    axes.set_ylim(0, 2)
    fig.layout()
    middle = _pixel(fig, axes, 1.0, 1.0)
    assert np.abs(middle - np.array(pal.color('a2')) * 255).max() <= 2
    rgba, (px, py) = fig.to_rgba(200), axes.page(1.0, 1.0)
    # 900 points squared is a radius of 15 points, and the rim is the outer 1.3 of them
    rim = rgba[rgba.shape[0] - 1 - int(py * 200 / 72), int((px + 14.4) * 200 / 72), :3].astype(int)
    assert np.abs(rim - np.array(pal.color('a1')) * 255).max() <= 2
    fig, axes = vc.subplots(palette = pal)
    axes.plot([0, 2], [1, 1], color = 'a2', lw = 8.0)
    axes.set_ylim(0, 2)
    fig.layout()
    rgba, (px, py) = fig.to_rgba(200), axes.page(1.0, 1.0)
    row, col = rgba.shape[0] - 1 - int(py * 200 / 72), int(px * 200 / 72)
    assert np.abs(rgba[row, col, :3].astype(int) - np.array(pal.color('a2')) * 255).max() <= 2
    assert np.abs(rgba[row - int(5.5 * 200 / 72), col, :3].astype(int) - np.array(pal.color('a1')) * 255).max() <= 2


def test_every_plot_draws_seared_in_every_format(tmp_path):
    pal = vc.register_palette(_seared())
    rng = np.random.default_rng(3)
    try:
        fig, axes = vc.subplots(2, 3, palette = 'seared')
        axes[0, 0].bar(['a', 'b'], [1.0, 2.0])
        axes[0, 1].barh(['a', 'b'], [1.0, 2.0])
        axes[0, 2].boxplot([rng.normal(size = 20), rng.normal(size = 20)])
        axes[1, 0].violinplot([rng.normal(size = 20), rng.normal(size = 20)])
        axes[1, 1].stacked_bar(['a', 'b'], [[1.0, 2.0], [2.0, 1.0]], labels = ['x', 'y'])
        axes[1, 2].ridgeline(np.linspace(0, 1, 30), [np.sin(np.linspace(0, 3, 30))] * 3)
        for suffix in ('png', 'pdf', 'svg'):
            fig.save(tmp_path / f'seared.{suffix}')
            assert (tmp_path / f'seared.{suffix}').stat().st_size > 1000
        dendro = vc.clustermap(rng.normal(size = (6, 5)), palette = 'seared')[0]
        assert dendro.to_png(72)[:4] == b'\x89PNG'
        with pytest.raises(ValueError):
            vc.Palette('x', pal.a, pal.b, '#000000', '#111111', '#222222', bar = 'seared')
    finally:
        del vc.palettes['seared']


def _corners(op):
    """A path op's points where its outline turns or ends, and whether any of it is curved."""
    return (np.array([step[-2:] for step in op['path'] if step[0] in 'mlc'], dtype = float),
            any(step[0] == 'c' for step in op['path']))


def test_a_lip_stands_every_mark_on_a_slab_of_its_darker_shade():
    pal = vc.get_palette('relief')
    fig, axes = vc.subplots(palette = 'relief')
    axes.bar(['a'], [1.0], color = 'a1')
    under, bar = [op for op in fig.display_list() if op['kind'] == 'path' and op.get('mark')]
    assert np.allclose(under['fill_rgb'], pal.color('a0')) and np.allclose(bar['fill_rgb'], pal.color('a1'))
    (slab, _), (shape, _) = _corners(under), _corners(bar)
    # To the right of the bar and short of its top by the lip, and never below its base, which stands on the axis
    assert np.isclose(slab[:, 0].max(), shape[:, 0].max() + pal.lip)
    assert np.isclose(slab[:, 1].max(), shape[:, 1].max() - pal.lip) and np.isclose(slab[:, 1].min(), shape[:, 1].min())
    # The darkest shade has none darker, so its slab is its own color darkened
    fig, axes = vc.subplots(palette = 'relief')
    axes.bar(['a'], [1.0], color = 'a0')
    under = [op for op in fig.display_list() if op['kind'] == 'path' and op.get('mark')][0]
    assert max(under['fill_rgb']) < min(pal.color('a0'))
    fig, axes = vc.subplots(palette = 'relief')
    axes.scatter([1.0], [1.0], s = 900, color = 'b1')
    axes.plot([0, 2], [0.5, 0.5], color = 'a1', lw = 8.0)
    axes.set_xlim(0, 2)
    axes.set_ylim(0, 2)
    fig.layout()
    rgba, (px, py), (lx, ly) = fig.to_rgba(200), axes.page(1.0, 1.0), axes.page(1.0, 0.5)
    seen = lambda x, y: rgba[rgba.shape[0] - 1 - int(y * 200 / 72), int(x * 200 / 72), :3].astype(int)
    # A point of 900 points squared, scaled by the palette, with its slab showing just past it, down and to the right
    off = (math.sqrt(900 * pal.point_scale) / 2 + 0.8) * math.sqrt(0.5)
    assert np.abs(seen(px, py) - np.array(pal.color('b1')) * 255).max() <= 2
    assert np.abs(seen(px + off, py - off) - np.array(pal.color('b0')) * 255).max() <= 2
    assert np.abs(seen(px - off, py + off) - 255).max() <= 2
    assert np.abs(seen(lx, ly) - np.array(pal.color('a1')) * 255).max() <= 2
    assert np.abs(seen(lx, ly - 4.7) - np.array(pal.color('a0')) * 255).max() <= 2
    assert np.abs(seen(lx, ly + 4.7) - 255).max() <= 2
    # Without a lip nothing lies under a mark
    fig, axes = vc.subplots(palette = dataclasses.replace(pal, name = 'level', lip = 0.0))
    axes.bar(['a'], [1.0], color = 'a1')
    assert len([op for op in fig.display_list() if op['kind'] == 'path' and op.get('mark')]) == 1


def test_fire_heats_bars_on_the_plots_scale_and_bar_round_softens_their_value_end():
    pal = vc.get_palette('ember')
    fig, axes = vc.subplots(palette = 'ember')
    axes.bar(['a', 'b'], [1.0, 2.0], color = 'a1')
    low, high = [op for op in fig.display_list() if op['kind'] == 'path' and op.get('mark')]
    (short, curved), (tall, _) = _corners(low), _corners(high)
    # One scale for both bars, from their base to the far side of the plot, from the lighter shade to the darker
    assert low['fill_grad'][1][1] == high['fill_grad'][1][1] and low['fill_grad'][1][3] == high['fill_grad'][1][3]
    assert low['fill_grad'][1][3] > tall[:, 1].max() > short[:, 1].max()
    assert [stop[1][:3] for stop in low['fill_grad'][2]] == [pal.color(shade) for shade in ('a2', 'a1', 'a0')]
    # Soft corners at the value, square ones at the base: the outline is as wide as the bar only below its top
    assert curved and np.isclose(np.ptp(short[short[:, 1] == short[:, 1].min(), 0]), np.ptp(short[:, 0]))
    assert np.isclose(np.ptp(short[short[:, 1] == short[:, 1].max(), 0]), np.ptp(short[:, 0]) - 2 * pal.bar_round)
    # A bar that runs down has them at its lower end
    fig, axes = vc.subplots(palette = 'ember')
    axes.bar(['a'], [-1.0], color = 'a1')
    down, _ = _corners([op for op in fig.display_list() if op['kind'] == 'path' and op.get('mark')][0])
    assert np.isclose(np.ptp(down[down[:, 1] == down[:, 1].min(), 0]), np.ptp(down[:, 0]) - 2 * pal.bar_round)
    # A stack's pieces are flat, with every corner soft, and a box, whose two ends are both data, stays square
    fig, axes = vc.subplots(palette = 'ember')
    axes.stacked_bar(['a', 'b'], [[1.0, 2.0], [2.0, 1.0]], labels = ['x', 'y'])
    pieces = [op for op in fig.display_list() if op['kind'] == 'path' and op.get('mark')]
    assert len(pieces) == 4 and all(op.get('fill_grad') is None and _corners(op)[1] for op in pieces)
    fig, axes = vc.subplots(palette = 'ember')
    axes.boxplot([np.arange(20.0)], points = False, fliers = False)
    boxes = [op for op in fig.display_list() if op['kind'] == 'path' and op['fill'] and op.get('mark')]
    assert boxes and not any(_corners(op)[1] for op in boxes)
    # The corners are a setting of their own, for any palette's bars
    fig, axes = vc.subplots(palette = dataclasses.replace(vc.get_palette('aura'), name = 'soft', bar_round = 4.0))
    axes.barh(['a'], [1.0])
    across, curved = _corners([op for op in fig.display_list() if op['kind'] == 'path' and op.get('mark')][0])
    assert curved and np.isclose(np.ptp(across[across[:, 0] == across[:, 0].max(), 1]), np.ptp(across[:, 1]) - 8.0)
    fig, axes = vc.subplots(palette = 'aura')
    axes.barh(['a'], [1.0])
    assert not _corners([op for op in fig.display_list() if op['kind'] == 'path' and op.get('mark')][0])[1]


@pytest.mark.parametrize('palette', ['relief', 'ember', 'relief-dark', 'ember-dark', 'lifted', 'kiln'])
def test_every_plot_draws_with_a_lip_and_with_soft_corners_in_every_format(tmp_path, palette):
    # A lip and soft corners with every other effect too: spheres, glow, gradients, shadows, needles, rounded cells
    own = {'lifted': dataclasses.replace(vc.get_palette('lumen'), name = 'lifted', lip = 2.0, bar_round = 3.0),
           'kiln': dataclasses.replace(vc.get_palette('couture'), name = 'kiln', lip = 1.5, bar_round = 3.0,
                                       heat_round = 0.2, bar = 'fire', point = 'cut')}
    rng = np.random.default_rng(3)
    fig, axes = vc.subplots(2, 4, palette = own.get(palette, palette))
    axes[0, 0].bar(['a', 'b'], [1.0, -2.0])
    axes[0, 1].barh(['a', 'b'], [1.0, 2.0])
    axes[0, 2].boxplot([rng.normal(size = 20), rng.normal(size = 20)], points = True)
    axes[0, 3].violinplot([rng.normal(size = 20), rng.normal(size = 20)])
    axes[1, 0].stacked_bar(['a', 'b'], [[1.0, 2.0], [2.0, 1.0]], labels = ['x', 'y'])
    axes[1, 1].ridgeline(np.linspace(0, 1, 30), [np.sin(np.linspace(0, 3, 30))] * 3)
    axes[1, 2].stem([1.0, 2.0, 3.0], [1.0, -2.0, 0.5])
    axes[1, 2].plot([1.0, 2.0, 3.0], [0.5, 1.0, 0.2], dash = 'dashed', label = 'line')
    axes[1, 3].scatter(rng.normal(size = 80), rng.normal(size = 80), hue = rng.integers(0, 2, 80))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        for suffix in ('png', 'pdf', 'svg', 'pptx', 'eps'):
            fig.save(tmp_path / f'plots.{suffix}')
            assert (tmp_path / f'plots.{suffix}').stat().st_size > 1000
        assert fig.to_svg(interactive = True) and fig.to_svg(themes = True)
        assert vc.open(tmp_path / 'plots.pdf').to_png(72) == fig.to_png(72)
        heat = vc.clustermap(rng.normal(size = (6, 5)), palette = own.get(palette, palette))[0]
        assert heat.to_png(72)[:4] == b'\x89PNG'


@pytest.fixture
def qt():
    # Never a window: offscreen, and no widget is shown
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    pytest.importorskip('PySide6.QtWidgets')
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield vc.qt
    app.processEvents()


def test_importing_viscose_does_not_load_qt():
    code = ("import sys, viscose; assert not any(m.startswith('PySide6') for m in sys.modules); "
            "assert 'viscose.qt' not in sys.modules")
    subprocess.run([sys.executable, '-c', code], check = True)
    # decks and animations, with the xml and urllib modules behind them, load when first asked for
    code = ("import sys, viscose; assert not {'viscose.drawingml', 'viscose.motion', 'viscose.revision', "
            "'viscose.pictures', 'viscose.journal', 'viscose.mpl', 'matplotlib', 'xml.sax'} & set(sys.modules); "
            "assert {'deck', 'animate', 'compare', 'from_matplotlib', 'Picture', 'source_data'} <= set(dir(viscose)); "
            "assert callable(viscose.deck) and callable(viscose.animate) and 'viscose.motion' in sys.modules; "
            "assert isinstance(viscose.__version__, str)")
    subprocess.run([sys.executable, '-c', code], check = True)
    # Without Qt, vc.qt says how to install it
    code = "import sys, viscose; sys.modules['PySide6'] = None; viscose.qt"
    run = subprocess.run([sys.executable, '-c', code], capture_output = True, text = True)
    assert run.returncode and 'ImportError: viscose.qt needs PySide6' in run.stderr and 'viscose[qt]' in run.stderr


def test_a_canvas_drafts_while_redraws_come_and_settles_after(qt):
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.scatter([0.0, 1.0], [0.0, 1.0])
    ax.annotate('abc', (0.0, 0.0), glyph = _beads, spread = True)
    canvas = qt.Canvas(fig)
    canvas.draw_idle()
    # Only the canvas's own layout and painting draft, so a file saved meanwhile is placed in full
    assert canvas.drafting and canvas.settle.isActive() and not fig._draft
    canvas.settled()
    assert not canvas.drafting and not fig._draft
    # A zoom that leaves a drawing's point outside the limits draws the others, moved with their points while it drafts
    # and placed in full after, where looking for that drawing's place had recursed without end
    ax.annotate('de', (1.0, 1.0), glyph = _beads, spread = True)
    canvas.settled()
    qt.paint_page(fig, 72, False)
    kept = next(a for a in ax.artists if a.get('s') == 'de')
    before, at = ax._place_glyphs()[id(kept)], ax.page(1.0, 1.0)
    ax.set_xlim(0.5, 1.5)
    canvas.draw_idle()
    fig._draft = True
    try:
        drafted = ax._place_glyphs()
        qt.paint_page(fig, 72, False)
    finally:
        fig._draft = False
    shift = np.subtract(ax.page(1.0, 1.0), at)
    assert list(drafted) == [id(kept)] and np.allclose(drafted[id(kept)][:2], np.add(before[:2], shift))
    canvas.settled()
    assert list(ax._place_glyphs()) == [id(kept)] and qt.paint_page(fig, 72, False).width() > 0


def test_qt_paints_what_the_rasterizer_draws(qt):
    from PySide6.QtGui import QColor
    fig, axes = vc.subplots(palette = _seared())
    axes.bar([0, 1], [1.0, 3.0], color = 'a1')
    axes.plot([0, 1], [3.5, 3.5], color = 'b1', lw = 6.0)
    axes.set_ylim(0, 4)
    fig.layout()
    image = qt.paint_page(fig, 200, False)
    rgba = fig.to_rgba(200)
    assert (image.height(), image.width()) == rgba.shape[:2]
    # The middles of the bars at several heights, of the line, and of the empty plot
    for x, y in ((0, 0.5), (1, 0.5), (1, 2.9), (0.5, 3.5), (0.5, 2.0)):
        px, py = axes.page(x, y)
        col, row = int(px * 200 / 72), rgba.shape[0] - 1 - int(py * 200 / 72)
        color = QColor(image.pixel(col, row))
        assert np.abs(np.array([color.red(), color.green(), color.blue()]) - rgba[row, col, :3].astype(int)).max() <= 3


def test_qt_paints_every_kind_of_mark_as_the_rasterizer_does(qt):
    from PySide6.QtGui import QImage
    # Lines, dashes, sticks, bands, transparent points with edges, markers, text with subscripts, a gradient color bar,
    # a legend, and an image with alpha
    figure = vc.Figure(6, 4, _seared())
    ax = figure.add_axes([0.12, 0.15, 0.68, 0.75])
    rng = np.random.default_rng(0)
    ax.plot([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 2.0, 4.0], color = 'a1', lw = 1.5, label = 'line')
    ax.plot([0.0, 3.0], [0.5, 0.5], color = 'b1', dash = (3.0, 1.3), label = 'dashed')
    ax.vlines([0.5, 1.5, 2.5], 0.0, [1.0, 2.0, 3.0], color = ['a0', 'a2', 'b1'], lw = 1.2)
    ax.axvspan(1.0, 1.4, color = 'a2')
    ax.scatter(rng.uniform(0, 3, 40), rng.uniform(0, 4, 40), s = rng.uniform(10, 80, 40), c = rng.uniform(0, 1, 40),
               edge = ('white', 0.5), alpha = 0.9)
    ax.scatter([0.3, 0.6], [3.5, 3.5], s = 40, color = 'b1', marker = 'v', edge = ('white', 0.6))
    ax.annotate('^{1,3}A_{2α}', (2.0, 1.0), size = 9, rotation = 90.0, halo = 0.0)
    ax.text(0.5, 1.02, 'A title', size = 11, ha = 'center', va = 'baseline', axes_fraction = True)
    square = np.zeros((20, 20, 4), np.uint8)
    square[..., 2], square[5:15, 5:15, 3] = 200, 255
    ax.image(square, 2.5, 1.1, 20 * 72 / 200, 20 * 72 / 200, y_fraction = True)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 4)
    ax.set_xlabel('m/z')
    ax.legend('upper right')
    ax.colorbar('Scale')
    painted = qt.paint_page(figure, 200).convertToFormat(QImage.Format_RGBA8888)
    rows = np.frombuffer(painted.constBits(), np.uint8).reshape(painted.height(), painted.bytesPerLine())
    pixels = rows[:, :4 * painted.width()].reshape(painted.height(), painted.width(), 4)[..., :3].astype(float)
    raster = figure.to_rgba(200)[..., :3].astype(float)
    assert pixels.shape == raster.shape
    # Nearly the same everywhere, once a pixel of antialiasing is forgiven: a shifted, mirrored, or missing mark would
    # stand out. This palette's darkest shade makes its edges the costliest, about 46 levels at most
    assert np.abs(pixels - raster).mean() < 1.5
    blurred = lambda image: sum(np.roll(np.roll(image, dx, 0), dy, 1) for dx in (-2, -1, 0, 1, 2)
                                for dy in (-2, -1, 0, 1, 2)) / 25
    assert np.abs(blurred(pixels) - blurred(raster)).max() < 50


def test_qt_paints_a_dark_page_in_its_own_color(qt):
    from PySide6.QtGui import QColor
    pal = _seared().dark()
    fig, axes = vc.subplots(palette = pal)
    axes.plot([0, 1], [0, 1])
    assert QColor(qt.paint_page(fig, 72).pixel(2, 2)).name().upper() == pal.css('paper')


def test_a_target_gives_the_nearest_point_first(qt):
    fig, axes = vc.subplots()
    axes.scatter([1.0, 1.1, 5.0], [1.0, 1.0, 1.0])
    axes.set_xlim(0, 6)
    axes.set_ylim(0, 2)
    fig.layout()
    x, y = axes.page(1.08, 1.0)
    found, details = qt.Target(axes, [1.0, 1.1, 5.0], [1.0, 1.0, 1.0], radius = 60.0).contains(qt.ChartEvent(x, y))
    assert found and details['ind'] == [1, 0]
    assert not qt.Target(axes, [5.0], [1.0]).contains(qt.ChartEvent(x, y))[0]
    # A stick answers along its length, from zero up to its point
    x, y = axes.page(5.0, 0.5)
    assert qt.Target(axes, [5.0], [1.0], stick = True).contains(qt.ChartEvent(x, y))[0]
    assert not qt.Target(axes, [5.0], [1.0]).contains(qt.ChartEvent(x, y))[0]


def test_the_figure_editor_selects_drags_types_removes_and_undoes(qt):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QCheckBox
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.scatter([1.0, 2.0, 3.0], [1.0, 4.0, 2.0])
    ax.annotate('peak', (2.0, 4.0), offset = (6, 0), ha = 'left')
    ax.set_xlabel('Day')
    calls = list(fig._calls)
    editor = qt.FigureEditor(fig)
    # Laid out off screen, so that no window opens
    editor.setAttribute(Qt.WA_DontShowOnScreen)
    editor.resize(900, 600)
    editor.show()
    sheet = editor.sheet
    def at(kind):
        return sheet.box(next(e for e in editor.figure.elements() if e.kind == kind)).center().toPoint()
    QTest.mouseClick(sheet, Qt.LeftButton, pos = at('note'))
    assert editor.selection.kind == 'note' and editor.form.rowCount() == 6
    start = at('note')
    QTest.mousePress(sheet, Qt.LeftButton, pos = start)
    for k in range(1, 6):
        QTest.mouseMove(sheet, start + QPoint(8 * k, 4 * k))
    QTest.mouseRelease(sheet, Qt.LeftButton, pos = start + QPoint(40, 20))
    assert editor.at == 1 and editor.figure._calls[1][3]['pin'] and editor.selection.kind == 'note'
    QTest.mouseDClick(sheet, Qt.LeftButton, pos = at('xname'))
    sheet.typing.setText('Time')
    QTest.keyClick(sheet.typing, Qt.Key_Return)
    assert editor.figure.axes[0].xlabel == 'Time' and editor.at == 2
    editor.step(-1)
    assert editor.figure.axes[0].xlabel == 'Day'
    editor.step(1)
    editor.select(next(e for e in editor.figure.elements() if e.kind == 'note'))
    QTest.keyClick(sheet, Qt.Key_Right, Qt.ShiftModifier)
    assert editor.figure._calls[1][3]['offset'][0] == pytest.approx(editor.history[2]._calls[1][3]['offset'][0] + 10)
    QTest.keyClick(sheet, Qt.Key_Delete)
    assert editor.at == 4 and not any(c[1] == 'annotate' for c in editor.figure._calls)
    editor.select(None)
    editor.change('palette', 'poster')
    assert editor.figure.pal.name == 'poster' and not editor.redo_action.isEnabled()
    # The page as the files draw it arrives from its worker; the figure given stays as it was
    sheet.pool.waitForDone()
    QApplication.processEvents()
    assert sheet.image.width() == round(sheet.scale()[0] * editor.figure.width * sheet.devicePixelRatioF())
    assert fig._calls == calls
    exec(editor.figure.to_code(), ns := {})
    assert ns['fig'].to_png(72.0) == editor.figure.to_png(72.0)
    editor.close()
    # A tick label is chosen on its own, keeps the choice when it is typed over, and is highlighted by a check; the
    # axis lines are two checks, and the axes' highlight a list typed in
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.bar(['A', 'B', 'C'], [3.0, 5.0, 2.0])
    editor = qt.FigureEditor(fig)
    editor.setAttribute(Qt.WA_DontShowOnScreen)
    editor.resize(900, 600)
    editor.show()
    sheet = editor.sheet
    def field(caption):
        form, role = editor.form, editor.form.ItemRole
        return next(form.itemAt(i, role.FieldRole).widget() for i in range(form.rowCount())
                    if form.itemAt(i, role.LabelRole) and form.itemAt(i, role.LabelRole).widget().text() == caption)
    tick = next(e for e in editor.figure.elements() if e.kind == 'xtick' and e.key == 'B')
    tick = sheet.box(tick).center().toPoint()
    QTest.mouseClick(sheet, Qt.LeftButton, pos = tick)
    assert editor.selection[:4] == ('xtick', 0, None, 'B')
    QTest.mouseDClick(sheet, Qt.LeftButton, pos = tick)
    sheet.typing.setText('Beta')
    QTest.keyClick(sheet.typing, Qt.Key_Return)
    assert editor.selection.key == 'Beta' and editor.selection.part == ('B', )
    field('Highlighted').click()
    assert editor.figure.axes[0]._focus == {'B'}
    editor.select(next(e for e in editor.figure.elements() if e.kind == 'axes'))
    was = editor.figure.axes[0]._spines()
    next(b for b in field('Axis lines').findChildren(QCheckBox) if b.text() == 'left').click()
    assert set(editor.figure.axes[0]._spines()) == set(was) ^ {'left'}
    field('Highlight').setText('A; B')
    field('Highlight').editingFinished.emit()
    assert editor.figure.axes[0]._focus == {'A', 'B'}
    exec(editor.figure.to_code(), ns := {})
    assert ns['fig'].to_png(72.0) == editor.figure.to_png(72.0)
    editor.close()


def test_a_combo_box_list_drops_down_within_the_screen_with_every_item_in_reach(qt):
    from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionComboBox
    app = QApplication.instance()
    previous = app.style().name()
    app.setStyle('Fusion')
    builder = qt.FigureBuilder()
    box = builder.medium
    assert box.count() > box.maxVisibleItems()
    option = QStyleOptionComboBox()
    box.initStyleOption(option)
    assert box.style().styleHint(QStyle.SH_ComboBox_Popup, option, box) == 0
    # Fusion's popup put the list over the whole screen with the last item on the box, the first ones above its top
    box.setCurrentIndex(box.count() - 1)
    box.showPopup()
    screen, shown = box.screen().availableGeometry(), box.view().window().geometry()
    bar = box.view().verticalScrollBar()
    assert screen.contains(shown) and shown.height() < screen.height() / 2
    assert bar.maximum() > 0 and bar.value() == bar.maximum()
    bar.setValue(0)
    first = box.view().visualRect(box.model().index(0, 0))
    assert box.view().viewport().rect().contains(first)
    box.hidePopup()
    app.setStyle(previous)


def test_the_figure_builder_composes_the_ticked_figures_for_where_they_are_seen(qt, tmp_path, monkeypatch):
    import time
    from PySide6.QtWidgets import QDialog, QFileDialog
    def made(kind, title):
        fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
        if kind == 'points':
            ax.scatter([1, 2, 3, 4], [2, 4, 1, 3], hue = ['a', 'a', 'b', 'b'], names = ['p', 'q', 'r', 's'])
        else:
            ax.bar(['x', 'y', 'z'], [3.0, 1.0, 2.0])
        ax.set_title(title)
        return fig
    first, second, third = made('points', 'Points'), made('bars', 'Bars'), made('bars', 'More bars')
    # A file viscose saved is offered as it is, and opens once ticked
    second.save(str(tmp_path / 'second.png'))
    builder = qt.FigureBuilder({'first': first, 'second': str(tmp_path / 'second.png'), 'third': third})
    shown = []
    builder.built.connect(shown.append)
    builder.build()
    assert builder.figure is None and not builder.save_button.isEnabled()
    # The ticked figures in the list's order, rows of two, and one marked whole row on a row of its own across both
    builder.tick(['first', 'second', 'third'], whole = ['third'])
    builder.build()
    mosaic = builder.mosaic()
    assert [len(r) for r in mosaic] == [2, 2] and mosaic[0][0] is first and mosaic[1][0] is mosaic[1][1] is third
    opened = mosaic[0][1]
    assert builder.figure.to_pdf() == vc.compose([[first, opened], [third, third]]).to_pdf()
    assert shown[-1] is builder.figure
    # Rows of other lengths span the page alike, over as many columns as every row divides
    builder.tick(['first', 'second', 'third'])
    builder.columns.setValue(2)
    assert [len(r) for r in builder.mosaic()] == [2, 2] and builder.mosaic()[1] == [third, third]
    builder.columns.setValue(3)
    assert builder.mosaic() == [[first, opened, third]]
    # Up and Down change the order panels read in
    builder.panels.setCurrentItem(builder.panels.topLevelItem(2))
    builder.move(-1)
    assert builder.mosaic() == [[first, third, opened]]
    # For a journal's column, in another palette, without letters, with a title
    builder.medium.setCurrentIndex(builder.medium.findData('nature-2'))
    builder.colors.setCurrentIndex(builder.colors.findData('poster'))
    builder.letters.setChecked(False)
    builder.title.setText('Three panels')
    builder.build()
    f = builder.figure
    assert f._medium.name == 'nature-2' and f._title == 'Three panels'
    assert f.width * f._zoom == pytest.approx(183 / 25.4 * 72)
    assert f.to_pdf() == vc.compose([[first, third, opened]], palette = 'poster', letters = False,
                                    title = 'Three panels', medium = 'nature-2').to_pdf()
    # New figures join unticked at the end, and those still offered keep their place and tick
    builder.set_figures({'second': str(tmp_path / 'second.png'), 'first': first, 'third': third,
                         'fourth': made('bars', '4')})
    items = [builder.panels.topLevelItem(i) for i in range(builder.panels.topLevelItemCount())]
    assert [item.text(0) for item in items] == ['first', 'third', 'second', 'fourth']
    assert items[3].checkState(0) == qt.Qt.Unchecked
    builder.build()
    assert builder.mosaic() == [[first, third, opened]]
    # Saved in any format, through the dialog's file types too
    assert builder.save(str(tmp_path / 'built.pdf')) == str(tmp_path / 'built.pdf')
    assert vc.open(str(tmp_path / 'built.pdf'))._title == 'Three panels'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName',
                        lambda *args: (str(tmp_path / 'hover'), 'SVG with hover text (*.svg)'))
    builder.save()
    assert 'data-h' in (tmp_path / 'hover.svg').read_text(encoding = 'utf-8')
    # Edited in the figure editor, which a rebuild then starts again from the panels
    monkeypatch.setattr(qt, 'edit',
                        lambda figure, parent, done: figure.edit(figure.find(1, figure.height - 1), title = 'Edited'))
    builder.edit_figure()
    assert builder.figure._title == 'Edited' and shown[-1] is builder.figure
    builder.build()
    assert builder.figure._title == 'Three panels'
    # A chart view shows a finished figure on the page it holds, saves it as it is, edits it in place, and names what
    # the mouse is over
    view = qt.ChartView()
    view.resize(600, 400)
    view.grab()
    shown = view.show_figure(first)
    assert view.figure is shown and shown._held and view.finished is first
    view.save(str(tmp_path / 'first.pdf'))
    assert vc.open(str(tmp_path / 'first.pdf')).to_pdf() == first.to_pdf()
    edits = []
    view.edited.connect(edits.append)
    assert view.edit_figure()._title == 'Edited' and view.finished is edits[-1] and view.figure._title == 'Edited'
    tips = []
    monkeypatch.setattr(qt.QToolTip, 'showText', lambda position, text, widget: tips.append(text))
    view.grab()
    ax = view.figure.axes[0]
    a = next(a for a in ax.artists if a['kind'] == 'points')
    view.name_under(qt.ChartEvent(*map(float, ax.page(a['x'][0], a['y'][0]))))
    assert tips == [a['names'][0]]
    # The page shows as it saves, laid out and drawn on a worker thread while the window goes on
    builder.resize(900, 600)
    builder.show()
    end = time.time() + 60
    while builder.sheet.image is None and time.time() < end:
        qt.QApplication.processEvents()
        time.sleep(0.02)
    assert builder.sheet.image is not None and not builder.sheet.image.isNull()
    builder.hide()
    # A dialog of its own gives the figure built, or None when closed
    class Closed(QDialog):
        def exec(self):
            return QDialog.Rejected
    monkeypatch.setattr(qt, 'QDialog', Closed)
    assert qt.build({'first': first}) is None


def test_a_chart_saves_and_edits_in_every_format_from_its_view(qt, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMenu, QMessageBox
    # A failure says so in a message box, which offscreen would wait for a click forever
    failures = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda parent, title, message: failures.append(message))
    view = qt.ChartView(2.5, 'poster')
    view.resize(500, 250)
    view.grab()
    ax = view.new_figure().add_subplot()
    ax.bar(['a long first category', 'b', 'c'], [3.0, 1.0, 2.0])
    ax.set_title('Counts per category, with a title long enough to wrap in a window')
    # A file draws the chart as drawing it on a page of its size does, which no window holds, light while dark mode is
    # on for the window
    fresh = vc.Figure(view.figure.width / 72, view.figure.height / 72, 'poster')
    fresh_ax = fresh.add_subplot()
    fresh_ax.bar(['a long first category', 'b', 'c'], [3.0, 1.0, 2.0])
    fresh_ax.set_title('Counts per category, with a title long enough to wrap in a window')
    assert view.figure._held and not view.for_file()._held
    assert view.for_file().to_png(dpi = 72) == fresh.to_png(dpi = 72)
    previous = vc.dark_mode(True)
    try:
        assert not view.for_file().pal.is_dark
    finally:
        vc.dark_mode(*previous)
    # A window turning dark draws the chart shown again in the dark palette, on the page the view holds
    shown = view.figure
    view.set_palette('poster-dark')
    assert view.figure is not shown and view.figure.pal.is_dark and view.figure._held and view.palette == 'poster-dark'
    assert (view.figure.width, view.figure.height) == (shown.width, shown.height)
    assert view.for_file().to_png(dpi = 72) == fresh.to_png(dpi = 72)
    view.set_palette('poster')
    night = qt.ChartView(2.5, 'poster-dark')
    night.new_figure().add_subplot().bar(['a long first category', 'b', 'c'], [3.0, 1.0, 2.0])
    assert night.figure.pal.is_dark and night.for_file().pal.name == 'poster'
    # The dialog offers every format, opens on the type of the path it starts at, adds a type's suffix to a name typed
    # without one, and gives hover text for that SVG
    asked = []
    def answer(name, kind):
        def dialog(parent, title, path, types, first):
            asked.append((path, types, first))
            return name, kind
        return dialog
    for kind, how in qt.SAVE_FORMATS:
        suffix = kind[kind.rfind('*') + 1:-1]
        monkeypatch.setattr(QFileDialog, 'getSaveFileName', answer(str(tmp_path / ('chart ' + kind[:3])), kind))
        view.file = lambda: str(tmp_path / 'chart.svg')
        path = view.save()
        assert path == str(tmp_path / ('chart ' + kind[:3])) + suffix and Path(path).stat().st_size > 0
        assert asked[-1][2] == 'SVG (*.svg)' and asked[-1][1].count(';;') == 6
        assert ('data-h' in Path(path).read_text(encoding = 'utf-8')) == bool(how) if suffix == '.svg' else True
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', answer(str(tmp_path / 'typed.png'), 'PDF (*.pdf)'))
    assert qt.save_dialog(None, 'Save', 'x.pdf') == (str(tmp_path / 'typed.png'), {})
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', answer('', ''))
    assert qt.save_dialog(None, 'Save', 'x.pdf') == (None, None) and view.save() is None
    # Edit chart… saves what the editor gives back, and nothing when it is closed; export stands in for the window's
    edited = []
    monkeypatch.setattr(qt, 'edit', lambda figure, parent, done: edited.append(figure) or figure.edit(title = 'Edited'))
    target = tmp_path / 'edited.pdf'
    assert view.save(str(target), editing = True) == str(target) and vc.open(target)._title == 'Edited'
    monkeypatch.setattr(qt, 'edit', lambda figure, parent, done: None)
    assert view.save(str(tmp_path / 'closed.pdf'), editing = True) is None and not (tmp_path / 'closed.pdf').exists()
    view.export = lambda: fresh
    fresh.save(tmp_path / 'fresh.png')
    assert view.save(str(tmp_path / 'export.png')) and (tmp_path / 'export.png').read_bytes() == (
        tmp_path / 'fresh.png').read_bytes()
    # Its right click offers both, and nothing on a view that only says something
    shown = []
    class Menu(QMenu):
        def exec(self, at):
            shown.append([a.text() for a in self.actions()])
    monkeypatch.setattr(qt, 'QMenu', Menu)
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QContextMenuEvent
    # A right click opens the menu and picks nothing
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    pressed = []
    view.canvas.pressed.connect(pressed.append)
    QTest.mouseClick(view.canvas, Qt.RightButton, pos = QPoint(100, 100))
    QTest.mouseClick(view.canvas, Qt.LeftButton, pos = QPoint(100, 100))
    assert [e.button for e in pressed] == [1]
    click = QContextMenuEvent(QContextMenuEvent.Mouse, QPoint(5, 5), QPoint(5, 5))
    view.contextMenuEvent(click)
    assert shown == [['Save chart…', 'Edit chart…']]
    empty = qt.ChartView()
    empty.new_figure().add_axes([0.0, 0.0, 1.0, 1.0]).off().text(0.5, 0.5, 'Nothing chosen', axes_fraction = True)
    empty.contextMenuEvent(click)
    assert len(shown) == 1 and not failures


def test_a_canvas_answers_the_mouse_and_its_toolbar_keeps_views(qt):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    view = qt.ChartView(palette = 'poster')
    fig, axes = vc.subplots(palette = 'poster')
    axes.plot([0, 10], [0, 10])
    canvas = qt.Canvas(fig)
    canvas.resize(600, 400)
    canvas.grab()
    fig.layout()
    pressed, spans = [], []
    canvas.pressed.connect(pressed.append)
    x, y = canvas.to_widget(*axes.page(5.0, 5.0))
    QTest.mouseClick(canvas, Qt.LeftButton, pos = QPoint(round(x), round(y)))
    assert len(pressed) == 1 and pressed[0].button == 1
    assert np.allclose(axes.data(pressed[0].x, pressed[0].y), (5.0, 5.0), atol = 0.1)
    # With a span, a drag across the axes gives its range in data coordinates instead of a press
    canvas.span = lambda lo, hi: spans.append((lo, hi))
    x2, _ = canvas.to_widget(*axes.page(8.0, 5.0))
    QTest.mousePress(canvas, Qt.LeftButton, pos = QPoint(round(x), round(y)))
    QTest.mouseMove(canvas, QPoint(round(x2), round(y)))
    QTest.mouseRelease(canvas, Qt.LeftButton, pos = QPoint(round(x2), round(y)))
    assert len(pressed) == 1 and np.allclose(spans[0], (5.0, 8.0), atol = 0.1)
    # and a click there without a drag still picks, on release
    QTest.mouseClick(canvas, Qt.LeftButton, pos = QPoint(round(x2), round(y)))
    assert len(spans) == 1 and len(pressed) == 2
    assert np.allclose(axes.data(pressed[1].x, pressed[1].y), (8.0, 5.0), atol = 0.1)
    bar = qt.Toolbar(canvas)
    home = axes.get_xlim()
    bar.zoom.setChecked(True)
    assert bar.mode == 'zoom'
    bar.begin()
    axes.set_xlim(2, 4)
    bar.push_current()
    bar.move_by(-1)
    assert axes.get_xlim() == home
    bar.move_by(1)
    assert axes.get_xlim() == (2, 4)
    bar.home()
    assert axes.get_xlim() == home
    bar.pan.setChecked(True)
    assert bar.mode == 'pan' and not bar.zoom.isChecked()
    # The arrows take the palette's button text color, also after a switch to a dark theme (the style's are black)
    from PySide6.QtGui import QPalette, QColor
    palette = bar.palette()
    palette.setColor(QPalette.ButtonText, QColor('#ebdff8'))
    bar.setPalette(palette)
    image = bar.arrows[0][1].icon().pixmap(16, 16).toImage()
    inked = [image.pixelColor(x, y) for x in range(image.width()) for y in range(image.height())
             if image.pixelColor(x, y).alpha() > 200]
    assert inked and all(c.lightnessF() > 0.85 for c in inked)
    # and are drawn again on a screen of another pixel ratio
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication
    tinted, bar.tint = [], lambda: tinted.append(1)
    QApplication.sendEvent(bar, QEvent(QEvent.DevicePixelRatioChange))
    assert tinted
    del bar.tint
    # A chart view's new figures keep its palette
    assert view.figure.pal.name == 'poster' and view.new_figure().pal.name == 'poster'
    assert view.canvas.figure is view.figure


def test_ticks_and_number_format():
    assert nice_ticks(0, 14.2) == [0, 2, 4, 6, 8, 10, 12, 14]
    assert nice_ticks(0, 1.08) == [0, .2, .4, .6, .8, 1.0]
    assert nice_ticks(0, 100) == [0, 20, 40, 60, 80, 100]
    assert nice_ticks(5, 5) == [5]
    assert fmt(0.0) == '0' and fmt(2.5) == '2.5' and fmt(1e6) == '10^{6}' and fmt(2e-5) == '2×10^{-5}'


def test_log_axes_and_categories():
    fig, ax = vc.subplots(palette = 'lumen')
    ax.set_yscale('log')
    ax.set_xscale('log')
    ax.scatter([1, 10, 100], [1, 100, 10000], s = 10)
    ax._limits()
    assert ax.yticks == [1.0, 10.0, 100.0, 1000.0, 10000.0] and fig.to_png(72)[:4] == b'\x89PNG'
    fig, ax = vc.subplots()
    ax.bar(['b', 'a', 'b'], [1, 2, 3])
    ax._limits()
    assert ax.xlabels == ['b', 'a'] and ax.xticks == [0, 1]


def test_nans_are_skipped():
    fig, ax = vc.subplots(palette = 'aura')
    ax.plot([0, 1, np.nan, 3], [1, 2, 3, 4])
    ax.scatter([0, np.nan], [1, 2])
    h = np.array([[1.0, np.nan], [2.0, 3.0]])
    fig2, ax2 = vc.subplots(palette = 'poster')
    ax2.heatmap(h, cmap = 'sequential')
    assert fig.to_png(72)[:4] == b'\x89PNG' and fig2.to_png(72)[:4] == b'\x89PNG'


def test_vlines_span_and_image_land_where_the_data_says():
    fig = vc.Figure(4, 3, 'poster')
    ax = fig.add_axes([0.2, 0.2, 0.7, 0.7])
    ax.vlines([1.0, 3.0], 0.0, [2.0, 4.0], color = ['#FF0000', '#0000FF'], lw = 2.0)
    ax.axvspan(1.5, 2.5, color = '#00FF00', alpha = 1.0)
    # A black square of 20 points, one row of it white, so that its orientation shows
    square = np.zeros((10, 10, 4), np.uint8)
    square[..., 3] = 255
    square[0] = 255
    ax.image(square, 3.5, 2.0, 20.0, 20.0)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    fig.layout()
    px = fig.to_rgba(72.0)
    assert px.shape == (216, 288, 4) and (px[..., 3] == 255).all()
    at = lambda x, y: tuple(px[int(216 - ax.page(x, y)[1]), int(ax.page(x, y)[0]), :3])
    assert at(1.0, 1.0)[0] > 200 and at(1.0, 1.0)[2] < 50 and at(3.0, 3.0)[2] > 200 and at(1.0, 3.0) == (255, 255, 255)
    assert at(2.0, 2.0)[1] > 200 and at(2.0, 2.0)[0] < 50
    cx, cy = ax.page(3.5, 2.0)
    assert tuple(px[int(216 - cy), int(cx), :3]) == (0, 0, 0)
    assert tuple(px[int(216 - cy - 9), int(cx), :3]) == (255, 255, 255)
    # All formats take them, also an image without alpha
    ax.image(np.zeros((4, 4, 3), np.uint8), 0.5, 0.5, 8.0, 8.0)
    assert fig.to_pdf().startswith(b'%PDF') and '<image' in fig.to_svg()


def test_display_list_is_the_page_without_its_shadow():
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
    ax.plot([0.0, 1.0], [0.0, 1.0], label = 'a line')
    ops = fig.display_list()
    assert ops and all('kind' in op and 'ctm' in op for op in ops) and not any(op['kind'] == 'image' for op in ops)
    assert any(op['kind'] == 'text' for op in ops) and any(op['kind'] == 'path' and op['stroke'] for op in ops)
    # Without a layout of its own it keeps what the last one settled
    ax.set_xlim(0.0, 0.5)
    assert fig.display_list(layout = False)
    assert ax.xlim != (0.0, 0.5) and fig.layout() and ax.xlim == (0.0, 0.5)


def test_page_and_data_are_each_others_reverse():
    for scale in ('linear', 'log'):
        fig, ax = vc.subplots(figsize = (5, 4), palette = 'poster')
        ax.plot([1.0, 100.0], [1.0, 100.0]).set_xscale(scale).set_yscale(scale)
        fig.layout()
        assert np.allclose(ax.data(*ax.page(np.array([2.0, 50.0]), np.array([3.0, 40.0]))), ([2.0, 50.0], [3.0, 40.0]))


def test_what_leaves_the_axes_goes_with_its_position():
    fig = vc.Figure(4, 3, 'poster')
    ax = fig.add_axes([0.2, 0.2, 0.7, 0.4])
    ax.plot([1.0, 1.0], [1.1, 1.3], color = '#FF0000', lw = 3.0, clip = False, y_fraction = True)
    ax.annotate('peak', (3.0, 2.0), clip = True)
    ax.image(np.zeros((4, 4, 4), np.uint8) + 255, 3.0, 1.2, 10.0, 10.0, y_fraction = True)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    ops = fig._canvas().ops
    assert sum(op['kind'] == 'image' for op in ops) == 1
    assert any(op['kind'] == 'text' and 'peak' in op['text'] for op in ops)
    # Above the axes while in view
    px = fig.to_rgba(72.0)
    cx, cy = ax.page(1.0, 0.0)
    above = px[int(216 - ax.rect[1] - 1.2 * ax.rect[3]), int(cx)]
    assert above[0] > 200 > above[1]
    ax.set_xlim(1.5, 2.5)
    ops = fig._canvas().ops
    assert not any(op['kind'] == 'image' for op in ops)
    assert not any(op['kind'] == 'text' and 'peak' in op['text'] for op in ops)
    assert not any(op['kind'] == 'path' and op['stroke'] and tuple(op['stroke_rgb']) == (1.0, 0.0, 0.0) for op in ops)


def test_offset_moves_a_line_in_points():
    fig = vc.Figure(4, 3, 'poster')
    ax = fig.add_axes([0.2, 0.2, 0.7, 0.7])
    ax.plot([2.0, 2.0], [2.0, 2.0], color = '#FF0000', lw = 3.0, offset = [(0.0, 0.0), (0.0, 30.0)])
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    px = fig.to_rgba(72.0)
    cx, cy = ax.page(2.0, 2.0)
    assert px[int(216 - cy - 15), int(cx), 1] < 100 and px[int(216 - cy - 40), int(cx), 1] > 200


def test_ticks_set_by_hand_follow_narrowed_limits():
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'poster')
    ax.plot([0.0, 100.0], [0.0, 100.0])
    ax.set_yticks([0, 25, 50, 75, 100], ['a', 'b', 'c', 'd', 'e'])
    ax.set_ylim(30, 80)
    fig.layout()
    assert ax.yticks == [50, 75] and ax.ylabels == ['c', 'd']


def test_one_axis_keeps_one_notation():
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'poster')
    ax.plot([0.0, 1.0], [0.0, 3e5])
    fig.layout()
    assert all('10^' in s or s == '0' for s in ax.ylabels)
    assert fmt(80000.0) == '80000' and fmt(80000.0, True) == '8×10^{4}' and fmt(0.0, True) == '0'


def test_colorbar_of_one_value_and_of_counts():
    fig = vc.Figure(4, 3, 'poster')
    ax = fig.add_axes([0.1, 0.2, 0.6, 0.7])
    ax.scatter([1.0, 2.0], [1.0, 2.0], c = [2.0, 2.0])
    ax.colorbar('Runs', integer = True)
    assert fig.to_rgba(72.0).shape[2] == 4
    fig = vc.Figure(4, 3, 'poster')
    ax = fig.add_axes([0.1, 0.2, 0.6, 0.7])
    ax.scatter([1.0, 2.0], [1.0, 2.0], c = [1.0, 2.0])
    ax.colorbar('Runs', integer = True)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.layout()
    assert [op['text'] for op in fig._canvas().ops if op['kind'] == 'text' and op['text'] != 'Runs'] == ['1', '2']


def test_colorbar_ticks_of_a_short_bar_stay_apart():
    # A short bar's tenths ran together, each label over the next
    fig = vc.Figure(6, 1.2, 'poster')
    ax = fig.add_axes([0.1, 0.2, 0.6, 0.6])
    ax.scatter([1.0, 2.0], [1.0, 2.0], c = [0.3, 0.8])
    ax.colorbar('Confidence')
    ax.set_xticks([])
    ax.set_yticks([])
    fig.layout()
    ys = [op['ctm'][5] + op['y'] for op in fig._canvas().ops if op['kind'] == 'text' and op['text'].startswith('0.')]
    assert len(ys) >= 2 and min(b - a for a, b in zip(ys, ys[1:])) >= 8.4 * fig.pal.spacing


def test_sideways_markers_and_a_library_palette():
    fig = vc.Figure(4, 3, 'poster')
    ax = fig.add_axes([0.1, 0.2, 0.8, 0.7])
    ax.scatter([1.0], [1.0], marker = '>')
    ax.scatter([2.0], [1.0], marker = '<')
    assert fig.to_png(72.0).startswith(b'\x89PNG')
    # A library's own palette wins over another library's default, and gives way to the user's choice
    from viscose.palettes import _default
    saved = list(_default)
    try:
        _default[:] = ['lumen', False]
        vc.default_palette('aura')
        assert vc.get_palette(None, 'poster').name == 'poster' and vc.get_palette('couture', 'poster').name == 'couture'
        vc.set_palette('lumen')
        assert vc.get_palette(None, 'poster').name == 'lumen'
    finally:
        _default[:] = saved


def test_boxplot_shows_quartiles_whiskers_and_fliers():
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'lumen')
    ax.boxplot({'a': [1, 2, 3, 4, 5, 100], 'b': [2.0, np.nan, 2.0], 'c': []})
    box = next(a for a in ax.artists if a['kind'] == 'box')
    low, q1, median, q3, high, out = box['stats'][0]
    assert (low, q1, median, q3, high) == (1, 2.25, 3.5, 4.75, 5) and list(out) == [100]
    assert box['stats'][1][:5] == (2, 2, 2, 2, 2) and box['stats'][2] is None
    fig.layout()
    assert ax.xlabels == ['a', 'b', 'c'] and ax.get_ylim()[1] > 100
    assert pixels(fig).shape


def test_boxplot_without_fliers_leaves_them_out_of_the_limits():
    fig, ax = vc.subplots(figsize = (5, 4))
    ax.boxplot([[1, 2, 3, 4, 5, 100]], fliers = False, points = False)
    assert ax.get_ylim()[1] < 10


@pytest.mark.parametrize('name', NAMES)
def test_boxplot_in_every_palette(name, tmp_path):
    fig, ax = vc.subplots(figsize = (5, 4), palette = name)
    ax.boxplot([[1, 2, 3, 4, 9], [2, 3, 4, 5, 6]], labels = ['a', 'b'], colors = ['a3', 'b1'])
    for suffix in ('png', 'pdf', 'svg'):
        assert fig.save(tmp_path / f'box.{suffix}').stat().st_size > 0


def test_contour_lines_follow_their_level():
    grid = np.linspace(-2, 2, 41)
    xx, yy = np.meshgrid(grid, grid)
    fig, ax = vc.subplots(figsize = (4, 4))
    ax.contour(grid, grid, xx ** 2 + yy ** 2, levels = [1.0], color = 'a1')
    lines = next(a for a in ax.artists if a['kind'] == 'contour')['lines']
    assert len(lines) == 1
    xs, ys = lines[0]
    # A closed circle of radius one, walked in one go
    assert (xs[0], ys[0]) == (xs[-1], ys[-1]) and len(xs) > 30
    assert np.allclose(np.hypot(xs, ys), 1.0, atol = 0.01)
    assert pixels(fig).shape


def test_contour_levels_saddles_gaps_and_shape():
    grid = np.linspace(-1, 1, 5)
    xx, yy = np.meshgrid(grid, grid)
    fig, ax = vc.subplots(figsize = (4, 4))
    saddle = xx * yy + 0.01
    saddle[0, 0] = np.nan
    ax.contour(grid, grid, saddle, levels = 3)
    ax.contour(grid, grid, np.ones_like(xx), levels = [5.0])
    assert [len(a['lines']) > 0 for a in ax.artists if a['kind'] == 'contour'] == [True, False]
    assert pixels(fig).shape
    with pytest.raises(ValueError, match = 'one row per y'):
        ax.contour(grid, grid[:-1], xx)


def test_heatmap_annotations_read_over_their_cells():
    fig, ax = vc.subplots(figsize = (4, 4), palette = 'aura')
    ax.heatmap([[1.0, 0.0], [np.nan, -0.5]], annot = True, fmt = '.1f', vmin = -1, vmax = 1)
    written = {a['s']: a for a in ax.artists if a['kind'] == 'text'}
    assert sorted(written) == ['-0.5', '0.0', '1.0']
    assert written['1.0']['rgb'] == (1.0, 1.0, 1.0) and written['0.0']['rgb'] == ax.pal.color('ink')
    assert (written['1.0']['x'], written['1.0']['y']) == (0.5, 1.5)
    assert pixels(fig).shape


def test_reversed_sequential_scale_starts_dark():
    pal = get_palette('aura')
    assert np.allclose(pal.sequential_r(0.0), pal.color('a0')) and np.allclose(pal.sequential_r(1.0), pal.color('a3'))
    fig, ax = vc.subplots(figsize = (4, 4))
    ax.heatmap([[0.0, 1.0]], cmap = 'sequential_r', colorbar = True)
    assert pixels(fig).shape
    with pytest.raises(ValueError, match = 'sequential_r'):
        ax.heatmap([[0.0]], cmap = 'magma')


def test_set_tick_size_and_labels_that_must_all_show_make_room():
    labels = [f'atom {i}' for i in range(100)]
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.heatmap(np.eye(100), labels, labels, show_all = True, cmap = 'sequential').set_tick_size(6.0)
    assert ax._tick_sizes() == (6.0, 6.0)
    fig.layout()
    assert len(ax.xticks) == len(ax.yticks) == 100
    assert ax.rect[2] / 100 >= 6.0 and ax.rect[3] / 100 >= 6.0
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.heatmap(np.eye(100), labels, labels, cmap = 'sequential')
    fig.layout()
    assert len(ax.yticks) < 100 and (fig.width, fig.height) < (4 * 72.0 * 3 + 1, 3 * 72.0 * 3 + 1)


def test_dendrogram_links_take_their_colors_and_keep_their_labels():
    icoord, dcoord = [[5, 5, 15, 15], [25, 25, 35, 35], [10, 10, 30, 30]], [[0, 1, 1, 0], [0, 2, 2, 0], [1, 3, 3, 2]]
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.dendrogram(icoord, dcoord, n = 4, labels = list('abcd'), scale = True, colors = ['a1', 'b1', 'muted'],
                  show_all = True)
    lines = [op for op in fig.display_list() if op['kind'] == 'path' and op['stroke']]
    drawn = {tuple(round(v, 3) for v in op['stroke_rgb']) for op in lines}
    assert {tuple(round(v, 3) for v in ax.pal.color(k)) for k in ('a1', 'b1', 'muted')} <= drawn
    assert ax.xlabels == list('abcd')


def test_small_ticks_keep_one_notation():
    assert tick_labels([0.0008, 0.001, 0.0012]) == ['8×10^{-4}', '10^{-3}', '1.2×10^{-3}']
    assert tick_labels([0, 0.5, 1]) == ['0', '0.5', '1']
    assert tick_labels([0, 0.0005]) == ['0', '5×10^{-4}']


def test_text_runs_and_measure():
    assert runs('log_{2} x') == [('log', 0.0, 1.0), ('2', -0.22, 0.7), (' x', 0.0, 1.0)]
    assert runs('10^{3}')[1] == ('3', 0.38, 0.7)
    assert width('abc', 10, tracking = 1.0) == pytest.approx(width('abc', 10) + 3.0)
    # 'Title' is wider in bold, which 'abc' need not be
    assert width('Title', 10, True) != width('Title', 10)


def test_transparent_background_and_fixed_axes():
    fig = vc.Figure(4, 3, 'poster')
    ax = fig.add_axes((.2, .2, .6, .6))
    ax.plot([0, 1], [0, 1])
    fig._layout()
    assert ax.rect[0] == pytest.approx(.2 * fig.width)
    assert fig.to_png(72, background = None)[25] == 6
    assert fig._repr_png_()[:4] == b'\x89PNG'


def test_svg_shadow_sits_under_the_marks():
    svg = all_marks('lumen').to_svg()
    assert svg.index('<image') < svg.index('<path ') and re.search(r'href="data:image/png;base64,', svg)


def test_svg_keeps_a_large_heatmap_in_drawing_order_and_clipped():
    fig, ax = vc.subplots(palette = 'poster')
    ax.heatmap(np.arange(10000.0).reshape(100, 100), [str(i) for i in range(100)], [str(i) for i in range(100)])
    ax.axvline(50.0)
    svg = fig.to_svg()
    image = svg.index('<image')
    assert svg.rindex('clip-path="url(#', 0, image) > svg.index('<g transform="matrix(')
    assert svg.rindex('<path ') > image


def test_svg_groups_of_a_figure_with_a_shadow_keep_their_ids():
    fig, ax = vc.subplots(palette = 'aura')
    ax.arrow(0, 0, 1, 1, gid = 'gwedge0')
    ax.bar(['a'], [1.0])
    svg = fig.to_svg()
    assert '<image' in svg and re.search(r'<g id="gwedge0">\s*<path d="', svg)


def test_slate_can_tell_a_figure():
    svg = all_marks('aura').to_svg()
    assert '<metadata>viscose' in svg[:3000]
    # annotate_figure's search for labels, which a marker written as a comment would match from the top of the page
    assert not re.findall(r'<!--.*-->[\s\S]*?</g>', svg)
    shown = []
    with patch('builtins.display', shown.append, create = True):
        vc.show_png(b'png')
    assert shown[0]._repr_png_() == b'png' and type(shown[0]).__module__.startswith('viscose.')
    assert vc.Figure.__module__.startswith('viscose.')


def test_shadow_at_high_resolution_matches_the_page_grid():
    fig, ax = vc.subplots(figsize = (2, 2), palette = 'aura')
    ax.bar(['a'], [1])
    fig.layout()
    top, left, planes = fig._shadow_under(300.0)
    assert planes.shape[0] == 4 and top + planes.shape[1] <= 600 and left + planes.shape[2] <= 600
    # Premultiplied, so no channel exceeds its alpha
    assert planes.dtype == np.float32 and (planes[:3] <= planes[3] + 1e-6).all() and planes.min() >= 0
    # The soft shadow reaches past the bar but fades out before the corner of its box
    assert planes[3, 0, 0] < 1 / 255 and planes[3].max() > 0.1


def test_colliding_tick_labels_turn_and_then_thin():
    fig, ax = vc.subplots(figsize = (6, 4), palette = 'lumen')
    ax.bar([f'a long category {i}' for i in range(12)], range(12))
    fig._layout()
    assert ax.xrot == 90.0 and len(ax.xlabels) == 12
    fig, ax = vc.subplots(figsize = (6, 4), palette = 'poster')
    ax.heatmap(np.zeros((200, 4)), list('abcd'), [f'row{i}' for i in range(200)])
    fig._layout()
    assert 10 < len(ax.ylabels) < 200
    fig, ax = vc.subplots(figsize = (6, 4), palette = 'poster')
    ax.heatmap(np.zeros((200, 4)), list('abcd'), [f'row{i}' for i in range(200)], show_all = True)
    fig._layout()
    assert len(ax.ylabels) == 200


def test_rotated_ticks_at_any_angle_leave_room():
    fig, ax = vc.subplots(figsize = (6, 4), palette = 'lumen')
    ax.bar(['a label', 'another label'], [1, 2])
    ax.set_xticks([0, 1], ['a label', 'another label'], rotation = 45.0)
    fig._layout()
    assert ax._margins()[2] > 20 and fig.to_png(72)[:4] == b'\x89PNG'


def test_long_labels_widen_the_figure_rather_than_squeeze_the_plot():
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'couture')
    ax.heatmap(np.zeros((3, 3)), list('abc'), ['G' * 90, 'x', 'y'])
    fig._layout()
    assert fig.width > 5 * 72 and ax.rect[2] > 0.3 * fig.width


def test_labels_stay_on_the_page():
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'poster')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.annotate('A label far too long to fit on the right of this point', (0.9, 0.5), offset = (5, 0))
    c = fig._canvas()
    op = [o for o in c.ops if o['kind'] == 'text' and o['text'].startswith('A label')][0]
    # Flipped to end at its point: the text starts at x, in front of the anchor that the transform holds
    assert op['x'] < 0 and op['ctm'][4] < fig.width


def test_large_heatmap_is_one_image_with_holes_for_missing_values():
    m = np.random.default_rng(0).random((100, 60))
    m[0, 0] = np.nan
    fig, ax = vc.subplots(figsize = (4, 4), palette = 'poster')
    ax.heatmap(m, cmap = 'sequential')
    c = fig._canvas()
    images = [o for o in c.ops if o['kind'] == 'image']
    assert len(images) == 1 and images[0]['alpha'][0] == 0 and images[0]['alpha'][1] == 255
    assert fig.to_pdf().count(b'/Subtype /Image') >= 1 and '<image' in fig.to_svg() and fig.to_png(72)[:4] == b'\x89PNG'


def test_svg_has_a_white_page():
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'poster')
    ax.plot([0, 1], [0, 1])
    assert '<rect width="216" height="216" fill="#FFFFFF" />' in fig.to_svg()


def test_many_discs_are_stamped_in_raster_output_only():
    fig, ax = vc.subplots(figsize = (4, 4), palette = 'poster')
    rng = np.random.default_rng(0)
    ax.scatter(rng.random(2000), rng.random(2000), s = 16, color = 'a1')
    kinds = lambda c: {o['kind'] for o in c.ops if o.get('mark')}
    assert kinds(fig._canvas(stamp_dpi = 150.0)) == {'image'} and kinds(fig._canvas()) == {'path'}
    assert b'/Subtype /Image' not in fig.to_pdf() and fig.to_png(72)[:4] == b'\x89PNG'


@pytest.mark.parametrize('stamped', [True, False])
def test_later_points_cover_the_rings_of_earlier_ones(stamped):
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'poster')
    rng = np.random.default_rng(0)
    ax.scatter(rng.normal(0, 0.3, 6000), rng.normal(0, 0.3, 6000), s = 20, color = '#FF0000')
    ax.set_xlim(-0.3, 0.3)
    ax.set_ylim(-0.3, 0.3)
    from viscose import marks
    old, marks.STAMP_MIN = marks.STAMP_MIN, 300 if stamped else 10 ** 9
    try:
        img = pixels(fig, 100)
    finally:
        marks.STAMP_MIN = old
    x0, y0, w, h = ax.rect
    sc = 100 / 72.0
    top, bottom = int((fig.height - y0 - h) * sc) + 5, int((fig.height - y0) * sc) - 5
    middle = img[top:bottom, int(x0 * sc) + 5:int((x0 + w) * sc) - 5]
    assert (middle[..., 1] < 128).mean() > 0.5


def test_transparent_points_build_up_where_they_overlap():
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'aura')
    ax.scatter(np.full(600, 0.5), np.full(600, 0.5), s = 300, color = '#FF0000', alpha = 0.02)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.pal = vc.get_palette('poster')
    for a in fig.axes:
        a.pal = fig.pal
    assert pixels(fig, 100)[..., 1].min() < 80


def test_ticks_never_shrink_to_one():
    assert vc.axes.nice_ticks(0.1, 9.9, 4) == [2, 4, 6, 8]
    assert vc.axes.nice_ticks(0.0, 1.0) == pytest.approx([0, 0.2, 0.4, 0.6, 0.8, 1.0])


def test_two_long_labels_grow_the_page_by_the_longer_one():
    def width(labels):
        fig, ax = vc.subplots(figsize = (4, 3), palette = 'couture')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        for i, s in enumerate(labels):
            ax.annotate(s, (0.5, 0.2 + 0.5 * i))
        fig._layout()
        return fig.width
    long = 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    assert width([long, long]) == pytest.approx(width([long]))


def test_a_heatmap_y_label_clears_its_color_bar():
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'lumen')
    ax.heatmap(np.arange(12.0).reshape(3, 4), list('abcd'), list('uvw'), colorbar = True)
    ax.set_ylabel('Glycans')
    c = fig._canvas()
    label = [o for o in c.ops if o['kind'] == 'text' and o['text'] == 'Glycans'][0]
    bar = [o for o in c.ops if o['kind'] == 'path' and o.get('fill_grad') is not None][0]
    assert label['ctm'][4] < min(s[1] for s in bar['path'] if s[0] in 'ml') - 1.0


def test_stamped_discs_match_traced_discs():
    def draw(n):
        rng = np.random.default_rng(1)
        fig, ax = vc.subplots(figsize = (3, 3), palette = 'poster')
        ax.scatter(rng.random(n), rng.random(n), s = 60, color = 'a1')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        return fig
    from viscose import marks
    old, marks.STAMP_MIN = marks.STAMP_MIN, 10 ** 9
    try:
        traced = pixels(draw(400), 150).astype(float)
    finally:
        marks.STAMP_MIN = old
    stamped = pixels(draw(400), 150).astype(float)
    # Their edges may differ by a fraction of a pixel, but never on average
    assert np.abs(traced - stamped).mean() < 2.0


def test_hue_style_and_size_map_to_color_shape_and_area():
    fig, ax = vc.subplots(figsize = (6, 4), palette = 'poster')
    x = np.arange(6.0)
    ax.scatter(x, x, hue = list('aabbcc'), style = list('xyxyxy'), size = x + 1)
    pts = [a for a in ax.artists if a['kind'] == 'points']
    assert len(pts) == 6 and {a['marker'] for a in pts} == {'o', 'X'} and len({a['rgb'] for a in pts}) == 3
    assert pts[0]['s'][0] < pts[-1]['s'][0]
    labels = [i[0] for i in ax.legend_items]
    assert labels[:4] == ['Color', 'a', 'b',
                          'c'] and 'Shape' in labels and 'Size' in labels and ax._legend_opts == 'direct'
    assert fig.to_png(72)[:4] == b'\x89PNG'
    # The colors are named where their points lie, and shapes and sizes, which have no such place, keep the legend
    shown = [ax.legend_items[i][0] for i in ax._legend_keep]
    assert ax._legend_loc == 'right' and shown[0] == 'Shape' and 'Size' in shown
    assert not {'Color', 'a', 'b'} & set(shown)
    assert sorted(a['s'] for a in ax.artists if a.get('direct')) == ['a', 'b', 'c']


def _every_plot(palette):
    x = np.linspace(0.1, 9, 30)
    fig, axes = vc.subplots(3, 3, figsize = (12, 11), palette = palette)
    fig.suptitle('Every plot', 'in one figure')
    axes[0][0].plot(x, np.sin(x), label = 'sine', marker = True)
    axes[0][0].axhline(0.5, label = 'half')
    axes[0][0].legend()
    axes[0][1].scatter(x, np.cos(x), hue = ['a', 'b', 'c'] * 10, size = x, style = ['p', 'q'] * 15)
    axes[0][2].bar([1, 2, 3], [3, 1, 2], color = ['a1', '#112233', 'tomato'])
    axes[1][0].hist(np.sin(x), bins = 8)
    axes[1][0].fill_between(x[:5], 1, 2)
    axes[1][1].boxplot({'one': x[:15], 'two': x[15:]})
    axes[1][1].annotate('a note', (0, 3))
    axes[1][2].heatmap(np.outer(x[:6], x[:4]), annot = True)
    axes[2][0].stacked_bar([1, 2], [[1, 2], [3, 4]], labels = ['u', 'v'])
    axes[2][0].set(xlabel = 'x', ylabel = 'y')
    axes[2][1].ridgeline(x, [np.sin(x) + 1, np.cos(x) + 1], labels = ['r', 's'])
    axes[2][2].stem(x[:6], x[:6])
    axes[2][2].set_yscale('log')
    axes[2][2].errorbar(x[:6], x[:6], 0.1)
    return fig


def test_a_figure_in_another_palette_equals_one_drawn_in_it():
    moved, direct = _every_plot('poster').in_palette('couture'), _every_plot('couture')
    assert moved.pal.name == 'couture'
    assert moved.to_png(72.0) == direct.to_png(72.0)
    assert moved.to_pdf() == direct.to_pdf()
    twice = _every_plot('lumen').in_palette('aura').in_palette('poster')
    assert twice.to_png(72.0) == _every_plot('poster').to_png(72.0)


def test_rendering_records_nothing_and_leaves_the_original_alone():
    fig = _every_plot('poster')
    before = fig.to_png(72.0)
    calls = len(fig._calls)
    fig.to_svg()
    fig.in_palette('aura').to_svg()
    assert len(fig._calls) == calls and fig.pal.name == 'poster' and fig.to_png(72.0) == before


def test_a_clustermap_in_another_palette_equals_one_drawn_in_it():
    data = np.random.default_rng(1).normal(0, 1, (12, 6))
    fig, heat = vc.clustermap(data, palette = 'poster', title = 'Map', colorbar_label = 'z')
    direct = vc.clustermap(data, palette = 'aura', title = 'Map', colorbar_label = 'z')[0]
    moved = fig.in_palette('aura')
    assert moved.row_order == fig.row_order and moved.to_png(72.0) == direct.to_png(72.0)


def _source_of(path):
    """The JSON a saved PDF, SVG, or PNG carries, read without viscose."""
    import base64
    import json
    import zlib
    data = path.read_bytes()
    if data[:4] == b'%PDF':
        stream = re.search(rb'/Subtype /application#2Fvnd\.viscose\+json .*?/Length (\d+) >>\nstream\n', data)
        packed = data[stream.end():stream.end() + int(stream.group(1))]
    elif data[:4] == b'\x89PNG':
        at = data.index(b'vcSc')
        packed = data[at + 4:at + int.from_bytes(data[at - 4:at], 'big') + 4]
    else:
        packed = base64.b64decode(re.search(rb'<metadata id="viscose-source">([^<]*)</metadata>', data).group(1))
    return json.loads(zlib.decompress(packed).partition(b'\n')[0])


def test_a_figure_comes_back_from_its_own_file(tmp_path):
    fig = _every_plot('poster')
    direct = _every_plot('couture')
    for suffix in ('pdf', 'svg', 'png'):
        path = fig.save(tmp_path / f'every.{suffix}', dpi = 72)
        back = vc.open(path)
        assert back.pal.name == 'poster' and back.to_pdf() == fig.to_pdf() and back.to_png(72.0) == fig.to_png(72.0)
        assert vc.open(path.read_bytes(), 'couture').to_png(72.0) == direct.to_png(72.0)
        # Without its source, a file is what to_pdf, to_svg, and to_png give
        assert fig.save(tmp_path / f'plain.{suffix}', dpi = 72, source = False).read_bytes() == {
            'pdf': fig.to_pdf, 'svg': lambda: fig.to_svg().encode(), 'png': lambda: fig.to_png(72.0)}[suffix]()
    # Saving twice writes the same file, and a reopened figure saves its own source again
    assert fig.save(tmp_path / 'again.pdf').read_bytes() == fig.save(tmp_path / 'every.pdf').read_bytes()
    assert vc.open(vc.open(tmp_path / 'every.svg').save(tmp_path / 'third.svg')).to_png(72.0) == fig.to_png(72.0)
    assert 'open' not in vc.__all__


def test_a_clustermap_a_journal_page_and_a_dark_or_custom_palette_come_back(tmp_path):
    data = np.random.default_rng(1).normal(0, 1, (12, 6))
    fig = vc.clustermap(data, palette = 'aura', title = 'Map', colorbar_label = 'z')[0]
    back = vc.open(fig.save(tmp_path / 'map.pdf'))
    assert back.row_order == fig.row_order and back.to_png(72.0) == fig.to_png(72.0)
    # Clustered once: the file holds the tree's coordinates, and reopening never clusters again
    with patch('viscose.figure.linkage', side_effect = AssertionError):
        vc.open(tmp_path / 'map.pdf')
    page = vc.Figure(89, 60, 'lumen', unit = 'mm')
    ax = page.add_axes((12, 6, 70, 40), unit = 'mm')
    ax.plot(range(5), [1, 3, 2, 5, 4])
    page.letter(2, 3, 'a', 'Rises')
    page.text(0.5, 0.02, 'note', ha = 'center')
    assert vc.open(page.save(tmp_path / 'page.svg')).to_pdf() == page.to_pdf()
    wide = vc.open(tmp_path / 'page.svg', size = (183, 60), unit = 'mm')
    assert round(wide.width / vc.figure.UNITS['mm'], 6) == 183
    previous = vc.dark_mode(True, '#2B2B2B')
    try:
        dark = _every_plot('lumen')
    finally:
        vc.dark_mode(*previous)
    back = vc.open(dark.save(tmp_path / 'dark.png', dpi = 72))
    assert back.pal.paper == '#2B2B2B' and back.to_png(72.0) == dark.to_png(72.0)
    big = dataclasses.replace(vc.get_palette('couture'), name = 'couture-big', tick_size = 14.0)
    custom = _every_plot(big)
    assert vc.open(custom.save(tmp_path / 'custom.pdf')).to_png(72.0) == custom.to_png(72.0)
    assert 'settings' in _source_of(tmp_path / 'custom.pdf')['palette']
    assert _source_of(tmp_path / 'map.pdf')['palette'] == 'aura'


def test_a_source_is_json_that_names_methods_and_runs_no_code(tmp_path):
    fig, ax = vc.subplots(figsize = (5, 4))
    pct = lambda v: f'{v:+.1f}'
    ax.heatmap(np.arange(12.0).reshape(3, 4), annot = True, fmt = pct)
    ax.set_title('With "quotes", ü, and a line\nbreak')
    path = fig.save(tmp_path / 'fmt.svg')
    source = _source_of(path)
    assert source['format'] == 1 and source['calls'][0][1] == 'heatmap' and source['arrays'][0]['values'][:3] == [
        0.0, 1.0, 2.0]
    with pytest.raises(ValueError, match = 'functions'):
        vc.open(path)
    assert vc.open(path, functions = {'<lambda>': pct}).to_png(72.0) == fig.to_png(72.0)
    # A file that names anything but a plot method opens nothing
    import base64
    import json
    import zlib
    source['calls'][0][1] = '_canvas'
    forged = zlib.compress(json.dumps(source).encode())
    text = path.read_text(encoding = 'utf-8')
    text = re.sub(r'(<metadata id="viscose-source">)[^<]*', lambda m: m.group(1) + base64.b64encode(forged).decode(),
                  text)
    with pytest.raises(ValueError, match = 'not a plot method'):
        vc.open(text.encode())
    with pytest.raises(ValueError, match = 'carries no figure source'):
        vc.open(fig.save(tmp_path / 'bare.pdf', source = False))


def test_to_code_writes_a_script_that_draws_the_figure_again(tmp_path):
    pd = pytest.importorskip('pandas')
    import runpy
    def again(fig, path = None):
        code = fig.to_code(path)
        made = runpy.run_path(str(path))['fig'] if path else (exec(code, ns := {}) or ns['fig'])
        assert made.to_png(72.0) == fig.to_png(72.0) and made.to_pdf() == fig.to_pdf()
        return code
    rng = np.random.default_rng(11)
    # A grid that shares x, a function by its source, a highlight, text on the page, and alt text of its own
    fig, axes = vc.subplots(1, 2, figsize = (7, 3), sharex = True, width_ratios = [1, 2], palette = 'aura-dark')
    axes[0].scatter(rng.normal(size = 40), rng.normal(size = 40), hue = ['a', 'b'] * 20, names = list('pq') * 20)
    axes[1].heatmap(rng.random((3, 4)), annot = True, fmt = lambda v: f'{v:.1f}', highlight = {'1', 2})
    fig.suptitle('Two panels', 'A subtitle long enough to be broken into several lines of the script, at its words, '
                 'as nothing else would fit within a line of 120 characters')
    fig.text(0.01, 0.01, 'Note')
    fig.alt_text = 'Points and cells.'
    code = again(fig)
    assert "vc.subplots(1, 2, figsize = (7, 3), width_ratios = [1, 2], sharex = True, palette = 'aura-dark')" in code
    assert "fmt = lambda v: f'{v:.1f}'" in code and "fig.text(0.01, 0.01, 'Note')" in code
    assert all(len(line) <= 120 for line in code.splitlines())
    # A clustermap of a table comes back from its file as vc.clustermap of that table, in its rows' own order
    table = pd.DataFrame(rng.random((6, 4)), index = [f'g{i}' for i in range(6)], columns = list('wxyz'))
    clustered, _ = vc.clustermap(table, method = 'ward', figsize = (5, 5), palette = 'lumen')
    clustered.axes[0].set_xlabel('Samples')
    reopened = vc.open(clustered.save(tmp_path / 'cluster.svg'))
    code = again(reopened)
    assert "vc.clustermap(data, method = 'ward', figsize = (5, 5), palette = 'lumen')" in code
    assert "index = ['g0', 'g1', 'g2', 'g3', 'g4', 'g5']" in code and "ax.set_xlabel('Samples')" in code
    # A composed page for a journal's column, its panels each a function
    mosaic, axes = vc.subplot_mosaic('ab;.b', figsize = (6, 4))
    axes['a'].bar(['x', 'y'], [1, 2])
    axes['b'].plot([0, 1, 2], [2, 0, 1], label = 'line')
    code = again(vc.compose([[mosaic, clustered]], title = 'Composed').for_medium('nature-2'))
    assert code.count('def panel_') == 2 and "vc.subplot_mosaic([['a', 'b'], ['.', 'b']]" in code
    assert "fig = vc.compose([a, b], title = 'Composed'" in code and "fig = fig.for_medium('nature-2')" in code
    # Axes in millimeters in a palette of one's own, and arrays too large to write out going into an .npz beside it
    own = dataclasses.replace(vc.get_palette('poster'), name = 'own', tick_size = 9.0)
    page = vc.Figure(120, 80, palette = own, unit = 'mm')
    ax = page.add_axes((15, 10, 90, 55), unit = 'mm')
    ax.scatter(rng.normal(size = 12000), rng.normal(size = 12000), s = 2)
    page.letter(3, 3, 'a')
    code = again(page, tmp_path / 'page.py')
    assert "palette = vc.Palette(name = 'own'" in code and "x = arrays['x']" in code
    assert (tmp_path / 'page.npz').exists() and "fig.letter(3.0, 3.0, 'a')" in code
    # A table of a pandas subclass, such as glycowork's, goes into the source and into code as a DataFrame
    class Glycans(pd.DataFrame):
        pass
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.boxplot(Glycans({'class': ['A', 'B'] * 5, 'share': np.arange(10.0)}), x = 'class', y = 'share')
    assert 'pd.DataFrame(' in again(vc.open(fig.save(tmp_path / 'sub.pdf', source = True)))
    # pandas arrays, such as the StringArray of a str column's .values under pandas 3 and the masked array of a nullable
    # column, go into the source and into code as the numpy arrays they read as, so the figure opens again
    from viscose.figure import _pandas_array
    fig, ax = vc.subplots(figsize = (4, 3))
    names = pd.Series(list('abcd')).astype(str).values
    ax.scatter(np.arange(4.0), pd.array([1, 2, 3, 4], dtype = 'Int64'), names = names)
    ax.bar(pd.Series(['x', 'y'], dtype = 'string').array, pd.Series([1.0, 2.0], dtype = 'Float64'))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        reopened = vc.open(fig.save(tmp_path / 'arrays.svg'))
    assert reopened.to_png(72.0) == fig.to_png(72.0)
    again(reopened)
    # Text missing as pandas' NA stays NA, which reads as <NA> in a legend, as it did before saving
    assert _pandas_array(pd.array(['a', None], dtype = 'string')).tolist() == ['a', pd.NA]
    assert np.isnan(_pandas_array(pd.array([1, None], dtype = 'Int64'))[1])
    assert _pandas_array(pd.array([True, False], dtype = 'boolean')).dtype == bool and _pandas_array([1]) is None


def test_an_edit_or_a_drag_is_a_call_so_the_figure_saves_reopens_and_writes_as_code(tmp_path):
    from viscose.figure import Element
    def centre(e):
        return (e.box[0] + e.box[2]) / 2, (e.box[1] + e.box[3]) / 2
    def found(f, kind, **match):
        return next(e for e in f.elements() if e.kind == kind and all(getattr(e, k) == v for k, v in match.items()))
    fig, (a0, a1) = vc.subplots(1, 2, figsize = (7, 3))
    a0.scatter([1.0, 2.0, 3.0], [1.0, 4.0, 2.0], label = 'Wild type')
    a0.plot([1.0, 2.0, 3.0], [2.0, 3.0, 1.0], label = 'Knockout')
    a0.annotate('peak', (2.0, 4.0), offset = (6, 0), ha = 'left')
    a0.set(xlabel = 'Day', ylabel = 'Signal')
    a0.legend()
    a1.bar(['A', 'B'], [3.0, 5.0], color = 'b1')
    fig.text(0.02, 0.02, 'Note')
    calls = list(fig._calls)
    # A click finds what drew the element under it, down to its call, and a click on nothing finds the page
    note, bars = found(fig, 'note'), found(fig, 'marks', axes = 1)
    assert fig.find(*centre(note)) == note and fig._calls[note.call][1] == 'annotate'
    # down to what a highlight knows the mark under it by, here the bar's category
    bar = fig.find(bars.box[2] - 3, bars.box[1] + 3)
    assert bar[:4] == bars[:4] and bar.part == ('B', ) and fig._calls[bars.call][1] == 'bar'
    assert fig.find(*centre(bars)).kind == 'axes'
    assert fig.find(1.0, fig.height - 1.0).kind == 'figure'
    assert fig.properties(note) == {'text': 'peak', 'color': 'ink', 'size': None, 'bold': None, 'shown': True}
    assert fig.properties(bars)['color'] == 'b1'
    # Edits change the calls of a new figure: an argument in place, a value within set(), a limit left open
    g = fig.edit(note, text = 'Peak', color = 'b2')
    g = g.edit(found(g, 'xname'), text = 'Time')
    g = g.edit(found(g, 'axes', axes = 0), ylim = (0, None))
    g = g.edit(found(g, 'marks', axes = 1), color = 'a2')
    assert fig._calls == calls and g.axes[0].xlabel == 'Time' and g.axes[0].get_ylim()[0] == 0
    assert ('set', {'xlabel': 'Time', 'ylabel': 'Signal'}) in [(c[1], c[3]) for c in g._calls]
    assert g._calls[note.call][2:] == (('Peak', (2.0, 4.0)), {'offset': (6, 0), 'ha': 'left', 'color': 'b2'})
    with pytest.raises(ValueError):
        g.edit(note, rotation = 3)
    # A drag pins an annotation where it is dropped, nudges a direct label, and moves the page's text
    moved = g.drag(found(g, 'note'), 30.0, -12.0)
    assert moved._calls[note.call][3]['pin'] and np.allclose(np.subtract(centre(found(moved, 'note')),
                                                                         centre(found(g, 'note'))), (30, -12), atol = 1)
    label = found(moved, 'label', key = 'Knockout')
    nudged = moved.drag(label, 0.0, 8.0)
    assert nudged.axes[0]._nudge == {'Knockout': (0.0, 8.0)}
    assert np.allclose(np.subtract(centre(found(nudged, 'label', key = 'Knockout')), centre(label)), (0, 8), atol = 0.5)
    page = nudged.drag(found(nudged, 'text'), 72.0, 0.0)
    assert page._texts[0]['x'] == pytest.approx(0.02 + 1 / 7)
    # What can go goes, and the page takes a size and a palette of its own
    gone = page.edit(found(page, 'marks', axes = 1), shown = False).edit(Element('figure'), size = (6, 3),
                                                                       palette = 'poster')
    assert not any(c[1] == 'bar' for c in gone._calls)
    assert (gone.width, gone.height, gone.pal.name) == (432, 216, 'poster')
    # The figure as edited is the figure as if written that way: in code, in its file, and in another palette
    exec(gone.to_code(), ns := {})
    assert ns['fig'].to_png(72.0) == gone.to_png(72.0)
    gone.save(tmp_path / 'edited.pdf')
    again = vc.open(tmp_path / 'edited.pdf')
    assert again.to_png(72.0) == gone.to_png(72.0)
    assert gone.in_palette('aura').to_png(72.0) == again.edit(Element('figure'), palette = 'aura').to_png(72.0)
    # Without a pin or a nudge, a figure draws as it did
    assert fig.to_pdf() == fig.edit(note, text = 'peak').to_pdf()
    # One tick label renamed, set in a shade, or left out, as set_xticks writes every tick; the axis lines; and a
    # highlight of a bar clicked, of a category by its tick label, renamed or not, and of a heatmap's row
    tick = found(fig, 'xtick', key = 'A')
    assert fig.properties(tick) == {'text': 'A', 'color': None, 'highlit': False, 'size': None, 'rotation': 0.0,
                                    'shown': True}
    t = fig.edit(tick, text = 'Wild')
    t = t.edit(found(t, 'xtick', key = 'B'), color = 'a0')
    assert [e.key for e in t.elements() if e.kind == 'xtick' and e.axes == 1] == ['Wild', 'B']
    assert t.axes[1]._xemph == {'B': 'a0'}
    assert found(t, 'xtick', key = 'Wild').part == ('A', )
    t = t.edit(found(t, 'xtick', key = 'Wild'), highlit = True).edit(Element('axes', 1), spines = (False, True))
    assert t.axes[1]._focus == {'A'} and t.axes[1]._spines() == ('bottom', )
    t = t.edit(t.find(bar.box[2] - 3, bar.box[1] + 3), highlit = True)
    assert t.properties(Element('axes', 1))['highlight'] == ['A', 'B']
    t = t.edit(found(t, 'xtick', key = 'B'), shown = False)
    assert [e.key for e in t.elements() if e.kind == 'xtick' and e.axes == 1] == ['Wild']
    assert not t.edit(Element('axes', 1), highlight = None).axes[1]._focus
    cm = vc.clustermap(np.arange(24.0).reshape(6, 4) % 5, xticklabels = list('abcd'), yticklabels = list('uvwxyz'),
                       figsize = (4, 4))[0]
    row = [e for e in cm.elements() if e.kind == 'ytick'][0]
    h = cm.edit(row, text = 'Renamed')
    h = h.edit(found(h, 'ytick', key = 'Renamed'), highlit = True)
    assert h.axes[0]._focus == {row.key} and found(h, 'ytick', key = 'Renamed').part == (row.key, )
    for edited in (t, h):
        exec(edited.to_code(), ns := {})
        assert ns['fig'].to_png(72.0) == edited.to_png(72.0)
        edited.save(tmp_path / 'ticks.pdf')
        assert vc.open(tmp_path / 'ticks.pdf').to_png(72.0) == edited.to_png(72.0)


def test_large_arrays_follow_the_json_exactly_and_a_large_source_stays_out(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    n = 30000
    x = rng.normal(size = n)
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'poster')
    ax.scatter(x, x.astype(np.float32).astype(float), s = 4)
    ax.plot(np.arange(n, dtype = np.int64), np.where(np.arange(n) % 7 == 0, np.nan, x), alpha = 0.2)
    path = fig.save(tmp_path / 'large.png', dpi = 40, source = True)
    assert {a.get('store') for a in _source_of(path)['arrays']} == {'<f8', '<f4', '<i2'}
    assert vc.open(path).to_png(40.0) == fig.to_png(40.0)
    ctx = {'axes': {}, 'arrays': [], 'seen': {}, 'tail': []}
    vc.figure._encode([np.arange(n) % 3 == 0, np.arange(n) % 3 == 0], ctx)
    assert len(ctx['arrays']) == 1 and ctx['arrays'][0]['store'] == '|u1'
    # Past SOURCE_FLOOR and larger than the file, a source stays out, with a warning naming the way to keep it
    monkeypatch.setattr(vc.figure, 'SOURCE_FLOOR', 1000)
    small, ax = vc.subplots(figsize = (3, 2))
    # Names are kept for each point and never drawn, so these make a source far larger than the page
    ax.scatter(rng.normal(size = 500), rng.normal(size = 500), s = 2,
               names = [rng.bytes(800).hex() for _ in range(500)])
    for suffix in ('pdf', 'svg', 'png'):
        with pytest.warns(UserWarning, match = 'source = True keeps it'):
            plain = small.save(tmp_path / f'small.{suffix}', dpi = 20)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            kept = small.save(tmp_path / f'kept.{suffix}', dpi = 20, source = True)
        assert kept.stat().st_size > plain.stat().st_size and vc.open(kept).to_png(20.0) == small.to_png(20.0)
    # A PDF/X is the page alone, for print
    with pytest.raises(ValueError, match = 'carries no figure source'):
        vc.open(fig.save(tmp_path / 'print.pdf', press = True))


def test_long_form_keeps_only_its_columns_and_their_categories(tmp_path):
    pd = pytest.importorskip('pandas')
    rng = np.random.default_rng(3)
    df = pd.DataFrame({'class': pd.Categorical(rng.choice(['high-Man', 'complex', 'hybrid'], 90),
                                               categories = ['hybrid', 'complex', 'high-Man']),
                       'tissue': rng.choice(['tumor', 'normal'], 90), 'value': rng.gamma(2, 3, 90),
                       'unused': ['x' * 500] * 90}, index = np.arange(100, 190))
    fig, ax = vc.subplots(figsize = (6, 4))
    ax.boxplot(df, x = 'class', y = 'value', hue = 'tissue')
    ax.bracket('hybrid', 'complex', 0.003)
    path = fig.save(tmp_path / 'long.pdf')
    frame = _source_of(path)['calls'][0][2][0]['$frame']
    assert [c for c, _ in frame] == ['class', 'value', 'tissue'] and frame[0][1]['categories'][0] == 'hybrid'
    assert vc.open(path).to_png(72.0) == fig.to_png(72.0)


def test_a_figure_held_to_a_window_stays_held_in_another_palette():
    fig, ax = vc.subplots(palette = 'poster')
    ax.plot([1, 2], [3, 4], label = 'a long name that needs room on the page')
    fig.set_size(3, 2)
    moved = fig.in_palette('aura')
    moved.layout()
    assert (moved.width, moved.height) == (3 * 72.0, 2 * 72.0)


def test_names_follow_their_points_through_the_groups():
    fig, ax = vc.subplots()
    ax.scatter([1, 2, 3], [4, 5, 6], hue = ['a', 'b', 'a'], names = ['one', 'two', 'three'])
    points = [a for a in ax.artists if a['kind'] == 'points']
    assert [(a['x'].tolist(), a['names'].tolist()) for a in points] == [([1, 3], ['one', 'three']), ([2], ['two'])]
    plain, axis = vc.subplots()
    axis.scatter([1, 2], [3, 4], names = ['one', 'two'])
    assert axis.artists[0]['names'].tolist() == ['one', 'two']
    plain.to_svg()
    with pytest.raises(ValueError):
        axis.scatter([1, 2], [3, 4], names = ['one'])


def test_heatmap_cells_know_their_names_also_undrawn():
    fig, ax = vc.subplots()
    ax.heatmap(np.eye(2), ['s1', 's2'], ['g1', 'g2'])
    assert (ax.artists[0]['rows'], ax.artists[0]['columns']) == (['g1', 'g2'], ['s1', 's2'])
    ax.heatmap(np.eye(2), names = (['g1', 'g2'], None))
    assert (ax.artists[1]['rows'], ax.artists[1]['columns']) == (['g1', 'g2'], None)
    with pytest.raises(ValueError):
        ax.heatmap(np.eye(2), names = (['g1'], None))
    frame = type('Frame', (), {'columns': list('xyz'), 'index': list('abcd'),
                               '__array__': lambda self, *a, **k: np.arange(12.0).reshape(4, 3) ** 2})()
    fig, heat = vc.clustermap(frame, xticklabels = 2, yticklabels = False, palette = 'couture')
    cells = heat.artists[0]
    assert cells['rows'] == [frame.index[i] for i in fig.row_order]
    assert cells['columns'] == [frame.columns[i] for i in fig.col_order]
    assert not heat._ytl and fig.to_svg()
    fig, heat = vc.clustermap(np.arange(12.0).reshape(4, 3) ** 2, palette = 'couture')
    assert heat.artists[0]['rows'] is None and heat.artists[0]['columns'] is None


def test_hue_keeps_explicit_colors_and_markers():
    fig, ax = vc.subplots(palette = 'lumen')
    ax.scatter([0, 1], [0, 1], hue = ['up', 'down'], colors = {'up': 'a1', 'down': 'b1'}, style = ['p', 'q'],
               markers = {'p': 'D', 'q': '*'},
               legend = False)
    pts = [a for a in ax.artists if a['kind'] == 'points']
    assert pts[0]['rgb'] == fig.pal.color('a1') and pts[1]['rgb'] == fig.pal.color('b1')
    assert pts[0]['marker'] == 'D' and pts[1]['marker'] == '*' and ax._legend_opts is None


def test_numeric_hue_with_many_values_is_a_scale():
    fig, ax = vc.subplots(palette = 'lumen')
    ax.scatter(np.arange(20.0), np.arange(20.0), hue = np.arange(20.0))
    ax.colorbar('Value')
    assert fig.to_png(72)[:4] == b'\x89PNG' and ax._scale['hi'] == 19.0 and ax._margins()[1] > 20


@pytest.mark.parametrize('marker', list(vc.marks.MARKERS))
def test_every_marker_is_drawn(marker):
    fig, ax = vc.subplots(figsize = (2, 2), palette = 'lumen')
    ax.scatter([0.5], [0.5], s = 400, color = '#FF0000', marker = marker)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    assert (pixels(fig, 144) < 200).any()


def test_a_long_legend_wraps_inside_the_figure():
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'couture')
    ax.scatter(np.arange(30.0), np.arange(30.0), hue = [f'A long group name {i % 30}' for i in range(30)],
               legend = 'below')
    fig._layout()
    assert ax._legend_size[1] > 16.0 and ax.rect[1] > 16.0
    fig, ax = vc.subplots(figsize = (5, 3), palette = 'poster')
    ax.scatter(np.arange(40.0), np.arange(40.0), hue = [f'g{i}' for i in range(40)], legend = 'right')
    fig._layout()
    assert ax._legend_size[1] <= ax.rect[3] + 1.0


def test_colorbar_on_heatmap_and_in_clustermap_corner():
    m = np.random.default_rng(1).normal(size = (6, 4))
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'aura')
    ax.heatmap(m, list('abcd'), list('uvwxyz'), colorbar = True, colorbar_label = 'z-score')
    assert ax._cbar['label'] == 'z-score' and fig.to_png(72)[:4] == b'\x89PNG'
    drawn = [o['text'] for o in fig._canvas().ops if o['kind'] == 'text']
    assert 'z-score' in drawn
    fig, heat = vc.clustermap(m, palette = 'lumen', colorbar_label = 'Abundance')
    assert 'Abundance' in [o['text'] for o in fig._canvas().ops if o['kind'] == 'text']


def test_clustermap_parity():
    pytest.importorskip('scipy')
    from scipy.cluster.hierarchy import leaves_list, linkage
    pd = pytest.importorskip('pandas')
    m = np.random.default_rng(1).normal(size = (8, 5))
    df = pd.DataFrame(m, index = [f'g{i}' for i in range(8)], columns = list('abcde'))
    z_rows, z_cols = linkage(m, 'single'), linkage(m.T, 'single')
    fig, heat = vc.clustermap(df, row_linkage = z_rows, col_linkage = z_cols, xlabel = 'Samples', ylabel = 'Glycans',
                              vmin = -2, vmax = 2)
    assert list(fig.row_order) == list(leaves_list(z_rows)[::-1]) or sorted(fig.row_order) == list(range(8))
    assert heat._ytl[::-1] == [f'g{i}' for i in fig.row_order] and heat.xlabel == 'Samples' and heat._scale['hi'] == 2.0
    fig._layout()
    x0, _, w, _ = heat.rect
    drawn = [o for o in fig._canvas().ops if o['kind'] == 'text' and o['text'] == 'Glycans']
    assert drawn and drawn[0]['ctm'][4] > x0 + w
    fig, heat = vc.clustermap(df, row_cluster = False, col_cluster = False, colorbar = False, cmap = 'sequential')
    assert fig.row_order == list(range(8)) and fig.col_order == list(range(5)) and fig.to_png(72)[:4] == b'\x89PNG'


def test_svg_label_is_written_for_annotate_figure():
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'poster')
    ax.scatter([0.2], [0.5], s = 30)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.annotate('Neu5Ac(a2-3)Gal', (0.2, 0.5), offset = (5, 0), svg_label = True)
    svg = fig.to_svg()
    m = re.search(r'<!-- Neu5Ac\(a2-3\)Gal -->\s*<g transform="translate\(([\d.]+) ([\d.]+)\)', svg)
    assert m
    # In page coordinates, where SVG's y runs down from the top
    x, y = float(m.group(1)), float(m.group(2))
    assert abs(x - (float(ax._tx(0.2)) + 5)) < 0.01 and abs(y - (fig.height - float(ax._ty(0.5)))) < 8
    assert re.search(r'<!--.*-->[\s\S]*?</g>', svg).group(0).count('<g') == 1
    assert b'%PDF' == fig.to_pdf()[:4]


def test_svg_lines_can_be_read_for_placing_glycans():
    # glycowork's _figure_ink reads what a figure has drawn from these lines, to keep glycan drawings clear of it
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
    ax.scatter([1, 2], [1, 2])
    ax.scatter([1.5], [1.5], s = 100, edge = ('muted', 1.0), gid = 'node')
    ax.axhline(1.5)
    ax.plot([1, 2], [2, 1])
    ax.set(title = 'A title', xlabel = 'x')
    ax.annotate('Gal(b1-3)GalNAc', (1, 1), svg_label = True)
    svg = fig.to_svg()
    lines = svg.split('\n')
    # y runs up from the page's foot, and the smallest clip is the plot area, a point wider all around
    assert f'<g transform="matrix(1 0 0 -1 0 {fig.height:g})">' in lines
    clips = [[float(v) for v in m] for m in re.findall(
        r'<clipPath[^>]*><rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"', svg)]
    x0, y0, w, h = min(clips, key = lambda c: c[2] * c[3])
    assert np.allclose((x0 + 1, y0 + 1, w - 2, h - 2), ax.rect, atol = 0.01)
    numbers = lambda d: np.array(re.findall(r'-?\d*\.?\d+', d), dtype = float).reshape(-1, 2)
    # Marks stand in absolute page coordinates: points are filled paths within a clip, flat ones one subpath each
    point = next(line for line in lines if 'clip-path' in line and 'fill="none"' not in line)
    parts = [numbers(part) for part in re.search(r'<path d="([^"]*)"', point).group(1).split('M')[1:]]
    middles = [(xy.min(0) + xy.max(0)) / 2 for xy in parts]
    assert np.allclose(middles, [(ax._tx(1), ax._ty(1)), (ax._tx(2), ax._ty(2))], atol = 0.05)
    # a line is a stroke without a fill, and a guide also has dashes
    strokes = [line for line in lines if 'clip-path' in line and 'fill="none"' in line]
    assert sorted('stroke-dasharray' in line for line in strokes) == [False, True]
    # a node with a gid has no clip, and its fill and its stroke on one line
    assert re.search(r'<g id="node">\n<path d="[^"]*" fill="#[^"]*" stroke="#[^"]*" stroke-width="[^"]*" />', svg)
    # text is outlines, each with a transform and no clip
    text = [line for line in lines if re.match(r'<path d="[^"]*" transform="matrix\(', line)]
    assert len(text) > 2 and not any('clip-path' in line or 'stroke=' in line for line in text)
    title = numbers(re.search(r'<path d="([^"]*)"', text[-1]).group(1))
    a, b, c, d, _e, f = (float(v) for v in re.search(r'matrix\(([^)]*)\)', text[-1]).group(1).split())
    assert (a, b, c, d) == (1, 0, 0, 1) and f + title[:, 1].min() > y0 + h
    # A label left as text says how far it reaches, in page coordinates
    assert re.search(r'<g transform="translate\([\d.]+ [\d.]+\) matrix\([^)]*\)" data-right="[\d.]+">', svg)


def test_a_glycan_label_near_the_edge_keeps_its_side_and_grows_the_page():
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'poster')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.annotate('Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', (0.9, 0.5), offset = (5, 0), svg_label = True)
    x = float(re.search(r'translate\(([\d.]+) ', fig.to_svg()).group(1))
    assert abs(x - (float(ax._tx(0.9)) + 5)) < 0.01 and fig.width > 4 * 72


def labeled_figure(*labels, shape = (1, 1), column = 0):
    fig, axes = vc.subplots(*shape, figsize = (4, 3), palette = 'poster')
    ax = np.ravel(axes)[column]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for label, tag in labels:
        ax.annotate(label, (0.9 if tag else 0.1, 0.5), offset = (5, 0), svg_label = tag)
    svg = fig.to_svg()
    bare = re.search(r'<rect width="[\d.]+" height="[\d.]+" fill="[^"]*" data-width-unlabeled="([\d.]+)"', svg)
    return fig, svg, float(bare.group(1)) if bare else None


def test_a_glycan_label_records_what_the_page_needs_without_it():
    # The plain label is too long for either side of its point, and its point leaves more room on the right
    glycan, plain = 'Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc' * 2, 'a label that stays ' * 3
    fig, svg, bare = labeled_figure((glycan, True))
    assert abs(bare - 4 * 72) < 0.01 and fig.width > 4 * 72
    # What is left as text says how far it reaches, and slate's mark stays right after the root tag
    right = float(re.search(r'data-right="([\d.]+)"', svg).group(1))
    # Its ink, which starts at the point and stands in from the advance by the last glyph's side bearing
    name = vc.text.fonts()[1 if fig.pal.text_bold else 0]
    ink = width(glycan, 8.6, fig.pal.text_bold) - 8.6 * (vc.text._bearings(name, glycan[0])[0] +
                                                         vc.text._bearings(name, glycan[-1])[1])
    assert abs(right - (float(fig.axes[0]._tx(0.9)) + 5 + ink)) < 0.05
    assert re.search(r'<svg[^>]*>\n<metadata>viscose</metadata>\n', svg)
    # Another label keeps the room it needs, as much as on a page of its own
    fig, _, none = labeled_figure((plain, False))
    assert fig.width > 4 * 72 and none is None
    assert abs(labeled_figure((glycan, True), (plain, False))[2] - fig.width) < 0.01
    # Only the last column's growth can go, as an earlier one has a column to its right
    fig, _, bare = labeled_figure((glycan, True), shape = (1, 2))
    assert abs(bare - fig.width) < 0.01
    fig, _, bare = labeled_figure((glycan, True), shape = (1, 2), column = 1)
    assert abs(bare - 4 * 72) < 0.01 and fig.width > 4 * 72


def test_element_ids_wrap_their_paths():
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'lumen')
    ax.arrow(0, 0, 1, 1, gid = 'gwedge0')
    ax.scatter([0.5], [0.5], s = 60, gid = 'gwnode0', edge = ('#888888', 1.0))
    ax.off()
    svg = fig.to_svg()
    assert re.search(r'<g id="gwedge0">\s*<path d="', svg) and re.search(r'<g id="gwnode0">\s*<path d="', svg)


def test_arrow_points_at_its_target():
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'poster')
    ax.arrow(0.1, 0.5, 0.9, 0.5, color = '#FF0000', lw = 3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    img = pixels(fig, 144)
    red = (img[:, :, 0] > 200) & (img[:, :, 1] < 80)
    x0, y0, w, h = ax.rect
    ys, xs = np.nonzero(red)
    assert abs(xs.max() / 2.0 - (x0 + w * 0.9)) < 2.0 and abs(ys.mean() / 2.0 - (fig.height - y0 - h / 2)) < 2.0
    # Wider at the head than along the shaft
    assert red.sum(axis = 0).max() > 1.5 * red[:, xs.min() + 10].sum()


def test_axes_fraction_text_and_multiple_lines():
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'poster')
    ax.plot([0, 100], [0, 100])
    ax.text(0.02, 0.98, 'F = 1.2\np = 0.03', axes_fraction = True, va = 'top')
    c = fig._canvas()
    a = [o for o in c.ops if o['kind'] == 'text' and o['text'] == 'F = 1.2'][0]
    b = [o for o in c.ops if o['kind'] == 'text' and o['text'] == 'p = 0.03'][0]
    x0, y0, w, h = ax.rect
    assert abs(a['ctm'][4] - (x0 + 0.02 * w)) < 0.01 and abs(a['ctm'][5] - (y0 + 0.98 * h)) < 0.01
    assert b['ctm'][5] < a['ctm'][5]
    assert ax.xlim[1] < 200


def test_hlines_set_invert_and_margins():
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'aura')
    ax.hlines([0, 1, 2], [-1, -2, 0], [1, 0, 2])
    ax.set(xlabel = 'Effect', ylabel = 'Study', title = 'Forest', ylim = (2.5, -0.5))
    ax.margins(0.1)
    ax._limits()
    assert ax.xlabel == 'Effect' and ax.ylim == (2.5, -0.5) and ax.xlim == pytest.approx((-2.4, 2.4))
    fig, ax = vc.subplots()
    ax.plot([0, 1], [0, 1])
    ax.invert_yaxis()
    ax.invert_xaxis()
    ax._limits()
    assert ax.ylim[0] > ax.ylim[1] and ax.xlim[0] > ax.xlim[1] and fig.to_png(72)[:4] == b'\x89PNG'


def test_a_label_too_long_for_either_side_grows_the_page():
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'couture')
    ax.scatter([0.5], [0.5])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    label = 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    ax.annotate(label, (0.5, 0.5), offset = (5, 0))
    c = fig._canvas()
    a = [o for o in c.ops if o['kind'] == 'text' and o['text'] == label][0]
    tw = vc.text.width(label, 8.6, False)
    assert fig.width > 4 * 72
    assert a['ctm'][4] + a['x'] >= 0 and a['ctm'][4] + a['x'] + tw <= fig.width + 1.0


def test_show_goes_to_display_when_there_is_one_and_is_silent_otherwise(monkeypatch):
    import builtins
    seen = []
    monkeypatch.setattr(builtins, 'display', lambda obj: seen.append(obj._repr_png_()), raising = False)
    fig, ax = vc.subplots(figsize = (2, 2), palette = 'poster')
    ax.plot([0, 1], [0, 1])
    fig.show(72)
    assert seen and seen[0][:4] == b'\x89PNG'
    monkeypatch.delattr(builtins, 'display')
    # Under pytest, stdin is no terminal, so nothing opens
    assert fig.show(72) is None


@pytest.mark.parametrize('variable', ['CLAUDECODE', 'CI', 'PYTEST_CURRENT_TEST', 'VISCOSE_NO_VIEWER'])
def test_show_opens_no_viewer_in_a_console_run_by_a_tool(monkeypatch, variable):
    import os
    import sys
    from viscose import figure
    opened = []
    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(os, 'startfile', opened.append, raising = False)
    monkeypatch.setattr(sys, 'stdin', type('Console', (), {'isatty': lambda self: True})())
    for name in figure.NO_VIEWER:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv(variable, '1')
    figure.show_png(b'png')
    assert not opened
    monkeypatch.delenv(variable)
    figure.show_png(b'png')
    assert len(opened) == 1
    os.remove(opened[0])


def test_clearing_the_users_choice_gives_way_to_the_library_again():
    module = sys.modules['viscose.palettes']
    before, library = list(module._default), list(module._library)
    try:
        module._default[:] = ['lumen', False]
        vc.default_palette('aura')
        vc.set_palette('poster')
        assert vc.subplots()[0].pal.name == 'poster'
        vc.set_palette(None)
        assert vc.subplots()[0].pal.name == 'aura'
        vc.default_palette('couture')
        assert vc.subplots()[0].pal.name == 'couture'
    finally:
        module._default[:], module._library[:] = before, library


def test_a_library_default_gives_way_to_the_users_choice():
    state = sys.modules['viscose.palettes']._default
    before = list(state)
    try:
        state[:] = 'lumen', False
        vc.default_palette('aura')
        assert vc.subplots()[0].pal.name == 'aura'
        vc.set_palette('poster')
        vc.default_palette('aura')
        assert vc.subplots()[0].pal.name == 'poster'
    finally:
        state[:] = before


def test_css_names_and_clear_color_errors():
    pal = vc.get_palette('aura')
    assert pal.color('CornflowerBlue') == pal.color('#6495ED') and pal.css('saddlebrown') == '#8B4513'
    assert pal.css('a1') == '#A3214E' and pal.color('white') == (1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match = 'notacolor'):
        pal.color('notacolor')
    fig, ax = vc.subplots(palette = 'aura')
    with pytest.raises(ValueError, match = 'vlag'):
        ax.heatmap(np.eye(2), cmap = 'vlag')
    with pytest.raises(ValueError, match = 'name'):
        ax.scatter([0.0], [0.0], c = [1.0], cmap = 'name')


def test_hue_groups_stand_apart():
    pal = vc.get_palette('aura')
    assert pal.contrast(2) == [pal.color('a1'), pal.color('b1')] and len(set(pal.contrast(8))) == 8
    assert len({tuple(np.round(c, 3)) for c in pal.contrast(12)}) == 12
    fig, ax = vc.subplots(palette = 'aura')
    ax.scatter([0, 1], [0, 1], hue = ['Control', 'Tumor'])
    assert [a['rgb'] for a in ax.artists] == pal.contrast(2)


def test_histogram_frequency_is_counts_per_unit():
    fig, ax = vc.subplots(palette = 'poster')
    ax.hist([0.1, 0.1, 0.1, 0.9], bins = [0.0, 0.5, 1.0], frequency = True)
    assert list(ax.artists[0]['h']) == [6.0, 2.0]


def test_empty_plots_draw_nothing_without_failing():
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'aura')
    ax.bar([], [], label = 'none')
    ax.scatter(np.array([]), np.array([]), color = 'a1')
    assert fig.to_png(72)[:4] == b'\x89PNG'


@pytest.mark.parametrize('name', NAMES)
def test_shapes_too_small_for_a_scanline_draw_without_failing(name):
    fig, axes = vc.subplots(2, 3, figsize = (6, 6), palette = name)
    axes = np.asarray(axes).ravel()
    axes[0].bar(['a', 'b', 'c'], [100.0, 1e-3, 0.0])
    axes[0].stacked_bar(['d'], [[100.0, 1e-3]])
    axes[1].scatter([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], s = [0.0, 1e-6, 30.0])
    axes[2].arrow(0.0, 0.0, 1e-4, 0.0)
    axes[2].arrow(0.0, 1.0, 1.0, 1.0)
    # Enough to be stamped in a raster output, as discs and from a table
    axes[3].scatter(np.arange(60.0), np.arange(60.0), s = 1e-6)
    axes[4].scatter(np.arange(60.0), np.arange(60.0), s = 1e-6, marker = '^')
    axes[5].scatter(np.arange(60.0), np.arange(60.0), s = 0.0, marker = '^')
    for dpi in (72, 100):
        assert fig.to_png(dpi)[:4] == b'\x89PNG'
    assert fig.to_pdf()[:4] == b'%PDF' and '<svg' in fig.to_svg()


def test_a_flat_outline_and_a_zero_area_point_draw_nothing():
    c = pdfwrite.Canvas(BytesIO(), pagesize = (10, 10))
    marks.polygon(c, [0.0, 1.0, 1.0, 0.0], [5.0, 5.0, 5.0, 5.0], (0.0, 0.0, 0.0))
    marks.points(c, get_palette('poster'), [1.0], [1.0], 0.0, (0.0, 0.0, 0.0))
    assert not c.ops


def test_dendrogram_names_its_leaves_and_keeps_its_scale():
    fig, ax = vc.subplots(palette = 'aura')
    ax.dendrogram([[5.0, 5.0, 15.0, 15.0]], [[0.0, 2.0, 2.0, 0.0]], 'left', 2, labels = ['p', 'q'], scale = True)
    fig.to_svg()
    assert ax.ylabels == ['p', 'q'] and list(ax.yticks) == [0.5, 1.5] and ax._yright and len(ax.xticks) > 1
    fig, ax = vc.subplots(palette = 'aura')
    ax.dendrogram([[5.0, 5.0, 15.0, 15.0]], [[0.0, 2.0, 2.0, 0.0]], 'top', 2, labels = ['p', 'q'])
    fig.to_svg()
    assert ax.xlabels == ['p', 'q'] and not len(ax.yticks)


def test_clustermap_takes_tick_labels_in_seaborns_forms():
    frame = type('Frame', (), {'columns': list('abc'), 'index': [f'r{i}' for i in range(40)],
                               '__array__': lambda self, *a, **k: np.arange(120.0).reshape(40, 3) ** 1.5})()
    fig, heat = vc.clustermap(frame, xticklabels = False, yticklabels = 2, figsize = (4, 4), palette = 'aura')
    assert heat._xtl is None and heat.show_all == (False, True)
    assert sum(bool(s) for s in heat._ytl) == 20
    fig, heat = vc.clustermap(frame, xticklabels = True, figsize = (4, 4), palette = 'aura')
    assert heat.show_all == (True, False) and sorted(heat._xtl) == ['a', 'b', 'c']
    fig, heat = vc.clustermap(np.arange(9.0).reshape(3, 3) ** 2, xticklabels = True, figsize = (4, 4), palette = 'aura')
    assert sorted(heat._xtl) == ['0', '1', '2'] and heat._ytl is None
    assert fig.to_png(72)[:4] == b'\x89PNG'


def test_long_titles_stay_on_the_page():
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
    ax.plot([0, 1], [0, 1])
    ax.set_title('Medium title that just about fits' * 4)
    title = [o for o in fig._canvas().ops if o['kind'] == 'text' and o['text'].startswith('Medium')][0]
    assert title['size'] == 9.0 and fig.width > 288.0
    assert title['ctm'][4] + width(ax.title_text, 9.0, True) <= fig.width
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
    ax.plot([0, 1], [0, 1])
    ax.set_title('Short')
    assert [o for o in fig._canvas().ops if o['kind'] == 'text' and o['text'] == 'Short'][0]['size'] == 15.0
    assert fig.width == 288.0
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'aura')
    fig.suptitle('A figure title much wider than its figure')
    ax.plot([0, 1], [0, 1])
    fig._canvas()
    assert fig.width >= width('A figure title much wider than its figure', fig.pal.title_size, True)


def test_a_legend_inside_the_axes_keeps_a_halo():
    def strokes(loc):
        fig, ax = vc.subplots(figsize = (4, 3), palette = 'poster')
        ax.plot([0, 1], [0, 1], label = 'line')
        ax.legend(loc)
        ops = fig._canvas().ops
        return sum(o['kind'] == 'path' and o['stroke'] and o['stroke_rgb'] == (1.0, 1.0, 1.0) for o in ops)
    assert strokes('lower right') > strokes('below')


def test_a_figure_shown_with_viewer_off_opens_no_window(monkeypatch):
    # A terminal with none of the silencing variables, where only viewer = False stands between the figure and a window
    for name in vc.figure.NO_VIEWER:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(sys, 'stdin', type('Tty', (), {'isatty': lambda self: True})())
    monkeypatch.setattr(vc.figure.os, 'startfile', lambda *a: pytest.fail('opened a window'), raising = False)
    monkeypatch.setattr(vc.figure.subprocess, 'Popen', lambda *a, **k: pytest.fail('opened a window'))
    monkeypatch.setattr(vc.figure.tempfile, 'NamedTemporaryFile', lambda *a, **k: pytest.fail('wrote a file to open'))
    fig, ax = vc.subplots(figsize = (2, 2), palette = 'aura')
    ax.plot([0, 1], [0, 1])
    fig.show(72, viewer = False)
    vc.show_png(b'', viewer = False)


def test_show_renders_nothing_where_nothing_can_show_it(monkeypatch):
    fig, ax = vc.subplots(figsize = (2, 2), palette = 'aura')
    ax.plot([0, 1], [0, 1])
    monkeypatch.setattr(vc.Figure, 'to_png', lambda *a, **k: pytest.fail('rendered for nobody'))
    assert fig.show() is None


def test_small_heatmap_cells_keep_their_color():
    fig, ax = vc.subplots(figsize = (1.5, 1.5), palette = 'aura')
    ax.heatmap(np.ones((40, 40)), cmap = 'sequential', vmin = 0, vmax = 1)
    img = pixels(fig, 144)
    x0, y0, w, h = ax.rect
    top, bottom = int((fig.height - y0 - h) * 2) + 2, int((fig.height - y0) * 2) - 2
    assert img[top:bottom, int(x0 * 2) + 2:int((x0 + w) * 2) - 2, :3].mean() < 200


def test_stamped_overlaps_show_no_crescents():
    # Discs that overlap within one batch were written all at once, so the last one's edge cut into the one below it
    rng = np.random.default_rng(0)
    fig, ax = vc.subplots(palette = 'aura')
    ax.scatter(rng.normal(size = 400), rng.normal(size = 400), s = 40)
    stamped = fig._canvas(stamp_dpi = 200.0)
    drawn = raster.render(stamped.ops, fig.width, fig.height, 200 / 72, 200 / 72, (1.0, 1.0, 1.0))
    old = vc.marks.STAMP_MIN
    vc.marks.STAMP_MIN = 10 ** 9
    try:
        traced = fig._canvas(stamp_dpi = 200.0)
    finally:
        vc.marks.STAMP_MIN = old
    vector = raster.render(traced.ops, fig.width, fig.height, 200 / 72, 200 / 72, (1.0, 1.0, 1.0))
    assert not (np.abs(drawn.astype(int) - vector.astype(int)).max(axis = 2) > 80).any()


def test_stamped_order_holds_across_sizes():
    # A later small disc lies over an earlier large one, whatever order the sizes are handled in
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'poster')
    ax.scatter(np.zeros(60), np.zeros(60), s = np.r_[np.full(59, 400.0), 30.0], color = 'a0', edge = ('white', 1.0))
    arr = pixels(fig, 144)
    assert (arr.min(axis = 2) > 200).any()


@pytest.mark.parametrize('marker', ['s', 'D', '^', 'v', 'X', 'P', '*'])
@pytest.mark.parametrize('name', NAMES)
def test_stamped_markers_match_vector(name, marker):
    rng = np.random.default_rng(1)
    x, y = rng.uniform(size = 60), rng.uniform(size = 60)
    fig, ax = vc.subplots(figsize = (4, 4), palette = name)
    ax.scatter(x * 30, y * 30, s = 30, marker = marker)
    canvas = fig._canvas(stamp_dpi = 144.0)
    assert any(op['kind'] == 'image' and op.get('mark') for op in canvas.ops)
    stamped = raster.render(canvas.ops, fig.width, fig.height, 2.0, 2.0, (1.0, 1.0, 1.0))
    old = vc.marks.STAMP_MIN
    vc.marks.STAMP_MIN = 10 ** 9
    try:
        canvas = fig._canvas(stamp_dpi = 144.0)
    finally:
        vc.marks.STAMP_MIN = old
    assert not any(op['kind'] == 'image' for op in canvas.ops)
    vector = raster.render(canvas.ops, fig.width, fig.height, 2.0, 2.0, (1.0, 1.0, 1.0))
    # Ink in the same places, whichever way it was laid down
    assert np.mean(np.abs(stamped.astype(float) - vector.astype(float))) < 2.5


def test_many_sizes_stay_vector():
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'poster')
    ax.scatter(np.arange(60.0), np.arange(60.0), s = np.arange(60.0) + 5.0, marker = '^')
    assert not any(op['kind'] == 'image' for op in fig._canvas(stamp_dpi = 144.0).ops)


def test_shadow_is_cropped_and_stays_on_the_grid():
    fig, ax = vc.subplots(figsize = (4, 4), palette = 'aura')
    ax.bar(['a', 'b'], [1.0, 2.0])
    # For PDF and SVG, an image at no more than SHADOW_DPI, on that resolution's own pixels and smaller than the page
    op = fig._shadow_op(300.0)
    a, _, _, d, e, f = op['ctm']
    sc = SHADOW_DPI / 72.0
    assert op['w'] < fig.width * sc and op['h'] < fig.height * sc
    for value, size in ((a * sc, op['w']), (d * sc, op['h'])):
        assert abs(value - size) < 1e-6
    assert abs(e * sc - round(e * sc)) < 1e-6 and abs(f * sc - round(f * sc)) < 1e-6
    assert len(op['alpha']) == op['w'] * op['h'] and len(op['rgb']) == 3 * op['w'] * op['h']
    # For PNG, a layer on the output's own pixels, as much smaller than the page
    top, left, planes = fig._shadow_under(300.0)
    assert planes.shape[1] < fig.height * 300 / 72 and planes.shape[2] < fig.width * 300 / 72


def test_shadow_does_not_wrap_around_the_page():
    # A mark at the very bottom of the page casts its shadow off the page, not back in at the top
    fig = vc.Figure(4, 4, palette = 'aura')
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0)).off()
    ax.bar([0, 1], [1.0, 1.0], width = 1.0)
    ax.set_ylim(0.0, 3.0)
    arr = pixels(fig, 100)
    assert arr[:10].min() == 255


@pytest.mark.parametrize('build', [lambda ax: ax.plot([], []), lambda ax: ax.hist([]),
                                   lambda ax: ax.bar([1, 2], [0, 0]), lambda ax: ax.plot([1, np.nan], [np.nan, 1]),
                                   lambda ax: ax.plot([1, 2]).set_xlim(5, 5), lambda ax: ax.plot([1, 2]).set_ylim(0, 0),
                                   lambda ax: ax.plot([1, 10]).set_yscale('log').set_ylim(0, 10),
                                   lambda ax: ax.plot([1, 10]).set_xscale('log').set_xlim(-1, 0)])
def test_data_or_limits_without_a_range_still_draw(tmp_path, build):
    for ext in ('png', 'pdf', 'svg'):
        fig, ax = vc.subplots(figsize = (3, 2))
        build(ax)
        fig.save(tmp_path / f'a.{ext}', dpi = 50)
        for lim in (ax.xlim, ax.ylim):
            assert np.isfinite(lim).all() and lim[0] != lim[1]


def test_bars_of_no_height_stand_on_the_axis():
    fig, ax = vc.subplots()
    ax.bar([1, 2], [0, 0])
    fig._canvas()
    assert ax.ylim == (0.0, 1.0)


def test_log_limit_keeps_the_end_that_is_valid():
    fig, ax = vc.subplots()
    ax.plot([1, 10]).set_yscale('log').set_ylim(0, 100)
    fig._canvas()
    assert 0 < ax.ylim[0] < 1 and ax.ylim[1] == 100


def test_bad_input_fails_where_it_is_given():
    _, ax = vc.subplots()
    for call, message in ((lambda: ax.plot([1, 2, 3], [1, 2]), 'same length'),
                          (lambda: ax.scatter([1, 2, 3], [1, 2]), 'same length'),
                          (lambda: ax.set_xscale('symlog'), 'linear'), (lambda: ax.set_yscale('symlog'), 'linear'),
                          (lambda: ax.set_xlim(np.nan, 1), 'finite'), (lambda: ax.set_ylim(0, np.inf), 'finite'),
                          (lambda: ax.heatmap(np.zeros((0, 0))), 'one cell')):
        with pytest.raises(ValueError, match = message):
            call()


def test_short_hex_colors():
    pal = get_palette('aura')
    assert pal.color('#abc') == pal.color('#AABBCC')
    with pytest.raises(ValueError, match = 'Unknown color'):
        pal.color('bad')


def test_clustermap_needs_no_scipy():
    with patch.dict(sys.modules, {'scipy': None, 'scipy.cluster': None, 'scipy.cluster.hierarchy': None}):
        fig, heat = vc.clustermap(np.random.default_rng(2).normal(size = (6, 4)), palette = 'aura')
        assert sorted(fig.row_order) == list(range(6)) and fig.to_png(36.0)[:4] == b'\x89PNG'


def test_linkage_matches_scipy():
    pytest.importorskip('scipy')
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import pdist
    rng = np.random.default_rng(4)
    m = rng.normal(size = (40, 6))
    # Canberra gives exactly 1 per coordinate of opposite signs, and so exact ties, which either order may take
    raw = rng.gamma(1.0, 1.0, (40, 6))
    for metric in vc.figure.METRICS:
        data = raw if metric in ('jensenshannon', 'canberra') else m
        for method in vc.figure.LINKAGES:
            if method in ('centroid', 'median', 'ward') and metric != 'euclidean':
                continue
            ours = vc.linkage(data, method, metric, optimal_ordering = False)
            theirs = linkage(pdist(data, metric), method)
            assert np.array_equal(ours[:, [0, 1, 3]], theirs[:, [0, 1, 3]]), (metric, method)
            assert np.allclose(ours[:, 2], theirs[:, 2], rtol = 1e-12), (metric, method)
    drawn, theirs = vc.figure._tree(vc.linkage(m)), dendrogram(vc.linkage(m), no_plot = True)
    assert drawn['leaves'] == theirs['leaves'] and drawn['icoord'] == theirs['icoord']
    assert np.allclose(drawn['dcoord'], theirs['dcoord'], rtol = 1e-15)
    rows = lambda u, v: np.abs(u - v).sum()
    assert np.array_equal(vc.linkage(m[:12], 'complete', rows, False), linkage(m[:12], 'complete', 'cityblock'))


def test_optimal_order_is_the_best_the_tree_allows():
    from itertools import product
    rng = np.random.default_rng(7)
    for trial in range(60):
        n, method = int(rng.integers(3, 10)), vc.figure.LINKAGES[trial % 7]
        m = rng.normal(size = (n, 3))
        d = np.sqrt(((m[:, None] - m[None]) ** 2).sum(-1))
        z = vc.linkage(m, method, optimal_ordering = False)
        def leaves(turn):
            turned = z.copy()
            turned[turn, :2] = turned[turn, 1::-1]
            return vc.figure._tree(turned)['leaves']
        cost = lambda order: d[order[:-1], order[1:]].sum()
        best = min(cost(leaves(np.array(t, bool))) for t in product([False, True], repeat = n - 1))
        ordered = vc.linkage(m, method)
        assert cost(vc.figure._tree(ordered)['leaves']) == pytest.approx(best, abs = 1e-12)
        assert np.array_equal(np.sort(ordered[:, :2], 1), z[:, :2]) and np.array_equal(ordered[:, 2:], z[:, 2:])


def test_a_long_chain_clusters_without_recursion():
    # Each point a little farther from the last, so single linkage makes a chain as deep as the data is long
    x = np.cumsum(np.linspace(1.0, 2.0, 1500))[:, None]
    fig, heat = vc.clustermap(np.hstack([x, x]), col_cluster = False, method = 'single', yticklabels = False)
    assert fig.row_order in (list(range(1500)), list(range(1499, -1, -1)))


def test_linkage_says_what_it_cannot_do():
    m = np.random.default_rng(1).normal(size = (5, 3))
    for kwargs, match in (({'method': 'nearest'}, 'Unknown method'), ({'metric': 'hamming'}, 'Unknown metric'),
                          ({'method': 'ward', 'metric': 'cityblock'}, 'euclidean')):
        with pytest.raises(ValueError, match = match):
            vc.linkage(m, **kwargs)
    with pytest.raises(ValueError, match = 'undefined'):
        vc.linkage(np.vstack([m, np.ones(3)]), metric = 'correlation')
    with pytest.raises(ValueError, match = 'negative'):
        vc.linkage(m, metric = 'jensenshannon')
    with pytest.raises(ValueError, match = 'finite'):
        vc.linkage(np.where(np.eye(5, 3) > 0, np.nan, m))


def test_subplots_returns_axes_as_matplotlib_does():
    assert isinstance(vc.subplots()[1], vc.Axes)
    for shape in ((1, 3), (3, 1)):
        fig, line = vc.subplots(*shape)
        assert line.shape == (3,) and list(line) == fig.axes and isinstance(line[2], vc.Axes)
    fig, grid = vc.subplots(2, 3)
    assert grid.shape == (2, 3) and grid[0, 1] is grid[0][1] is fig.axes[1]
    assert list(grid.flat) == list(grid.ravel()) == fig.axes
    _, (left, right) = vc.subplots(1, 2)
    left.plot([1, 2])
    right.plot([1, 2])


def test_marker_forms_in_pdf():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size = 500), rng.normal(size = 500)
    for name in NAMES:
        fig, ax = vc.subplots(palette = name)
        ax.scatter(x, y, s = 20)
        small = fig.to_pdf()
        assert small.startswith(b'%PDF') and b'/Subtype /Form' in small


def test_varied_sizes_in_pdf_are_paths():
    fig, ax = vc.subplots(palette = 'poster')
    ax.scatter(np.arange(100.0), np.arange(100.0), s = np.arange(100.0) + 5.0)
    assert b'/Subtype /Form' not in fig.to_pdf()


@pytest.mark.parametrize('name', NAMES)
def test_scalars_and_missing_values_draw_in_every_format(name):
    calls = [lambda ax: ax.bar(1, 2), lambda ax: ax.barh(1, 2), lambda ax: ax.stem(1, 2), lambda ax: ax.scatter(1, 2),
             lambda ax: ax.fill_between([], [], []), lambda ax: ax.bar([0, 1, 2], [1, np.nan, 2]),
             lambda ax: ax.barh([0, 1, 2], [1, np.inf, 2]), lambda ax: ax.fill_between([0, 1, 2, 3], [1, np.nan, 2, 3]),
             lambda ax: ax.stem([0, 1, 2], [1, np.nan, 2]), lambda ax: ax.errorbar([0, 1, 2], [1, np.nan, 2], .1),
             lambda ax: ax.hlines([0, np.nan], [0, 0], 1), lambda ax: ax.vlines([0, np.nan], [0, 0], 1),
             lambda ax: ax.ridgeline(np.arange(4.0), [[0, 1, np.nan, 0], [0, 0, 0, 0]], ['a', 'b']),
             lambda ax: ax.arrow(0, 0, np.nan, 1), lambda ax: ax.axhline(np.nan), lambda ax: ax.axvline(np.nan),
             lambda ax: ax.axvspan(np.nan, 1), lambda ax: ax.axhspan(np.nan, 1), lambda ax: ax.text(np.nan, 1, 'a'),
             lambda ax: ax.annotate('a', (1, np.nan)), lambda ax: ax.scatter([0, 1], [0, 1], c = [np.nan, np.nan]),
             lambda ax: ax.contour(np.arange(3.0), np.arange(3.0), np.full((3, 3), np.nan)),
             lambda ax: ax.heatmap(np.full((3, 3), np.nan), colorbar = True),
             lambda ax: ax.boxplot([[0.0, 10.0]], whis = 0), lambda ax: ax.scatter([0, 1], [0, 1], s = -1.0),
             lambda ax: ax.violinplot([[np.nan, 1.0], [], [np.inf, 1.0, 2.0]]), lambda ax: ax.stripplot([[np.nan]])]
    for call in calls:
        fig, ax = vc.subplots(figsize = (3, 2), palette = name)
        call(ax)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert fig.to_png(36.0)[:4] == b'\x89PNG' and fig.to_pdf()[:4] == b'%PDF' and '<svg' in fig.to_svg()


def test_zooming_leaves_no_label_off_the_page():
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.bar(['a', 'b', 'c', 'd', 'e'], [3, 5, 2, 8, 6])
    ax.annotate('far', (0, 3), (10, 10))
    ax.annotate('kept', (0, 3), (10, 10), clip = False)
    ax.annotate('near', (3, 8), (10, 10))
    ax.set_xlim(1.5, 3.5)
    shown = {op['text'] for op in fig._canvas().ops if op['kind'] == 'text'}
    # Only the categories within the limits take ticks, and a label whose point left them goes, as in matplotlib
    assert ax.xlabels == ['c', 'd'] and {'c', 'd', 'near', 'kept'} <= shown and not {'a', 'b', 'e', 'far'} & shown
    # Heights that add up past the largest float, of which numpy warns, leave their bar out rather than reach
    # glycorender
    fig, ax = vc.subplots(figsize = (3, 2))
    with np.errstate(over = 'ignore'):
        ax.stacked_bar(['a', 'b'], [[1e308, 1e308], [1.0, 2.0]])
        assert fig.to_png(36.0)[:4] == b'\x89PNG'
    with pytest.raises(ValueError, match = 'one label per curve'):
        vc.subplots()[1].ridgeline(np.arange(3.0), [], ['a', 'b'])


def test_a_nan_breaks_a_line_and_a_band():
    fig, ax = vc.subplots(palette = 'poster')
    ax.plot([0, 1, 2, 3, 4, 5], [1, 2, np.nan, 3, 2, 1])
    ax.fill_between([0, 1, 2, 3], [1, np.nan, 2, 3])
    c = fig._canvas()
    lines = [op for op in c.ops if op['kind'] == 'path' and op['stroke'] and op.get('mark')]
    assert sum(len([s for s in op['path'] if s[0] == 'm']) for op in lines) == 2
    bands = [op for op in c.ops if op['kind'] == 'path' and op['fill'] and op.get('mark')]
    assert len(bands) == 1


def test_ticks_on_tiny_and_crowded_ranges_stay_apart():
    assert nice_ticks(1e-12, 5e-12)[:2] == pytest.approx([1e-12, 2e-12], rel = 1e-6)
    assert nice_ticks(0, 0.3) == [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    labels = tick_labels([1234567.0, 1234568.0, 1234569.0])
    assert len(set(labels)) == 3
    assert fmt(999900.0) == '10^{6}' and fmt(-999900.0) == '-10^{6}'
    assert len(set(tick_labels([1000.001, 1000.002]))) == 2
    fig, ax = vc.subplots(figsize = (3, 2))
    ax.plot([0, 1, 2], [1e-12, 3e-12, 5e-12])
    ax.set_xticks([0.5, 0.5, 1.0], ['a', 'b', 'c'], 90)
    ax.set_yticks([1e-12, 1e-12])
    assert fig.to_png(36.0)[:4] == b'\x89PNG'


def test_log_axes_leave_out_what_they_cannot_show():
    fig, ax = vc.subplots()
    ax.bar([0, 1, 2], [1, 10, 100])
    ax.set_yscale('log')
    ax._limits()
    assert 0.5 < ax.ylim[0] < 1.0 and ax.yticks == [1.0, 10.0, 100.0]
    fig, ax = vc.subplots()
    ax.plot([0, 1, 2], [2, 3, 4])
    ax.set_yscale('log')
    ax._limits()
    assert ax.ylim[1] < 5.0 and len(ax.yticks) >= 2
    fig, ax = vc.subplots()
    ax.plot([0, 1], [-1, -2])
    ax.set_yscale('log')
    ax._limits()
    assert ax.ylim[0] < 1.0 and 10.0 < ax.ylim[1] < 20.0
    # A bar's gradient runs from the bottom of the axes, not from far below the page
    fig, ax = vc.subplots(palette = 'lumen')
    ax.bar([0], [100])
    ax.bar([1], [1])
    ax.set_yscale('log')
    ops = fig._canvas().ops
    assert all(y > 0 for op in ops if op['kind'] == 'path' and op.get('mark') for s in op['path'] for y in s[2::2])


def test_a_mapped_color_survives_style_and_size():
    rng = np.random.default_rng(0)
    x, y, z = rng.normal(size = 40), rng.normal(size = 40), rng.normal(size = 40)
    fig, ax = vc.subplots(palette = 'poster')
    ax.scatter(x, y, hue = z, size = rng.uniform(1, 9, 40))
    assert len({a['rgb'] for a in ax.artists}) > 5 and sum(len(a['x']) for a in ax.artists) == 40
    fig, ax = vc.subplots(palette = 'poster')
    ax.scatter(x, y, c = z, style = ['a', 'b'] * 20, legend = False)
    assert sum(len(a['x']) for a in ax.artists) == 40 and {a['marker'] for a in ax.artists} == {'o', 'X'}
    assert ax._legend_opts is None


def test_a_marker_holds_without_a_style():
    fig, ax = vc.subplots()
    ax.scatter([0, 1], [0, 1], hue = ['a', 'b'], marker = 's')
    assert {a['marker'] for a in ax.artists} == {'s'}


def test_hist_bars_take_the_width_of_their_bins():
    fig, ax = vc.subplots()
    ax.hist([0.5, 1.5, 3.0, 10.0], bins = [0, 1, 2, 5, 20])
    assert ax.artists[0]['w'] == pytest.approx(np.array([1, 1, 3, 15]) * 0.94)
    fig, ax = vc.subplots()
    ax.bar([0, 1, 3], [1, 2, 3], width = [0.5, 1, 2])
    assert fig.to_png(36.0)[:4] == b'\x89PNG'


def test_needle_tops_stay_clear_of_neighbors():
    def top_span(**kw):
        fig, ax = vc.subplots(palette = 'couture')
        ax.bar([0, 1, 2], [1, 2, 3], **kw)
        tops = [op for op in fig._canvas().ops if op['kind'] == 'path' and op['stroke'] and op.get('mark')]
        return (tops[1]['path'][1][1] - tops[1]['path'][0][1]) / float(ax._tx(1) - ax._tx(0))
    assert top_span() == pytest.approx(0.25 * 2.4)
    # Tops of wider bars leave half the gap free, so that two never meet as one line
    assert top_span(width = 0.4) == pytest.approx(0.7)
    assert top_span(width = 1.0) == pytest.approx(1.0)


def test_negative_bars_keep_their_base_at_zero():
    fig, ax = vc.subplots(palette = 'lumen')
    ax.bar([0], [-1.0])
    ax.bar([1], [1.0])
    down, up = [op['fill_grad'][1] for op in fig._canvas().ops if op.get('fill_grad') and op.get('mark')]
    assert down[1] > down[3] and up[1] < up[3]


@pytest.mark.parametrize('cells', [(3, 3), (60, 60)])
def test_heatmap_follows_its_limits(cells):
    m = np.arange(float(cells[0] * cells[1])).reshape(cells)
    def drawn(change):
        fig, ax = vc.subplots(figsize = (3, 3), palette = 'couture')
        ax.heatmap(m, cmap = 'sequential')
        change(ax)
        ax.off()
        return pixels(fig), fig, ax
    plain, fig, ax = drawn(lambda ax: None)
    flipped, fig, ax = drawn(lambda ax: ax.invert_yaxis())
    x0, y0, w, h = ax.rect
    upper, lower = int(fig.height - y0 - h * 0.75), int(fig.height - y0 - h * 0.25)
    col = int(x0 + w / 2)
    assert plain[upper, col].sum() > plain[lower, col].sum()
    assert flipped[upper, col].sum() < flipped[lower, col].sum()


def test_annotated_heatmap_shows_the_cells_in_view():
    fig, ax = vc.subplots(figsize = (3, 3))
    ax.heatmap(np.arange(9.0).reshape(3, 3), annot = True, fmt = '.0f')
    ax.set_xlim(1, 2)
    fig.layout()
    assert len([a for a in ax.artists if a['kind'] == 'text' and a['clip']]) == 9
    with patch('viscose.text.draw', wraps = vc.text.draw) as draw:
        fig._canvas()
    shown = [call.args[3] for call in draw.call_args_list]
    assert '1' in shown and '4' in shown and '7' in shown and '0' not in shown and '8' not in shown


def test_turned_labels_turn_back_when_there_is_room():
    fig, ax = vc.subplots(figsize = (2, 2))
    ax.bar(['a long category', 'another long one'], [1, 2])
    fig.layout()
    assert ax.xrot == 90.0 and ax._xrot == 0.0
    fig.set_size(12, 2).layout()
    assert ax.xrot == 0.0


def test_saving_twice_gives_the_same_file():
    for name in NAMES:
        fig, ax = vc.subplots(figsize = (3, 2), palette = name)
        ax.bar(['a long category', 'another long one', 'and a third'], [1, 2, 3], label = 'bars')
        ax.annotate('a very long annotation at the edge', (2, 3))
        ax.legend('below')
        # Gradients take their ids from a counter across the process
        first = re.sub(r'grad\d+', 'grad', fig.to_svg())
        fig.to_png(36.0)
        ax.get_xlim()
        assert re.sub(r'grad\d+', 'grad', fig.to_svg()) == first


def test_get_xlim_leaves_a_settled_page_alone():
    fig, ax = vc.subplots(figsize = (2, 2))
    ax.bar([str(i) * 6 for i in range(30)], np.arange(30.0))
    fig.layout()
    settled = list(ax.xticks)
    ax.get_xlim()
    assert ax.xticks == settled


def test_room_on_the_right_is_shared_in_order():
    rng = np.random.default_rng(0)
    fig, ax = vc.subplots(figsize = (6, 4), palette = 'lumen')
    ax.scatter(rng.normal(size = 30), rng.normal(size = 30), hue = rng.normal(size = 30), size = rng.uniform(1, 9, 30))
    ax.colorbar('Score')
    fig.layout()
    x0, _, w, _ = ax.rect
    with patch('viscose.marks.polygon', wraps = marks.polygon) as bar:
        fig._canvas()
    legend_right = x0 + w + 16.0 + ax._legend_grid()[1][0]
    bars = [min(call.args[1]) for call in bar.call_args_list if len(call.args) > 5 and call.args[5] is not None]
    assert max(bars) >= legend_right and max(bars) < fig.width


def test_axis_names_clear_a_spine_without_tick_labels():
    fig, ax = vc.subplots(figsize = (3, 2), palette = 'couture')
    ax.plot([0, 1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    fig.layout()
    with patch('viscose.text.draw', wraps = vc.text.draw) as draw:
        fig._canvas()
    spots = {call.args[3]: (call.args[1], call.args[2]) for call in draw.call_args_list}
    x0, y0, _, _ = ax.rect
    off = fig.pal.spine_offset
    assert spots['X'][1] < y0 - off and spots['X'][1] > 8 and spots['Y'][0] < x0 - off and spots['Y'][0] > 6


def test_several_lines_take_their_room():
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.plot([0, 1])
    margins = ax._limits() or ax._margins()
    ax.set_xlabel('one\ntwo')
    ax.set_ylabel('one\ntwo')
    ax.set_title('one\ntwo')
    grown = ax._margins()
    assert grown[0] > margins[0] and grown[2] > margins[2] and grown[3] > margins[3]
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.bar(['a\nb', 'c\nd'], [1, 2])
    ax._limits()
    assert ax._xtick_height() > 2 * ax._tick_sizes()[0]
    # A block of lines sits where va says, as a whole
    with patch('viscose.text.draw', wraps = vc.text.draw) as draw:
        canvas = pdfwrite.Canvas(BytesIO(), pagesize = (100, 100))
        vc.text.draw(canvas, 50, 50, 'a\nb\nc', 10, (0, 0, 0), va = 'center')
    ys = [call.args[2] for call in draw.call_args_list if call.args[3] in 'abc']
    assert ys[1] == pytest.approx(50) and ys[0] > 50 > ys[2]


def test_long_axis_names_shrink_then_grow_the_page():
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.plot([0, 1])
    ax.set_xlabel('A name that is a little too long for this small figure, as they can be')
    fig.layout()
    with patch('viscose.text.draw', wraps = vc.text.draw) as draw:
        fig._canvas()
    size = next(call.args[4] for call in draw.call_args_list if call.args[3].startswith('A name'))
    assert size < fig.pal.label_size
    assert width(ax.xlabel, size) <= fig.width
    fig, ax = vc.subplots(figsize = (2, 2))
    ax.plot([0, 1])
    ax.set_ylabel('A name that would not fit this figure even at the smallest size that can be read')
    fig.layout()
    assert fig.height > 2 * 72.0


def test_mistakes_fail_at_the_call_with_a_clear_message():
    fig, ax = vc.subplots()
    with pytest.raises(ValueError, match = 'marker'):
        ax.scatter([0], [0], marker = 'x')
    with pytest.raises(ValueError, match = 'marker'):
        ax.plot([0, 1], marker = 'x')
    with pytest.raises(ValueError, match = 'marker'):
        ax.scatter([0], [0], style = ['a'], markers = ['x'])
    with pytest.raises(ValueError, match = 'legend'):
        ax.legend('center')
    with pytest.raises(ValueError, match = 'colorbar'):
        ax.colorbar(loc = 'left')
    with pytest.raises(ValueError, match = 'one label each'):
        ax.set_xticks([0, 1], ['a'])
    with pytest.raises(ValueError, match = 'rows and columns'):
        ax.heatmap([1.0, 2.0])
    with pytest.raises(ValueError, match = 'one label each'):
        ax.heatmap(np.eye(2), xticklabels = ['a'])
    with pytest.raises(ValueError, match = 'same length'):
        ax.stem([0, 1], [1])
    with pytest.raises(ValueError, match = 'Unknown color'):
        fig.pal.color('a9')
    with pytest.raises(ValueError, match = 'bar'):
        vc.Palette('typo', ['#000000'] * 4, ['#000000'] * 4, '#000000', '#000000', '#000000', bar = 'neddle')
    with pytest.raises(ValueError, match = 'four shades'):
        vc.Palette('short', ['#000000'] * 3, ['#000000'] * 4, '#000000', '#000000', '#000000')
    fig, ax = vc.subplots()
    ax.plot([0, 1])
    ax.colorbar()
    with pytest.raises(ValueError, match = 'color scale'):
        fig.to_svg()


def test_color_none_draws_nothing():
    for name in NAMES:
        fig, ax = vc.subplots(figsize = (3, 2), palette = name)
        ax.bar([0, 1], [1, 2], color = ['a1', 'none'], label = 'kept')
        ax.scatter([0, 1], [0, 1], color = 'none', label = 'gone')
        ax.vlines([0, 1], 0, 1, color = ['none', 'a1'])
        ax.legend()
        assert fig.to_png(36.0)[:4] == b'\x89PNG' and [s[0] for s in ax.legend_items] == ['kept']


def test_arrays_of_objects_are_numbers():
    fig, ax = vc.subplots()
    ax.plot(np.array([1, 2, 3], dtype = object), np.array([1.5, 2.5, 3.5], dtype = object))
    ax._limits()
    assert not ax._cats['x'] and not ax._cats['y'] and ax.artists[0]['x'].dtype == float


def test_image_takes_gray_and_floats():
    fig, ax = vc.subplots(figsize = (2, 2))
    ax.plot([0, 1], [0, 1])
    ax.image(np.array([[0.0, 1.0], [1.0, 0.0]]), 0.5, 0.5, 20, 20)
    ax.image(np.array([[0, 255], [255, 0]], dtype = np.uint8), 0.5, 0.5, 20, 20)
    assert ax.artists[-1]['rgb'] == ax.artists[-2]['rgb'] == bytes([0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0])


def test_asymmetric_errors_and_horizontal_spans():
    fig, ax = vc.subplots()
    ax.errorbar([0, 1], [1, 2], [[0.1, 0.2], [0.3, 0.4]])
    ax.axhspan(5, 6, label = 'band')
    ax._limits()
    assert ax.artists[0]['lo'] == pytest.approx([0.9, 1.8]) and ax.artists[0]['hi'] == pytest.approx([1.3, 2.4])
    assert ax.ylim[1] > 6.0 and ax.legend_items[0][0] == 'band'


def test_clustermap_of_little_or_missing_data():
    for shape in ((1, 4), (4, 1), (1, 1)):
        fig, heat = vc.clustermap(np.arange(float(np.prod(shape))).reshape(shape), palette = 'couture')
        assert fig.to_png(36.0)[:4] == b'\x89PNG'
    gappy = np.eye(3)
    gappy[0, 1] = np.nan
    with pytest.raises(ValueError, match = 'finite'):
        vc.clustermap(gappy)
    fig, heat = vc.clustermap(gappy, row_cluster = False, col_cluster = False)
    assert fig.to_png(36.0)[:4] == b'\x89PNG'


def test_any_background_color():
    fig, ax = vc.subplots(figsize = (1, 1))
    assert fig.to_rgba(72.0, background = '#000000')[0, 0, :3].tolist() == [0, 0, 0]
    assert fig.to_rgba(72.0, background = (1.0, 1.0, 1.0))[0, 0, :3].tolist() == [255, 255, 255]
    assert fig.to_rgba(72.0, background = None)[0, 0, 3] == 0
    assert fig.pal.groups(2, 0) == fig.pal.groups(2)


def test_a_page_of_any_color():
    dark = vc.Palette('night', ['#F7C6B8', '#EC5B3F', '#B53D25', '#7A2A1A'],
                      ['#C2CFF7', '#3E63DD', '#2F4CB0', '#223576'], '#E8EAF0', '#8C92A3', '#5C6273', point = 'cut',
                      ridge = 'deep', paper = '#171A21')
    assert dark.css('paper') == '#171A21' and vc.palette('aura').css('paper') == '#FFFFFF'
    assert dark.on('#FFFFFF') == 'black' and dark.on('#000000') == 'white' and vc.palette('aura').on('#FFFFFF') == 'ink'
    assert np.allclose(dark.diverging(0.5), dark.color('paper'))
    rng = np.random.default_rng(0)
    fig, axes = vc.subplots(1, 3, figsize = (8, 3), palette = dark)
    axes[0].scatter(rng.normal(size = 60), rng.normal(size = 60), s = 30, label = 'points')
    axes[0].annotate('a name', (0.0, 0.0))
    axes[0].legend('upper right')
    axes[1].ridgeline(np.linspace(0, 1, 40), [np.sin(np.linspace(0, 3, 40))] * 3)
    axes[2].heatmap(rng.normal(size = (4, 4)), annot = True)
    px = fig.to_rgba(72.0)
    assert px[0, 0, :3].tolist() == [0x17, 0x1A, 0x21]
    # A white ring, ridge, or halo would be the brightest thing on such a page
    assert not (px[..., :3] > 250).all(axis = 2).any()
    assert fig.to_rgba(72.0, background = None)[0, 0, 3] == 0
    assert fig.to_png(72.0)[:4] == b'\x89PNG'
    assert 'fill="#171A21"' in fig.to_svg()
    # The page's color lies under everything in a PDF, whose page is otherwise white
    with patch.object(marks, 'polygon', wraps = marks.polygon) as drawn:
        fig.to_pdf()
    assert any(isinstance(c.args[1], list) and c.args[1] == [0.0, fig.width, fig.width, 0.0]
               and c.args[3] == dark.color('paper') for c in drawn.call_args_list)
    # A soft shadow over a dark page shows as a glow, and fails in no format
    glow = vc.Palette('glow', dark.a, dark.b, dark.ink, dark.muted, dark.faint, shadow = 0.5, paper = dark.paper)
    fig, ax = vc.subplots(figsize = (2, 2), palette = glow)
    ax.bar([0, 1], [1, 2])
    assert fig.to_png(72.0)[:4] == b'\x89PNG' and fig.to_pdf()[:4] == b'%PDF' and '<svg' in fig.to_svg()


@pytest.mark.parametrize('name', NAMES)
def test_every_palette_has_a_dark_version(name):
    from viscose.palettes import DARK_L, _oklch
    light = vc.get_palette(name)
    dark = light.dark()
    assert dark.is_dark and not light.is_dark and dark.name == name + '-dark' and light.paper == '#FFFFFF'
    assert dark.dark() is dark and light.dark() is dark and vc.get_palette(name + '-dark') is dark
    lum = lambda c: float(np.dot(dark.color(c), (0.2126, 0.7152, 0.0722)))
    # Shades run from the strongest against the page to the faintest, all clear of it, and the text is lighter still
    for k in 'ab':
        shades = [lum(f'{k}{i}') for i in range(4)]
        assert shades == sorted(shades, reverse = True) and shades[3] > 4 * lum('paper')
        assert all(_oklch(dark.color(f'{k}{i}'))[0] > DARK_L[0] - 0.01 for i in range(4))
    assert lum('ink') > lum('muted') > lum('faint') > lum('paper') and dark.on('ink') == 'black'
    assert np.allclose(dark.diverging(0.5), dark.color('paper'))
    # The page is a near-black in the main hue, or the color given, such as an app's own surface
    assert light.dark('#1E1E1E').css('paper') == '#1E1E1E' and lum('paper') < 0.1
    # No orange or gold darkens into olive or brown: warm shades keep a red share well above their blue one
    for c in {'aura': (), 'ember': dark.a[2:]}.get(name, dark.b):
        r, g, b = dark.color(c)
        assert r > g > b and r - b > 0.3
    fig, ax = vc.subplots(figsize = (3, 2), palette = dark)
    ax.bar([0, 1, 2], [1, 2, 3], color = ['a1', 'b1', 'a3'])
    ax.scatter([0, 1, 2], [2, 1, 3], s = 60)
    ax.plot([0, 1, 2], [1, 3, 2], label = 'line')
    ax.legend()
    px = fig.to_rgba(72.0)
    assert px[0, 0, :3].tolist() == [int(dark.css('paper')[i:i + 2], 16) for i in (1, 3, 5)]
    assert fig.to_pdf()[:4] == b'%PDF' and f'fill="{dark.paper}"' in fig.to_svg()


def test_dark_settings_replace_what_is_derived():
    pal = vc.Palette('mine', ['#14213D', '#27477E', '#5C85C5', '#C4D5EE'], ['#8F5B00', '#D08C00', '#F2B83B', '#FBE5B0'],
                     '#14213D', '#5A6478', '#E6EAF1',
                     dark_settings = {'b': ['#FFE2A0', '#F2B83B', '#C98A1A', '#8F6010'], 'title_color': '#F2B83B'})
    dark = pal.dark()
    assert dark.b == ['#FFE2A0', '#F2B83B', '#C98A1A', '#8F6010'] and dark.title_color == '#F2B83B'
    assert dark.a != pal.a and dark.dark_settings == {} and dark.is_dark
    # An already dark palette stays as it is
    night = vc.Palette('night', dark.a, dark.b, dark.ink, dark.muted, dark.faint, paper = '#101010')
    assert night.dark() is night


def test_dark_mode_turns_every_palette_dark():
    module = sys.modules['viscose.palettes']
    before, library, mode = list(module._default), list(module._library), list(module._dark)
    try:
        module._default[:] = ['lumen', False]
        vc.default_palette('aura')
        vc.dark_mode(True)
        assert vc.subplots()[0].pal.name == 'aura-dark' and vc.subplots(palette = 'poster')[0].pal.name == 'poster-dark'
        # A user's choice made in dark mode is the light palette's, so that it stays when the mode ends
        vc.set_palette('couture')
        assert module._default[0] == 'couture' and vc.subplots()[0].pal.name == 'couture-dark'
        assert vc.get_palette(None, vc.get_palette('lumen')).name == 'couture-dark'
        assert vc.dark_mode(True, paper = '#202124') == (True, None)
        assert vc.subplots()[0].pal.paper == '#202124'
        previous = vc.dark_mode(False)
        assert previous == (True, '#202124') and not vc.subplots()[0].pal.is_dark
        vc.dark_mode(*previous)
        assert vc.subplots()[0].pal.paper == '#202124'
        # A library's own palette, passed as an instance, turns dark too
        vc.set_palette(None)
        assert vc.get_palette(None, module.LUMEN).name == 'lumen-dark'
        vc.dark_mode(False)
        assert vc.subplots()[0].pal.name == 'aura' and vc.subplots(palette = 'lumen-dark')[0].pal.is_dark
        with pytest.raises(ValueError, match = 'each also with -dark'):
            vc.get_palette('dusk-dark')
    finally:
        module._default[:], module._library[:], module._dark[:] = before, library, mode


def test_a_figure_in_dark_mode_equals_one_drawn_in_the_dark_palette():
    module = sys.modules['viscose.palettes']
    mode = list(module._dark)
    try:
        vc.dark_mode(True)
        fig = all_marks('lumen')
        vc.dark_mode(False)
        assert fig.to_png(72.0) == all_marks('lumen-dark').to_png(72.0)
        assert fig.in_palette('aura-dark').to_png(72.0) == all_marks('aura-dark').to_png(72.0)
    finally:
        module._dark[:] = mode


def test_a_dark_sphere_is_lit_from_above():
    pal = vc.get_palette('lumen').dark()
    rim, base, spot = (layer[3] for layer in marks._layers(pal, np.zeros(1), np.zeros(1), np.full(1, 5.0),
                                                           pal.color('a1'), None))
    lum = lambda c: float(np.dot(c, (0.2126, 0.7152, 0.0722)))
    assert lum(rim) < lum(base) < lum(spot)


@pytest.mark.parametrize('n, dpi', [(10, 72.0), (200, 72.0), (200, None)])
def test_hollow_rings(n, dpi):
    rng = np.random.default_rng(0)
    for name in NAMES:
        fig, ax = vc.subplots(figsize = (2, 2), palette = name)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.scatter(rng.uniform(0.1, 0.9, n), rng.uniform(0.1, 0.9, n), s = 400 if n == 10 else 40, color = 'none',
                   edge = ('#FF0000', 1.5), label = 'none in the legend')
        ax.scatter([0.5], [0.5], s = 900, color = 'none', edge = ('#0000FF', 1.0), z = 9)
        assert not ax.legend_items
        px = fig.to_rgba(144.0 if dpi else 72.0)
        r, g, b = (px[..., k].astype(int) for k in range(3))
        assert ((r > 200) & (g < 80) & (b < 80)).any() and ((b > 200) & (g < 80) & (r < 80)).any()
        assert fig.to_pdf()[:4] == b'%PDF' and '<svg' in fig.to_svg()
    fig, ax = vc.subplots(figsize = (2, 2), palette = 'poster')
    ax.scatter([0, 1], [0, 1], s = 900, color = 'none', edge = ('#0000FF', 1.0))
    ax.set_xlim(-1, 2)
    ax.set_ylim(-1, 2)
    fig.layout()
    x, y = ax.page(0.0, 0.0)
    assert fig.to_rgba(72.0)[int(fig.height - y), int(x), :3].tolist() == [255, 255, 255]
    # Color 'none' without an edge still draws nothing
    fig, ax = vc.subplots(figsize = (2, 2), palette = 'poster')
    ax.scatter([0, 1], [0, 1], s = 900, color = 'none')
    assert (fig.to_rgba(72.0)[..., :3] > 200).mean() > 0.9


@pytest.mark.parametrize('scale', [1e-4, 1.0, 1e6])
def test_a_histogram_fills_its_axis_at_any_scale(scale):
    rng = np.random.default_rng(0)
    fig, ax = vc.subplots(figsize = (3, 3))
    ax.hist(rng.uniform(0.0, 1.0, 500) * scale, bins = 20)
    lo, hi = ax.get_xlim()
    assert -0.1 * scale < lo < 0.0 and 1.0 * scale < hi < 1.1 * scale


def test_script_characters_are_runs():
    assert runs('log₂ CPM') == runs('log_{2} CPM') == [('log', 0.0, 1.0), ('2', -0.22, 0.7), (' CPM', 0.0, 1.0)]
    assert runs('10⁻³') == [('10', 0.0, 1.0), ('-', 0.38, 0.7), ('3', 0.38, 0.7)]
    assert width('log₂ CPM', 10.0) == width('log_{2} CPM', 10.0)
    # Which the fonts have no glyphs for, so without this they would draw as boxes
    fig, ax = vc.subplots(figsize = (2, 2))
    ax.set_ylabel('log₂ CPM')
    ax.plot([0, 1], [0, 1])
    fig.layout()
    assert fig.to_rgba(72.0)[0, 0, 3] == 255


def test_a_page_held_to_a_window_never_grows():
    def busy(fig, ax):
        ax.bar(['a very long category name indeed', 'another very long category name'], [1, 2])
        ax.set_ylabel('a very long axis name for a page this small')
        ax.annotate('a very long annotation that fits on neither side of its point', (0.5, 1.5))
        fig.suptitle('A title that is far wider than the page it sits on')
    fig, ax = vc.subplots(figsize = (2, 1.2))
    busy(fig, ax)
    fig.layout()
    assert fig.width > 2 * 72.0
    fig.set_size(2, 1.2).layout()
    assert (fig.width, fig.height) == (2 * 72.0, 1.2 * 72.0)
    assert fig.to_rgba(100.0).shape[:2] == (round(1.2 * 100.0), round(2 * 100.0))
    # Saving it twice stays the same, and so does a later size
    assert fig.to_png(72.0) == fig.to_png(72.0)
    fig.set_size(3, 2).layout()
    assert (fig.width, fig.height) == (3 * 72.0, 2 * 72.0)


def test_add_subplot_lays_out_a_window_page_so_nothing_leaves_it():
    """Axes from add_subplot get the room their legend and notes take, as subplots' do: a legend on the right stays on
    a page held to a window, moves below the plot where it would take most of the width, and a note above the plot sits
    under the title and wraps to the page"""
    classes = ['Oligomannose', 'Hybrid', 'Complex, fucosylated', 'Complex, sialylated and fucosylated']
    def page(width, height):
        fig = vc.Figure(width, height, 'lumen').set_size(width, height)
        ax = fig.add_subplot()
        ax.stacked_bar([10.0, 40.0, 80.0], np.ones((3, 4)), labels = classes)
        ax.set_title('A protein')
        ax.text(0.0, 1.02, 'A note over the plot that says how to read it, long enough to need two lines on a '
                'narrow page', axes_fraction = True, va = 'bottom', size = 7.5)
        ax.legend('right')
        fig.layout()
        return fig, ax
    fig, ax = page(9, 3)
    x, y, w, h = ax.rect
    legend_w, legend_h = ax._legend_size
    assert ax._legend_loc == 'right' and x + w + legend_w <= fig.width and w > 0.5 * fig.width
    note = next(a for a in ax.artists if a['kind'] == 'text' and a['frac'])
    assert '\n' not in note['s'] and y + h + ax._notes_above() < fig.height
    fig, ax = page(4, 3)
    assert ax._legend_loc == 'below' and ax.rect[2] > 0.6 * fig.width and ax._legend_size[0] <= ax.rect[2] + 1.0
    note = next(a for a in ax.artists if a['kind'] == 'text' and a['frac'])
    assert '\n' in note['s'] and note['s'].replace('\n', ' ') == note['raw']
    assert max(width(line, 7.5) for line in note['s'].split('\n')) <= fig.width - ax.rect[0]
    assert ax.rect[1] + ax.rect[3] + ax._notes_above() < fig.height
    with pytest.raises(ValueError):
        fig.add_subplot(2, 1, 1)
    # A file of the same drawing copies it in another palette as laid out
    assert fig.in_palette('couture').axes[0]._cell == (0, 0)
    # Every layout starts from the same guess for the note's room, so a page saves the same twice and from its twin
    def free():
        fig = vc.Figure(4, 3, 'lumen')
        ax = fig.add_subplot()
        ax.plot([1, 2, 3], [1, 3, 2])
        ax.set_title('A protein')
        ax.text(0.0, 1.05, 'A note over the plot that says how to read it, long enough to need two lines',
                axes_fraction = True)
        return fig
    fig = free()
    first = fig.to_pdf()
    assert fig.to_pdf() == first and free().in_palette('lumen').to_pdf() == first
    # Axes that share an axis and rows of their own heights, made in any order, draw as subplots draws them, and the
    # page comes back from its code
    def shared(made):
        if made:
            fig = vc.Figure(5, 4, 'aura')
            top = fig.add_subplot(2, 1, 1, height_ratios = [1, 3])
            ax = fig.add_subplot(2, 1, 2, sharex = top)
        else:
            fig, (top, ax) = vc.subplots(2, 1, figsize = (5, 4), palette = 'aura', height_ratios = [1, 3],
                                         sharex = True)
        top.plot([1, 2, 3], [0, 5, 1])
        top.set_ylabel('Signal')
        ax.scatter([1, 2, 3], [400, 900, 650], c = [1, 2, 3])
        ax.colorbar('Runs')
        ax.set_xlabel('Time')
        return fig
    fig = shared(True)
    assert fig.to_png(72.0) == shared(False).to_png(72.0)
    fig.layout()
    top, ax = fig.axes
    assert top._outer['x'] and not ax._outer['x'] and top.rect[0] == ax.rect[0] and top.rect[2] == ax.rect[2]
    assert top.rect[3] < ax.rect[3] / 2
    exec(fig.to_code(), ns := {})
    assert ns['fig'].to_png(72.0) == fig.to_png(72.0)
    with pytest.raises(ValueError):
        fig.add_subplot(2, 1, 1, height_ratios = [1, 2, 3])
    # A title too long for a page held to a window wraps at its words, and a glycan, one word, after its brackets and
    # hyphens; a page that can grow keeps it on one line, and the alt text and the editor read it as given
    glycan = 'Fuc(a1-3)[GalNAc(b1-4)]GlcNAc(b1-2)Man(a1-3/6)[Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc'
    def titled(held):
        fig = vc.Figure(4, 2.2, 'lumen')
        if held:
            fig.set_size(4, 2.2)
        ax = fig.add_subplot()
        ax.boxplot({'A': [1.0, 2.0, 3.0], 'B': [2.0, 3.0, 5.0]})
        ax.set_title(glycan, size = 8)
        fig.layout()
        return fig, ax
    fig, ax = titled(True)
    assert '\n' in ax.title_text and ax.title_text.replace('\n', '') == glycan
    title = next(e for e in fig.elements() if e.kind == 'title')
    assert title.box[2] <= fig.width and title.box[3] <= fig.height
    assert fig.properties(title)['text'] == glycan and glycan in fig.alt_text
    fig, ax = titled(False)
    assert ax.title_text == glycan and fig.width > 4 * 72


def test_a_narrow_window_keeps_its_labels_and_legend_on_the_page():
    """On a page held to a narrow window, labels at line ends that would squeeze the plot give way to the legend, a
    legend entry wider than its cell wraps at its words inside it, and category names lie flat in lines at a smaller
    size where turned they would push the plot off the page"""
    classes = ['Oligomannose', 'Hybrid', 'Complex, fucosylated', 'Complex, sialylated and fucosylated']
    def lines(width, height):
        fig = vc.Figure(width, height, 'aura').set_size(width, height)
        ax = fig.add_subplot()
        for i, n in enumerate(classes):
            ax.plot(np.arange(5), np.arange(5) * (i + 1), label = n)
        ax.legend()
        fig.layout()
        return fig, ax
    fig, ax = lines(2.5, 4)
    entries = ax._legend_entries(room = ax._legend_room())[2]
    assert ax._legend_loc == 'below' and not any(a.get('direct') for a in ax.artists)
    assert ax.rect[2] > 0.4 * fig.width and ax._legend_size[0] <= ax._room[2] - 6.0
    assert any('\n' in e[0] for e in entries)
    assert sum(bool(a.get('direct')) for a in lines(9, 4)[1].artists) == len(classes)
    first = fig.to_pdf()
    assert fig.to_pdf() == first and lines(2.5, 4)[0].to_pdf() == first
    for palette in ('aura', 'couture', 'poster'):
        fig = vc.Figure(4, 3, palette).set_size(4, 3)
        ax = fig.add_subplot()
        ax.bar(classes, [1, 2, 3, 4])
        ax.set_title('A protein')
        fig.layout()
        assert ax.xrot == 0.0 and '\n' in ax.xlabels[3] and ax.rect[3] > 0.3 * fig.height
        assert TICK_MIN <= ax._tick_sizes()[0] <= fig.pal.tick_size
        # Where even flat lines cannot fit their words between the ticks, the labels stay turned, in lines
        fig = vc.Figure(3.2, 3.0, palette).set_size(3.2, 3.0)
        ax = fig.add_subplot()
        ax.bar(classes + ['Complex, neither'], [1, 2, 3, 4, 5])
        ax.set_title('A protein')
        fig.layout()
        assert ax.xrot == 90.0 and '\n' in ax.xlabels[3] and ax.rect[3] > 0.25 * fig.height
        assert ax._xtick_height() <= ax._glyph_room('x') + 1e-9


def _paper_page(palette):
    """A journal page with every piece of the paper layer."""
    fig = vc.Figure(183, 90, palette = palette, unit = 'mm')
    x = np.linspace(0, 1, 12)
    a = fig.add_axes((16, 12, 60, 50), unit = 'mm')
    for k in range(4):
        a.plot(x, 0.5 * x ** (1 + k / 4))
        a.annotate(f'line {k}', (1, 0.5), offset = (4, 0), spread = True)
    a.set_yscale('sqrt')
    a.set_yticks([0, 0.05, 0.1, 0.3, 0.5], fmt = '{:.0%}')
    b = fig.add_axes((100, 12, 60, 50), unit = 'mm')
    b.step(x, x ** 2, where = 'post')
    b.tick_params(axis = 'y', length = 0, labels = False)
    b.set_spines(left = False)
    b.set_xscale('function', functions = (np.sqrt, np.square))
    fig.letter(2, 4, 'a', 'Heading')
    fig.letter(86, 4, 'b')
    fig.text(0.98, 0.02, 'note', ha = 'right')
    return fig


def _texts(c):
    """Every text op's text, and each label set as several ops, as tabular figures in a font whose figures differ in
    width are, one op per character in cells less than a size apart."""
    ops = [o for o in c.ops if o['kind'] == 'text']
    rows = {}
    for o in ops:
        rows.setdefault((round(o['ctm'][5] + o['y'], 2), o['ctm'][:4], o['size']), []).append(o)
    words = []
    for row in rows.values():
        row.sort(key = lambda o: o['ctm'][4] + o['x'])
        word = [row[0]]
        for prev, o in zip(row, row[1:]):
            if o['ctm'][4] + o['x'] - prev['ctm'][4] - prev['x'] > o['size']:
                words.append(''.join(w['text'] for w in word))
                word = []
            word.append(o)
        words.append(''.join(w['text'] for w in word))
    return [o['text'] for o in ops] + words


@pytest.mark.parametrize('name', NAMES)
def test_a_page_in_millimeters_keeps_its_size_and_places_axes_from_the_top_left(name):
    fig = _paper_page(name)
    c = fig._canvas()
    mm = 72.0 / 25.4
    assert fig.width == pytest.approx(183 * mm) and fig.height == pytest.approx(90 * mm)
    assert fig.axes[0].rect == pytest.approx((16 * mm, (90 - 62) * mm, 60 * mm, 50 * mm))
    heading = 'HEADING' if fig.pal.caps else 'Heading'
    assert {'a', heading, 'b', 'note', '0%', '50%'} <= set(_texts(c))
    assert fig.to_png(72.0)[:4] == b'\x89PNG' and fig.to_pdf()[:4] == b'%PDF' and '<svg' in fig.to_svg()


def test_a_paper_page_in_another_palette_equals_one_drawn_in_it():
    assert _paper_page('poster').in_palette('couture').to_png(72.0) == _paper_page('couture').to_png(72.0)
    assert _paper_page('lumen').in_palette('aura').to_pdf() == _paper_page('aura').to_pdf()


def test_a_letter_heading_sits_on_the_letter_baseline():
    fig = vc.Figure(100, 50, palette = 'couture', unit = 'mm')
    fig.letter(5, 5, 'a', 'Heading')
    letter, heading = [o for o in fig._canvas().ops if o['kind'] == 'text']
    baseline = lambda o: o['ctm'][5] + o['y']
    assert baseline(letter) == pytest.approx(baseline(heading)) and heading['ctm'][4] > letter['ctm'][4]
    with pytest.raises(ValueError, match = 'unit'):
        fig.text(0, 0, 'x', unit = 'cm')


def test_sqrt_and_function_scales_space_by_their_map():
    for scale, functions in (('sqrt', None), ('function', (np.sqrt, np.square))):
        fig, ax = vc.subplots(figsize = (4, 4))
        ax.plot([0, 1], [0, 1])
        ax.set_xlim(0, 1)
        ax.set_xscale(scale, functions)
        fig.layout()
        x0, _, w, _ = ax.rect
        assert float(ax._tx(0.25)) == pytest.approx(x0 + w / 2)
        assert float(ax.data(*ax.page(0.36, 0.5))[0]) == pytest.approx(0.36)
    with pytest.raises(ValueError, match = 'scale'):
        ax.set_yscale('symlog')
    with pytest.raises(ValueError, match = 'functions'):
        ax.set_yscale('sqrt', (np.sqrt, np.square))
    with pytest.raises(ValueError, match = 'functions'):
        ax.set_yscale('function')


def test_a_sqrt_axis_keeps_zero_and_below_in_order():
    fig, ax = vc.subplots(figsize = (4, 4))
    ax.scatter([-0.04, 0, 0.01, 0.6], [0, 1, 2, 3])
    ax.set_xscale('sqrt')
    fig.layout()
    assert np.all(np.diff(ax._tx([-0.04, 0, 0.01, 0.6])) > 0) and ax.xlim[0] < -0.04


def test_tick_formats_write_automatic_and_given_ticks():
    fig, ax = vc.subplots(figsize = (4, 4))
    ax.plot([0, 1], [0, 2])
    ax.set_xticks(fmt = '{:.0%}')
    ax.set_yticks([0, 1, 2], fmt = lambda v: f'{v:g} mM')
    fig.layout()
    assert ax.xlabels[0] == '0%' and ax.xlabels[-1] == '100%' and ax.ylabels == ['0 mM', '1 mM', '2 mM']
    with pytest.raises(ValueError, match = 'need the ticks'):
        ax.set_xticks(labels = ['a'])


@pytest.mark.parametrize('name', NAMES)
def test_tick_params_set_length_pad_size_and_labels_per_axis(name):
    def margins(**kw):
        fig, ax = vc.subplots(figsize = (4, 4), palette = name)
        ax.plot([0, 1], [0, 1])
        ax.tick_params(**kw)
        fig.layout()
        return ax, ax._margins()
    _, plain = margins()
    ax, hidden = margins(axis = 'y', labels = False)
    assert hidden[0] < plain[0] and hidden[2] == plain[2] and ax.ylabels == [] and len(ax.yticks)
    assert not set(_texts(ax.figure._canvas())) & {'0.2', '0.4', '0.6', '0.8'} - set(ax.xlabels)
    _, padded = margins(axis = 'x', pad = 20)
    assert padded[2] == pytest.approx(plain[2] + 15) and padded[0] == plain[0]
    ax, small = margins(labelsize = 5)
    assert ax._tick_sizes() == (5, 5) and small[0] < plain[0]
    with pytest.raises(ValueError, match = 'axis'):
        ax.tick_params(axis = 'z')


def test_tick_length_zero_drops_the_ticks_from_the_page():
    def ticks(**kw):
        fig, ax = vc.subplots(figsize = (4, 4), palette = 'couture')
        ax.plot([0, 1], [0, 1])
        ax.tick_params(**kw)
        return len(fig._canvas().ops), ax._margins()[0]
    (with_ticks, left), (without, tight) = ticks(), ticks(axis = 'y', length = 0)
    assert without < with_ticks and tight == pytest.approx(left - get_palette('couture').tick_length)


def test_set_spines_overrides_the_palette():
    def spines(name, **kw):
        fig, ax = vc.subplots(figsize = (4, 4), palette = name)
        ax.bar([1, 2], [1, 2])
        ax.set_spines(**kw)
        return ax._spines()
    assert spines('aura') == () and spines('aura', left = True) == ('left', )
    assert spines('couture', left = False) == ('bottom', ) and spines('couture') == ('left', 'bottom')


def test_steps_turn_at_their_points():
    for where, xs, ys in (('pre', [0, 0, 1, 1, 2], [1, 2, 2, 3, 3]), ('post', [0, 1, 1, 2, 2], [1, 1, 2, 2, 3]),
                          ('mid', [0, 0.5, 0.5, 1.5, 1.5, 2], [1, 1, 2, 2, 3, 3])):
        fig, ax = vc.subplots(figsize = (3, 3))
        ax.step([0, 1, 2], [1, 2, 3], where = where, label = where)
        line = ax.artists[0]
        assert line['x'].tolist() == xs and line['y'].tolist() == ys and ax.legend_items[0][0] == where
    with pytest.raises(ValueError, match = 'where'):
        ax.step([0, 1], [0, 1], where = 'after')


def test_spread_labels_part_as_little_as_they_must():
    fig, ax = vc.subplots(figsize = (5, 5), palette = 'poster')
    ax.plot([0, 10], [0, 10])
    for s, y in (('one', 5.0), ('two', 5.0), ('three', 5.05)):
        ax.annotate(s, (5, y), offset = (6, 0), size = 8, spread = True)
    # A label in a column of its own, or on the other side, stays where it belongs
    ax.annotate('apart', (0.2, 5.0), offset = (6, 0), size = 8, spread = True)
    ax.annotate('still', (5, 5.0), offset = (-6, 0), size = 8, ha = 'right', spread = True)
    c = fig._canvas()
    y = {o['text']: o['ctm'][5] for o in c.ops if o['kind'] == 'text'}
    column = [y[s] for s in ('one', 'two', 'three')]
    assert np.diff(sorted(column)) == pytest.approx([1.25 * 8] * 2)
    # Least squares under the gap puts the column's middle where its points' middle is
    want = [float(ax._ty(v)) for v in (5.0, 5.0, 5.05)]
    assert np.mean(column) == pytest.approx(np.mean(want))
    assert y['apart'] == pytest.approx(want[0]) and y['still'] == pytest.approx(want[0])
    # Only moved labels get a leader
    leaders = [o for o in c.ops if o['kind'] == 'path' and o.get('stroke') and o['line_width'] == 0.5]
    assert len(leaders) == 2


def _journal(name = 'journal', **settings):
    """A palette for small type, from couture's colors."""
    pal = get_palette('couture')
    base = dict(point = 'flat', bar = 'flat', spines = ('left', 'bottom'), tick_size = 5.8, label_size = 6.5,
                title_size = 7.0, spacing = 0.55)
    base.update(settings)
    return vc.Palette(name, pal.a, pal.b, pal.ink, pal.muted, pal.faint, **base)


def test_spacing_scales_the_gaps_that_the_plot_code_sets():
    def margins(spacing):
        fig, ax = vc.subplots(figsize = (4, 4), palette = _journal(spacing = spacing))
        ax.plot([0, 1], [0, 1], label = 'line')
        ax.set_title('Title', size = 7)
        ax.legend('below')
        fig.layout()
        return np.array(ax._margins()), ax._legend_grid()[1][1]
    (wide, row), (tight, short) = margins(1.0), margins(0.5)
    assert np.all(tight < wide) and short == pytest.approx(row / 2)
    fig, ax = vc.subplots(figsize = (4, 4), palette = _journal(spacing = 0.5))
    ax.annotate('note', (0.5, 0.5))
    assert ax.artists[0]['size'] == pytest.approx(4.3) and ax.artists[0]['halo'] == pytest.approx(1.3)


def test_a_palette_font_is_used_where_the_machine_has_it_and_falls_back_where_not():
    from viscose import text
    missing = _journal('nofont', font = ('NoSuchFamily', 'no_such_font.ttf', 'no_such_font_bold.ttf'))
    fig, ax = vc.subplots(figsize = (3, 3), palette = missing)
    ax.set_title('Falls back', size = 7)
    with pytest.warns(UserWarning, match = 'NoSuchFamily'):
        fonts = {o['font'] for o in fig._canvas().ops if o['kind'] == 'text'}
    assert fonts and fonts <= set(text.fonts())
    with pytest.raises(ValueError, match = 'font'):
        _journal('bad', font = ('Arial', ))


def test_a_palette_brings_its_own_scales():
    pal = _journal(sequential_stops = ('#ffffff', '#ff0000', '#000000'),
                   diverging_stops = ('#0000ff', '#ffffff', '#ff0000'))
    assert tuple(pal.sequential(0.5)) == pytest.approx((1.0, 0.0, 0.0))
    assert tuple(pal.diverging(0.0)) == pytest.approx((0.0, 0.0, 1.0))
    assert tuple(get_palette('aura').sequential(1.0)) == pytest.approx(get_palette('aura').color('a0'))
    with pytest.raises(ValueError, match = 'stops'):
        _journal('one', sequential_stops = ('#ffffff', ))


@pytest.mark.parametrize('marker', ['h', 'p'])
def test_hexagons_and_pentagons_cover_about_a_circle(marker):
    from viscose.marks import MARKERS
    xs, ys = np.array(MARKERS[marker]).T
    area = 0.5 * abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1)))
    assert area == pytest.approx(np.pi, rel = 0.03)
    fig, ax = vc.subplots(figsize = (3, 3))
    ax.scatter(np.arange(60.0), np.arange(60.0), marker = marker)
    assert fig.to_png(72)[:4] == b'\x89PNG' and fig.to_pdf()[:4] == b'%PDF'


def test_axline_crosses_the_axes_and_leaves_the_limits_alone():
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'couture')
    ax.scatter([1, 2], [1, 3])
    before = ax.get_xlim(), ax.get_ylim()
    ax.axline((0, 0), slope = 1, label = 'identity')
    assert (ax.get_xlim(), ax.get_ylim()) == before and ax.legend_items[-1][0] == 'identity'
    c = fig._canvas()
    line = [o for o in c.ops if o.get('stroke') and o.get('dash')][-1]
    (_, x0, y0), (_, x1, y1) = line['path'][0], line['path'][1]
    assert (y1 - y0) / (x1 - x0) > 0 and line['clip'] is not None
    with pytest.raises(ValueError, match = 'slope'):
        ax.axline((0, 0))


def test_rectangles_fill_and_outline_in_data_or_axes_fractions():
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'poster')
    ax.rectangle(0, 0, 2, 1, color = 'a2', radius = 3)
    ax.rectangle(0.1, 0.1, 0.5, 0.5, color = 'none', edge = ('ink', 0.5), axes_fraction = True)
    assert ax.get_xlim()[1] > 2
    ops = [o for o in fig._canvas().ops if o['kind'] == 'path' and not o.get('mark')]
    filled = [o for o in ops if o['fill'] and o['fill_rgb'] == fig.pal.color('a2')]
    outlined = [o for o in ops if o['stroke'] and not o['fill'] and o['line_width'] == 0.5]
    assert filled and any(s[0] == 'c' for s in filled[0]['path']) and outlined


def test_arrows_shrink_take_a_head_length_and_bend():
    def shaft(**kw):
        fig, ax = vc.subplots(figsize = (3, 3), palette = 'poster')
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.arrow(1, 5, 9, 5, **kw)
        ops = [o for o in fig._canvas().ops if o.get('mark')]
        return ops[0]['path'], ops[-1]['path']
    (line, _), (short, _) = shaft(), shaft(shrink = (10, 10))
    assert short[0][1] == pytest.approx(line[0][1] + 10)
    _, head = shaft(head = 3)
    assert max(s[1] for s in head if len(s) > 1) - min(s[1] for s in head if len(s) > 1) == pytest.approx(3)
    bent, _ = shaft(bend = 0.2)
    assert len(bent) > 3 and max(s[2] for s in bent if len(s) > 1) > line[0][2] + 1


def test_linespacing_sets_the_distance_between_lines():
    def gap(spacing):
        fig, ax = vc.subplots(figsize = (3, 3))
        ax.text(0.5, 0.5, 'one\ntwo', size = 10, axes_fraction = True, linespacing = spacing)
        one, two = [o['ctm'][5] for o in fig._canvas().ops if o['kind'] == 'text' and o['text'] in ('one', 'two')]
        return one - two
    assert gap(1.0) == pytest.approx(10.0) and gap(1.25) == pytest.approx(12.5)


def test_emphasized_tick_labels_are_bold_in_their_color():
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'couture')
    ax.barh(['one', 'two', 'ours'], [1, 2, 3])
    ax.set_yticks([0, 1, 2], ['one', 'two', 'ours'], emphasis = {'ours': 'a1'})
    ops = {o['text']: o for o in fig._canvas().ops if o['kind'] == 'text'}
    assert ops['ours']['fill_rgb'] == fig.pal.color('a1') and ops['ours']['font'].endswith('Bold')
    assert not ops['one']['font'].endswith('Bold')


def test_x_labels_on_top_take_their_room_above():
    def layout(**kw):
        fig, ax = vc.subplots(figsize = (4, 4), palette = 'couture')
        ax.heatmap(np.eye(3), ['alpha', 'beta', 'gamma'], ['a', 'b', 'c'])
        ax.set_title('Map', size = 9)
        ax.tick_params(axis = 'x', **kw)
        fig.layout()
        labels = {o['text']: o['ctm'][5] for o in fig._canvas().ops if o['kind'] == 'text'}
        return ax, labels
    low, below = layout()
    ax, above = layout(top = True)
    assert below['alpha'] < low.rect[1] and above['alpha'] > ax.rect[1] + ax.rect[3] and above['Map'] > above['alpha']
    with pytest.raises(ValueError, match = 'top'):
        ax.tick_params(axis = 'y', top = True)


def test_axis_names_take_their_own_size():
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'poster')
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel('Power', size = 5.6)
    ax.set_ylabel('FDR', size = 9)
    sizes = {o['text']: o['size'] for o in fig._canvas().ops if o['kind'] == 'text'}
    assert sizes['POWER' if fig.pal.caps else 'Power'] == 5.6 and sizes['FDR'] == 9


def test_heatmap_annotations_take_a_function():
    fig, ax = vc.subplots(figsize = (3, 3))
    ax.heatmap(np.array([[0.25, 0.5]]), annot = True, fmt = lambda v: f'{100 * v:.0f}%')
    assert {a['s'] for a in ax.artists if a['kind'] == 'text'} == {'25%', '50%'}


def test_a_mosaic_spans_cells_and_leaves_dots_empty():
    fig, axes = vc.subplot_mosaic([['a', 'b', '.'], ['c', 'c', 'c']], figsize = (6, 4), height_ratios = [2, 1])
    assert set(axes) == {'a', 'b', 'c'} and axes['c']._span == (1, 3)
    for ax in axes.values():
        ax.plot([0, 1], [0, 1])
    fig.layout()
    a, b, c = (axes[k].rect for k in 'abc')
    assert c[2] > 2.5 * a[2] and c[1] + c[3] < a[1] and a[3] > c[3] and b[0] > a[0] + a[2]
    direct, twins = vc.subplot_mosaic([['a', 'b', '.'], ['c', 'c', 'c']], figsize = (6, 4), height_ratios = [2, 1],
                                      palette = 'aura')
    for ax in twins.values():
        ax.plot([0, 1], [0, 1])
    assert fig.in_palette('aura').to_png(72) == direct.to_png(72)
    with pytest.raises(ValueError, match = 'rectangle'):
        vc.subplot_mosaic('ab;ba')
    fig, axes = vc.subplot_mosaic('ab;cc')
    assert axes['c']._span == (1, 2)


def _panels():
    rng = np.random.default_rng(3)
    volcano, ax = vc.subplots(figsize = (5, 4))
    ax.scatter(rng.normal(size = 60), rng.exponential(size = 60), names = [f'g{i}' for i in range(60)])
    ax.set_xlabel('Log2FC')
    volcano.suptitle('Volcano', 'tumor against normal')
    heat, _ = vc.clustermap(rng.normal(size = (12, 6)), title = 'Clustermap')
    bars, axes = vc.subplots(1, 2, figsize = (7, 3), sharey = True)
    axes[0].bar(['A', 'B', 'C'], [1, 2, 3], color = bars.pal.color('b1'))
    axes[1].bar(['A', 'B', 'C'], [3, 1, 2])
    return volcano, heat, bars


def test_compose_lays_finished_figures_out_as_panels_of_one_page(tmp_path):
    volcano, heat, bars = _panels()
    fig = vc.compose([[volcano, heat], [bars, bars]])
    fig.layout()
    assert len(fig.axes) == 1 + 4 + 2 and [len(ax.artists) for ax in fig.axes[:1]] == [len(volcano.axes[0].artists)]
    v, h, top, left, corner, b0, b1 = fig.axes
    # Each panel keeps to its own region: the volcano left of the clustermap, the bars below both
    assert v._room[0] + v._room[2] <= left._room[0] + 1e-6 and b0._room[1] + b0._room[3] <= h._room[1] + 1e-6
    # The clustermap's trees still follow its heatmap, and the shared bars still share
    assert top.rect[0] == h.rect[0] and top.rect[2] == h.rect[2] and left.rect[1] == h.rect[1]
    assert b0.get_ylim() == b1.get_ylim() and b0.rect[1] == b1.rect[1]
    # Plots whose cells meet at a left edge, a top, or a bottom line up there, across panels too
    assert v.rect[0] == b0.rect[0] and v.rect[1] == h.rect[1] == left.rect[1]
    assert v.rect[1] + v.rect[3] == top.rect[1] + top.rect[3] == corner.rect[1] + corner.rect[3]
    # Letters and headings take room over each panel's top row only
    assert v._lead > 0 and top._lead > 0 and corner._lead > 0 and b0._lead > 0 and h._lead == left._lead == 0
    names = {op.get('name') for op in fig._shapes()}
    assert {'panel a', 'panel b', 'panel c'} <= names
    # As drawn in one palette, as it reopens from its file, and as saving it twice writes it
    assert vc.compose([[volcano, heat], [bars, bars]], palette = 'aura').to_png(72) == fig.in_palette('aura').to_png(72)
    assert vc.open(fig.save(tmp_path / 'figure.pdf')).to_pdf() == fig.to_pdf() == fig.to_pdf()
    # Files that viscose saved compose as their figures do, and so do labels with their figures
    assert vc.compose([[volcano.save(tmp_path / 'volcano.svg'), heat], [bars, bars]]).to_png(72) == fig.to_png(72)
    assert vc.compose('ab;cc', {'a': volcano, 'b': heat, 'c': bars}).to_png(72) == fig.to_png(72)
    plain = vc.compose([volcano, bars], letters = False, figsize = (183, 70), unit = 'mm', title = 'Both')
    assert plain._base == pytest.approx((183 / 25.4 * 72, 70 / 25.4 * 72)) and plain.to_png(72)
    assert {op.get('name') for op in plain._shapes()} >= {'panel Volcano', 'title'}
    fixed = vc.Figure(3, 3)
    fixed.add_axes((0.1, 0.1, 0.8, 0.8)).plot([0, 1], [0, 1])
    for bad, error in (([[volcano, heat], [heat, volcano]], 'rectangle'), ([volcano, fixed], 'add_axes'),
                       ('ab', 'No figure given'), ([[volcano], [heat, bars]], 'equal length')):
        with pytest.raises(ValueError, match = error):
            vc.compose(bad)
    with pytest.raises(ValueError, match = 'letters'):
        vc.compose([volcano, heat], letters = 'abc')
    # A legend that a later panel's legend repeats shows once, there, and one that adds entries stays
    def groups(levels, seed):
        rng = np.random.default_rng(seed)
        f, ax = vc.subplots(figsize = (3, 3))
        ax.scatter(rng.normal(size = 30), rng.normal(size = 30), hue = [levels[i % len(levels)] for i in range(30)])
        ax.legend('right')
        return f
    two, more = groups(['healthy', 'cancer'], 1), groups(['healthy', 'cancer', 'ST'], 2)
    page = vc.compose([two, groups(['healthy', 'cancer'], 3), more])
    page.layout()
    assert [bool(ax._legend_keep) for ax in page.axes] == [False, False, True]
    page = vc.compose([more, two])
    page.layout()
    assert [bool(ax._legend_keep) for ax in page.axes] == [True, True]
    assert vc.open(page.save(tmp_path / 'page.svg')).to_png(72) == page.to_png(72)
    # A composed figure as a panel: its panels take the letters in turn, under its own heading
    inner = vc.compose([volcano, heat], title = 'Both')
    nested = vc.compose([inner, bars], letters = 'ABC')
    nested.layout()
    leads = {t['s'] or t['title']: t for t in nested._texts if t.get('lead')}
    assert set(leads) == {'A', 'B', 'C', 'Both'} and nested._drops[id(leads['Both'])] == 0
    drops = {k: nested._drops[id(t)] for k, t in leads.items()}
    assert drops['A'] > 0 and drops['B'] > 0 and drops['C'] == 0


def test_a_figure_for_a_medium_prints_at_its_width_and_meets_its_type_and_lines(tmp_path):
    import zipfile
    from viscose.figure import UNITS
    volcano, heat, bars = _panels()
    mm = UNITS['mm']
    fig = volcano.for_medium('nature-1')
    assert fig._medium is vc.media['nature-1'] and fig.to_png(72) == fig.to_png(72)
    # Every format prints the page at the column's width
    png = fig.to_png(300)
    assert struct_size(png)[0] == round(89 / 25.4 * 300)
    pdf = fig.to_pdf()
    box = [float(v) for v in re.search(rb'/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]', pdf).groups()]
    assert box[0] == pytest.approx(89 * mm, abs = 0.01)
    svg = fig.to_svg()
    assert float(re.search(r'<svg[^>]* width="([\d.]+)"', svg).group(1)) == pytest.approx(89 * mm, abs = 0.01)
    # Its drawing keeps the page's own points, which glycowork reads, and only its size scales
    assert float(re.search(r'viewBox="0 0 ([\d.]+)', svg).group(1)) == pytest.approx(fig.width, abs = 0.01)
    slide = zipfile.ZipFile(BytesIO(fig.to_pptx())).read('ppt/presentation.xml').decode()
    assert int(re.search(r'<p:sldSz cx="(\d+)"', slide).group(1)) == round(89 * mm * 12700)
    # Type within the column's 5 to 7 pt, panel letters apart, and lines from 0.25 pt, glycan drawings apart
    page = vc.compose([[volcano, heat], [bars, bars]], medium = 'nature-2')
    z, ops = page._zoom, page._shapes()
    det = lambda m: math.sqrt(abs(m[0] * m[3] - m[1] * m[2]))
    sizes = [op['size'] * det(op['ctm']) * z for op in ops if op['kind'] == 'text' and not op.get('glyph')
             and not (op.get('name') or '').startswith('panel')]
    assert 5 - 1e-6 <= min(sizes) and max(sizes) <= 7 + 1e-6
    widths = [op['line_width'] * det(op['ctm']) * z for op in ops if op['kind'] == 'path' and op['stroke']
              and op['stroke_alpha'] > 0 and tuple(op['stroke_rgb']) != page.pal.color('paper')]
    assert min(widths) >= 0.25 - 1e-6 and page.check() == [] and page.width * z == pytest.approx(183 * mm)
    # Checked as it would be laid out, and as made; a slide takes larger type, and a page taller than a medium is told
    assert volcano.check('nature-1') == fig.check() == []
    tall = volcano.for_medium('nature-1', height = 200)
    assert any('Height 200 mm' in said for said in tall.check())
    assert vc.media['slide'].type == 16 and volcano.for_medium('slide')._zoom > 1
    # The medium travels with the file and comes back with it, and a file or a palette's figure can be laid out anew
    back = vc.open(fig.save(tmp_path / 'col.pdf'))
    assert back._medium == fig._medium and back.to_pdf() == fig.to_pdf()
    assert vc.open(tmp_path / 'col.pdf', medium = 'cell-1').to_png(72) == volcano.for_medium('cell-1').to_png(72)
    assert fig.in_palette('aura').to_png(72) == vc.open(tmp_path / 'col.pdf', 'aura').to_png(72)
    assert volcano.save(tmp_path / 'col2.png', medium = 'nature-1').read_bytes()[:-4] != b''
    assert struct_size((tmp_path / 'col2.png').read_bytes())[0] == round(89 / 25.4 * 300)
    vc.register_medium(vc.Medium('house', 120, 8, min_type = 7))
    assert volcano.for_medium('house')._zoom == pytest.approx(8 / volcano.pal.tick_size)
    del vc.media['house']
    with pytest.raises(ValueError, match = 'Unknown medium'):
        volcano.for_medium('nature-9')
    with pytest.raises(ValueError, match = 'needs a medium'):
        volcano.check()


def struct_size(png):
    """A PNG's (width, height) in pixels, from its header."""
    import struct
    return struct.unpack('>II', png[16:24])


def _tiff_tags(data):
    """A TIFF's first directory, tag by tag, as (type, count, value or offset)."""
    at = struct.unpack('<I', data[4:8])[0]
    return {tag: (kind, n, value) for tag, kind, n, value in (
        struct.unpack('<HHII', data[at + 2 + 12 * k:at + 14 + 12 * k])
        for k in range(struct.unpack('<H', data[at:at + 2])[0]))}


def test_tiff_and_eps_carry_the_page_and_its_source(tmp_path):
    volcano, heat, bars = _panels()
    # Uncompressed, a TIFF's strips are the page's pixels, at the size its dpi gives
    data = volcano.to_tiff(72, compression = 'none')
    tags = _tiff_tags(data)
    page = volcano.to_rgba(72)[..., :3]
    h, w = page.shape[:2]
    assert tags[256][2] == w and tags[257][2] == h and tags[259][2] == 1
    offsets = struct.unpack('<%dI' % tags[273][1], data[tags[273][2]:tags[273][2] + 4 * tags[273][1]])
    counts = struct.unpack('<%dI' % tags[279][1], data[tags[279][2]:tags[279][2] + 4 * tags[279][1]])
    pixels = b''.join(data[o:o + c] for o, c in zip(offsets, counts))
    assert pixels == page.tobytes() and data == volcano.to_tiff(72, compression = 'none')
    # Saved, each format carries the figure's source, which brings the figure back, in CMYK too
    for name, opts in (('v.tif', {}), ('v.tiff', dict(press = True, compression = 'deflate')), ('v.eps', {}),
                       ('c.eps', dict(press = True))):
        path = volcano.save(tmp_path / name, dpi = 72, **opts)
        assert vc.open(path).to_png(72) == volcano.to_png(72)
    assert _tiff_tags((tmp_path / 'v.tiff').read_bytes())[262][2] == 5
    eps = (tmp_path / 'v.eps').read_bytes()
    assert eps.startswith(b'%!PS-Adobe-3.0 EPSF-3.0') and b'/FontType 42 def' in eps and b'%viscose-source ' in eps
    # For a medium, both print at its width
    mm = 72 / 25.4
    col = heat.for_medium('nature-1')
    assert _tiff_tags(col.to_tiff(300, compression = 'deflate'))[256][2] == round(89 / 25.4 * 300)
    box = re.search(rb'%%HiResBoundingBox: 0 0 ([\d.]+) ([\d.]+)', col.to_eps()).groups()
    assert float(box[0]) == pytest.approx(89 * mm, abs = 0.01)
    with pytest.raises(ValueError, match = 'compression is for a TIFF'):
        volcano.save(tmp_path / 'x.png', compression = 'lzw')
    with pytest.raises(ValueError, match = 'needs a background'):
        volcano.to_tiff(72, background = None, press = True)


def test_a_responsive_svg_holds_a_layout_per_medium_that_its_width_picks(tmp_path):
    rng = np.random.default_rng(4)
    volcano, ax = vc.subplots(figsize = (7, 4))
    ax.scatter(rng.normal(size = 60), rng.exponential(size = 60), names = [f'g{i}' for i in range(60)])
    ax.set_xlabel('Log2FC')
    volcano.layout()
    svg = volcano.to_svg(responsive = 'phone')
    # The page as drawn and a phone's layout at its proportions, each a drawing of its own, the second hidden where
    # no CSS runs and shown below the width halfway between the two
    assert svg.count('<svg') == 3 and 'class="vcr1" display="none"' in svg
    narrow = vc.media['phone'].width * 72 / 25.4
    cut = re.search(r'max-width:([\d.]+)px', svg).group(1)
    assert float(cut) == pytest.approx((volcano.width + narrow) / 2, abs = 0.01)
    ids = re.findall(r'\bid="([^"]+)"', svg)
    assert len(ids) == len(set(ids))
    for found in re.findall(r'url\(#([^)]+)\)', svg):
        assert found in ids
    both = vc.open(volcano.save(tmp_path / 'both.svg', themes = True, interactive = True, responsive = ['phone']))
    assert both.to_png(72) == volcano.to_png(72)
    text = (tmp_path / 'both.svg').read_text(encoding = 'utf-8')
    dark = volcano.to_svg(themes = True, interactive = True).count('prefers-color-scheme:dark')
    assert text.count('prefers-color-scheme:dark') == 2 * dark and text.count('viscose-source') == 1
    with pytest.raises(ValueError, match = 'Only an SVG holds several layouts'):
        volcano.save(tmp_path / 'x.png', responsive = 'phone')


def test_a_title_beside_another_column_fits_its_cell_and_a_corner_bar_thins_its_ticks():
    fig, axes = vc.subplots(1, 2, figsize = (6, 3))
    for ax in axes:
        ax.plot([0, 1], [0, 1])
    axes[0].set_title('A rather long title for half a page')
    fig.layout()
    ax = axes[0]
    reach = ax.rect[0] + width(ax.title_text, ax._title_size(), ax.pal.title_bold)
    assert reach <= ax._room[0] + ax._room[2] + 0.5 and 9.0 < ax._title_size() < 15.0
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.plot([0, 1], [0, 1])
    ax.set_title('A long title over the only column, which may run to the page')
    fig.layout()
    assert ax._title_room is None and ax._title_size() == pytest.approx(max(9.0, min(15.0, 15.0 * (
        fig._base[0] - ax.rect[0] - 3.0) / width(ax.title_text, 15.0, ax.pal.title_bold))))
    drawn = []
    real = vc.text.draw
    def note(c, x, y, s, size, *args, **kwargs):
        drawn.append((x, s, size, kwargs.get('va')))
        return real(c, x, y, s, size, *args, **kwargs)
    data = np.linspace(-3.4, 3.4, 30).reshape(6, 5)
    fig, _ = vc.clustermap(data, figsize = (5, 5))
    with patch('viscose.text.draw', note):
        fig.display_list()
    ticks = sorted((x, s) for x, s, size, va in drawn if size == pytest.approx(7.4) and va == 'top')
    # Seven ticks, -3 to 3, would run together on a bar this short
    assert '0' in [s for _, s in ticks] and 2 <= len(ticks) < 7
    half = [width(s, 7.4, tabular = True) / 2 for _, s in ticks]
    assert all(ticks[i + 1][0] - ticks[i][0] >= half[i] + half[i + 1] for i in range(len(ticks) - 1))


def test_a_palette_minus_writes_numbers_only():
    fig, ax = vc.subplots(figsize = (3, 3), palette = _journal(minus = '−'))
    ax.bar(['-a', 'b'], [-2, 3])
    fig.layout()
    assert '−2' in ax.ylabels and ax.xlabels == ['-a', 'b']
    fig, ax = vc.subplots(figsize = (3, 3))
    ax.plot([-2, 2], [0, 1])
    fig.layout()
    assert '-2' in ax.xlabels


def test_labels_that_fit_false_keeps_stay_as_set():
    def labels(**kw):
        fig, ax = vc.subplots(figsize = (2, 2), palette = 'poster')
        ax.plot([0, 100], [0, 1])
        ax.set_xticks(list(range(0, 101, 10)), [f'{v} units' for v in range(0, 101, 10)])
        ax.set_yticks(list(np.linspace(0, 1, 21)))
        ax.tick_params(**kw)
        fig.layout()
        return ax
    crowded, kept = labels(), labels(fit = False)
    assert crowded.xrot == 90.0 and len(crowded.yticks) < 21
    assert kept.xrot == 0.0 and len(kept.xticks) == 11 and len(kept.yticks) == 21


def test_a_title_pad_moves_the_title_and_its_room():
    def place(pad):
        fig, ax = vc.subplots(figsize = (3, 3))
        ax.plot([0, 1], [0, 1])
        ax.set_title('Title', size = 9, pad = pad)
        title = [o for o in fig._canvas().ops if o['kind'] == 'text' and o['text'] == 'Title'][0]
        return title['ctm'][5] - (ax.rect[1] + ax.rect[3]), ax._margins()[3]
    (near, room), (far, more) = place(2.0), place(12.0)
    assert near == pytest.approx(2.0) and far == pytest.approx(12.0) and more == pytest.approx(room + 10.0)


def test_nice_ticks_take_quarter_steps():
    assert nice_ticks(0, 0.8, 4) == [0, 0.2, 0.4, 0.6, 0.8]
    assert nice_ticks(0, 0.8, 4, steps = (1, 2, 2.5, 5, 10)) == [0, 0.25, 0.5, 0.75]


def test_an_offset_label_that_is_not_spread_has_no_leader():
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'couture')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for v in np.linspace(0.1, 0.9, 7):
        ax.annotate('n', (v, v * 0.731), offset = (2.2, -2.2), va = 'top', halo = 0)
    assert not [o for o in fig._canvas().ops if o['kind'] == 'path' and o.get('stroke')
                and o['line_width'] == pytest.approx(0.5 * fig.pal.spacing)]


def test_boxes_cover_points_lines_bars_and_text():
    fig, ax = vc.subplots(figsize = (4, 4), palette = 'poster')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.scatter([2, 50], [2, 2], s = 100)
    ax.plot([0, 10], [5, 5], lw = 2)
    ax.bar([8], [3], width = 1)
    ax.text(5, 8, 'label', size = 10, ha = 'center', va = 'center')
    fig.layout()
    boxes = ax.boxes()
    px, py = ax.page(2, 2)
    r = np.sqrt(100 * fig.pal.point_scale) / 2
    assert [px - r, py - r, px + r, py + r] in boxes.tolist()
    assert not np.any(boxes[:, 0] > ax.page(10, 0)[0] + 20)
    line = boxes[np.isclose(boxes[:, 3] - boxes[:, 1], 2)]
    assert len(line) > 50 and np.allclose((line[:, 1] + line[:, 3]) / 2, ax.page(0, 5)[1])
    bx0, by0 = ax.page(7.5, 0)
    assert any(np.allclose(b, [bx0, by0, ax.page(8.5, 3)[0], ax.page(8.5, 3)[1]]) for b in boxes)
    tx, ty = ax.page(5, 8)
    label = [b for b in boxes if abs((b[0] + b[2]) / 2 - tx) < 1e-6 and b[1] < ty < b[3]]
    assert label and label[0][2] - label[0][0] == pytest.approx(width('label', 10, fig.pal.text_bold))
    # Asking records nothing for in_palette
    assert len(fig._calls) == 6


def test_placed_text_keeps_its_side_where_an_annotation_turns():
    def ha(method):
        fig = vc.Figure(80, 40, unit = 'mm')
        ax = fig.add_axes((5, 5, 70, 30), unit = 'mm')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        args = ('name near the edge', (0.98, 0.5)) if method == 'annotate' else (0.98, 0.5, 'name near the edge')
        getattr(ax, method)(*args)
        fig.layout()
        return ax.artists[-1]['_ha']
    assert ha('annotate') == 'right' and ha('text') == 'left'


def _group_fills(fig):
    """The fill colors of the marks drawn, in drawing order."""
    return [op['fill_rgb'] for op in fig._canvas().ops if op['kind'] == 'path' and op.get('mark') and op['fill']]


def test_boxplot_draws_every_value_over_a_paler_box():
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'poster')
    values = [1.0, 2.0, 2.0, 2.0, 3.0, 4.0, 50.0]
    ax.boxplot({'a': values}, colors = ['a1'])
    offsets = ax.artists[0]['offsets'][0]
    # Every value is a point, equal values apart, within the jitter's share of the box, the same on every call
    assert len(offsets) == 7 and len(set(offsets[1:4])) == 3 and np.abs(offsets).max() <= 0.7 * 0.5 / 2
    again = vc.subplots(palette = 'poster')[1].boxplot({'a': values}, colors = ['a1']).artists[0]['offsets'][0]
    assert np.array_equal(offsets, again)
    fig.layout()
    assert ax.get_ylim()[1] > 50
    pal = fig.pal
    fills = _group_fills(fig)
    assert pal.color('a2') in fills and fills.count(pal.color('a1')) == 7
    # Without points, a value beyond the whiskers shows as a flier only, and the box keeps its color
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'poster')
    ax.boxplot({'a': values}, colors = ['a1'], points = False)
    fills = _group_fills(fig)
    assert pal.color('a2') not in fills and fills.count(pal.color('a1')) == 2


def test_the_palest_box_takes_darker_points():
    fig, ax = vc.subplots(palette = 'poster')
    ax.boxplot([[1, 2, 3]], colors = ['a3'])
    assert _group_fills(fig).count(fig.pal.color('a2')) == 3


def test_stripplot_draws_points_alone():
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'aura')
    ax.stripplot({'a': [1.0, 1.0, 1.0, np.nan], 'b': [2.0, 3.0], 'c': []})
    strip = ax.artists[0]
    assert not strip['box'] and len(strip['values'][0]) == 3 and len(set(strip['offsets'][0])) == 3
    fig.layout()
    # Aura's flat points are one path per group, and no box goes under them
    assert ax.xlabels == ['a', 'b', 'c'] and _group_fills(fig) == fig.pal.contrast(2)


def test_violins_hold_one_area_and_match_a_gaussian_kernel():
    stats = pytest.importorskip('scipy.stats')
    rng = np.random.default_rng(2)
    a, b = rng.normal(0, 1, 40), rng.normal(3, 2, 25)
    fig, ax = vc.subplots(palette = 'lumen')
    ax.violinplot([a, b], width = 0.8)
    shapes = ax.artists[0]['shapes']
    # Seaborn's kernel: Scott's bandwidth, cut two bandwidths past the extremes
    for v, (grid, half) in zip((a, b), shapes):
        kde = stats.gaussian_kde(v)
        bw = np.sqrt(kde.covariance[0, 0])
        assert grid[0] == pytest.approx(v.min() - 2 * bw) and grid[-1] == pytest.approx(v.max() + 2 * bw)
        ratio = half / kde(grid)
        assert np.allclose(ratio, ratio[0])
    areas = [np.trapezoid(half, grid) for grid, half in shapes]
    assert areas[0] == pytest.approx(areas[1], rel = 0.02)
    assert max(half.max() for _, half in shapes) == pytest.approx(0.4)


def test_violin_points_stay_inside_and_inner_is_checked():
    v = np.random.default_rng(5).normal(0, 1, 60)
    fig, ax = vc.subplots(palette = 'couture')
    ax.violinplot([v, [2.0], [2.0, 2.0]], inner = 'points')
    art = ax.artists[0]
    grid, half = art['shapes'][0]
    assert np.all(np.abs(art['offsets'][0]) <= 0.8 * np.interp(v, grid, half) + 1e-12)
    # A single value, or equal ones, has no spread and shows as points
    assert art['shapes'][1] is None and art['shapes'][2] is None
    assert fig.to_png(72)[:4] == b'\x89PNG'
    with pytest.raises(ValueError, match = 'inner'):
        ax.violinplot([v], inner = 'quartiles')


@pytest.mark.parametrize('name', NAMES)
def test_violins_and_strips_in_every_palette_and_format(name, tmp_path):
    rng = np.random.default_rng(6)
    fig, axes = vc.subplots(1, 3, figsize = (9, 3), palette = name)
    data = {'u': rng.normal(0, 1, 30), 'v': rng.normal(1, 0.5, 20)}
    axes[0].violinplot(data)
    axes[1].violinplot(data, inner = 'points')
    axes[2].stripplot(data)
    for suffix in ('png', 'pdf', 'svg'):
        assert fig.save(tmp_path / f'groups.{suffix}').stat().st_size > 0
    fig.layout()
    assert len(axes[0].boxes()) == 2 and len(axes[2].boxes()) == 2


def test_shared_axes_share_limits_and_label_only_outer_panels():
    fig, axes = vc.subplots(2, 3, figsize = (9, 6), sharex = True, sharey = 'row')
    for i, ax in enumerate(axes.ravel()):
        ax.plot([0, i + 1], [0, 10 * (i // 3 + 1) + i])
        ax.set_xlabel('time')
        ax.set_ylabel('level')
    fig.layout()
    assert len({ax.get_xlim() for ax in axes.ravel()}) == 1
    assert axes[0, 0].get_ylim() == axes[0, 2].get_ylim() != axes[1, 0].get_ylim()
    assert [bool(ax.xlabels) for ax in axes.ravel()] == [False] * 3 + [True] * 3
    assert [bool(ax.ylabels) for ax in axes.ravel()] == [True, False, False] * 2
    assert [ax.xlabel for ax in axes.ravel()] == [''] * 3 + ['time'] * 3
    assert [ax.ylabel for ax in axes.ravel()] == ['level', '', ''] * 2
    # Plot areas line up along rows and columns
    rects = np.array([ax.rect for ax in axes.ravel()]).reshape(2, 3, 4)
    assert np.allclose(rects[0, :, 1], rects[0, 0, 1]) and np.allclose(rects[:, 0, 0], rects[0, 0, 0])
    assert np.allclose(rects[..., 2], rects[0, 0, 2]) and np.allclose(rects[..., 3], rects[0, 0, 3])


def test_shared_axes_share_set_limits_scales_and_inversion():
    fig, axes = vc.subplots(1, 2, sharey = True)
    axes[0].plot([1, 10], [1, 100])
    axes[1].plot([1, 10], [5, 50])
    axes[1].set_yscale('log')
    axes[0].invert_yaxis()
    fig.layout()
    assert axes[0]._yscale == 'log' and axes[0].get_ylim() == axes[1].get_ylim() and axes[1].get_ylim()[1] > 0
    axes[1].set_ylim(2, 20)
    fig.layout()
    assert axes[0].get_ylim() == axes[1].get_ylim() == (20, 2)
    with pytest.raises(ValueError, match = 'sharex'):
        vc.subplots(1, 2, sharex = 'rows')


def test_group_plots_and_shared_axes_in_another_palette_equal_ones_drawn_in_it():
    rng = np.random.default_rng(7)
    data = {'a': rng.normal(0, 1, 20), 'b': rng.normal(1, 1, 15)}
    def draw(palette):
        fig, axes = vc.subplots(1, 3, figsize = (9, 3), palette = palette, sharey = True)
        axes[0].boxplot(data)
        axes[0].set_ylabel('value')
        axes[1].violinplot(data)
        axes[2].stripplot(data)
        axes[2].set_ylabel('hidden')
        return fig
    moved, direct = draw('poster').in_palette('aura'), draw('aura')
    assert moved.to_png(72.0) == direct.to_png(72.0) and moved.to_pdf() == direct.to_pdf()


def _bracketed(palette, invert = False, log = False, **kw):
    rng = np.random.default_rng(5)
    data = {name: rng.lognormal(m, 0.4, 25) for name, m in zip('abcd', (0.0, 0.5, 1.2, 1.6))}
    fig, ax = vc.subplots(figsize = (5, 4), palette = palette, **kw)
    ax.boxplot(data)
    if log:
        ax.set_yscale('log')
    if invert:
        ax.invert_yaxis()
    ax.bracket(0, 1, 0.012)
    ax.bracket('b', 'c', '**')
    ax.bracket(0, 2, 2.3e-5)
    ax.bracket(2, 3, 'n.s.')
    ax.bracket('a', 'd', '***\nall')
    return fig, ax, data


def _bracket_parts(ax):
    """Each bracket's span, line, and top on the page, in drawing order."""
    plan = ax._bracket_plan()
    return [plan[id(a)] for a in ax.artists if a['kind'] == 'bracket']


@pytest.mark.parametrize('invert, log', [(False, False), (True, False), (False, True)])
def test_brackets_sit_over_their_groups_stack_and_fit_the_axes(invert, log):
    fig, ax, data = _bracketed('lumen', invert, log)
    fig.layout()
    x0, y0, w, h = ax.rect
    parts = _bracket_parts(ax)
    for (left, right, line, top), (g0, g1) in zip(parts, [(0, 1), (1, 2), (0, 2), (2, 3), (0, 3)]):
        assert left == pytest.approx(ax.page(g0, 0)[0]) and right == pytest.approx(ax.page(g1, 0)[0])
        # Above every value of the groups it spans, on the page, and within the axes
        highest = max(float(np.max(ax.page(0, v)[1])) for v in list(data.values())[g0:g1 + 1])
        assert line - 4.0 > highest and top <= y0 + h
    # Brackets that meet lie one above the other, the narrower lower
    for i, j in [(0, 1), (1, 2), (0, 2), (2, 4), (3, 4)]:
        assert parts[i][3] < parts[j][2] - 4.0 or parts[j][3] < parts[i][2] - 4.0
    assert parts[2][2] > parts[0][3] and parts[4][2] > max(p[3] for p in parts[:4])
    # The limits grew only at the page's top
    bare = vc.subplots(figsize = (5, 4))[1].boxplot(data)
    if log:
        bare.set_yscale('log')
    if invert:
        bare.invert_yaxis()
    assert bare.get_ylim()[0] == pytest.approx(ax.ylim[0])
    assert (ax.ylim[1] < bare.get_ylim()[1]) if invert else (ax.ylim[1] > bare.get_ylim()[1])


def test_brackets_write_p_values_and_find_groups_by_name():
    fig, ax, _ = _bracketed('poster')
    assert [a['s'] for a in ax.artists if a['kind'] == 'bracket'] == ['p = 0.012', '**', 'p = 2.3×10^{-5}', 'n.s.',
                                                                    '***\nall']
    assert vc.subplots(palette = _journal(minus = '−'))[1].bracket(0, 1, 1e-7).artists[0]['s'] == 'p = 10^{−7}'
    # Categories of a line join the boxes' after them, rather than land on them
    ax.plot(['u', 'v'], [1, 2])
    assert (ax.bracket('u', 'v').artists[-1]['x0'], ax.artists[-1]['x1']) == (4.0, 5.0)
    for ends in (('a', 'zz'), (1, 1), (0, np.nan)):
        with pytest.raises(ValueError, match = 'bracket'):
            ax.bracket(*ends)


def test_brackets_keep_limits_set_by_hand_and_cast_no_shadow():
    fig, ax, _ = _bracketed('aura')
    ax.set_ylim(0, 30)
    fig.layout()
    assert ax.ylim == (0.0, 30.0) and len(ax._bracket_plan()) == 5
    c = fig._canvas()
    texts = [op for op in c.ops if op['kind'] == 'text' and op['text'] in ('**', 'n.s.')]
    assert len(texts) == 2 and not any(op.get('mark') or op.get('clip') for op in texts)
    # Limits that leave no room above the data, or leave its ends behind, hide a bracket, as zooming in a window would
    ax.set_ylim(0, 3)
    fig.layout()
    shown = ax._bracket_plan()
    assert 0 < len(shown) < 5 and max(v[3] for v in shown.values()) <= ax.rect[1] + ax.rect[3] + 0.5
    ax.set_xlim(-0.5, 1.5)
    fig.layout()
    assert all(a['x1'] <= 1 for a in ax.artists if a['kind'] == 'bracket' and id(a) in ax._bracket_plan())
    assert '**' not in [op['text'] for op in fig._canvas().ops if op['kind'] == 'text']


def test_brackets_share_their_lift_with_axes_sharing_y_and_stay_put_on_saving_again():
    rng = np.random.default_rng(2)
    fig, (a, b) = vc.subplots(1, 2, figsize = (8, 4), sharey = True)
    a.boxplot([rng.normal(0, 1, 20), rng.normal(1, 1, 20)])
    b.violinplot([rng.normal(0, 1, 20), rng.normal(3, 1, 20)])
    b.bracket(0, 1, '*')
    first = fig.to_png(72.0)
    assert a.ylim == b.ylim and a._lift['y'] == b._lift['y'] > 1.0
    a.get_ylim()
    assert a.ylim == b.ylim and fig.to_png(72.0) == first


def test_bracket_boxes_cover_line_and_text():
    fig, ax, _ = _bracketed('couture')
    fig.layout()
    boxes, (left, right, line, top) = ax.boxes(), _bracket_parts(ax)[1]
    on_line = boxes[np.isclose((boxes[:, 1] + boxes[:, 3]) / 2, line) & (boxes[:, 0] >= left - 1)
                    & (boxes[:, 2] <= right + 1)]
    assert len(on_line) > 20
    label = boxes[np.isclose((boxes[:, 0] + boxes[:, 2]) / 2, (left + right) / 2) & (boxes[:, 1] > line)
                  & (boxes[:, 1] < top)]
    assert len(label) == 1 and label[0][3] <= top + 1e-6
    assert label[0][2] - label[0][0] == pytest.approx(width('**', fig.pal.tick_size, fig.pal.text_bold))


def test_brackets_in_another_palette_equal_ones_drawn_in_it():
    moved, direct = _bracketed('poster', True)[0].in_palette('couture'), _bracketed('couture', True)[0]
    assert moved.to_png(72.0) == direct.to_png(72.0) and moved.to_pdf() == direct.to_pdf()
    assert re.sub(r'grad\d+', 'grad', moved.to_svg()) == re.sub(r'grad\d+', 'grad', direct.to_svg())


@pytest.mark.parametrize('name', NAMES)
def test_boxes_and_inner_boxes_draw_on_a_turned_axis(name):
    def ops(turn):
        fig, (a, b) = vc.subplots(1, 2, palette = name)
        a.boxplot([[1, 2, 3, 4, 9], [2, 3, 5, 6]])
        b.violinplot([[1, 2, 3, 4, 9], [2, 3, 5, 6]])
        if turn:
            a.invert_yaxis()
            b.invert_yaxis()
        return len(fig._canvas().ops)
    assert ops(True) == ops(False)


def _rasterized(palette, rasterized = True, **kw):
    rng = np.random.default_rng(4)
    fig, ax = vc.subplots(figsize = (3, 3), palette = palette)
    ax.scatter(rng.normal(size = 300), rng.normal(size = 300), hue = rng.choice(['a', 'b', 'c'], 300),
               rasterized = rasterized, **kw)
    ax.set_xlabel('log2 fold change')
    return fig, ax


@pytest.mark.parametrize('name', NAMES)
def test_a_rasterized_scatter_is_one_image_in_vector_output_only(name):
    fig, ax = _rasterized(name)
    ops = fig._canvas().ops
    images = [op for op in ops if op['kind'] == 'image' and op.get('mark')]
    texts = [op for op in ops if op['kind'] == 'text']
    # One image for all three colors, clipped to the axes, with the axes, the legend, and the text still vector
    assert len(images) == 1 and images[0]['clip'] and len(texts) > 5
    assert any(op['kind'] == 'path' and op.get('mark') is None for op in ops)
    x0, y0, w, h = ax.rect
    a, _, _, d, e, f = images[0]['ctm']
    assert e > x0 - 10.0 and f > y0 - 10.0 and e + a < x0 + w + 10.0 and f + d < y0 + h + 10.0
    assert images[0]['w'] == pytest.approx(a * 300 / 72) and images[0]['h'] == pytest.approx(d * 300 / 72)
    # PNG stays as it was, and the image matches what it draws
    plain = _rasterized(name, False)[0]
    assert fig.to_png(72.0) == plain.to_png(72.0)
    drawn = raster.render(ops, fig.width, fig.height, 300 / 72, 300 / 72, (1.0, 1.0, 1.0)).astype(int)
    stamped = raster.render(plain._canvas(stamp_dpi = 300).ops, fig.width, fig.height, 300 / 72, 300 / 72,
                            (1.0, 1.0, 1.0)).astype(int)
    assert np.abs(drawn - stamped).max() <= 2
    # Beside a soft shadow, which is an image of its own
    assert b'/Subtype /Image' in fig.to_pdf() and fig.to_svg().count('<image') == 1 + bool(fig.pal.shadow)


def test_rasterized_points_take_their_dpi_any_marker_and_no_clip():
    fig, ax = _rasterized('couture', 72, s = np.linspace(5, 60, 300), marker = 's')
    fig.layout()
    op = [op for op in fig._canvas().ops if op['kind'] == 'image'][0]
    assert op['w'] == pytest.approx(op['ctm'][0], abs = 1e-9)
    # A named scatter has no clip, so its image covers what its points reach on the page
    fig, ax = vc.subplots(figsize = (3, 3))
    ax.scatter([0, 1], [0, 1], gid = 'dots', rasterized = True)
    ops = fig._canvas().ops
    assert [op['gid'] for op in ops if op['kind'] == 'image'] == ['dots'] and '<g id="dots">' in fig.to_svg()
    # Nothing to draw, or nothing in view, makes no image
    fig, ax = vc.subplots(figsize = (3, 3))
    ax.scatter([], [], rasterized = True)
    ax.scatter([5.0], [5.0], rasterized = True)
    ax.set_xlim(0, 1)
    assert not [op for op in fig._canvas().ops if op['kind'] == 'image']


def test_a_rasterized_scatter_in_another_palette_equals_one_drawn_in_it():
    moved, direct = _rasterized('poster')[0].in_palette('aura'), _rasterized('aura')[0]
    assert moved.to_pdf() == direct.to_pdf() and moved.to_png(72.0) == direct.to_png(72.0)
    assert re.sub(r'grad\d+', 'grad', moved.to_svg()) == re.sub(r'grad\d+', 'grad', direct.to_svg())


def test_data_without_a_range_keeps_its_ticks_off_the_corners():
    fig, ax = vc.subplots(figsize = (3, 2.4), palette = 'poster')
    ax.scatter(1.0, 2.0)
    fig.layout()
    for ticks, (lo, hi) in ((ax.xticks, ax.xlim), (ax.yticks, ax.ylim)):
        assert lo < min(ticks) and max(ticks) < hi


@pytest.mark.parametrize('name, marker', [('poster', 'o'), ('lumen', 'o'), ('aura', '^')])
def test_marks_under_opaque_blocks_are_skipped_and_change_nothing(name, marker):
    rng = np.random.default_rng(9)
    x, y = rng.normal(size = 6000) * 8 + 50, rng.normal(size = 6000) * 8 + 50
    def stamped():
        c = pdfwrite.Canvas(BytesIO(), pagesize = (100, 100))
        c.stamp_dpi = 150.0
        c.state['clip'] = [((0, 0, 100, 100), c.state['ctm'])]
        marks.points(c, get_palette(name), x, y, 30.0, (0.2, 0.4, 0.6), marker = marker)
        return c.ops[-1]['rgb'] + c.ops[-1]['alpha']
    calls = []
    hidden = marks._hidden
    with patch.object(marks, '_hidden', lambda *a: calls.append(hidden(*a)) or calls[-1]):
        skipping = stamped()
    with patch.object(marks, '_hidden', lambda buf, cx, *a: np.zeros(len(cx), bool)):
        assert stamped() == skipping
    assert sum(v.sum() for v in calls) > 3000


def _tidy(n = 12, seed = 9):
    """Long-form data: a value per sample, with its class, condition, and name."""
    rng = np.random.default_rng(seed)
    rows = [(c, h, rng.normal(i + 2 * j, 1.0), f'{c}-{h}-{k}') for i, c in enumerate(['sialyl', 'fucosyl', 'mannose'])
            for j, h in enumerate(['healthy', 'cancer']) for k in range(n)]
    return {key: [r[i] for r in rows] for i, key in enumerate(['cls', 'cond', 'value', 'sample'])}


def _same_stats(a, b):
    return len(a) == len(b) and all(s is t is None or s is not None and t is not None and np.allclose(s[:5], t[:5])
                                    and np.array_equal(s[5], t[5]) for s, t in zip(a, b))


def test_long_form_input_matches_a_dict_of_groups():
    pd = pytest.importorskip('pandas')
    tidy = _tidy()
    by = {c: [v for v, k in zip(tidy['value'], tidy['cls']) if k == c] for c in dict.fromkeys(tidy['cls'])}
    for method in ('boxplot', 'stripplot', 'violinplot'):
        wide = getattr(vc.subplots()[1], method)(by).artists[0]
        for table in (tidy, pd.DataFrame(tidy)):
            ax = getattr(vc.subplots()[1], method)(table, x = 'cls', y = 'value')
            long = ax.artists[0]
            assert np.array_equal(long['x'], wide['x']) and all(np.array_equal(a, b) for a, b in
                                                                 zip(long['values'], wide['values']))
            assert _same_stats(long['stats'], wide['stats']) and not long['horizontal'] and ax._cats['x'] == {
                'sialyl': 0, 'fucosyl': 1, 'mannose': 2}
    # Columns given as values work alike, numbers as categories go by size, and order chooses and orders them
    ax = vc.subplots()[1].boxplot(x = [3, 1, 2, 1], y = [1.0, 2.0, 3.0, 4.0])
    assert list(ax._cats['x']) == ['1', '2', '3'] and list(ax.artists[0]['values'][0]) == [2.0, 4.0]
    ax = vc.subplots()[1].boxplot(tidy, x = 'cls', y = 'value', order = ['mannose', 'sialyl'])
    assert list(ax._cats['x']) == ['mannose', 'sialyl'] and len(ax.artists[0]['values'][0]) == 24
    with pytest.raises(ValueError, match = 'orient'):
        vc.subplots()[1].boxplot(tidy, x = 'cls', y = 'value', orient = 'sideways')
    with pytest.raises(ValueError, match = 'hue'):
        vc.subplots()[1].boxplot([[1, 2]], hue = ['a', 'b'])


def test_hue_sets_groups_side_by_side_with_one_legend():
    tidy = _tidy()
    fig, ax = vc.subplots(figsize = (6, 4), palette = 'poster')
    ax.boxplot(tidy, x = 'cls', y = 'value', hue = 'cond', points = False)
    ax.stripplot(tidy, x = 'cls', y = 'value', hue = 'cond')
    box = ax.artists[0]
    # Two levels share 0.8 of each category, each box 0.8 of its share
    assert np.allclose(box['x'], [-0.2, 0.2, 0.8, 1.2, 1.8, 2.2]) and np.allclose(box['w'], 0.32)
    assert box['rgb'][::2] == [fig.pal.contrast(2)[0]] * 3 and box['rgb'][1::2] == [fig.pal.contrast(2)[1]] * 3
    assert box['groups'][:2] == [('sialyl', 'healthy'), ('sialyl', 'cancer')]
    # The strip over the boxes adds points to the legend, and nothing twice
    assert [e[0] for e in ax.legend_items] == ['cond', 'healthy', 'cancer', 'healthy', 'cancer']
    assert [e[2] for e in ax.legend_items] == ['header', 'patch', 'patch', 'point', 'point']
    assert ax.bracket(('fucosyl', 'healthy'), ('fucosyl', 'cancer'), 0.01).artists[-1]['x0'] == pytest.approx(0.8)
    with pytest.raises(ValueError, match = 'hue'):
        ax.bracket(('fucosyl', 'unknown'), 'sialyl')
    nested = {c: {h: [v for v, k, g in zip(tidy['value'], tidy['cls'], tidy['cond']) if (k, g) == (c, h)]
                  for h in ('healthy', 'cancer')} for c in ('sialyl', 'fucosyl', 'mannose')}
    again = vc.subplots()[1].boxplot(nested, points = False).artists[0]
    assert np.allclose(again['x'], box['x']) and _same_stats(again['stats'], box['stats'])
    fig.layout()
    # One box per group of the boxes, then of the strip, side by side across the page, before the bracket's pieces
    boxes = ax.boxes()[:12]
    assert ax.xlabels == ['sialyl', 'fucosyl', 'mannose'] and np.all(np.diff(boxes[:6, 0]) > 0)


def test_horizontal_groups_run_across_with_the_first_on_top():
    tidy = _tidy()
    fig, ax = vc.subplots(figsize = (6, 4), palette = 'lumen')
    ax.violinplot(tidy, x = 'value', y = 'cls', hue = 'cond')
    art = ax.artists[0]
    assert art['horizontal'] and list(ax._cats['y']) == ['sialyl', 'fucosyl', 'mannose'] and ax._yinv
    fig.layout()
    assert ax.ylabels == ['sialyl', 'fucosyl', 'mannose'] and ax.ylim[0] > ax.ylim[1]
    # Each violin is wider than tall on the page, and the first group is the highest
    boxes = ax.boxes()
    assert np.all(boxes[:, 2] - boxes[:, 0] > boxes[:, 3] - boxes[:, 1]) and boxes[0, 3] == boxes[:, 3].max()
    assert ax.get_xlim()[0] < min(tidy['value']) and ax.get_xlim()[1] > max(tidy['value'])
    for orient in ('h', 'v'):
        # With numbers on both axes, orient alone says which are the values
        drawn = vc.subplots(figsize = (6, 4), palette = 'lumen')[1].boxplot(tidy, x = 'value', y = 'value',
                                                                             orient = orient)
        assert drawn.artists[0]['horizontal'] == (orient == 'h')


@pytest.mark.parametrize('name', NAMES)
def test_hue_horizontal_and_swarms_in_every_palette_and_format(name, tmp_path):
    tidy = _tidy(30)
    fig, axes = vc.subplots(2, 2, figsize = (9, 7), palette = name)
    axes[0, 0].boxplot(tidy, x = 'cls', y = 'value', hue = 'cond', swarm = True)
    axes[0, 1].violinplot(tidy, x = 'value', y = 'cls', hue = 'cond', inner = 'swarm', density_norm = 'width')
    axes[1, 0].stripplot(tidy, x = 'value', y = 'cls', swarm = True, names = 'sample')
    axes[1, 1].boxplot(tidy, x = 'value', y = 'cls', points = False)
    axes[1, 1].violinplot(tidy, x = 'value', y = 'cls', inner = 'box', alpha = 0.5)
    for suffix in ('png', 'pdf', 'svg'):
        assert fig.save(tmp_path / f'groups.{suffix}').stat().st_size > 0


def test_names_follow_their_values():
    fig, ax = vc.subplots()
    ax.stripplot({'a': [1.0, np.nan, 3.0], 'b': [2.0]}, names = {'a': ['x', 'y', 'z'], 'b': ['w']})
    assert [list(n) for n in ax.artists[0]['names']] == [['x', 'z'], ['w']]
    tidy = _tidy(3)
    ax.boxplot(tidy, x = 'cls', y = 'value', names = 'sample')
    assert list(ax.artists[1]['names'][0]) == ['sialyl-healthy-0', 'sialyl-healthy-1', 'sialyl-healthy-2',
                                               'sialyl-cancer-0', 'sialyl-cancer-1', 'sialyl-cancer-2']
    assert vc.subplots()[1].boxplot([[1.0]]).artists[0]['names'] is None
    with pytest.raises(ValueError, match = 'names'):
        vc.subplots()[1].boxplot({'a': [1.0, 2.0]}, names = {'a': ['x']})
    with pytest.raises(ValueError, match = 'names'):
        vc.subplots()[1].boxplot(tidy, x = 'cls', y = 'value', names = ['x'])


@pytest.mark.parametrize('horizontal', [False, True])
def test_swarm_points_never_overlap_and_stay_within_their_group(horizontal):
    rng = np.random.default_rng(4)
    data = {'a': rng.normal(0, 1, 60), 'b': rng.normal(1, 0.5, 30)}
    fig, ax = vc.subplots(figsize = (6, 6), palette = 'couture')
    ax.stripplot(data, swarm = True, orient = 'h' if horizontal else 'v')
    fig.layout()
    art = ax.artists[0]
    offsets, sizes = ax._spread(art)
    assert offsets is ax._spread(art)[0]
    for x, v, u, s in zip(art['x'], art['values'], offsets, sizes):
        assert 0 < np.abs(u).max() <= 0.4 + 1e-9
        px, py = ax.page(v, x + u) if horizontal else ax.page(x + u, v)
        gaps = np.hypot(px[:, None] - px[None], py[:, None] - py[None]) + np.eye(len(v)) * 1e9
        assert gaps.min() >= np.sqrt(s * fig.pal.point_scale) - 1e-6
    # Equal values beyond the width squeeze into it, where the others keep their places
    tied = vc.subplots(figsize = (6, 2))[1].stripplot([[0.0] * 150 + list(np.linspace(1, 9, 9))], swarm = True)
    tied.figure.layout()
    u = tied._spread(tied.artists[0])[0][0]
    assert np.abs(u[:150]).max() == pytest.approx(0.4) and np.all(u[150:] == 0)


def test_shared_axes_merge_their_categories():
    fig, axes = vc.subplots(1, 2, figsize = (8, 3), sharex = True, sharey = True)
    axes[0].boxplot({'a': [1, 2, 3], 'b': [2, 3, 4]})
    axes[1].stripplot({'c': [1, 2], 'a': [3, 4]})
    assert axes[0]._cats['x'] is axes[1]._cats['x'] and axes[1].artists[0]['x'].tolist() == [2.0, 0.0]
    fig.layout()
    assert axes[0].xlabels == axes[1].xlabels == ['a', 'b', 'c'] and axes[0].get_xlim() == axes[1].get_xlim()
    # Unshared panels keep categories of their own, and a replay in another palette shares them as drawn
    fig2, axes2 = vc.subplots(1, 2, sharey = True)
    axes2[0].boxplot({'a': [1, 2]})
    axes2[1].boxplot({'c': [1, 2]})
    assert axes2[1].artists[0]['x'].tolist() == [0.0]
    moved = fig.in_palette('aura')
    assert moved.axes[0]._cats['x'] is moved.axes[1]._cats['x']
    assert moved.axes[1].artists[0]['x'].tolist() == [2.0, 0.0]


def test_hue_and_swarms_in_another_palette_equal_ones_drawn_in_it():
    tidy = _tidy()
    def draw(palette):
        fig, axes = vc.subplots(1, 2, figsize = (8, 3), palette = palette, sharex = True)
        axes[0].boxplot(tidy, x = 'cls', y = 'value', hue = 'cond', swarm = True)
        axes[1].violinplot(tidy, x = 'cls', y = 'value', hue = 'cond', inner = 'swarm', order = ['mannose', 'sialyl'])
        return fig
    moved, direct = draw('lumen').in_palette('poster'), draw('poster')
    assert moved.to_png(72.0) == direct.to_png(72.0) and moved.to_pdf() == direct.to_pdf()


def test_violins_scale_by_area_count_or_width():
    rng = np.random.default_rng(3)
    data = [rng.normal(0, 1, 40), rng.normal(0, 0.1, 10)]
    peaks = {norm: [h.max() for _, h in vc.subplots()[1].violinplot(data, density_norm = norm).artists[0]['shapes']]
             for norm in ('area', 'count', 'width')}
    assert peaks['width'] == pytest.approx([0.4, 0.4]) and max(peaks['area']) == pytest.approx(0.4)
    # The narrow group peaks highest by area, and its fewer values bring it down by count
    assert peaks['area'][1] / peaks['area'][0] == pytest.approx(4 * peaks['count'][1] / peaks['count'][0])
    with pytest.raises(ValueError, match = 'density_norm'):
        vc.subplots()[1].violinplot(data, density_norm = 'height')


def _beads(label, vertical = False):
    """A stand-in for GlycoDraw, as CI has no glycowork: a row of outlined discs per '|'-separated part of a label of
    letters, the first part lowest and longest, its rightmost disc the root (the lowest in a vertical drawing), and a
    bit of text; anything else is no drawing."""
    if not label.replace('|', '').isalpha():
        return None
    rows = label.split('|')
    w, h = 50 * max(map(len, rows)), 50 * len(rows)
    body = []
    for r, row in enumerate(rows):
        for i, _ in enumerate(row):
            x, y = w - 25 - 50 * i, h - 25 - 50 * r
            x, y = (y, w - x) if vertical else (x, y)
            body.append(f'<circle cx="{x}" cy="{y}" r="18" fill="#058F60" stroke="#000000" stroke-width="2"/>')
    body.append(f'<text x="{w / 2}" y="{h - 2}" font-size="12" text-anchor="middle">b4</text>')
    w, h = (h, w) if vertical else (w, h)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'{"".join(body)}</svg>')


def _symbols(ops):
    """Middles and sizes of the discs among a display list's ops, on the page, one per subpath, as a glyph's discs of
    one paint are one path."""
    out = []
    for op in ops:
        if op['kind'] == 'path' and op['fill'] and op['stroke'] and op['fill_rgb'] == pytest.approx(
                (5 / 255, 143 / 255, 96 / 255)):
            m, subs = op['ctm'], []
            for s in op['path']:
                if s[0] == 'm':
                    subs.append([])
                subs[-1] += [(m[0] * s[i] + m[2] * s[i + 1] + m[4], m[1] * s[i] + m[3] * s[i + 1] + m[5])
                             for i in range(1, len(s), 2)]
            for pts in map(np.array, subs):
                out.append((*(pts.min(0) + pts.max(0)) / 2, np.ptp(pts, axis = 0).max()))
    return np.array(out).reshape(-1, 3)


def test_glyph_labels_sit_their_root_on_the_tick():
    fig, ax = vc.subplots(figsize = (5, 4))
    ax.barh(['abc|d', 'ab', '42'], [1, 2, 3])
    ax.tick_params('y', glyphs = _beads)
    ops = fig.display_list()
    beads = _symbols(ops)
    # Four discs and two, and the label that draws nothing stays text
    assert len(beads) == 6 and any(op['kind'] == 'text' and op['text'] == '42' for op in ops)
    for y in ax._ty([0.0, 1.0]):
        # Each glyph's root, its rightmost disc, is level with its tick, and the drawing ends left of the axes
        row = beads[np.abs(beads[:, 1] - y) < 1e-6]
        assert len(row) and row[:, 0].max() + row[0, 2] / 2 < ax.rect[0]
    assert np.ptp(beads[:, 2]) < 1e-6 and beads[0, 2] <= ax._tick_sizes()[1] * vc.text.GLYPH_SYMBOL + 1e-6


def test_glyph_labels_grow_the_page_before_any_is_left_out():
    names = ['abcdefghijklmn'[k] + 'a' * (k % 3 + 1) + '|ab|a' for k in range(14)]
    fig, ax = vc.subplots(figsize = (5, 3))
    ax.barh(names, np.arange(14))
    ax.tick_params('y', glyphs = _beads)
    fig.layout()
    assert ax.ylabels == names and fig.height > 3 * 72
    # Neighbors in a column never meet, whether the labels share one or stagger in two
    boxes = sorted((y + e[1], y + e[3]) for y, e in zip(ax._ty(ax.yticks), (
        ax._glyph_extent('y', vc.text.glyph(_beads, s)) for s in ax.ylabels)))
    step = ax._gcols
    assert all(lo[1] <= hi[0] for lo, hi in zip(boxes[:-step], boxes[step:]))
    # Past what the page may grow, labels are left out as text would be
    fig, ax = vc.subplots(figsize = (5, 1))
    ax.barh([n + 'a' * k for k in range(4) for n in names], np.arange(56))
    ax.tick_params('y', glyphs = _beads)
    fig.layout()
    assert len(ax.ylabels) < 56 and fig.height <= 3 * 72 + 1e-6


def test_crowded_x_glyphs_run_up_the_page():
    asked = []
    def maker(label, vertical):
        asked.append(vertical)
        return _beads(label, vertical)
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.boxplot({'abcdefghijkl'[:k] + 'xyz'[k % 3]: [1, 2, k] for k in range(5, 12)})
    ax.tick_params('x', glyphs = maker)
    beads = _symbols(fig.display_list())
    assert ax.xrot == 90.0 and True in asked
    for x in ax._tx(ax.xticks):
        # The root, the lowest disc, sits on the tick, and the drawing hangs below the axes
        column = beads[np.abs(beads[:, 0] - x) < 1e-6]
        assert len(column) >= 5 and column[:, 1].max() < ax.rect[1]


def test_annotation_glyphs_draw_vertically_when_asked():
    # A row of four discs lies along x, or stands along y with vertical = True, its root lowest at the point
    for vertical in (False, True):
        fig, ax = vc.subplots(figsize = (4, 3))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.annotate('abcd', (0.5, 0.5), glyph = _beads, size = 8, vertical = vertical)
        discs = _symbols(fig.display_list())
        assert len(discs) == 4
        along, across = (discs[:, 1], discs[:, 0]) if vertical else (discs[:, 0], discs[:, 1])
        assert np.ptp(across) < 0.5 and np.ptp(along) > 20
        # its text, the stand-in's linkage, is drawn at this size too
        assert any(op['kind'] == 'text' and op.get('text') == 'b4' for op in fig.display_list())


def test_glyphs_are_stickers_on_a_dark_page_and_halos_over_marks():
    fig, ax = vc.subplots(palette = 'aura-dark')
    ax.scatter([0, 1], [0, 1])
    ax.annotate('abc', (0.5, 0.5), glyph = _beads)
    cut = [op for op in fig.display_list() if op['kind'] == 'path' and op['fill_rgb'] == (1.0, 1.0, 1.0)]
    # One cut runs around the discs, and one around the text's box where the text is drawn
    assert all(op['cap'] == 1 and op['stroke'] for op in cut)
    assert sorted([s[0] for s in op['path']].count('m') for op in cut) in ([3], [1, 3])
    fig, ax = vc.subplots()
    ax.annotate('abc', (0.5, 0.5), glyph = _beads)
    assert sum(op['fill_rgb'] == fig.pal.color('paper') for op in fig.display_list() if op['kind'] == 'path') in (1, 2)
    fig, ax = vc.subplots()
    ax.annotate('abc', (0.5, 0.5), glyph = _beads, halo = 0.0)
    assert not any(op['kind'] == 'path' and op['cap'] == 1 and op['fill_rgb'] == fig.pal.color('paper')
                   for op in fig.display_list())


def test_spread_glyphs_stack_across_both_sides_of_their_points():
    fig, ax = vc.subplots(figsize = (5, 4))
    ax.scatter([0, 1, 2, 3], [1.0, 1.02, 1.04, 0.98])
    for x, y, side in ((0, 1.0, 'left'), (1, 1.02, 'left'), (3, 1.04, 'right'), (2, 0.98, 'right')):
        ax.annotate('abcd|ab', (x, y), offset = (4, 0) if side == 'left' else (-4, 0), ha = side, glyph = _beads,
                    spread = True)
    fig.layout()
    boxes = ax.boxes()[-4:]
    assert len(_symbols(fig.display_list())) == 24
    # The four drawings span one another across the page, so they stack, and no two meet
    for i in range(4):
        for j in range(i + 1, 4):
            a, b = boxes[i], boxes[j]
            assert a[3] <= b[1] + 1e-6 or b[3] <= a[1] + 1e-6 or a[2] <= b[0] or b[2] <= a[0]


def test_spread_glyphs_beside_directly_named_groups_settle():
    # Placing the groups' names once asked where the spread glyphs went, which asked where the names went, without end
    fig, ax = vc.subplots(figsize = (5, 4))
    ax.scatter([0, 1, 2, 3, 4, 5], [1.0, 1.1, 0.2, 0.3, 0.25, 0.15], hue = ['up', 'up', 'flat', 'flat', 'flat', 'flat'])
    ax.annotate('abcd|ab', (0, 1.0), glyph = _beads, spread = True)
    ax.annotate('abc|a', (1, 1.1), glyph = _beads, spread = True)
    fig.layout()
    assert len(_symbols(fig.display_list())) == 10
    assert {'up', 'flat'} <= {o['text'] for o in fig._canvas().ops if o['kind'] == 'text'}


def test_legend_rows_hold_their_glyphs():
    fig, ax = vc.subplots(figsize = (5, 4))
    for name in ('abc|ab|a', 'ab', 'x1'):
        ax.plot([0, 1], [0, 1], label = name)
    ax.legend('right', glyphs = _beads)
    ops = fig.display_list()
    assert len(_symbols(ops)) == 8 and any(op['kind'] == 'text' and op['text'] == 'x1' for op in ops)
    spots, (w, h) = ax._legend_grid()
    assert h > 3 * vc.axes.LEGEND_ROW and spots[1][1] - spots[0][1] > vc.axes.LEGEND_ROW


def test_a_label_held_to_a_share_of_the_height_stays_in_its_band():
    fig, ax = vc.subplots(figsize = (5, 4))
    ax.vlines([1.0, 2.0, 3.0], 0.0, [1.0, 3.0, 2.0])
    ax.annotate('abc', (2.0, 0.9), glyph = _beads, y_fraction = True, ha = 'center', va = 'bottom')
    ax.annotate('peak', (3.0, 0.95), y_fraction = True, ha = 'center')
    fig.layout()
    x0, y0, w, h = ax.rect
    # Its discs just over nine tenths of the height, over its text and cut, whatever the data, which it leaves the
    # limits to, centered on x
    discs = _symbols(fig.display_list())
    assert 0.0 < (discs[:, 1] - discs[:, 2] / 2).min() - (y0 + 0.9 * h) < 6.0 and ax.get_ylim()[1] < 3.5
    assert discs[:, 0].mean() == pytest.approx(float(ax._tx(2.0)), abs = 0.01)
    # Zooming keeps it in its band, and leaving its x behind takes it away
    lowest = (discs[:, 1] - discs[:, 2] / 2).min() - (y0 + 0.9 * h)
    ax.set_ylim(0.0, 1.5)
    discs = _symbols(fig.display_list())
    assert (discs[:, 1] - discs[:, 2] / 2).min() - (ax.rect[1] + 0.9 * ax.rect[3]) == pytest.approx(lowest)
    ax.set_xlim(0.0, 1.5)
    assert not any(op['kind'] == 'text' and op['text'] == 'peak' for op in fig.display_list())
    with pytest.raises(ValueError, match = 'y_fraction'):
        ax.annotate('ab', (1.0, 0.5), glyph = _beads, y_fraction = True, spread = True)


def test_spread_glyphs_move_with_their_points_while_a_window_drafts():
    fig, ax = vc.subplots(figsize = (5, 4))
    xs, ys = [0.0, 1.0, 2.0, 3.0], [1.0, 1.02, 1.04, 0.98]
    ax.scatter(xs, ys)
    for x, y in zip(xs, ys):
        ax.annotate('abcd|ab', (x, y), glyph = _beads, spread = True)
    fig.layout()
    settled = dict(ax._place_glyphs())
    ax.set_xlim(-0.5, 3.4)
    fig._draft = True
    fig.layout()
    moved = ax._place_glyphs()
    # Each drawing and its leader moved by just as much as its point
    for a, (px, py) in zip([a for a in ax.artists if a['kind'] == 'text'], ax._glyph_settled[1]):
        dx = float(ax._tx(a['x'])) - px
        (gx, gy, leader, _), (sx, sy, slead, _) = moved[id(a)], settled[id(a)]
        assert gx - sx == pytest.approx(dx) and gy == pytest.approx(sy) and (leader is None) == (slead is None)
    # Once it settles, they are placed in full, as a file always places them
    fig._draft = False
    fig.layout()
    full = ax._place_glyphs()
    fresh, axf = vc.subplots(figsize = (5, 4))
    axf.scatter(xs, ys)
    for x, y in zip(xs, ys):
        axf.annotate('abcd|ab', (x, y), glyph = _beads, spread = True)
    axf.set_xlim(-0.5, 3.4)
    fresh.layout()
    places = [np.array(sorted(v[:2] for v in p.values()), dtype = float) for p in (full, axf._place_glyphs())]
    assert places[0] == pytest.approx(places[1])


def test_named_arrows_and_annotations_answer_the_mouse():
    import json
    fig, ax = vc.subplots(figsize = (5, 4))
    ax.arrow(0.0, 0.0, 1.0, 1.0, name = 'Gal(b1-4)', lw = 1.0)
    ax.arrow(1.0, 0.0, 2.0, 1.0, name = 'Gal(b1-4)', lw = 1.0)
    ax.scatter([0.0, 1.0], [0.0, 1.0], names = ['abc', 'ab'])
    ax.annotate('abc', (0.0, 0.0), glyph = _beads)
    ax.annotate('ab', (1.0, 1.0))
    ax.off()
    plain = fig._canvas().ops
    hover = fig._canvas(hover = True, layout = False).ops
    # Each named arrow gains an unpainted grip as wide as the pointer needs, and each label of a point its whole box,
    # and nothing else changes
    grips = [o for o in hover if o.get('grip')]
    lines = [o for o in grips if o['stroke']]
    assert len(lines) == 2 and all(o['line_width'] == vc.axes.GRIP and o['stroke_alpha'] == 0.0 for o in lines)
    assert len(grips) == 4 and all(o['fill_alpha'] == 0.0 for o in grips if o['fill'])
    assert [{k: v for k, v in o.items() if k not in vc.figure.TAGS} for o in hover if o not in grips] == plain
    texts, table = json.loads(re.search(r'var T = (.*?), word = ', fig.to_svg(interactive = True)).group(1))
    rows = [([texts[k] for k in names], [texts[k] for k in said]) for names, said, *_ in table]
    # Arrows of one name light together, a drawing lights its point and says its label, a text label lights its point
    # without a box of its own, and points of axes switched off say no positions
    assert (['Gal(b1-4)'], ['Gal(b1-4)']) in rows and (['abc'], ['abc']) in rows and (['ab'], []) in rows
    assert (['ab'], ['ab']) in rows


def test_hidden_names_the_points_a_field_takes():
    rng = np.random.default_rng(0)
    xy = rng.normal(size = (3000, 2)) * 0.3
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'poster')
    ax.scatter(xy[:, 0], xy[:, 1], s = 60, names = ['p%d' % i for i in range(3000)])
    ax.scatter([5.0], [5.0])
    fig.layout()
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    fig.layout()
    hidden = ax.hidden(ax.artists[0])
    shown = {o.get('part') for o in fig._shapes() if str(o.get('part')).startswith('p')}
    assert hidden.shape == (3000, ) and 2000 < hidden.sum() < 3000
    assert shown == {'p%d' % i for i in np.flatnonzero(~hidden)}
    assert not ax.hidden(ax.artists[1]).any()
    fig, ax = vc.subplots()
    ax.scatter(xy[:, 0], xy[:, 1], density = False)
    assert not ax.hidden(ax.artists[0]).any()


def test_glyph_figures_save_everywhere_and_replay_in_another_palette(tmp_path):
    def draw(palette):
        fig, heat = vc.clustermap(np.arange(12.0).reshape(4, 3) % 5, yticklabels = ['abc', 'ab|a', 'abcd', 'zz9'],
                                  palette = palette, glyphs = _beads)
        heat.annotate('ab', (1, 1), glyph = _beads)
        return fig
    for kind in ('png', 'pdf', 'svg'):
        draw('lumen').save(tmp_path / f'glyphs.{kind}')
    # The drawing's text is embedded with the page's own
    assert b'/FontFile2' in (tmp_path / 'glyphs.pdf').read_bytes()
    moved, direct = draw('couture').in_palette('poster'), draw('poster')
    assert moved.to_png(72.0) == direct.to_png(72.0) and moved.to_pdf() == direct.to_pdf()


def test_glyph_makers_are_checked_and_registered():
    with pytest.raises(ValueError, match = 'Glyphs come from'):
        vc.subplots()[1].tick_params('y', glyphs = 'snfg')
    vc.register_glyphs('beads', _beads)
    fig, ax = vc.subplots()
    ax.bar(['abc', 'de'], [1, 2])
    ax.tick_params('x', glyphs = 'beads')
    assert len(_symbols(fig.display_list())) == 5
    ax.tick_params('x', glyphs = False)
    assert not len(_symbols(fig.display_list()))


def test_a_glyph_writes_each_paint_once_and_keeps_its_text_at_any_size():
    g = vc.text.glyph(_beads, 'abcd|ab')
    # Six discs of one paint are one path, and the cut one path for shapes and one for the text's box
    assert len([op for op in g.ops if op['kind'] == 'path']) == 1 and len(g.cut) == 2
    # A glyph's text, such as a glycan's linkages, is drawn however small the glyph
    c = pdfwrite.Canvas(BytesIO(), (200, 200))
    vc.text.draw_glyph(c, g, 100, 100, 3.0, (1.0, 1.0, 1.0))
    assert sum(op['kind'] == 'text' for op in c.ops) == 1 and len(c.ops) == 4 and c.glyphs
    c = pdfwrite.Canvas(BytesIO(), (200, 200))
    vc.text.draw_glyph(c, g, 100, 100, 30.0, (1.0, 1.0, 1.0))
    assert sum(op['kind'] == 'text' for op in c.ops) == 1 and len(c.ops) == 4 and c.glyphs


def test_crowded_glyph_rows_stagger_in_two_columns():
    names = ['abcdefghijklmnopqrstuvwxyz'[k] + 'a' * (k % 3 + 1) + '|ab|a|a' for k in range(26)]
    fig, ax = vc.subplots(figsize = (5, 3))
    ax.barh(names, np.arange(26))
    ax.tick_params('y', glyphs = _beads)
    ops = fig.display_list()
    # One column would need more than the threefold page, and two fit within it
    assert ax._gcols == 2 and ax.ylabels == names and fig.height <= 3 * 3 * 72 + 1e-6
    # Where the page may grow enough, the labels keep one column, and past what it may, some are left out once
    fig, ax = vc.subplots(figsize = (5, 8))
    ax.barh(names, np.arange(26))
    ax.tick_params('y', glyphs = _beads)
    fig.layout()
    assert ax._gcols == 1 and ax.ylabels == names
    fig, ax = vc.subplots(figsize = (5, 2))
    ax.barh(names, np.arange(26))
    ax.tick_params('y', glyphs = _beads)
    fig.layout()
    assert len(ax.ylabels) == 13 and fig.height == pytest.approx(3 * 2 * 72)
    # Every other row reaches its label through a hairline, and both columns face the axes from the left
    widths, offsets = ax._ytick_columns(ax._tick_sizes()[1])
    assert sorted(set(offsets))[0] == 0.0 and len(set(offsets)) == 2 and widths > max(offsets)
    hairlines = [op for op in ops if op['kind'] == 'path' and op['stroke'] and not op['fill']
                 and abs(op['line_width'] - 0.4 * fig.pal.spacing) < 1e-9]
    assert len(hairlines) == 13
    beads = _symbols(ops)
    assert beads[:, 0].max() < ax.rect[0]


def test_glyph_rows_keep_to_a_page_that_cannot_grow():
    names = ['abcdefg'[k] * (k % 3 + 4) + '|ab|a|a' for k in range(7)]
    # Axes at a fixed place stagger only as wide as the room left of them, smaller where it is narrow, and past that
    # keep one column, below the least size, rather than run off the page
    for left, cols in ((40, 2), (25, 2), (14, 1)):
        fig = vc.Figure(8, 4)
        ax = fig.add_axes((left, 10, 140, 60), unit = 'mm')
        ax.barh(names, np.arange(7))
        ax.tick_params('y', glyphs = _beads, labelsize = 14)
        beads = _symbols(fig.display_list())
        assert ax.ylabels == names and ax._gcols == cols and (beads[:, 0] - beads[:, 2] / 2).min() >= 0
        boxes = sorted((y + e[1], y + e[3]) for y, e in zip(ax._ty(ax.yticks), (
            ax._glyph_extent('y', vc.text.glyph(_beads, s)) for s in ax.ylabels)))
        assert all(lo[1] <= hi[0] + 1e-6 for lo, hi in zip(boxes[:-cols], boxes[cols:]))
    assert vc.text.GLYPH_MIN / 2 <= ax._gscale['y'] < vc.text.GLYPH_MIN
    # A page held to a window's size keeps them within the share of their cell that margins may take
    fig, ax = vc.subplots(figsize = (5, 3))
    ax.barh(names, np.arange(7))
    ax.tick_params('y', glyphs = _beads, labelsize = 14)
    fig.set_size(5, 2)
    fig.layout()
    assert ax.ylabels == names and ax._margins()[0] + ax._margins()[1] <= 0.55 * ax._room[2] + 1e-6


def _crossings(spots):
    """How many pairs of the leaders among placed glyphs cross."""
    lines = [v[2] for v in spots.values() if v[2] is not None]
    turn = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return sum(turn(u[:2], u[2:], v[:2]) * turn(u[:2], u[2:], v[2:]) < 0 and
               turn(v[:2], v[2:], u[:2]) * turn(v[:2], v[2:], u[2:]) < 0
               for n, u in enumerate(lines) for v in lines[n + 1:])


def test_spread_glyphs_find_room_inside_the_axes():
    rng = np.random.default_rng(5)
    x, y = rng.normal(0, 0.3, 60), rng.normal(0, 0.3, 60)
    fig, ax = vc.subplots(figsize = (6, 5))
    ax.scatter(x, y)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    for i in range(8):
        ax.annotate('abc|ab', (x[i], y[i]), glyph = _beads, spread = True)
    fig.layout()
    boxes = ax.boxes()[-8:]
    x0, y0, w, h = ax.rect
    assert (boxes[:, 0] >= x0 - 1e-6).all() and (boxes[:, 2] <= x0 + w + 1e-6).all()
    assert (boxes[:, 1] >= y0 - 1e-6).all() and (boxes[:, 3] <= y0 + h + 1e-6).all()
    for i in range(8):
        for j in range(i + 1, 8):
            a, b = boxes[i], boxes[j]
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
    # Drawn where boxes() says, each with a leader where it stands apart, and no two leaders cross
    spots = ax._place_glyphs()
    assert len(spots) == 8 and not _crossings(spots)
    # A crowd too dense to label point by point keeps its drawings apart, uncrossed, on the page, and off its points
    fig, ax = vc.subplots(figsize = (6, 5))
    ax.scatter(np.zeros(14), np.linspace(0, 0.5, 14))
    ax.set_xlim(-10, 10)
    ax.set_ylim(-3, 3)
    for i, y in enumerate(np.linspace(0, 0.5, 14)):
        ax.annotate('abcde'[:i % 4 + 2] + '|ab', (0.0, y), glyph = _beads, spread = True)
    fig.layout()
    spots, boxes = ax._place_glyphs(), ax.boxes()[-14:]
    assert not _crossings(spots)
    # No drawing covers another's point
    px, ys = float(ax._tx(0.0)), ax._ty(np.linspace(0, 0.5, 14))
    assert (boxes[:, 1] >= 0).all()
    assert not any(b[0] + 1 < px < b[2] - 1 and b[1] + 1 < y < b[3] - 1 for i, b in enumerate(boxes)
                   for j, y in enumerate(ys) if i != j)
    for i in range(14):
        for j in range(i + 1, 14):
            a, b = boxes[i], boxes[j]
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
    # The same page places them the same way
    assert fig.to_png(72.0) == fig.to_png(72.0)
    # A few drawings with room around them grow past their type's size, and a size given by hand is the largest
    for size, largest in ((None, max(vc.axes.GLYPH_SIZES)), (6.0, 1.0)):
        fig, ax = vc.subplots(figsize = (6, 5))
        ax.scatter([0, 1], [0, 1])
        ax.annotate('ab', (0.2, 0.8), glyph = _beads, spread = True, size = size)
        fig.layout()
        (_, _, _, pts), = ax._place_glyphs().values()
        assert pts == pytest.approx((size or 8.6) * vc.text.GLYPH_SYMBOL * largest)


def test_a_halo_follows_tracked_letters():
    c = pdfwrite.Canvas(BytesIO(), (400, 100))
    vc.text.draw(c, 10, 50, 'HALO', 20, (0, 0, 0), tracking = 6.0, halo = 2.0)
    halo, letters = c.ops[0], c.ops[1]
    xs = [s[i] + halo['ctm'][4] for s in halo['path'] for i in range(1, len(s), 2)]
    _, w, (lead, tail) = vc.text._pieces('HALO', vc.text.fonts()[0], 20, 6.0, False)
    # The ink starts at the anchor, and the halo's last letter ends where the tracked text's ink does, not a tracking
    # per letter short
    assert w == pytest.approx(width('HALO', 20) + 4 * 6.0) and min(xs) == pytest.approx(10, abs = 0.05)
    assert max(xs) == pytest.approx(10 + w - lead - tail, abs = 0.05) and letters['char_space'] == 6.0


def test_glycans_draw_through_glycowork():
    pytest.importorskip('glycowork')
    assert vc.text.glyph('glycan', 'Gal(b1-4)GlcNAc') is not None and vc.text.glyph('glycan', 'not a glycan') is None


def _cloud(n = 20000, seed = 3):
    rng = np.random.default_rng(seed)
    return np.r_[rng.normal(0, 0.3, (n, 2)), rng.uniform(-4, 4, (40, 2))]


def test_points_that_pile_up_give_way_to_a_field_and_sparse_ones_stay():
    pal = get_palette('poster')
    xy = _cloud() * 40 + 200
    (bands, keep, veiled), = marks.crowd(pal, [(xy[:, 0], xy[:, 1], 3.0, pal.color('a1'))], (0.0, 0.0, 400.0, 400.0))
    # The core is a map of bands in the hue's shades, faint outside to strong inside, and its points give way to it
    shades = [pal.color(s) for s in pal.a[::-1]]
    assert len(bands) == marks.CROWD_BANDS and keep[:20000].mean() < 0.3
    assert bands[0][0] == pytest.approx(tuple(ramp(shades, 0.1)))
    assert bands[-1][0] == pytest.approx(tuple(ramp(shades, 0.9)))
    # Every outline closes on itself
    assert all(xs[0] == xs[-1] and ys[0] == ys[-1] for _, outlines in bands for xs, ys in outlines)
    far = np.hypot(*(xy[20000:] - 200).T) > 80
    assert far.sum() > 30 and keep[20000:][far].all()
    sparse = marks.crowd(pal, [(xy[20000:, 0], xy[20000:, 1], 3.0, pal.color('a1'))], (0.0, 0.0, 400.0, 400.0))
    assert sparse[0][0] is None and sparse[0][1].all() and not sparse[0][2].any()
    # Under the translucent outer bands lie some of the hidden points, thinned out, and none of those drawn
    assert not (veiled & keep).any() and 0 < veiled.sum() < (~keep).sum() / 2
    # Outlines keep far fewer vertices than the grid has cells along them, where marching squares sets one per cell
    spans = np.concatenate([np.hypot(np.diff(xs), np.diff(ys)) for _, outlines in bands for xs, ys in outlines])
    assert spans.mean() > 3 * marks.CROWD_CELL


def test_a_field_lies_under_the_points_in_every_format_and_density_false_keeps_them():
    xy = _cloud()
    fig, ax = vc.subplots(figsize = (4, 4), palette = 'aura')
    ax.scatter(xy[:, 0], xy[:, 1], s = 12)
    ops = fig.display_list()
    bands = [i for i, op in enumerate(ops) if op.get('even_odd')]
    shapes = [i for i, op in enumerate(ops) if op['kind'] in ('path', 'markers') and op.get('mark')
              and not op.get('even_odd')]
    # Vector bands under the points, each over a soft shadow in steps that cast none of their own
    assert len(bands) == marks.CROWD_BANDS and shapes and max(bands) < min(shapes)
    steps = [i for i, op in enumerate(ops) if op.get('grain') and op['kind'] == 'path']
    assert len(steps) == marks.CROWD_SOFT * marks.CROWD_BANDS and max(steps) < max(bands)
    assert not any(ops[i].get('mark') for i in steps)
    # The outer bands are translucent over a grain of the points they hold, one image that casts no shadow, and the
    # bands further in are opaque
    assert [ops[i]['fill_alpha'] for i in bands] == list(marks.CROWD_VEIL) + [1.0] * (
        marks.CROWD_BANDS - len(marks.CROWD_VEIL))
    grain = [i for i, op in enumerate(ops) if op.get('grain') and op['kind'] == 'image']
    assert len(grain) == 1 and grain[0] < min(bands)
    assert not ops[grain[0]].get('mark') and fig.to_pdf() == fig.to_pdf()
    plain, ax = vc.subplots(figsize = (4, 4), palette = 'aura')
    ax.scatter(xy[:, 0], xy[:, 1], s = 12, density = False)
    assert not any(op.get('even_odd') for op in plain.display_list())
    # Raster output thins the same points, and draws faster for it
    assert fig.to_png(dpi = 60) != plain.to_png(dpi = 60)


def test_a_color_scale_keeps_every_point():
    xy = _cloud()
    fig, ax = vc.subplots(figsize = (4, 4))
    ax.scatter(xy[:, 0], xy[:, 1], c = xy[:, 0], s = 12)
    assert not any(op.get('even_odd') for op in fig.display_list())


def test_tabular_figures_take_one_width_and_leave_tabular_fonts_alone(tmp_path):
    path = os.path.join(os.path.dirname(pdfwrite.__file__), 'fonts', 'Pyranova-Regular.ttf')
    pdfmetrics.registerFont(pdfwrite.TTFont('Pyranova', path))
    # Pyranova's figures are tabular, as Century Gothic's are, so its numbers stay one piece
    assert vc.text._figures('Pyranova') is None
    assert len(vc.text._pieces('10.5', 'Pyranova', 10, 0.0, True)[0]) == 1
    # A copy whose 1 is narrower has figures of two widths
    font, data = pdfmetrics.fonts['Pyranova'].ttf, bytearray(open(path, 'rb').read())
    hmtx = font.tables['hmtx'][0] + 4 * font.gid('1')
    data[hmtx:hmtx + 2] = struct.pack('>H', struct.unpack('>H', data[hmtx:hmtx + 2])[0] // 2)
    (tmp_path / 'narrow.ttf').write_bytes(bytes(data))
    pdfmetrics.registerFont(pdfwrite.TTFont('Narrow', str(tmp_path / 'narrow.ttf')))
    cell = vc.text._figures('Narrow')
    pieces, w, _ = vc.text._pieces('11', 'Narrow', 10, 0.0, True)
    assert cell and w == pytest.approx(2 * cell * 10) and len(pieces) == 2
    assert vc.text._pieces('10', 'Narrow', 10, 0.0, True)[1] == pytest.approx(w)


def test_numeric_y_labels_line_up_on_their_decimal_points():
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.plot([0, 1, 2], [0, 1.5, 0.2])
    ax.set_yticks([0, 0.5, 1, 1.5])
    ops = [op for op in fig.display_list() if op['kind'] == 'text']
    rows = {}
    for op in ops:
        rows.setdefault(round(op['ctm'][5] + op['y'], 2), []).append(op)
    points = []
    for label in ('0', '0.5', '1', '1.5'):
        row = next(r for r in rows.values() if ''.join(o['text'] for o in sorted(r, key = lambda o: o['x'])) == label)
        left, size = min(o['ctm'][4] + o['x'] for o in row), row[0]['size']
        # Where its cells start: a figure narrower than its cell stands centered in it, in a font whose figures differ
        left -= vc.text._pieces(label, vc.text.fonts()[0], size, 0.0, True)[0][0][1]
        points.append(left + width(label.split('.')[0], size, tabular = True))
    assert max(points) - min(points) < 1e-6


def test_text_lines_up_by_its_ink():
    c = pdfwrite.Canvas(BytesIO(), (200, 100))
    for ha in ('left', 'right'):
        c.ops = []
        vc.text.draw(c, 100, 50, 'Title', 20, (0, 0, 0), ha = ha)
        op = c.ops[0]
        name = vc.text.fonts()[0]
        lsb, rsb = vc.text._bearings(name, 'T')[0], vc.text._bearings(name, 'e')[1]
        start = op['ctm'][4] + op['x']
        expect = 100 - lsb * 20 if ha == 'left' else 100 + rsb * 20 - width('Title', 20)
        assert start == pytest.approx(expect)
    # Numbers set as a table's line up by their cells instead
    c.ops = []
    vc.text.draw(c, 100, 50, '15', 20, (0, 0, 0), ha = 'right', tabular = True)
    cells = min(o['ctm'][4] + o['x'] for o in c.ops) - vc.text._pieces('15', name, 20, 0.0, True)[0][0][1]
    assert cells == pytest.approx(100 - width('15', 20, tabular = True))


def test_apca_and_ciede2000_match_their_references():
    from viscose.palettes import apca, delta_e
    # APCA-W3's own examples, and Sharma, Wu, and Dalal's (2005) CIEDE2000 test pairs
    assert apca((0, 0, 0), (1, 1, 1)) == pytest.approx(106.04, abs = 0.05)
    assert apca((1, 1, 1), (0, 0, 0)) == pytest.approx(107.88, abs = 0.05)
    assert apca((0x88 / 255,) * 3, (1, 1, 1)) == pytest.approx(63.06, abs = 0.05)
    assert apca((1, 1, 1), (0x88 / 255,) * 3) == pytest.approx(68.54, abs = 0.05)
    pairs = [((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425), ((50, 3.1571, -77.2803), (50, 0, -82.7485), 2.8615),
             ((50, -1.3802, -84.2814), (50, 0, -82.7485), 1.0), ((50, 2.5, 0), (73, 25, -18), 27.1492),
             ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644)]
    assert delta_e([p[0] for p in pairs], [p[1] for p in pairs]) == pytest.approx([p[2] for p in pairs], abs = 1e-4)


def test_colors_of_different_hues_are_moved_apart_for_color_blind_readers():
    from viscose.palettes import CVD_MIN, apart
    rng = np.random.default_rng(5)
    fig, ax = vc.subplots(figsize = (4, 4), palette = 'aura')
    ax.scatter(rng.normal(size = 80), rng.normal(size = 80), hue = np.repeat(list('ABCD'), 20))
    fig.layout()
    colors = [a['rgb'] for a in ax.artists if a['kind'] == 'points']
    assert any(why == 'color vision' for _, _, why in fig.adjusted) and len(set(colors)) == 4
    # Each color's hue is its nearest palette shade's, as the check moves colors only within their hue
    from viscose.palettes import _hex, _oklab
    shades = [(i, fig.pal.color(s)) for i, h in enumerate((fig.pal.a, fig.pal.b)) for s in h]
    hue = lambda c: min(shades, key = lambda s: np.linalg.norm(_oklab(s[1]) - _oklab(c)))[0]
    assert all(apart(c, d) >= CVD_MIN for c in colors for d in colors if c != d and hue(c) != hue(d))
    # Each move is a small one, so that the figure keeps its look
    assert all(np.linalg.norm(_oklab(_hex(a)) - _oklab(_hex(b))) < 0.25 for a, b, _ in fig.adjusted)
    # The legend shows what the plot does, and laying out again changes nothing
    assert [e[1] for e in ax.legend_items] == colors
    before = list(fig.adjusted)
    fig.layout()
    assert fig.adjusted == before
    # Saving again writes the same file: each layout starts from the colors as drawn, as a moved color checked again
    # had moved once more (the gallery's groups in Aura-dark wrote another median color the second time)
    assert [a['rgb'] for a in ax.artists if a['kind'] == 'points'] == colors
    fig, _ = vc.subplots(figsize = (6, 4), palette = 'poster-dark')
    fig.axes[0].scatter(rng.normal(size = 80), rng.normal(size = 80), hue = np.repeat(list('ABCDEF'), 80 // 6 + 1)[:80])
    first, notes = fig.to_svg(), list(fig.adjusted)
    assert fig.adjusted and fig.to_svg() == first and fig.to_pptx() == fig.to_pptx()
    # Every layout says all that moved, the palette's own text too, and a series added after a save keeps its entry
    assert any(why == 'contrast' for *_, why in notes) and fig.adjusted == notes
    fig.axes[0].plot([0, 1], [0, 1], color = '#CC3333', label = 'added')
    fig.to_svg()
    assert [e[0] for e in fig.axes[0].legend_items] == list('ABCDEF') + ['added'] and '1 more' in fig.alt_text


def test_a_moved_color_never_merges_two_groups():
    # Six Aura groups: a1 and b0 run together for color-blind readers, and moving a1 lighter had put it 0.03 from a2,
    # so that two of a glycowork PCA's groups were one pink for every reader (2026-12-16)
    from viscose.palettes import CVD_MIN, _hex, apart
    rng = np.random.default_rng(5)
    for k in range(2, 9):
        fig, ax = vc.subplots(figsize = (4, 4), palette = 'aura')
        ax.scatter(rng.normal(size = 6 * k), rng.normal(size = 6 * k), hue = np.repeat([f'g{i}' for i in range(k)], 6))
        fig.layout()
        colors = [a['rgb'] for a in ax.artists if a['kind'] == 'points']
        moved = {tuple(float(v) for v in _hex(b)) for _, b, _ in fig.adjusted}
        assert len(set(colors)) == k
        assert all(apart(c, d) >= CVD_MIN for c in colors for d in colors if c != d and tuple(c) in moved)


def test_a_pale_shade_beside_another_hues_pale_shade_stays_pale():
    # Pale Aura pink and teal boxes side by side: the teal needs contrast and runs into the pink for color-blind
    # readers; holding the teal apart on its own had darkened it at its low chroma into a gray (2026-12-17), while the
    # pass over hues settles the pair with a small change
    from viscose.palettes import CVD_MIN, _hex, _oklch, apart
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
    rng = np.random.default_rng(0)
    ax.boxplot([rng.random(30) for _ in range(4)], positions = [0, 1, 2, 3], colors = ['a1', 'a3', 'b1', 'b3'],
               points = False, fliers = False, legend = False)
    fig.layout()
    moved = dict((a, b) for a, b, _ in fig.adjusted)
    teal = _hex(moved.get('#C1EFE8', '#C1EFE8'))
    pink = _hex(moved.get('#F6BFD0', '#F6BFD0'))
    assert _oklch(teal)[0] > 0.85 and apart(teal, pink) >= CVD_MIN


def test_legibility_leaves_passing_colors_alone_and_can_be_switched_off():
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'lumen')
    ax.plot([0, 1], [0, 1], color = 'a1')
    ax.plot([0, 1], [1, 0], color = 'yellow')
    ax.text(0.5, 0.5, 'pale', color = 'a3')
    fig.layout()
    found = {a['kind']: a['rgb'] for a in ax.artists}
    assert ax.artists[0]['rgb'] == fig.pal.color('a1') and found['text'] != fig.pal.color('a3')
    assert ax.artists[1]['rgb'] != (1.0, 1.0, 0.0)
    off, ax = vc.subplots(figsize = (4, 3), palette = 'lumen')
    off.legible = False
    ax.plot([0, 1], [1, 0], color = 'yellow')
    off.layout()
    assert ax.artists[0]['rgb'] == (1.0, 1.0, 0.0) and off.adjusted == []


def test_a_press_prints_what_it_can_and_keeps_the_hue_of_what_it_cannot():
    from viscose.palettes import REACH, _oklch, cielab, delta_e
    press = vc.Press()
    inside = np.array([get_palette('aura').color('a1')])
    assert delta_e(press.lab(press.separate(inside)), cielab(inside))[0] < REACH
    pale = get_palette('lumen').color('a3')
    printed = press.printed(np.array([pale]))[0]
    (L0, C0, h0), (L1, C1, h1) = _oklch(pale), _oklch(printed)
    # Out of the press's gamut, it gives up chroma, not hue or lightness
    assert C1 < C0 and abs(L1 - L0) < 0.03 and abs((h1 - h0 + np.pi) % (2 * np.pi) - np.pi) < 0.1
    ink = press.separate(np.array([[0.11, 0.1, 0.09], [1.0, 1.0, 1.0]]))
    # Near-black text takes mostly black ink, and white takes none
    assert ink[0, 3] > 0.6 and ink[1].max() < 1e-6 and (ink.sum(1) <= press.ink_limit + 1e-9).all()
    rows = press.gamut('lumen')
    assert rows[0][0] == 'a3' and rows[0][3] == max(r[3] for r in rows)


def test_the_default_press_writes_an_output_profile_that_reads_back():
    import struct
    icc = vc.Press().icc()
    assert icc[12:24] == b'prtrCMYKLab ' and icc[36:40] == b'acsp' and struct.unpack('>I', icc[:4])[0] == len(icc)
    count = struct.unpack('>I', icc[128:132])[0]
    tags = {sig for sig, _, _ in struct.iter_unpack('>4sII', icc[132:132 + 12 * count])}
    assert {b'desc', b'cprt', b'wtpt', b'A2B0', b'A2B1', b'B2A0', b'B2A1', b'gamt'} <= tags
    again = vc.Press(icc)
    gray = np.array([[0.5, 0.5, 0.5]])
    assert np.allclose(again.lab(vc.Press().separate(gray)), vc.Press().lab(vc.Press().separate(gray)))


def test_a_pdf_for_a_press_is_a_pdf_x_in_cmyk(tmp_path):
    import zlib
    if not hasattr(pdfwrite.Canvas(BytesIO()), 'pdfx'):
        pytest.skip('needs glycorender with CMYK output')
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
    fig.suptitle('Print')
    ax.bar(['a', 'b'], [1, 2], color = 'b2')
    ax.scatter(*_cloud(3000).T, s = 10)
    pdf = fig.to_pdf(press = True)
    assert pdf.startswith(b'%PDF-1.6') and b'DeviceRGB' not in pdf and b'/DeviceCMYK' in pdf
    for key in (b'/OutputIntents', b'/S /GTS_PDFX', b'(CGATS TR 001)', b'/DestOutputProfile', b'/TrimBox', b'/ID [',
                b'/Trapped /False', b'<pdfxid:GTS_PDFXVersion>PDF/X-4</pdfxid:GTS_PDFXVersion>', b'(Print)'):
        assert key in pdf
    streams = []
    for s in re.findall(rb'stream\n(.*?)\nendstream', pdf, re.S):
        try:
            streams.append(zlib.decompress(s))
        except zlib.error:
            pass
    content = [s for s in streams if b' cm' in s and b'BT' in s][0]
    assert re.search(rb' k\n', content) and not re.search(rb' rg\n', content) and not re.search(rb' RG\n', content)
    assert any(s[12:24] == b'prtrCMYKLab ' for s in streams)
    with pytest.raises(ValueError):
        fig.save(tmp_path / 'print.svg', press = True)
    proof = fig.to_png(dpi = 40, press = True)
    assert proof[:8] == b'\x89PNG\r\n\x1a\n' and proof != fig.to_png(dpi = 40)


def _in_theme(svg, dark):
    """An SVG of both themes as a reader without the dark rule, or with it, sees it: what only the other theme draws
    gone, and each class's dark paint in place of the light one, with each gradient and clip as what it is, as their
    ids hold a checksum of the text."""
    style = re.search(r'<style>(.*?)</style>\n', svg)
    props = dict(re.findall(r'(--c\d+):(#[0-9A-F]{6})', style.group(1))) if style else {}
    rules = {cls: [p.split(':', 1) for p in rule.split(';')]
             for cls, rule in re.findall(r' \.(k\d+)\{([^}]*)\}', style.group(1))} if style else {}
    out = []
    for line in (svg.replace(style.group(0), '') if style else svg).split('\n'):
        found = re.search(r' class="([^"]+)"', line)
        if found:
            cls, line = found.group(1), line.replace(found.group(0), '')
            if cls == ('vl' if dark else 'vd'):
                continue
            line = line.replace(' display="none"', '')
            for prop, value in rules.get(cls, []) if dark else []:
                value = re.sub(r'var\((--c\d+)\)', lambda m: props[m.group(1)], value)
                at = line.index(' />')
                head, start = line[:at], max(line[:at].rfind('<path '), line[:at].rfind('<rect '))
                element = head[start:]
                element = (re.sub(r' %s="[^"]*"' % prop, ' %s="%s"' % (prop, value), element)
                           if ' %s="' % prop in element else element + ' %s="%s"' % (prop, value))
                line = head[:start] + element + line[at:]
        out.append(line)
    text = '\n'.join(out)
    defs = dict(re.findall(r'<(?:linearGradient|radialGradient|clipPath) id="([^"]+)"(.*?)</', text))
    # The alt text's title and desc, whose ids hold the checksum too
    body = [re.sub(r' id="\w+_(title|desc)"', '', line) for line in text.split('\n')
            if not line.startswith(('<?xml', '<svg', '<defs>'))]
    return [re.sub(r' (fill|stroke)-opacity="1"', '', re.sub(r'url\(#([^)]+)\)', lambda m: defs[m.group(1)], line))
            for line in body]


@pytest.mark.parametrize('palette', ['aura', 'couture'])
def test_an_svg_in_both_themes_is_each_theme_exactly(palette):
    fig, axes = vc.subplots(1, 2, figsize = (8, 4), palette = palette)
    x = np.linspace(0, 6, 40)
    axes[0].plot(x, np.sin(x), label = 'sine')
    axes[0].bar([1, 2, 3], [0.5, 0.8, 0.3], color = fig.pal.groups(2, 1))
    axes[0].legend()
    axes[1].scatter(*_cloud(260).T, hue = ['a', 'b', 'c'] * 100)
    axes[1].annotate('note', (0, 0))
    both = fig.to_svg(themes = True)
    assert both.startswith('<?xml') and re.search(r'<svg id="vc[0-9a-f]{8}" ', both)
    assert '<metadata>viscose</metadata>' in both[:3000] and '@media (prefers-color-scheme:dark)' in both
    # glycowork and slate read the page from the first rectangle, which keeps the light page's literal color
    assert re.search(r'<rect width="[\d.]+" height="[\d.]+" fill="([^"]+)"', both).group(1) == fig.pal.css('paper')
    assert _in_theme(both, False) == _in_theme(fig.to_svg(), False)
    assert _in_theme(both, True) == _in_theme(fig.in_palette(fig.pal.dark()).to_svg(), False)
    # A figure drawn dark gives the same file, and the dark page can take a site's own color
    assert re.sub(r'vc[0-9a-f]{8}', '', fig.in_palette(fig.pal.dark()).to_svg(themes = True)) == re.sub(
        r'vc[0-9a-f]{8}', '', both)
    assert '#0D1117' in fig.to_svg(themes = '#0D1117')


def test_both_themes_take_an_svg_and_a_palette_that_has_a_light_one(tmp_path):
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'poster')
    ax.plot([0, 1], [0, 1])
    with pytest.raises(ValueError, match = 'SVG'):
        fig.save(tmp_path / 'f.png', themes = True)
    path = fig.save(tmp_path / 'f.svg', themes = True)
    assert b'prefers-color-scheme' in path.read_bytes() and vc.open(path).to_svg() == fig.to_svg()
    night = dataclasses.replace(get_palette('poster'), name = 'night', paper = '#101010', ink = '#EEEEEE')
    fig, ax = vc.subplots(figsize = (3, 3), palette = night)
    ax.plot([0, 1], [0, 1])
    with pytest.raises(ValueError, match = 'light palette'):
        fig.to_svg(themes = True)
    previous = vc.dark_mode(True)
    try:
        fig, ax = vc.subplots(figsize = (3, 3), palette = 'aura')
        ax.plot([0, 1], [0, 1])
        assert fig.pal.is_dark and 'prefers-color-scheme' in fig.to_svg(themes = True)
    finally:
        vc.dark_mode(*previous)


def test_both_themes_follow_a_pages_own_switch_where_dark_when_names_it():
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'aura')
    ax.scatter([0, 1, 2], [1, 0, 2], names = ['a', 'b', 'c'])
    system = fig.to_svg(themes = True, interactive = True)
    site = fig.to_svg(themes = True, interactive = True, dark_when = 'body.quarto-dark, body.vscode-dark')
    scope = re.search(r'<svg id="(vc[0-9a-f]{8})" ', site).group(1)
    # Every dark rule, of the theme and of the hover box, moves from the system's setting to the page's switch
    assert system.count('prefers-color-scheme') == 2 and 'prefers-color-scheme' not in site
    assert site.count(':is(body.quarto-dark, body.vscode-dark) #%s' % scope) > 3
    # The light page and everything drawn stay as they were
    strip = lambda s: re.sub(r'<style>.*?</style>|vc[0-9a-f]{8}', '', s, flags = re.S)
    assert strip(site) == strip(system)
    with pytest.raises(ValueError, match = 'themes'):
        fig.to_svg(dark_when = 'body.quarto-dark')
    with pytest.raises(ValueError, match = 'selector'):
        fig.to_svg(themes = True, dark_when = 'body{}')


def test_another_palette_takes_the_shades_a_caller_took_from_this_one():
    def draw(name):
        fig, ax = vc.subplots(figsize = (4, 3), palette = name)
        ax.stacked_bar(['a', 'b'], [[1, 2], [3, 1]], colors = fig.pal.groups(1, 1))
        ax.scatter([0, 1], [1, 2], color = fig.pal.css('b1'), edge = (fig.pal.color('a0'), 1.0))
        ax.plot([0, 1], [0, 3], color = '#123456')
        return fig
    assert draw('lumen').in_palette('aura').to_png(72.0) == draw('aura').to_png(72.0)


def test_lines_are_named_at_their_ends_instead_of_a_legend():
    t = np.linspace(0, 10, 50)
    figs = []
    for named in (True, False):
        fig, ax = vc.subplots(figsize = (5, 4), palette = 'lumen')
        for name, top in [('Wild type', 1.0), ('Knockout', 0.97), ('Control', 0.3)]:
            ax.plot(t, top * (1 - np.exp(-0.4 * t)), label = name)
        ax.axhline(0.5, label = 'Half')
        if named:
            ax.legend()
        figs.append((fig, ax))
    (fig, ax), (plain, bare) = figs
    fig.layout()
    labels = {a['s']: a for a in ax.artists if a.get('direct')}
    assert set(labels) == {'Wild type', 'Knockout', 'Control', 'Half'} and ax._legend_loc is None
    # Naming leaves the limits to the data, and laying out again changes nothing
    assert ax.get_xlim() == bare.get_xlim() and ax.get_ylim() == bare.get_ylim()
    assert fig.to_png(72.0) == fig.to_png(72.0)
    # Each label starts right of its line's end, on the page, and the two that end close together moved apart
    x0, y0, w, h = ax.rect
    spots = {op['text']: (op['ctm'][4] + op['x'], op['ctm'][5] + op['y']) for op in fig.display_list()
             if op['kind'] == 'text' and op['text'] in labels}
    assert all(x > x0 + 0.9 * w for x, _ in spots.values()) and max(x for x, _ in spots.values()) < fig.width
    assert abs(spots['Wild type'][1] - spots['Knockout'][1]) >= 0.9 * labels['Wild type']['size']
    # A pale line's label is as dark as text must be to read
    from viscose.palettes import LC_TEXT, apca
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
    ax.plot([0, 1], [0, 1], color = 'a3', label = 'pale')
    ax.legend()
    rgb = [op for op in fig.display_list() if op['kind'] == 'text' and op['text'] == 'pale'][0]['fill_rgb']
    assert apca(rgb, (1.0, 1.0, 1.0)) >= LC_TEXT and apca(get_palette('aura').color('a3'), (1.0, 1.0, 1.0)) < LC_TEXT


def test_groups_of_points_are_named_where_they_hold_together():
    rng = np.random.default_rng(5)
    centers = [(0, 0), (6, 0), (3, 6)]
    xy = np.concatenate([rng.normal(c, 0.8, (80, 2)) for c in centers])
    hue = np.repeat(['one', 'two', 'three'], 80)
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'couture')
    ax.scatter(*xy.T, hue = hue)
    fig.layout()
    spots = ax._place_direct()
    named = {a['s']: spots[id(a)] for a in ax.artists if a.get('direct') == 'cloud'}
    assert list(named) == ['ONE', 'TWO', 'THREE'] and ax._legend_loc is None
    # Each name lies nearer its own group than any other
    for k, (px, py) in enumerate(named.values()):
        assert np.argmin([np.hypot(px - ax._tx(u), py - ax._ty(v)) for u, v in centers]) == k
    # Groups that mingle have no place of their own, so they keep the legend, as does a legend placed by hand
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'couture')
    ax.scatter(*xy.T, hue = rng.permutation(hue))
    fig.layout()
    assert ax._legend_loc == 'right' and not [a for a in ax.artists if a.get('direct')]
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'couture')
    ax.scatter(*xy.T, hue = hue, legend = 'below')
    fig.layout()
    assert ax._legend_loc == 'below' and len(ax._legend_keep) == 3


def test_what_has_no_place_of_its_own_keeps_a_legend():
    def draw(name):
        fig, ax = vc.subplots(figsize = (5, 4), palette = name)
        ax.bar(['a', 'b'], [1, 2], label = 'counts')
        ax.stacked_bar(['a', 'b'], [[1, 2], [2, 1]], labels = ['low', 'high'])
        ax.hist(np.random.default_rng(1).normal(0, 1, 200), label = 'spread')
        ax.axvspan(0, 1, label = 'window')
        ax.legend()
        return fig.layout(), ax
    fig, ax = draw('poster')
    assert [ax.legend_items[i][0] for i in ax._legend_keep] == ['counts', 'window'] and ax._legend_loc == 'below'
    assert sorted(a['s'] for a in ax.artists if a.get('direct')) == ['high', 'low', 'spread']
    assert fig.in_palette('aura').to_png(36.0) == draw('aura')[0].to_png(36.0)


def _deck(data):
    """A deck's parts by name, each XML part parsed once to prove it well formed, its slides, and their shape names."""
    import zipfile
    import xml.etree.ElementTree as ET
    z = zipfile.ZipFile(BytesIO(data))
    parts = {n: z.read(n) for n in z.namelist()}
    for name, raw in parts.items():
        if name.endswith(('.xml', '.rels')):
            ET.fromstring(raw)
    count = sum(1 for n in parts if re.fullmatch(r'ppt/slides/slide\d+\.xml', n))
    slides = [parts['ppt/slides/slide%d.xml' % (i + 1)].decode() for i in range(count)]
    return parts, slides, [re.findall(r'<p:cNvPr id="\d+" name="([^"]*)"', s)[1:] for s in slides]


@pytest.mark.parametrize('palette', NAMES)
def test_a_deck_names_every_shape_so_that_morph_carries_one_figure_into_the_next(palette):
    def draw(heights, top):
        fig, ax = vc.subplots(figsize = (6, 4), palette = palette)
        fig.suptitle('Sialylation', 'by tissue')
        ax.bar(['Tumor', 'Normal', 'Liver'], heights, label = 'Sialylated')
        ax.plot([0, 1, 2], [1, top, 2], label = 'trend')
        ax.set_xlabel('log_{2} fold change')
        ax.legend('upper right')
        return fig
    parts, slides, names = _deck(vc.deck([draw([3, 5, 2], 4), draw([6, 2, 4], 7)], morph = 2.0))
    assert '[Content_Types].xml' in parts and 'ppt/theme/theme1.xml' in parts
    for found in names:
        assert all(n.startswith('!!') for n in found) and len(found) == len(set(found))
    # The same calls on new data draw shapes of the same names, which Morph pairs
    bars = [{n for n in found if 'bars' in n} for found in names]
    assert bars[0] == bars[1] and len({n.split(' #')[0] for n in bars[0]}) == 3
    assert '!!a0 line trend' in names[0] and '!!page title' in names[0] and '!!a0 x name' in names[1]
    # Named as shown, which in Couture is in capitals
    assert '!!a0 legend trend' in [n.lower() for n in names[0]] and '!!a0 x label Tumor' in names[1]
    assert 'p159:morph' not in slides[0] and 'p159:morph option="byObject"' in slides[1]
    assert 'p14:dur="2000"' in slides[1]
    # Text stays text, with its subscript as a lowered run of its own
    assert '<a:t>Sialylation</a:t>' in slides[0] and '<a:t>Tumor</a:t>' in slides[0]
    assert re.search(r'baseline="-\d+"[^>]*>(?:(?!</a:r>).)*<a:t>2</a:t>', slides[0])
    assert '<p:sldSz cx="%d" cy="%d"/>' % (6 * 72 * 12700, 4 * 72 * 12700) in parts['ppt/presentation.xml'].decode()


@pytest.mark.parametrize('palette', NAMES)
def test_a_slide_is_what_every_other_format_draws(palette):
    fig, ax = vc.subplots(figsize = (5, 4), palette = palette)
    ax.bar(['a', 'b', 'c'], [1, 3, 2])
    ax.plot([0, 1, 2], [2, 1, 3], dash = (3, 2), label = 'line')
    ax.boxplot({'x': [1, 2, 3, 4], 'y': [2, 3, 5, 6]}, points = False)
    ax.annotate('peak', (1, 3))
    ax.set_title('Title')
    assert [{k: v for k, v in op.items() if k not in vc.figure.TAGS} for op in fig._shapes()] == fig.display_list()


def _hls_hex(rgb):
    return '%02X%02X%02X' % tuple(int(round(v * 255)) for v in rgb)


def test_the_palette_is_the_decks_theme_and_its_hues_follow_the_accents():
    import colorsys
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'aura')
    ax.bar(['a', 'b'], [1, 2], color = 'a2')
    ax.plot([0, 1], [0, 1], color = '#3366FF')
    parts, slides, _ = _deck(fig.to_pptx())
    theme = parts['ppt/theme/theme1.xml'].decode()
    accents = re.findall(r'<a:accent\d><a:srgbClr val="([0-9A-F]{6})"/>', theme)
    assert accents == [_hls_hex(c) for c in fig.pal.contrast(6)]
    hls = {'accent%d' % (i + 1): colorsys.rgb_to_hls(*(int(a[k:k + 2], 16) / 255 for k in (0, 2, 4)))
           for i, a in enumerate(accents)}
    # Every shade is its hue's accent turned, scaled, and set to its own lightness, as PowerPoint applies them in HSL
    found = re.findall(r'<a:schemeClr val="(accent[12])"><a:hueOff val="(-?\d+)"/><a:satMod val="(\d+)"/>'
                       r'<a:lumMod val="1"/><a:lumOff val="(-?\d+)"/>', slides[0])
    made = {_hls_hex(colorsys.hls_to_rgb((hls[k][0] + int(t) / 216e5) % 1, hls[k][1] * 1e-5 + int(v) / 1e5,
                                         min(1.0, hls[k][2] * int(s) / 1e5))) for k, t, s, v in found}
    assert _hls_hex(fig.pal.color('a2')) in made
    # Text and page are the theme's own, and a color of no palette hue stays as it is
    assert '<a:schemeClr val="tx2"' in slides[0] and '<a:srgbClr val="3366FF"' in slides[0]
    master = _deck(fig.in_palette(fig.pal.dark()).to_pptx())[0]['ppt/slideMasters/slideMaster1.xml'].decode()
    assert 'bg1="dk1" tx1="lt1"' in master


def test_points_and_cells_take_their_own_names_and_move_with_them():
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'poster')
    ax.scatter([0, 1, 2], [1, 0, 2], names = ['Man5', 'Man9', 'Gal'], density = False)
    ax.set_xlim(-0.5, 1.5)
    points = [n for n in _deck(fig.to_pptx())[2][0] if 'points' in n]
    # The point beyond the limits is not drawn, and its neighbors keep their own names
    assert any(n.endswith('Man5') for n in points) and any(n.endswith('Man9') for n in points)
    assert not any('Gal' in n for n in points)
    m = np.array([[0.0, 5.0], [4.0, 1.0], [0.5, 4.5]])
    rows, cols = ['r1', 'r2', 'r3'], ['c1', 'c2']
    fig, ax = vc.subplots(figsize = (4, 4), palette = 'aura')
    ax.heatmap(m, xticklabels = cols, yticklabels = rows)
    flat = {n for n in _deck(fig.to_pptx())[2][0] if 'heat' in n}
    fig, _ = vc.clustermap(m, xticklabels = cols, yticklabels = rows, palette = 'aura')
    assert flat == {n for n in _deck(fig.to_pptx())[2][0] if 'heat' in n} and '!!a0 heat 0 r2 | c1' in flat


def test_shapes_stay_within_the_axes_and_halos_are_glows(tmp_path):
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'aura')
    x = np.linspace(0, 10, 100)
    ax.plot(x, np.sin(x) * 3, dash = (4, 2))
    ax.bar([2, 8], [5, 5])
    ax.annotate('note', (5, 0), halo = 3.0)
    ax.set_xlim(1, 7)
    ax.set_ylim(-2, 2)
    fig.layout()
    x0, y0, w, h = ax.rect
    k = 12700
    _, slides, _ = _deck(fig.to_pptx())
    shapes = re.findall(r'name="(!![^"]*(?:line|bars)[^"]*)".*?<a:off x="(-?\d+)" y="(-?\d+)"/><a:ext cx="(\d+)" '
                        r'cy="(\d+)"/>', slides[0])
    assert len(shapes) >= 2
    for name, ox, oy, cx, cy in shapes:
        assert (x0 - 2) * k <= int(ox) and int(ox) + int(cx) <= (x0 + w + 2) * k, name
        assert (fig.height - y0 - h - 2) * k <= int(oy) and int(oy) + int(cy) <= (fig.height - y0 + 2) * k, name
    # A round-capped dash takes its caps, and Aura's wide line keeps its gaps, as in every other format
    assert '<a:custDash>' in slides[0]
    assert '<a:glow rad=' in slides[0] and '<a:t>note</a:t>' in slides[0]
    path = fig.save(tmp_path / 'f.pptx')
    assert path.read_bytes()[:2] == b'PK'
    with pytest.raises(ValueError, match = 'CMYK'):
        fig.save(tmp_path / 'f.pptx', press = True)
    with pytest.raises(ValueError, match = 'at least one'):
        vc.deck([])


def test_a_heatmap_takes_true_and_false_for_its_labels():
    fig, ax = vc.subplots(figsize = (4, 4), palette = 'aura')
    ax.heatmap(np.eye(3), xticklabels = False, yticklabels = True)
    fig.layout()
    assert ax.xlabels == [] and ax.ylabels == ['2', '1', '0']


def test_a_heatmap_takes_the_names_of_a_table(tmp_path):
    pd = pytest.importorskip('pandas')
    table = pd.DataFrame(np.eye(2), index = ['Fuc', 'Gal'], columns = ['s1', 's2'])
    fig, axes = vc.subplots(1, 4, figsize = (12, 3), palette = 'aura')
    axes[0].heatmap(table)
    axes[1].heatmap(table, xticklabels = ['a', 'b'], yticklabels = False)
    axes[2].heatmap(table.reset_index(drop = True))
    axes[3].heatmap(table, names = (['g', 'h'], None))
    fig.layout()
    assert axes[0].xlabels == ['s1', 's2'] and axes[0].ylabels == ['Gal', 'Fuc']
    assert axes[1].xlabels == ['a', 'b'] and not axes[1].ylabels
    # Names that only count the rows say nothing, and a call that names cells for a viewer alone draws none
    assert axes[2].xlabels == ['s1', 's2'] and not axes[2].ylabels
    assert not axes[3].xlabels and not axes[3].ylabels
    fig.save(tmp_path / 'named.svg')
    assert vc.open(tmp_path / 'named.svg').to_svg() == fig.to_svg()


def test_a_legend_of_sizes_alone_says_what_they_are():
    data = {'x': [1, 2, 3], 'y': [1, 2, 3], 'Cells (%)': [20, 50, 80]}
    fig, (named, given, bare) = vc.subplots(1, 3, figsize = (12, 4))
    named.scatter(data, x = 'x', y = 'y', size = 'Cells (%)')
    given.scatter([1, 2, 3], [1, 2, 3], size = [20, 50, 80], size_label = 'Share')
    bare.scatter([1, 2, 3], [1, 2, 3], size = [20, 50, 80])
    assert named.legend_items[0][:3:2] == ('Cells (%)', 'header') and given.legend_items[0][0] == 'Share'
    assert all(item[2] != 'header' for item in bare.legend_items)


@pytest.mark.parametrize('loc', ['right', 'below', 'upper left'])
@pytest.mark.parametrize('palette', vc.palettes)
def test_a_legend_of_sizes_draws_each_as_large_as_the_plot(palette, loc, monkeypatch):
    fig, ax = vc.subplots(figsize = (7, 5), palette = palette)
    ax.scatter([1, 2, 3, 4], [1, 2, 3, 4], size = [25, 50, 75, 100], sizes = (20, 900), size_label = 'Cells (%)',
               legend = loc)
    fig.to_svg()
    drawn, points = [], vc.marks.points
    monkeypatch.setattr(vc.marks, 'points', lambda c, pal, x, y, s, *given, **more: (
        drawn.append((x[0], y[0], s)) if len(x) == 1 and np.ndim(s) == 0 else None,
        points(c, pal, x, y, s, *given, **more))[1])
    fig._canvas()
    shown = drawn[-4:]
    # 40, 60, 80, and 100 on the way from 25 to 100, over the areas asked for
    assert [s for *_, s in shown] == pytest.approx([20 + 880 * (v - 25) / 75 for v in (40, 60, 80, 100)])
    wide = [math.sqrt(s * ax.pal.point_scale) for *_, s in shown]
    for (x, y, _), (u, v, _), w, z in zip(shown, shown[1:], wide, wide[1:]):
        assert math.hypot(u - x, v - y) > (w + z) / 2


def _linked(palette, highlight = None):
    """Samples by name in three panels: a scatter of two groups, their values over boxes, and a heatmap's columns."""
    rng = np.random.default_rng(5)
    names, group = ['S%d' % i for i in range(12)], ['Tumor'] * 6 + ['Normal'] * 6
    fig, axes = vc.subplots(1, 3, figsize = (12, 4), palette = palette)
    axes[0].scatter(rng.normal(size = 12), rng.normal(size = 12), hue = group, names = names, highlight = highlight)
    axes[0].set_xlabel('PC1')
    axes[1].boxplot({'Tumor': rng.normal(size = 6), 'Normal': rng.normal(size = 6)}, names = [names[:6], names[6:]],
                    highlight = highlight)
    axes[2].heatmap(rng.normal(size = (4, 12)), xticklabels = names, yticklabels = list('ABCD'), highlight = highlight)
    return fig, axes


@pytest.mark.parametrize('palette', NAMES)
def test_a_highlight_keeps_its_focus_and_lets_the_rest_recede(palette):
    plain = {}
    for op in _linked(palette)[0]._shapes():
        plain.setdefault((op.get('artist'), op.get('part')), []).append(op)
    fig, _ = _linked(palette, ['S2', 'Normal', 'B'])
    ops = fig._shapes()
    pal = fig.pal
    elements = {}
    for i, op in enumerate(ops):
        elements.setdefault((op.get('artist'), op.get('part')), []).append((i, op))
    fills = lambda found: [tuple(o['fill_rgb']) for o in found if o['kind'] == 'path' and o['fill']
                           and o['fill_grad'] is None and o['fill_alpha'] > 0]
    # A point keeps its shades where the highlight names it or its series, and recedes in its own hue elsewhere, as
    # do the points over the boxes, with no shadow; the focus draws over the context
    for (artist, part), found in elements.items():
        if artist is None or not artist.startswith('points') or part is None:
            continue
        was, now = fills(plain[(artist, part)]), fills([o for _, o in found])
        if part in ('S2', 'Tumor S2') or artist == 'points Normal' or str(part).startswith('Normal'):
            assert now == was and all(o.get('mark') for _, o in found), (artist, part)
        else:
            back = [pal.recede(c) for c in was]
            if pal.lip:
                # The slab under a receded point is that point's own, a little darker than it
                back[0] = pal.color(marks.slab(pal, back[1]))
            assert now == back and not any(o.get('mark') for _, o in found), (artist, part)
    first = lambda part: min(i for (artist, p), found in elements.items() if p == part for i, _ in found)
    assert first('S2') > first('S3') and first('Tumor S2') > first('Tumor S3')
    # A heatmap keeps the rows and columns it names, and its other cells recede
    for (artist, part), found in elements.items():
        if artist and artist.startswith('heat') and part:
            row, column = part.split(' | ')
            was, now = np.array(fills(plain[(artist, part)])), np.array(fills([o for _, o in found]))
            assert np.allclose(now, was if row == 'B' or column == 'S2' else pal.recede(was), atol = 1e-9), part
    # It is a call like any other, which another palette draws again
    assert fig.in_palette('lumen').to_png(72.0) == _linked('lumen', ['S2', 'Normal', 'B'])[0].to_png(72.0)


def test_a_highlight_of_the_axes_takes_its_lines_and_their_labels():
    from viscose.palettes import LC_TEXT, legible
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'lumen')
    for k, name in enumerate('abc'):
        ax.plot(np.arange(5), np.arange(5) * (k + 1), label = name)
    ax.legend()
    plain = fig.display_list()
    ax.highlight('b')
    ops = fig._shapes()
    pal, colors = fig.pal, fig.pal.colors(3)
    line = lambda name: [i for i, o in enumerate(ops) if o.get('artist') == 'line %s' % name]
    stroke = lambda name: {tuple(ops[i]['stroke_rgb']) for i in line(name) if ops[i]['stroke']}
    assert min(line('b')) > max(line('a') + line('c'))
    assert stroke('b') == {colors[1]} and stroke('a') == {pal.recede(colors[0])}
    # The labels that name the lines recede with them, and the one in focus keeps its color
    label = lambda name: next(o['fill_rgb'] for o in ops if o['kind'] == 'text' and o.get('series') == name)
    assert _oklch(label('a'))[1] < _oklch(colors[0])[1]
    assert label('b') == pytest.approx(legible(colors[1], pal.color('paper'), LC_TEXT))
    ax.highlight(None)
    assert fig.display_list() == plain


@pytest.mark.parametrize('palette', NAMES)
def test_receded_shades_keep_their_hue_and_can_still_be_seen(palette):
    from viscose.palettes import LC_MARK, RECEDE, RECEDE_CHROMA, _oklab, _oklab_srgb, apca
    for pal in (get_palette(palette), get_palette(palette).dark()):
        page = pal.color('paper')
        for s in pal.a + pal.b:
            c = pal.color(s)
            r = pal.recede(c)
            (L, C, h), (Lr, Cr, hr) = _oklch(c), _oklch(r)
            # Its own lightness steps toward the page's by 0.01 at most past the floor, so within 2 Lc of it
            assert LC_MARK - 1e-6 <= apca(r, page) <= max(apca(c, page), LC_MARK) + 2.0, s
            assert Cr < C, s
            if Cr > 0.02:
                assert abs((h - hr + np.pi) % (2 * np.pi) - np.pi) < 0.15, s
            # Receding twice changes nothing, and a receded color's gradients are its original's, receded
            assert pal.recede(r) == r and pal.receded(r) and not pal.receded(c)
            assert pal.shades(r) == tuple(pal.recede(v) for v in pal.shades(c))
        # Cells recede all at once, by the same rule
        cells = np.array([[pal.color(s) for s in pal.a]])
        ok = _oklab(cells)
        ok[..., 0] += RECEDE * (_oklab(page)[0] - ok[..., 0])
        ok[..., 1:] *= RECEDE_CHROMA
        assert np.allclose(pal.recede(cells), _oklab_srgb(ok))


@pytest.mark.parametrize('palette', NAMES)
def test_an_interactive_svg_is_the_page_as_drawn_with_hover_text_and_links(palette):
    import json
    import xml.dom.minidom
    fig, _ = _linked(palette)
    plain = fig._canvas().ops
    hover = fig._canvas(hover = True, layout = False).ops
    # The same page, with an unpainted disc over each point that a flat palette draws in one path
    assert [{k: v for k, v in o.items() if k not in vc.figure.TAGS} for o in hover
            if not o.get('hit') and not o.get('grip')] == plain
    hits = [o for o in hover if o.get('hit')]
    assert all(o['fill_alpha'] == 0.0 for o in hits) and len(hits) == (24 if fig.pal.point == 'flat' else 0)
    svg = fig.to_svg(interactive = True)
    xml.dom.minidom.parseString(svg.encode())
    root = re.search(r'<svg id="(vc[0-9a-f]{8})"', svg).group(1)
    assert svg.count('<script>') == 1 and svg.index('<script>') > svg.rindex('data-h=')
    assert '#%s .vc-off' % root in svg and '@media print{#%s .vc-off' % root in svg
    assert svg.index('<metadata>viscose</metadata>') < 3000 and svg.index('<rect width=') < svg.index('<g transform')
    # Each text once, and rows that point at them
    texts, table = json.loads(re.search(r'var T = (.*?), word = ', svg).group(1))
    assert len(texts) == len(set(texts))
    word = lambda found: None if found is None else [texts[k] for k in found]
    table = [(word(names), word(said), word(series), axes, whole) for names, said, series, axes, whole in table]
    rows = {(tuple(names), tuple(said[:1]), axes): (said, series, whole) for names, said, series, axes, whole in table}
    # A point names its sample, its series, and where it lies, also over a box; a cell its row, column, and value; a
    # box its group
    said, series, whole = rows[(('S2', ), ('S2', ), 0)]
    assert said[1:] == ['Tumor', 'PC1 ' + said[2][4:], 'y ' + said[3][2:]] and series == ['Tumor'] and not whole
    said, series, whole = rows[(('S2', ), ('S2', ), 1)]
    assert said[1] == 'Tumor' and said[2].startswith('y ') and series == ['Tumor'] and not whole
    said, series, whole = rows[(('B', 'S2'), ('B', ), 2)]
    assert said[1] == 'S2' and said[2].startswith('value ')
    said, series, whole = rows[(('Tumor', ), ('Tumor', ), 1)]
    assert said[1].startswith('median ') and said[3] == 'n 6'
    # A tick label lights up what it names and keeps to no panel, and a label that names a series stands for it
    assert rows[(('S2', ), (), None)][1:] == (None, 0) and (('B', ), (), None) in rows
    assert any(series == ['Normal'] and whole for _, _, series, _, whole in table)
    both = fig.to_svg(themes = True, interactive = True)
    xml.dom.minidom.parseString(both.encode())
    assert both.count('prefers-color-scheme:dark') == 2 and both.count('<script>') == 1


def test_only_an_svg_is_interactive(tmp_path):
    fig, _ = _linked('aura')
    for suffix in ('png', 'pdf', 'pptx'):
        with pytest.raises(ValueError, match = 'script'):
            fig.save(tmp_path / f'f.{suffix}', interactive = True)
    path = fig.save(tmp_path / 'f.svg', interactive = True)
    assert 'data-h=' in path.read_text(encoding = 'utf-8') and vc.open(path).to_png(72.0) == fig.to_png(72.0)
    assert 'data-h=' not in fig.to_svg() and '<script' not in fig.to_svg()


def test_an_annotation_recedes_with_the_point_it_names():
    from viscose.palettes import LC_TEXT, legible
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
    ax.scatter([0.0, 1.0, 2.0], [0.0, 1.0, 0.5], names = ['p', 'q', 'r'], highlight = ['q'])
    for name, xy in (('p', (0.0, 0.0)), ('q', (1.0, 1.0)), ('r', (2.0, 0.5)), ('note', (2.0, 1.0))):
        ax.annotate(name, xy, offset = (6.0, 0.0))
    ink = fig.pal.color('ink')
    color = {o['text']: tuple(o['fill_rgb']) for o in fig.display_list() if o['kind'] == 'text'}
    faded = tuple(legible(fig.pal.recede(ink), fig.pal.color('paper'), LC_TEXT))
    # One on a receded point recedes, as far as text can and still be read; one on the focus, or away from the points,
    # keeps its ink, and so does one that the highlight names
    assert color['p'] == color['r'] == faded != ink and color['q'] == color['note'] == ink
    ax.highlight(['r'])
    ax.artists[0]['focus'] = None
    color = {o['text']: tuple(o['fill_rgb']) for o in fig.display_list() if o['kind'] == 'text'}
    assert color['r'] == ink and color['p'] == color['q'] == faded


def test_sticks_take_names_a_highlight_and_hover_text():
    import json
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'poster')
    ax.vlines([1.0, 2.0, 3.0], 0.0, [3.0, 1.0, 2.0], names = ['a', 'b', 'c'], highlight = ['b'])
    ax.stem([1.5, 2.5], [1.0, 2.0], names = ['d', 'e'], highlight = 'e')
    ax.set_xlabel('m/z')
    plain = fig._canvas().ops
    ops = fig._shapes()
    rgb = ax.artists[0]['rgb'][0]
    sticks = [tuple(o['stroke_rgb']) for o in ops if o.get('artist') == 'vsegs 0']
    # The context first, receded, and the stick in focus over it
    assert sticks == [fig.pal.recede(rgb), rgb]
    stems = [(o.get('part'), bool(o.get('mark'))) for o in ops if o.get('artist') == 'stems 0']
    assert {p for p, _ in stems} == {0, 1} and all(mark == (p == 1) for p, mark in stems)
    assert max(i for i, (p, _) in enumerate(stems) if p == 0) < min(i for i, (p, _) in enumerate(stems) if p == 1)
    # An interactive SVG is the same page, with an unpainted line over each stick and a wider one where the pointer
    # finds it, and names each under the mouse
    hover = fig._canvas(hover = True, layout = False).ops
    hits = [o for o in hover if o.get('hit')]
    assert len(hits) == 3 and all(o['stroke_alpha'] == 0.0 for o in hits)
    grips = [o for o in hover if o.get('grip')]
    assert len(grips) == 5 and all(o['stroke_alpha'] == 0.0 and o['line_width'] == vc.axes.GRIP for o in grips)
    assert [{k: v for k, v in o.items() if k not in vc.figure.TAGS} for o in hover
            if not o.get('hit') and not o.get('grip')] == plain
    svg = fig.to_svg(interactive = True)
    texts, table = json.loads(re.search(r'var T = (.*?), word = ', svg).group(1))
    said = [[texts[k] for k in row[1]] for row in table]
    assert ['b', 'm/z 2', 'y 1'] in said and ['e', 'm/z 2.5', 'y 2'] in said
    with pytest.raises(ValueError, match = 'one name per mark'):
        ax.vlines([1.0, 2.0], 0.0, 1.0, names = ['a'])


def test_a_spectrums_peaks_read_to_the_decimals_that_tell_them_apart_and_need_no_name():
    import json
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'lumen')
    ax.vlines([204.0867, 204.0901, 1113.59214], 0.0, [100.0, 0.41234, 32.0], names = ['HexNAc', None, 'y10'])
    ax.stem([12.5, 14.25], [1.0, 2.0], names = [None, 'late'])
    ax.set_xlabel('m/z')
    texts, table = json.loads(re.search(r'var T = (.*?), word = ', fig.to_svg(interactive = True)).group(1))
    said = [[texts[k] for k in row[1]] for row in table]
    assert ['HexNAc', 'm/z 204.0867', 'y 100'] in said and ['y10', 'm/z 1113.5921', 'y 32'] in said
    # A peak without a name says where it is, and lights up nothing else
    bare = next(row for row in table if [texts[k] for k in row[1]] == ['m/z 204.0901', 'y 0.4123'])
    assert bare[0] == [] and not any('None' in s for s in texts)
    assert ['late', 'm/z 14.25', 'y 2'] in said and ['m/z 12.5', 'y 1'] in said
    # A call drawn over others reads as they do, a name as its label looks, and an axis without signs has none here
    ax.vlines([1113.59214], 0.0, [-32.0], names = ['y_{10}/M'])
    ax.set_yticks([-100, 0, 100], ['100', '0', '100'])
    texts, table = json.loads(re.search(r'var T = (.*?), word = ', fig.to_svg(interactive = True)).group(1))
    assert ['y10/M', 'm/z 1113.5921', 'y 32'] in [[texts[k] for k in row[1]] for row in table]
    ax.set_yticks([-100, 0, 100], ['-100', '0', '100'])
    assert '32' in ax._says('y', -32.0) and ax._says('y', -32.0) != ax._says('y', 32.0)
    # and a highlight passes it by
    ax.highlight(['y10'])
    assert ax._focused(ax.artists[0], 3).tolist() == [False, False, True]


def test_a_peak_its_label_and_its_leader_light_up_together():
    import json
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'lumen')
    ax.vlines([100.0, 100.5, 101.0, 180.0], 0.0, [100.0, 40.0, 60.0, 30.0], names = ['HexNAc-H2O', None, 'b_{2}', 'y'])
    ax.annotate('abc', (150.0, 80.0), glyph = _beads, name = 'HexNAc-H2O')
    ax.annotate('-H2O', (150.0, 80.0), offset = (20.0, 0.0), name = ['HexNAc-H2O'], rotation = 90.0)
    ax.plot([100.0, 150.0], [100.0, 80.0], color = 'muted', lw = 0.5, name = 'HexNAc-H2O')
    ax.annotate('b_{2}', (101.0, 60.0), offset = (0.0, 3.0))
    ax.annotate('a note', (170.0, 80.0))
    plain = fig._canvas().ops
    hover = fig._canvas(hover = True, layout = False).ops
    assert [{k: v for k, v in o.items() if k not in vc.figure.TAGS} for o in hover
            if not o.get('hit') and not o.get('grip')] == plain
    texts, table = json.loads(re.search(r'var T = (.*?), word = ', fig.to_svg(interactive = True)).group(1))
    rows = [([texts[k] for k in names], [texts[k] for k in said]) for names, said, *_ in table]
    # The leader, the drawing with the loss beside it, which are one element, and the stick share the peak's name, and
    # all but the leader say it
    assert sorted(len(said) for names, said in rows if names == ['HexNAc-H2O']) == [0, 1, 3]
    assert (['b_{2}'], []) in rows and (['a note'], []) in rows
    # Every named stick is found nearest to it, over the peak without a name between them, and no farther than its grip
    grips = [o for o in hover if o.get('grip') and o['stroke']]
    widths = [o['line_width'] for o in grips]
    near = float(ax._tx(101.0) - ax._tx(100.0))
    assert near < vc.axes.GRIP and widths == pytest.approx([(vc.axes.GRIP + near) / 2] * 2 + [vc.axes.GRIP])
    # and so do those of another call, though not one that hangs from the axis
    ax.vlines([100.7, 101.2], 0.0, [20.0, -20.0], names = ['z', 'w'])
    grips = {round(x, 4): v for (x, up), v in ax._grips().items() if up}
    at = lambda x: round(float(ax._tx(x)), 4)
    assert len(grips) == 4 and grips[at(101.0)][0] == pytest.approx(0.15 * near) and grips[at(101.0)][1] == 4.5
    ax.artists.pop()
    # A label that names something here answers in its whole box, turned with it, and a note only on its letters
    assert sum(1 for o in hover if o.get('grip') and o['fill']) == 3
    left, bottom, right, top = vc.axes._text_box(ax.artists[2], 10.0, False)
    assert (left, right) == (0.0, pytest.approx(vc.text.width('-H2O', 10.0))) and bottom < 0.0 < top
    # A highlight of the peak keeps its leader too
    ax.highlight(['HexNAc-H2O'])
    assert ax._focused(ax.artists[3], 1).all() and not ax._focused(ax.artists[0], 4)[1:].any()


def test_a_palette_dresses_a_web_page_in_both_themes():
    lumen = vc.get_palette('lumen')
    css = lumen.stylesheet()
    light, dark = css.split('@media (prefers-color-scheme:dark)')
    for k in ('a0', 'b2', 'ink', 'paper'):
        assert '--vc-%s:%s;' % (k, lumen.css(k)) in light and '--vc-%s:%s;' % (k, lumen.dark().css(k)) in dark
    assert '@media' not in lumen.stylesheet(dark = False) and lumen.stylesheet(dark = False) == light
    # On a page with a switch and a dark background of its own
    switched = lumen.stylesheet(dark = '#0D1117', dark_when = 'body.quarto-dark', prefix = 'site')
    assert ':is(body.quarto-dark){' in switched and '--site-paper:#0D1117;' in switched and '@media' not in switched
    night = lumen.dark().stylesheet()
    assert night.startswith(':root{color-scheme:dark;') and '@media' not in night


def test_a_ring_is_seen_by_its_rim_and_a_dot_by_its_fill():
    fig, ax = vc.subplots(palette = 'poster')
    ax.scatter([0, 1, 2], [0, 1, 2], color = 'white', edge = ('a0', 1.2))
    ax.scatter([0, 1, 2], [1, 2, 3], color = 'a1', edge = ('white', 0.6))
    fig.layout()
    # Neither white, which the rim or the fill carries past, moves, nor so the white rims elsewhere
    assert not fig.adjusted and np.allclose(ax.artists[0]['rgb'], 1.0) and np.allclose(ax.artists[1]['edge'][0], 1.0)


def test_a_highlight_finds_every_series_by_its_label_and_keeps_the_order_of_what_never_recedes(tmp_path):
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
    ax.bar(['a', 'b'], [1.0, 2.0], label = 'X')
    ax.bar(['c', 'd'], [2.0, 1.0], label = 'Y')
    ax.plot([0.0, 1.0, 2.0], [1.0, 2.0, 1.5], label = 'l', marker = True)
    ax.stem([0.5, 1.5], [1.0, 0.5], label = 'S')
    ax.axhline(1.5, label = 'cut')
    ax.highlight({'X', 'l'})
    bars, line, markers, stems = ax.artists[0], ax.artists[2], ax.artists[3], ax.artists[4]
    # Bars, a line's markers, and stems belong to their label's series
    assert ax._focused(bars, 2).all() and ax._focused(markers, 3).all() and not ax._focused(stems, 2).any()
    assert ax._focused(line, 1).all() and not ax._focused(ax.artists[1], 2).any()
    # A guide never recedes, nor so its entry
    entries = [s for s, *_ in ax.legend_items]
    assert not ax._receding(entries.index('cut')) and ax._receding(entries.index('Y'))
    # A set is written into the file and comes back
    path = fig.save(tmp_path / 'set.svg')
    assert vc.open(path).to_png(72.0) == fig.to_png(72.0)
    # A highlight of everything draws what none does, error bars over the bars included
    draw = lambda keys: (lambda f, a: (a.bar(['a', 'b', 'c'], [1.0, 2.0, 3.0], highlight = keys),
                                       a.errorbar([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], 0.5), f)[-1])(*vc.subplots())
    # Pixel for pixel, as their alt text names the highlight
    assert np.array_equal(draw(['a', 'b', 'c']).to_rgba(72.0), draw(None).to_rgba(72.0))


def test_a_pale_color_in_focus_steps_up_beside_its_context():
    from viscose.palettes import LC_FOCUS, apca
    draw = lambda color, keys: (lambda f, a: (a.scatter([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], color = color,
                                                        names = ['p', 'q', 'r'], highlight = keys), f)[-1])(
        *vc.subplots(figsize = (3, 3), palette = 'aura'))
    fig = draw('a3', ['q'])
    pal = fig.pal
    stood = pal.stand(pal.color('a3'))
    # The pale shade steps to a stronger one of its own hue that stands out, and the point in focus is drawn as that
    # shade would be drawn without a highlight
    assert stood != pal.color('a3') and abs(apca(stood, pal.color('paper'))) >= LC_FOCUS
    fills = lambda f, part: [tuple(o['fill_rgb']) for o in f._shapes() if o.get('part') == part and o['fill']]
    assert fills(fig, 'q') == fills(draw(stood, None), 'q')
    # A color that stands out already stays, and a highlight of everything draws what none does
    assert pal.stand(pal.color('a1')) == pal.color('a1')
    assert np.array_equal(draw('a3', ['p', 'q', 'r']).to_rgba(72.0), draw('a3', None).to_rgba(72.0))


def test_an_end_left_none_stays_automatic_and_brackets_lift_it():
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.boxplot({'a': [3.0, 4.0, 5.0], 'b': [6.0, 7.0, 9.0], 'c': [2.0, 3.0, 4.0]})
    fig.layout()
    auto = ax.get_ylim()
    ax.set_ylim(0.0, None)
    fig.layout()
    assert ax.get_ylim()[0] == 0.0 and ax.get_ylim()[1] == pytest.approx(auto[1])
    ax.bracket('a', 'b', 0.003)
    ax.bracket('a', 'c', 0.04)
    fig.layout()
    # The bottom stays where it was set, and the top grows for both brackets, which all show
    assert ax.get_ylim()[0] == 0.0 and ax.get_ylim()[1] > auto[1]
    assert sum(1 for o in fig.display_list() if o['kind'] == 'text' and o['text'].startswith('p = ')) == 2
    ax.set_ylim(None, 9.5)
    fig.layout()
    assert ax.get_ylim()[1] == 9.5
    ax.set_ylim(None, None)
    with pytest.raises(ValueError, match = 'finite'):
        ax.set_ylim(0.0, float('nan'))


def test_a_hue_level_stays_in_the_legend_while_a_group_in_focus_holds_it():
    data = {'g': ['A'] * 8 + ['B'] * 8, 'h': ['p', 'q'] * 8, 'v': np.arange(16.0)}
    fig, ax = vc.subplots(palette = 'lumen')
    ax.boxplot(data, x = 'g', y = 'v', hue = 'h', highlight = ['A'])
    entries = [(i, s) for i, (s, _, kind, *_) in enumerate(ax.legend_items) if kind != 'header']
    assert entries and not any(ax._receding(i) for i, _ in entries)
    ax.highlight(None)
    ax.artists[0]['focus'] = {'A p'}
    assert all(ax._receding(i) for i, _ in entries)


def test_a_point_a_highlight_names_draws_over_the_field_it_lies_in():
    rng = np.random.default_rng(0)
    xy = rng.normal(size = (1500, 2)) * 0.3
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'poster')
    ax.scatter(np.r_[xy[:, 0], 0.0], np.r_[xy[:, 1], 0.0], s = 60,
               names = ['n%d' % i for i in range(1500)] + ['target'], highlight = 'target')
    ops = fig._shapes()
    assert any(o.get('part') == 'target' for o in ops)
    svg = fig.to_svg(themes = True, interactive = True)
    assert '.vc-on .vc-hit' in svg


def test_bars_name_a_mismatch_and_stacked_bars_take_a_highlight():
    fig, ax = vc.subplots(palette = 'aura')
    with pytest.raises(ValueError, match = 'one height per bar'):
        ax.bar(['a', 'b', 'c'], [1.0, 2.0])
    with pytest.raises(ValueError, match = 'one width per bar'):
        ax.barh(['a', 'b', 'c'], [1.0, 2.0])
    with pytest.raises(ValueError, match = 'row per bar'):
        ax.stacked_bar(['a', 'b'], [[1.0, 2.0, 3.0]])
    ax.bar(['a', 'b'], 1.0)
    ax.stacked_bar(['c', 'd'], [[1.0, 2.0], [3.0, 1.0]], labels = ['p', 'q'], highlight = ['q'])
    ops = fig._shapes()
    assert all(not o.get('mark') for o in ops if o.get('artist') == 'bars p')
    assert any(o.get('mark') for o in ops if o.get('artist') == 'bars q')


def _lines(palette = 'aura'):
    t = np.linspace(1.0, 20.0, 12)
    fig, ax = vc.subplots(figsize = (5, 3.5), palette = palette)
    for k in (1, 2, 3):
        ax.plot(t, np.sin(t / k) + k, label = 'series %d' % k)
    ax.axhline(2.0)
    ax.annotate('peak', (t[3], np.sin(t[3]) + 1))
    ax.legend()
    return fig


def test_a_build_reveals_a_figure_by_series_calls_or_highlights_on_one_page():
    fig = _lines()
    states = fig.build('series')
    assert len(states) == 4
    # One page for every step: the same axes and ticks, and each step drawing all the last one did and more
    for s in [fig] + states:
        s._layout()
    assert all(tuple(s.axes[0].rect) == tuple(fig.axes[0].rect) for s in states)
    named = [{o.get('_name') for o in vc.motion._named(s, 0.0, 0.0)} for s in states]
    assert all(a < b for a, b in zip(named, named[1:]))
    # The threshold line and the annotation, which no legend names, are there from the start, with no line's label
    assert {o.get('artist') for o in states[0]._shapes() if o.get('artist')} == {'hline 0'}
    texts = [o['text'] for o in states[0]._shapes() if o['kind'] == 'text']
    assert 'peak' in texts and not any(t.startswith('series') for t in texts)
    assert 'series 1' in [o['text'] for o in states[1]._shapes() if o['kind'] == 'text']
    # Calls: the three plot calls are one run, then the line, then the annotation
    assert len(fig.build('calls')) == 4
    lit = fig.build(['series 2', None])
    assert lit[0].axes[0]._focus == {'series 2'} and lit[1].axes[0]._focus is None
    with pytest.raises(ValueError, match = "'series', 'calls'"):
        fig.build('points')
    # A scatter's crowd field and its rasterized layer come from its first revealed artist
    rng = np.random.default_rng(1)
    big, ax = vc.subplots(figsize = (4, 3), palette = 'poster')
    ax.scatter(*rng.normal(size = (2, 3000)), hue = np.repeat(['a', 'b'], 1500), s = 30)
    ax.scatter(*rng.normal(size = (2, 300)), s = 10, rasterized = 150, label = 'r')
    steps = big.build('series')
    assert len(steps) == 4 and steps[2].to_png(72) and steps[1].to_svg()
    deck = vc.deck(fig, build = 'series')
    import zipfile
    assert sum(n.startswith('ppt/slides/slide') for n in zipfile.ZipFile(BytesIO(deck)).namelist()) == 4


def test_animate_morphs_figures_into_one_another_in_every_format(tmp_path):
    from viscose import motion
    fig = _lines()
    moved = _lines()
    moved.axes[0].set_xlim(0.0, 30.0)
    a, b = fig._shapes(), moved._shapes()
    film = motion._Film([fig, moved], 'morph')
    # Halfway, each shape the two figures share stands between them; at either end it is that figure's own
    name = next(n for n in film.order if 'line' in n and n in film.states[1])
    half = motion._between(film.states[0][name], film.states[1][name], 0.5)
    assert len(half) == 1 and half[0]['path'][0][1] == pytest.approx(
        (film.states[0][name]['path'][0][1] + film.states[1][name]['path'][0][1]) / 2)
    assert motion._between(film.states[0][name], None, 0.25)[0]['stroke_alpha'] == pytest.approx(0.75)
    assert motion._ease(0.0) == pytest.approx(0.0, abs = 1e-6) and motion._ease(0.5) == pytest.approx(0.5)
    png = vc.animate([fig, moved], tmp_path / 'a.png', hold = 0.5, transition = 0.2, fps = 10, dpi = 40)
    data = png.read_bytes()
    assert data[:8] == b'\x89PNG\r\n\x1a\n' and struct.unpack('>I', data[data.index(b'acTL') + 4:][:4])[0] == 4
    for how in ('fade', 'wipe', 'iris'):
        assert vc.animate([fig, moved], tmp_path / f'{how}.png', transition = 0.2, fps = 10, dpi = 30, how = how,
                          loop = False).stat().st_size
    svg = vc.animate([fig, moved], tmp_path / 'a.svg', hold = 1.0, transition = 0.5).read_text(encoding = 'utf-8')
    assert '<animate attributeName="d"' in svg and 'repeatCount="indefinite"' in svg and '<script' not in svg
    assert 'keyTimes="0.000000;0.333333;0.500000;0.833333;1.000000"' in svg
    stepped = fig.save(tmp_path / 'b.svg', build = 'series').read_text(encoding = 'utf-8')
    assert 'pauseAnimations' in stepped and '[1.0, 2.8, 4.6, 6.4]' in stepped and 'fill="freeze"' in stepped
    page = vc.animate([fig, moved], tmp_path / 'a.html', step = True).read_text(encoding = 'utf-8')
    assert page.startswith('<!doctype html>') and '<svg' in page and 'pauseAnimations' in page
    with pytest.raises(ValueError, match = 'morphs'):
        vc.animate([fig, moved], tmp_path / 'c.svg', how = 'fade')
    with pytest.raises(ValueError, match = 'Unsupported'):
        vc.animate([fig], tmp_path / 'c.gif')
    with pytest.raises(ValueError, match = 'how is one of'):
        vc.animate([fig], tmp_path / 'c.png', how = 'spin')
    with pytest.raises(ValueError, match = 'at least one'):
        vc.animate([], tmp_path / 'c.png')
    with pytest.raises(ValueError, match = 'pptx'):
        fig.save(tmp_path / 'c.png', build = 'series')
    assert fig.save(tmp_path / 'b.pptx', build = 'series').stat().st_size
    # A video wherever ffmpeg or OpenCV is, and a plain answer where neither is
    with patch('shutil.which', return_value = None), patch.dict(sys.modules, {'cv2': None}):
        with pytest.raises(RuntimeError, match = 'ffmpeg'):
            vc.animate([fig], tmp_path / 'c.mp4', dpi = 20)


def test_a_drag_selects_and_a_widget_gives_the_selection_and_zoom_to_python():
    fig = _lines()
    svg = fig.to_svg(interactive = True)
    assert 'viscose-select' in svg and '.vc-lasso' in svg and 'shiftKey' in svg
    anywidget = pytest.importorskip('anywidget')
    w = fig.widget()
    assert isinstance(w, anywidget.AnyWidget) and w.svg.count('viscose-select') == 1 and w.figure is not fig
    assert w.axes[0]['rect'] == pytest.approx(list(w.figure.axes[0].rect)) and w.height == fig.height
    calls = len(w.figure._calls)
    w.view = {'i': 0, 'x': [2.0, 10.0], 'y': [0.0, 3.0], 'draft': True}
    assert w.figure.axes[0].get_xlim() == pytest.approx((2.0, 10.0)) and w.axes[0]['x'] == pytest.approx([2.0, 10.0])
    w.view = {'i': 0, 'x': [3.0, 9.0], 'y': [0.0, 3.0], 'draft': False}
    assert len(w.figure._calls) == calls + 2 and fig.axes[0].get_xlim() != pytest.approx((3.0, 9.0))
    w.view = {'reset': True, 'n': 1}
    assert w.figure.axes[0].get_xlim() == pytest.approx(fig.axes[0].get_xlim())
    w.selected = ['series 1']
    assert w.selected == ['series 1']


def test_a_figure_describes_itself_in_every_format(tmp_path):
    fig = _lines()
    fig.suptitle('Growth', 'three lines')
    said = fig.alt_text
    assert said.startswith('Growth, three lines. 3 lines. x: from ')
    assert 'Series: series 1, series 2, and series 3.' in said
    assert 'Reference lines at y = 2.' in said and 'Labeled: peak.' in said
    # A build-up's step says only what it shows, and a highlight every panel shares is said once
    assert 'Series:' not in fig.build('series')[0].alt_text and 'A line' in fig.build('series')[1].alt_text
    lit = fig.build(['series 2'])[0].alt_text
    assert lit.endswith('Highlighted: series 2.') and lit.count('Highlighted') == 1
    z = np.random.default_rng(0).normal(size = (8, 5))
    tree, _ = vc.clustermap(z, palette = 'poster')
    assert tree.alt_text == ('A heatmap of 8 rows by 5 columns, in the order of hierarchical clustering, with '
                             'dendrograms.')
    page = vc.compose([fig, tree])
    assert page.alt_text.startswith('Panel a. ') and 'Panel b. A heatmap' in page.alt_text
    # Labels with no text of their own (blank row names) leave their sentence out
    blank, _ = vc.clustermap(z, yticklabels = [''] * 8, palette = 'poster')
    assert 'Rows:' not in blank.alt_text
    # Words of one's own go everywhere the figure goes, its source included, and None gives the figure's own back
    fig.alt_text = 'Three growth curves & a threshold <2>.'
    assert fig.in_palette('lumen').alt_text == fig.alt_text
    pdf = fig.save(tmp_path / 'f.pdf').read_bytes()
    assert vc.open(tmp_path / 'f.pdf').alt_text == fig.alt_text
    assert b'/StructTreeRoot' in pdf and b'/MarkInfo << /Marked true >>' in pdf and b'/Lang (en-US)' in pdf
    assert b'/Alt (Three growth curves & a threshold <2>.)' in pdf and b'/Title (Growth)' in pdf
    png = fig.to_png(50)
    assert b'tEXtDescription\x00Three growth curves' in png and b'tEXtTitle\x00Growth' in png
    svg = fig.to_svg()
    assert re.search(r'<svg [^>]*role="img" aria-labelledby="\w+title \w+desc"', svg)
    assert '>Three growth curves &amp; a threshold &lt;2&gt;.</desc>' in svg and svg.index('<metadata>viscose') < 300
    assert b'Three growth curves & a threshold <2>.\x00' in fig.to_tiff(30)
    import zipfile
    slide = zipfile.ZipFile(BytesIO(fig.to_pptx())).read('ppt/slides/slide1.xml').decode()
    assert 'name="!!figure" descr="Three growth curves &amp; a threshold &lt;2&gt;."' in slide
    assert slide.count('adec:decorative') == slide.count('<p:cNvPr') - 2
    animated = vc.animate([fig], tmp_path / 'f.svg').read_text(encoding = 'utf-8')
    ids = re.search(r'aria-labelledby="(vm\w{8}t) (vm\w{8}d)"', animated).groups()
    assert '<title id="%s">Growth</title><desc id="%s">Three' % ids in animated
    fig.alt_text = None
    assert fig.alt_text == said


def test_snfg_symbols_set_inline_in_any_label_in_their_colors():
    from viscose import text
    # Names and linkages between \snfg{} braces, or the symbols' own characters, read as the glycan's sequence
    plain = lambda s: ''.join(t for t, _, _ in text.runs(s))
    assert plain(r'$\snfg{Neu5Ac(a2-3)Gal}$ in milk') == 'Neu5Ac(a2-3)Gal in milk' and plain('core ') == 'core Fuc'
    # Two symbols and their bond, each a glyph of the SNFG font, and a symbol's character as wide as its name
    pieces, w, _ = text._pieces(r'$\snfg{Neu5Ac(a2-3)Gal}$', text.fonts()[0], 10.0, 0.0, False)
    assert len(pieces) == 3 and all(isinstance(p[0], int) for p in pieces) and w > 0
    assert text.width('', 10.0) == text.width(r'$\snfg{Fuc}$', 10.0) > 0
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
    ax.bar([r'$\snfg{Gal(b1-4)Glc}$', 'Fuc '], [1, 2])
    ax.set_ylabel(r'Abundance of $\snfg{Gal}$')
    fills = [tuple(round(v, 3) for v in o['fill_rgb']) for o in fig.display_list() if o['kind'] == 'path']
    # Fills in SNFG's yellow, blue, and red, and outlines and bonds in the labels' own color
    gal, glc, fuc = (0.988, 0.765, 0.149), (0.012, 0.522, 0.682), (0.761, 0.208, 0.216)
    assert fills.count(gal) == 2 and fills.count(glc) == 1 and fills.count(fuc) == 1
    assert tuple(round(v, 3) for v in fig.pal.color('muted')) in fills
    assert 'x: Gal(b1-4)Glc and Fuc Fuc' in fig.alt_text
    for out in (fig.to_png(72), fig.to_pdf(), fig.to_svg().encode(), fig.to_pptx()):
        assert out


def test_snfg_modifications_are_labels_centered_over_their_symbol():
    from viscose import text
    ttf = text.snfg()
    if not hasattr(ttf, 'place'):
        pytest.skip('glycorender places SNFG glyphs from 0.7.1')
    name = text.fonts()[0]
    # A modification takes no room on the line, and its label's middle is its symbol's
    assert text.width(r'$\snfg{Neu5Ac9Ac(a2-3)Gal3S(b1-4)GlcNAc6S}$', 10.0) == text.width(
        r'$\snfg{Neu5Ac(a2-3)Gal(b1-4)GlcNAc}$', 10.0)
    (symbol, at, *_), *label = text._pieces(r'$\snfg{GlcNAc6S}$', name, 10.0, 0.0, False)[0]
    middle = lambda g, x: x + sum(text._symbol(g)[0][::2]) / 2 * 10.0
    ink = [(x + text._symbol(g)[0][0] * 10.0, x + text._symbol(g)[0][2] * 10.0) for g, x, *_ in label]
    assert abs((ink[0][0] + ink[-1][1]) / 2 - middle(symbol, at)) < 0.15
    # Above it, as GlycoDraw sets it
    assert min(text._symbol(g)[0][1] for g, *_ in label) > text._symbol(symbol)[0][3] - 0.01


def test_snfg_symbols_and_math_keep_their_colors_read_as_text_and_recede_with_their_label():
    import io
    import json
    import zipfile
    from viscose import text
    name = text.fonts()[0]
    # A symbol's character within math is a symbol too, never the command written out
    pieces, _, _ = text._pieces('$ab$', name, 10.0, 0.0, False)
    assert [type(p[0]) for p in pieces] == [str, int, str] and not any('snfg' in str(p[0]) for p in pieces)
    # Tracked math advances as draw spaces its letters, so that no run sets over the next
    pieces, _, _ = text._pieces('MASS $mass/charge$ RATIO', name, 10.0, 2.0, False)
    for a, b in zip(pieces, pieces[1:]):
        assert b[1] >= a[1] + text.pdfmetrics.stringWidth(a[0], name, 10.0 * a[3]) + 2.0 * (len(a[0]) - 1) - 1e-6
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
    ax.scatter([1, 2], [1, 2], names = ['A', r'$\snfg{Neu5Ac}$'])
    ax.annotate(r'B $\snfg{Fuc}$', (2, 2), (6, 6))
    ax.set_title(r'Sialic acid $\snfg{Neu5Ac(a2-3)Gal}$')
    # PowerPoint keeps SNFG's purple and red, which a theme must not recolor, and names shapes as they read
    deck = zipfile.ZipFile(io.BytesIO(fig.to_pptx()))
    slide = deck.read('ppt/slides/slide1.xml').decode()
    assert 'A15989' in slide.upper() and 'C23537' in slide.upper() and '\\snfg' not in slide
    # The hover box says the sequence, while the name stays as given, which other figures match on
    svg = fig.to_svg(interactive = True)
    texts, table = json.loads(re.search(r'var T = (.*?), word = ', svg).group(1))
    said = [texts[k] for row in table for k in row[1]]
    assert 'Neu5Ac' in said and not any('snfg' in t for t in said) and r'$\snfg{Neu5Ac}$' in texts
    # Two figures saying different things carry fonts of different names, as an @font-face holds for the whole page
    other, ax2 = vc.subplots(figsize = (4, 3), palette = 'aura')
    ax2.scatter([1, 2], [1, 2], names = ['Xylose', 'Jump'])
    family = lambda s: re.search(r'font-family:(vc[0-9a-f]{8})', s).group(1)
    assert family(svg) != family(other.to_svg(interactive = True))
    # A label that recedes takes its symbols along
    fuc = (0.761, 0.208, 0.216)
    red = lambda f: sum(tuple(round(v, 3) for v in o['fill_rgb']) == fuc for o in f.display_list()
                        if o['kind'] == 'path')
    assert red(fig) == 1
    ax.highlight(['A'])
    assert red(fig) == 0
    # A palette brings italic files beside its regular and bold
    dataclasses.replace(fig.pal, name = 'own', font = ('Own', 'own.ttf', 'ownb.ttf', 'owni.ttf', 'ownbi.ttf'))


def test_an_interactive_svg_carries_the_house_font_for_its_hover_box():
    import base64
    import json
    from glycorender import ttf
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
    ax.scatter([1, 2], [2, 1], names = ['Tumor', 'Control'])
    svg = fig.to_svg(interactive = True)
    faces = re.findall(r"@font-face\{font-family:(vc[0-9a-f]{8});font-weight:(\w+);src:local\('Century Gothic[^)]*\),"
                       r"local\('CenturyGothic[^)]*\),url\(data:font/woff;base64,([A-Za-z0-9+/=]+)\) "
                       r"format\('woff'\)\}", svg)
    # Century Gothic where the reader has it, else Pyranova of only what the box says, its first line in bold
    assert [weight for _, weight, _ in faces] == ['normal', 'bold'] and faces[0][0] == faces[1][0]
    assert "font-family:'%s', 'Century Gothic'" % faces[0][0] in svg
    texts, table = json.loads(re.search(r'var T = (.*?), word = ', svg).group(1))
    said = [[texts[k] for k in row[1]] for row in table]
    folder = os.path.join(os.path.dirname(ttf.__file__), 'fonts')
    for (_, _, data), style, chars in zip(faces, ('Regular', 'Bold'), (''.join(t for r in said for t in r[1:]),
                                                                       ''.join(r[0] for r in said if r))):
        assert base64.b64decode(data) == ttf.subset_web(ttf.TTF(os.path.join(folder, f'Pyranova-{style}.ttf')), chars)
    assert 'Tumor' in ''.join(r[0] for r in said if r) and sum(len(data) for *_, data in faces) < 8000
    # A palette with a font of its own sets its box in that font and carries none
    otherwork = dataclasses.replace(fig.pal, name = 'own', font = ('Comic', 'comic.ttf', 'comicbd.ttf'))
    assert '@font-face' not in vc.figure._hover_style(otherwork, said = [['Tumor', 'x 1']])
    assert '@font-face' not in fig.to_svg()


def test_math_between_dollar_signs_sets_as_a_typesetter_would():
    from viscose import text
    # Plain readings for alt text and names, with a literal dollar sign kept
    plain = lambda s: ''.join(t for t, _, _ in text.runs(s))
    assert plain(r'$\Delta G$') == 'ΔG' and plain(r'$\frac{a+b}{c}$') == '(a + b)/c'
    assert plain(r'$\sqrt{x}$ and $\bar{x}$') == '√x and x̄' and plain(r'costs \$5') == 'costs $5'
    assert [r for _, r, _ in text.runs(r'$\log_2$ FC')] == [0.0, -0.22, 0.0]
    assert plain(r'$\mathrm{kJ\,mol^{-1}}$') == 'kJ mol−1' and plain(r'$\text{per mole}$') == 'per mole'
    # Symbols that Century Gothic and Pyranova both hold, a relation and an operator taking their space
    assert plain(r'$a \equiv b \div c$ $\uparrow$') == 'a ≡ b ÷ c ↑'
    name = text.fonts()[0]
    pieces, w, _ = text._pieces(r'$x = \frac{1}{2}$, $\sqrt[3]{y}$, $\hat{\beta}$', name, 10.0, 0.0, False)
    texts, rules = [p for p in pieces if p[0] is not None], [p for p in pieces if p[0] is None]
    # Variables lean and numbers and Greek stand, a relation takes space, and a fraction's bar and a root are rules
    assert [t for t, *_, slant in texts if slant] == ['x', 'y'] and len(rules) == 2 and len(rules[1][1]) == 5
    assert texts[1][1] - texts[0][1] > 0.25 * 10 + text.pdfmetrics.stringWidth('x', name, 10.0)
    one, two = (p for p in texts if p[0] in '12')
    middle = lambda p: p[1] + text.pdfmetrics.stringWidth(p[0], name, 10.0 * p[3]) / 2
    assert one[2] > 0 > two[2] and middle(one) == pytest.approx(middle(two))
    assert text.width(r'$x = \frac{1}{2}$', 10.0) < w
    # A hat's ink sits over its base's, and a root's index is set small
    hat, beta = next(p for p in texts if p[0] == 'ˆ'), next(p for p in texts if p[0] == 'β')
    assert hat[2] + hat[3] * text._ink(name, 'ˆ')[0] > text._ink(name, 'β')[1]
    assert any(t == '3' and k == 0.5 for t, _, _, k, _ in texts)
    # Drawn, an italic run is set in the italic face of its own family, Century Gothic's or Pyranova's, upright in its
    # frame; a line with rules is runs of their own
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
    ax.plot([0, 1], [0, 1], label = r'$\frac{V_{max}}{K_m}$')
    ax.set(xlabel = r'$t$ (h)', ylabel = r'$\log_2$ FC')
    ax.legend()
    ops = fig._shapes()
    t = next(o for o in ops if o['kind'] == 'text' and o['text'] == 't')
    assert t['font'] == name + '-Italic' and t['ttf'].mac_style & 2 and t['ctm'][2] == 0.0 and 'slant' not in t
    assert 'line' in t and next(o for o in ops if o['kind'] == 'text' and o['text'].strip() == 'FC')['font'] == name
    assert not any('line' in o for o in ops if o['kind'] == 'text' and o['text'] in ('V', 'K'))
    import zipfile
    slide = zipfile.ZipFile(BytesIO(fig.to_pptx())).read('ppt/slides/slide1.xml').decode()
    assert ' i="1"' in slide and '<a:t>t</a:t>' in slide
    for out in (fig.to_png(72), fig.to_pdf(), fig.to_svg().encode(), fig.to_eps(72)):
        assert out
    # A family without an italic face leans its upright face by Century Gothic Italic's angle and notes it, which
    # PowerPoint undoes for the box and sets as italic
    italic = text.pdfmetrics.fonts.pop(name + '-Italic')
    try:
        t = next(o for o in fig._shapes() if o['kind'] == 'text' and o['text'] == 't')
        assert t['font'] == name and t['slant'][0] == text.SLANT == pytest.approx(math.tan(math.radians(7.6)))
        assert t['ctm'][2] != 0.0 and ' i="1"' in zipfile.ZipFile(BytesIO(fig.to_pptx())).read(
            'ppt/slides/slide1.xml').decode()
    finally:
        text.pdfmetrics.fonts[italic.name] = italic


def _written_again(fig):
    """The figure that the script to_code writes draws."""
    found = {}
    exec(compile(fig.to_code(), 'figure', 'exec'), found)
    return found['fig']


DIGITS = 3


def test_every_edit_reaches_what_to_code_writes_and_saving_keeps(tmp_path):
    def kept(fig):
        fig.save(tmp_path / 'edited.png')
        return fig.to_png(40) == _written_again(fig).to_png(40) == vc.open(tmp_path / 'edited.png').to_png(40)
    def element(fig, kind, key = None, axes = 0):
        return next(e for e in fig.elements() if e.kind == kind and (key is None or e.key == key) and e.axes == axes)
    # A heatmap's labels stay when one of them takes a color
    fig, ax = vc.subplots()
    ax.heatmap(np.arange(15.0).reshape(5, 3), xticklabels = ['A', 'B', 'C'], yticklabels = list('vwxyz'))
    fig.layout()
    for kind, key in (('xtick', 'B'), ('ytick', 'x')):
        edited = fig.edit(element(fig, kind, key), color = 'b1')
        edited.layout()
        assert (edited.axes[0]._xtl, edited.axes[0]._ytl) == (fig.axes[0]._xtl, fig.axes[0]._ytl) and kept(edited)
    # A band takes a color, an alpha, and a label, though it has no size
    fig, ax = vc.subplots()
    ax.fill_between(np.linspace(0, 1, 20), np.linspace(0, 1, 20) ** 2, label = 'band')
    band = element(fig, 'marks')
    assert all(kept(fig.edit(band, **{k: v})) for k, v in (('color', 'b1'), ('alpha', 0.5), ('label', 'other')))
    # A clustermap's own highlight is its argument, which to_code writes
    rng = np.random.default_rng(1)
    table = {'r%d' % i: rng.normal(size = 4) for i in range(6)}
    rows = np.array(list(table.values()))
    fig, _ = vc.clustermap(rows, yticklabels = list(table), highlight = ['r1'])
    cleared = fig.edit(element(fig, 'ytick', 'r1'), highlit = False)
    assert 'highlight' not in cleared._made[1] and kept(cleared)
    added = fig.edit(element(fig, 'ytick', 'r3'), highlit = True)
    assert added._made[1]['highlight'] == ['r1', 'r3'] and kept(added)
    assert kept(fig.edit(element(fig, 'marks'), highlight = ['r2', 'r4']))
    # A panel's own text is its panel's, while the letters compose sets stay as compose sets them
    inner, ax = vc.subplots(figsize = (3, 3))
    ax.plot([0, 1], [0, 1])
    inner.text(0.5, 0.5, 'inner')
    composed = vc.compose([inner, fig])
    text = next(e for e in composed.elements() if e.kind == 'text' and composed._texts[e.key]['s'] == 'inner')
    assert kept(composed.edit(text, text = 'changed')) and kept(composed.drag(text, 10, -5))
    letter = vc.figure.Element('text', None, None, next(i for i, t in enumerate(composed._texts) if t.get('lead')))
    assert composed.properties(letter) == {} and not composed.moves(letter)
    with pytest.raises(ValueError, match = 'compose or panel set'):
        composed.drag(letter, 5, 5)
    # Dragging a label keeps the legend of what has no label where the scatter put it
    fig, ax = vc.subplots()
    ax.scatter(rng.normal(size = 40), rng.normal(size = 40), hue = ['A', 'B'] * 20)
    ax.axhline(0.5, label = 'cut')
    fig.layout()
    dragged = fig.drag(next(e for e in fig.elements() if e.kind == 'label'), 0, 0)
    dragged.layout()
    assert dragged.axes[0]._legend_loc == fig.axes[0]._legend_loc == 'right' and dragged.to_png(40) == fig.to_png(40)
    with pytest.raises(ValueError, match = "'below' or 'right'"):
        ax.legend(rest = 'above')


def test_to_code_writes_what_a_function_uses_and_a_palette_wherever_it_runs(tmp_path):
    # A function of its own, as a script defines one, uses a value of its module, which the script then holds
    def three_places(v):
        return f'{v:.{DIGITS}f}'
    fig, ax = vc.subplots()
    ax.plot([0, 1, 2], [1, 2, 3])
    ax.set_xticks([0, 1, 2], fmt = three_places)
    script = fig.to_code()
    assert 'DIGITS = 3' in script and _written_again(fig).to_png(40) == fig.to_png(40)
    # A palette registered here goes into the script whole, as the script may run where it is not
    vc.register_palette(dataclasses.replace(vc.palettes['aura'], name = 'house'))
    fig, ax = vc.subplots(palette = 'house')
    ax.plot([0, 1], [0, 1])
    fig.to_code(tmp_path / 'house.py')
    ran = subprocess.run([sys.executable, '-I', str(tmp_path / 'house.py')], capture_output = True, text = True,
                         env = {**os.environ, 'VISCOSE_NO_VIEWER': '1'})
    assert ran.returncode == 0, ran.stderr
    # A page no inch reaches exactly comes back exact through its medium's height
    fig, ax = vc.subplots(figsize = (6.4, 4.8))
    ax.plot([0, 1], [0, 1])
    composed = vc.compose([fig], medium = 'acs-1')
    again = _written_again(composed)
    assert again._base == composed._base and again.to_png(40) == composed.to_png(40)


def test_edge_data_draws_without_warnings_and_glyphs_keep_to_their_panel():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig, ax = vc.subplots()
        ax.errorbar([1, 2, 3], [1, np.inf, 3], [0.1, np.inf, 0.2])
        ax.stacked_bar(['a', 'b', 'c'], [[np.inf, -np.inf], [1.0, 2.0], [-np.inf, np.inf]])
        fig.to_png(40)
        fig, ax = vc.subplots()
        ax.ridgeline([], [[], []], labels = ['first', 'second'])
        fig.to_png(40)
        fig.to_pdf()
    with pytest.raises(ValueError, match = 'one alpha'):
        vc.subplots()[1].scatter([0, 1], [0, 1], alpha = [0.5, 1.0])
    # Seventeen drawings beside a narrow plot stay over it, smaller, where the next panel would have taken them
    rng = np.random.default_rng(4)
    crowded, ax = vc.subplots(figsize = (6.4, 4.8))
    x, y = rng.uniform(-20, 20, 17), rng.uniform(0, 4, 17)
    ax.scatter(x, y)
    for i, (u, v) in enumerate(zip(x, y)):
        ax.annotate('abcde'[:2 + i % 4] + '|ab', (u, v), glyph = _beads, spread = True)
    other, ax = vc.subplots(figsize = (6.4, 4.8))
    ax.plot([0, 1], [0, 1])
    page = vc.compose([crowded, other, other], medium = 'slide')
    page.layout()
    ax = page.axes[0]
    x0, y0, w, h = ax.rect
    for a in ax.artists:
        if id(a) in ax._place_glyphs():
            g, _, cut = ax._note(a)
            gx, gy, _, pts = ax._place_glyphs()[id(a)]
            assert gx + g.extent(pts, cut)[2] <= x0 + w + 1.0


def test_dates_tick_at_calendar_steps_with_their_context_and_come_back_from_every_file(tmp_path):
    import datetime
    from viscose.axes import _date, _days, date_labels, date_ticks
    pd = pytest.importorskip('pandas')
    day = lambda s: float(_days(np.array([s], dtype = 'datetime64[s]'))[0])
    # Years at round steps, months from January with the year where it changes, hours from midnight with the day
    assert date_labels(date_ticks(day('2001-03-01'), day('2025-06-01'))) == [
        '2005', '2010', '2015', '2020', '2025']
    assert date_labels(date_ticks(day('2023-06-10'), day('2025-02-01'))) == [
        'Jul\n2023', 'Oct', 'Jan\n2024', 'Apr', 'Jul', 'Oct', 'Jan\n2025']
    hours = date_labels(date_ticks(day('2023-11-29T03:00'), day('2023-12-01T20:00')))
    assert hours[0] == '12:00\nNov 29, 2023' and '00:00\nDec 1, 2023' in hours
    assert {_date(v).day for v in date_ticks(day('2024-01-01'), day('2024-04-01'), 8)} == {1, 15}
    # Every kind of date reads as days since 1970, a time zone by its wall clock, and NaT as missing
    zoned = pd.Series(pd.to_datetime(['2024-03-01 06:00', None]).tz_localize('Europe/Stockholm'))
    assert _days(zoned)[0] == day('2024-03-01T06:00') and np.isnan(_days(zoned)[1])
    assert _days([datetime.date(2024, 3, 1)])[0] == day('2024-03-01') and _days([1.0, 2.0]) is None
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig, ax = vc.subplots(figsize = (5, 3))
        t = pd.date_range('2025-11-02 08:00', periods = 40, freq = '6h', tz = 'Europe/Stockholm')
        ax.plot(t, np.sin(np.arange(40) / 5), label = 'signal')
        ax.axvline(pd.Timestamp('2025-11-08'), label = 'treatment')
        ax.annotate('peak', (datetime.datetime(2025, 11, 4, 12), 1.0))
        ax.axvspan(np.datetime64('2025-11-10'), datetime.date(2025, 11, 11))
        fig.layout()
        assert ax.xlabels[0] == 'Nov 3\n2025' and 'x = Nov 8, 2025' in fig.alt_text
        png = fig.to_png(60)
        for ext in ('png', 'pdf', 'svg'):
            fig.save(tmp_path / f'dated.{ext}')
            assert vc.open(tmp_path / f'dated.{ext}').to_png(60) == png
        space = {}
        exec(fig.to_code(), space)
        assert space['fig'].to_png(60) == png
        # Limits set or edited as dates, and ticks set by hand as dates with a format
        e = next(e for e in fig.elements() if e.kind == 'axes')
        edited = fig.edit(e, xlim = (np.datetime64('2025-11-04'), np.datetime64('2025-11-09')))
        edited.layout()
        assert edited.axes[0].xlabels[0].startswith('Nov 4') and edited.axes[0].get_xlim()[0] == day('2025-11-04')
        exec(edited.to_code(), space)
        assert space['fig'].to_png(60) == edited.to_png(60)
        fig, ax = vc.subplots()
        ax.plot(np.array(['2024-01-01', '2024-07-01'], dtype = 'datetime64[D]'), [1, 2])
        ax.set_xticks([datetime.date(2024, 2, 1), datetime.date(2024, 6, 1)], fmt = '{:%b %Y}')
        fig.layout()
        assert ax.xlabels == ['Feb 2024', 'Jun 2024']
        # An end date whose label, wide with its date, would run off the page or into the y labels is left out, and
        # the next one takes the date, on a turned axis too
        t = np.datetime64('2024-03-01T06:00') + np.arange(10) * np.timedelta64(25, 'm')
        for turned in (False, True):
            fig, ax = vc.subplots(figsize = (5, 3.5), palette = 'poster')
            ax.plot(t, np.arange(10.0))
            if turned:
                ax.invert_xaxis()
            fig.layout()
            first = int(np.argmin(ax.xticks))
            assert ax.xlabels[first].endswith('Mar 1, 2024') and len(ax.xticks) > 2
            right = max(float(v) for v in ax._tx(ax.xticks))
            assert right + width(ax.xlabels[int(np.argmax(ax.xticks))], ax._tick_sizes()[0]) / 2 <= fig.width
        # Both ends left out of a single day keep two dates or more, at a finer step
        fig, ax = vc.subplots(figsize = (5, 3.5), palette = 'poster-dark')
        ax.bar(np.array(['2024-03-01'], dtype = 'datetime64[D]'), [3.0], label = 'bars')
        ax.invert_xaxis()
        ax.legend()
        fig.layout()
        assert len(ax.xticks) > 1 and ax._date_drop['x']
        # Axes sharing dates tick alike, whether or not their labels show, and dates up the y axis thin as they crowd
        fig, axs = vc.subplots(2, 1, sharex = True, figsize = (2.5, 3), palette = 'couture')
        for a in axs:
            a.plot(pd.date_range('2024-01-01', periods = 400), np.arange(400.0))
        fig.layout()
        assert axs[0].xticks == axs[1].xticks
        fig, ax = vc.subplots(figsize = (4, 2))
        ax.barh(np.datetime64('2024-02-28T21:00') + np.arange(12) * np.timedelta64(1, 'h'), np.arange(12.0))
        fig.layout()
        assert np.diff(ax._ty(ax.yticks)).min() >= ax._tick_sizes()[1] * 2.3
        # A missing date keeps its unit in the source and in code, and text with pandas' NA keeps its dtype
        x = np.array(['2024-01-01', 'NaT', '2024-02-01'], dtype = 'datetime64[D]')
        fig, ax = vc.subplots()
        ax.scatter(x, [1.0, 2, 3], hue = pd.Series(pd.array(['a', None, 'b'], dtype = 'string')))
        ax.annotate('missing', (x[1], 2.0))
        fig.save(tmp_path / 'nat.svg')
        exec(fig.to_code(), space)
        assert vc.open(tmp_path / 'nat.svg').to_png(40) == space['fig'].to_png(40) == fig.to_png(40)


def test_pandas_draws_every_kind_through_viscose_as_its_plotting_backend():
    pd = pytest.importorskip('pandas')
    from pandas.plotting._core import _get_plot_backend
    assert _get_plot_backend('viscose') is vc
    rng = np.random.default_rng(0)
    t = pd.date_range('2024-01-01', periods = 30, freq = 'W', name = 'week')
    df = pd.DataFrame({'tumor': rng.normal(5, 1, 30), 'control': rng.normal(3, 1, 30)}, index = t)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        # A line over dates takes its axis name from the index and names its series directly
        ax = df.plot(backend = 'viscose', title = 'Weekly', ylabel = 'abundance')
        ax.figure.layout()
        assert ax.xlabel == 'week' and ax.ylabel == 'abundance' and ax.xlabels[0].endswith('2024')
        assert sorted(a['s'] for a in ax.artists if a.get('direct')) == ['control', 'tumor']
        # Every kind draws and saves, density named at the curves' peaks
        for kind in ('line', 'bar', 'barh', 'area', 'hist', 'box', 'kde', 'density'):
            ax = df.iloc[:6].plot(kind = kind, backend = 'viscose')
            ax.figure.to_png(30)
        assert {a['direct'] for a in ax.artists if a.get('direct')} == {'peak'}
        ax = df.iloc[:4].plot.bar(stacked = True, backend = 'viscose')
        ax.figure.layout()
        assert ax.xlabels[0] == 'Jan 7, 2024'
        s = pd.Series([3, 5, 2, 8], index = pd.PeriodIndex(['2024Q1', '2024Q2', '2024Q3', '2024Q4'], freq = 'Q'))
        ax = s.plot.bar(backend = 'viscose')
        ax.figure.layout()
        assert ax.xlabels == ['Jan 2024', 'Apr 2024', 'Jul 2024', 'Oct 2024']
        # Scatter with a column of groups as hue, of numbers as a color scale, sizes, and the index as names
        long = df.reset_index().assign(group = ['a', 'b'] * 15)
        ax = long.plot.scatter(x = 'tumor', y = 'control', c = 'group', backend = 'viscose')
        assert sum(len(a['x']) for a in ax.artists if a['kind'] == 'points') == 30
        ax = long.plot.scatter(x = 'week', y = 'tumor', c = 'control', s = 20, backend = 'viscose')
        assert ax._dates['x'] and len(ax.figure.axes) == 1
        ax.figure.to_png(30)
        # Subplots, a histogram per column, boxes grouped, and grouped frames, as pandas shapes their axes
        axes = df.plot(subplots = True, layout = (1, 2), backend = 'viscose')
        assert axes.shape == (1, 2) and [a.ylabel for a in axes.ravel()] == ['tumor', 'control']
        assert df.plot(subplots = True, backend = 'viscose').shape == (2, )
        pd.options.plotting.backend = 'viscose'
        try:
            assert df.hist().shape == (1, 2) and df['tumor'].hist().xlabel == 'tumor'
            axes = long.boxplot(column = ['tumor', 'control'], by = 'group')
            assert len(axes) == 2 and axes[0].title_text == 'tumor'
            assert long.plot.box(by = 'group').shape == (2, )
            grouped = long.groupby('group').boxplot()
            assert list(grouped.index) == ['a', 'b']
            # pandas' own grids, returns, stacking, and names, as its matplotlib backend gives them
            assert pd.DataFrame(rng.normal(size = (5, 5))).hist().shape == (3, 2)
            assert long.hist(by = 'group').shape == (2, )
            assert list(long.plot.box(by = 'group').index) == ['tumor', 'control']
            fig, ax = vc.subplots()
            assert long['tumor'].hist(ax = ax) is ax
            two = pd.DataFrame({'a': [1.0, 2, 3], 'b': [-1.0, -1, -1]})
            assert two.plot(x = 0, y = 1).xlabel == 'a'
            lines = [a['y'] for a in two.abs().plot(stacked = True).artists if a['kind'] == 'line']
            assert list(lines[1]) == [2.0, 3.0, 4.0]
            bands = [a for a in two.plot.area().artists if a['kind'] == 'band']
            assert list(bands[1]['y1']) == [-1.0, -1.0, -1.0]
            ax = two.plot.barh(xlabel = 'XL', ylabel = 'YL')
            assert (ax.xlabel, ax.ylabel) == ('XL', 'YL')
            assert two.plot.scatter('a', 'b', c = np.array([1.0, 5, 3]))._scale is not None
            # A scatter of a table by a MultiIndex takes use_index, as pandas does, and writes its code
            nested = two.set_index(pd.MultiIndex.from_tuples([('A', 1), ('A', 2), ('B', 1)], names = ['g', 'r']))
            fig = nested.plot.scatter('a', 'b', use_index = False).figure
            scope = {}
            exec(fig.to_code(), scope)
            assert scope['fig'].to_png() == fig.to_png()
            assert two.plot(y = 'a', label = 'A').ylabel == 'A'
            assert {a['dash'] for a in two.plot(linestyle = 'dashed').artists if a['kind'] == 'line'} == {(4.0, 2.0)}
            assert 'errors' in {a['kind'] for a in two.abs().plot.bar(stacked = True, yerr = 0.1).artists}
            twins = pd.DataFrame([[1, 2], [3, 4.0]], columns = ['a', 'a'])
            assert len([a for a in twins.plot().artists if a['kind'] == 'line']) == 2
            for wrong in (dict(stacked = True, y = ['a', 'b'], kind = 'area', x = None), dict(style = 'r--'),
                          dict(colormap = 'viridis'), dict(kind = 'barh', yerr = 0.1), dict(title = ['t']),
                          dict(kind = 'hist', orientation = 'horizontal')):
                with pytest.raises(ValueError):
                    two.assign(b = [-1.0, 1, -1]).plot(**wrong)
            with pytest.raises(ValueError, match = 'pie'):
                df.plot.pie(y = 'tumor')
            with pytest.raises(TypeError, match = 'cmap'):
                df.plot(cmap = 'viridis')
        finally:
            pd.options.plotting.backend = 'matplotlib'


def test_positions_take_what_a_user_has_and_say_what_is_wrong():
    from decimal import Decimal
    fig, ax = vc.subplots(palette = 'aura')
    ax.bar(['Liver', 'Colon'], [1, 2])
    # A category stands for its place wherever one does, before its bars or after them
    ax.annotate('hi', ('Colon', 1))
    ax.text('Liver', 1, 'low')
    ax.axvline('Colon')
    assert [a['x'] for a in ax.artists if a['kind'] == 'text'] == [1.0, 0.0]
    with pytest.raises(ValueError, match = 'Skin'):
        ax.annotate('no', ('Skin', 1))
    # Missing values and decimals are numbers
    fig, ax = vc.subplots(palette = 'aura')
    ax.plot([1, 2, 3], [Decimal('1.5'), None, Decimal(2)])
    line = ax.artists[0]['y']
    assert line.dtype == float and line[0] == 1.5 and np.isnan(line[1])
    ax.vlines(['x', 'y'], 0, [1, 2])
    for wrong, said in ((lambda: ax.plot([1, 2, 3], np.ones((3, 2))), 'one series at a time'),
                        (lambda: ax.hlines([1, 2, 3], 0, [1, 2]), 'one value for all segments or one each'),
                        (lambda: ax.text(1, 1, 'a', va = 'middle'), "va has to be"),
                        (lambda: ax.plot([1, 2], [1, 2], linewidth = 2), 'lw'),
                        (lambda: ax.imshow([[1]]), 'heatmap'), (lambda: fig.savefig('a.png'), 'save'),
                        (lambda: vc.subplots(0, 2), 'at least one'), (lambda: vc.Figure(-3, 2), 'above zero'),
                        (lambda: ax.scatter([1, 2, 3], [1, 2, 3], s = [1, 2]), '3'),
                        (lambda: ax.plot([1, 2], [1, 2], color = (255, 0, 0)), 'color'),
                        (lambda: fig.text(0.1, 0.1, 'x', color = 'nope'), 'nope'),
                        (lambda: fig.add_axes((0.1, 0.1, 0.5)), 'four numbers')):
        with pytest.raises((TypeError, ValueError, AttributeError), match = said):
            wrong()


def test_a_call_that_fails_leaves_the_figure_as_it_was():
    fig, ax = vc.subplots(palette = 'aura')
    with pytest.raises(Exception, match = 'nope'):
        ax.bar(['q', 'r'], [1, 2], color = ['a0', 'nope'], label = 'gone')
    ax.bar(['x'], [1], label = 'here')
    fig.layout()
    assert ax.xlabels == ['x'] and len(ax.artists) == 1 and [e[0] for e in ax.legend_items] == ['here']
    # What was passed is copied, so changing it afterwards changes no replay
    y = np.array([1.0, 2.0, 3.0])
    ax.plot([0, 1, 2], y)
    y[:] = 0.0
    assert list(fig.in_palette('poster').axes[0].artists[1]['y']) == [1.0, 2.0, 3.0]


def test_points_take_a_color_each_and_levels_in_the_order_of_any_group_plot():
    pd = pytest.importorskip('pandas')
    fig, ax = vc.subplots(palette = 'aura')
    ax.scatter([1, 2, 3], [1, 2, 3], color = ['a0', 'b0', 'a0'])
    assert sum(len(a['x']) for a in ax.artists) == 3 and len({tuple(a['rgb']) for a in ax.artists}) == 2
    fig.to_png(40)
    def levels(hue, **kw):
        fig, ax = vc.subplots(palette = 'aura')
        ax.scatter(range(len(hue)), range(len(hue)), hue = hue, **kw)
        assert sum(len(a['x']) for a in ax.artists if a['kind'] == 'points') == len(hue)
        return [e[0] for e in ax.legend_items]
    assert levels([10, 2, 2, 10]) == ['2', '10'] and levels(['b', 'a'], hue_order = ['a', 'b']) == ['a', 'b']
    assert levels(pd.Series(pd.Categorical(['b', 'a', 'b'], ['a', 'b']))) == ['a', 'b']
    # A point without a level is drawn, and named by none
    assert levels(['b', None, 'a']) == ['b', 'a']
    with pytest.raises(ValueError, match = 'nothing for b'):
        levels(['a', 'b'], colors = {'a': 'a0'})


def test_shared_axes_share_limits_and_margins_and_a_turned_axis_stays_turned():
    fig, (a, b) = vc.subplots(ncols = 2, sharey = True, palette = 'aura')
    a.plot([0, 1], [0, 1])
    b.plot([0, 1], [0, 5])
    b.set_ylim((0, 3))
    fig.layout()
    assert a.get_ylim() == b.get_ylim() == (0.0, 3.0)
    page = vc.Figure(5, 4, 'aura')
    top = page.add_subplot(211)
    top.plot([1, 10], [1, 2])
    top.set_xscale('log')
    low = page.add_subplot(2, 1, 2, sharex = top)
    low.plot([1, 100], [1, 2])
    page.layout()
    assert top.get_xlim() == low.get_xlim() and low._xscale == 'log'
    b.invert_yaxis()
    b.set_ylim(*b.get_ylim())
    assert b.get_ylim() == (3.0, 0.0) == a.get_ylim()
    b.set_ylim(0, 4)
    assert b.get_ylim() == (4.0, 0.0)


def test_numbers_that_crowd_take_a_coarser_step_and_never_turn():
    for palette in NAMES:
        fig, ax = vc.subplots(figsize = (2.6, 2.4), palette = palette)
        ax.plot([0, 90000], [0, 1])
        fig.layout()
        assert not ax.xrot and len(ax.xticks) >= 2 and len(set(np.round(np.diff(ax.xticks), 6))) == 1
        # Every integer digit is written, and a wide label at the end of an axis set by hand stays on the page
        assert all(re.fullmatch(r'\d+', v) for v in ax.xlabels)
        fig, ax = vc.subplots(figsize = (5, 4), palette = palette)
        ax.plot([0, 2.3e10], [0, 1])
        ax.set_xlim(7e9, 1.4e10)
        fig.layout()
        ends = float(ax.page(ax.xticks[-1], 0)[0]) + width(ax.xlabels[-1], fig.pal.tick_size, fig.pal.tick_bold) / 2
        assert ends <= fig.width


def test_group_plots_check_their_counts_and_take_a_table_as_it_is():
    pd = pytest.importorskip('pandas')
    table = pd.DataFrame({'a': [1, 2, 3.0], 'b': [2, 3, 4], 's': list('xyz')})
    fig, ax = vc.subplots(palette = 'aura')
    ax.boxplot(table)
    fig.layout()
    assert ax.xlabels == ['a', 'b']
    fig, ax = vc.subplots(palette = 'aura')
    ax.violinplot([1.0, 2.0, 2.5, 4.0])
    assert len(ax.artists[0]['groups']) == 1
    for kw in (dict(positions = [0, 1]), dict(labels = ['a']), dict(order = [1, 0])):
        with pytest.raises(ValueError):
            vc.subplots()[1].boxplot([[1, 2], [2, 3], [3, 4]], **kw)
    with pytest.raises(ValueError, match = 'nope'):
        vc.subplots()[1].boxplot(table, x = 'nope', y = 'a')
    # Error bars across the page, and a scale around zero whose one given end is zero
    fig, ax = vc.subplots(palette = 'aura')
    ax.barh(['a', 'b'], [1, 2])
    ax.errorbar([1, 2], ['a', 'b'], xerr = [0.1, 0.5])
    assert ax.get_xlim()[1] > 2.5
    heat = vc.subplots(palette = 'aura')[1].heatmap(np.array([[-3.0, 1], [2, 5]]), vmin = 0, cmap = 'diverging',
                                                    annot = True, fmt = 'd')
    assert heat._scale['lo'] < heat._scale['hi']
    heat.figure.to_png(30)


def test_a_color_every_panel_shares_moves_only_where_it_suits_them_all():
    # The line needs what marks need, though no step of its color brings the text of the other panel to what text needs
    fig, (a, b) = vc.subplots(ncols = 2, palette = 'aura')
    a.plot([0, 1], [0, 1], color = '#EFEFEF')
    b.plot([0, 1], [0, 1])
    b.text(0.5, 0.2, 'pale', color = '#EFEFEF')
    fig.layout()
    assert [n[2] for n in fig.adjusted] == ['contrast'] and np.allclose(a.artists[0]['rgb'], b.artists[1]['rgb'])
    # Two panels with other neighbors beside one color: it ends apart from all of them
    from viscose.palettes import CVD_MIN, apart
    fig, axes = vc.subplots(ncols = 2, palette = 'aura')
    for ax, other in zip(axes, ('b0', 'a2')):
        for i, c in enumerate(('a1', other)):
            ax.plot([0, 1], [i, i + 1], color = c)
    fig.layout()
    for ax, alike in zip(axes, (False, True)):
        assert alike or apart(ax.artists[0]['rgb'], ax.artists[1]['rgb']) >= CVD_MIN - 1e-9
    assert np.allclose(axes[0].artists[0]['rgb'], axes[1].artists[0]['rgb'])


def test_a_figure_moves_to_another_page_or_palette_with_all_it_holds(tmp_path):
    fig = vc.Figure(89, 60, unit = 'mm', palette = 'aura')
    ax = fig.add_axes((15, 10, 60, 35), unit = 'mm')
    ax.plot([1, 2], [1, 2], fig.pal.a[1])
    fig.text(5, 5, 'note', unit = 'mm', color = fig.pal.a[0])
    fig.layout()
    share = [v / fig.width for v in ax.rect]
    fig.save(tmp_path / 'f.pdf')
    # Axes and texts in millimeters keep their place on a page of another size
    for other in (fig.for_medium('nature-2'), vc.open(tmp_path / 'f.pdf', size = (178, 120), unit = 'mm')):
        other.layout()
        assert np.allclose([v / other.width for v in other.axes[0].rect], share, atol = 2e-3)
    # A color worked out from the palette and given by position turns with it
    twin = fig.in_palette('poster')
    assert np.allclose(twin.axes[0].artists[0]['rgb'], twin.pal.color('a1'))
    assert np.allclose(twin.pal.color(twin._texts[0]['color']), twin.pal.color('a0'))
    # A size for a figure made for a medium is the size it prints at
    lines = _lines()
    lines.for_medium('nature-1').save(tmp_path / 'm.svg')
    page = vc.open(tmp_path / 'm.svg', size = (120, 90), unit = 'mm')
    page.layout()
    assert abs(page.width * page._zoom / 72 * 25.4 - 120) < 1e-6
    # A step of a build-up stays that step in its file and in another palette, and dark mode leaves both as drawn
    step = lines.build()[1]
    step.save(tmp_path / 's.svg')
    assert vc.open(tmp_path / 's.svg').to_png(40) == step.to_png(40) != lines.to_png(40)
    with pytest.raises(ValueError, match = 'step of a build-up'):
        step.to_code()
    was = vc.dark_mode(True)
    try:
        assert lines.build()[0].pal.name == lines.for_medium('nature-1').pal.name == lines.pal.name
    finally:
        vc.dark_mode(*was)


def test_a_table_with_two_columns_of_one_name_comes_back(tmp_path):
    pd = pytest.importorskip('pandas')
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'aura')
    ax.boxplot(pd.DataFrame(np.arange(12.0).reshape(4, 3), columns = ['a', 'b', 'a']))
    scope = {}
    exec(fig.to_code(), scope)
    assert vc.open(fig.save(tmp_path / 'd.pdf')).to_png(40) == fig.to_png(40) == scope['fig'].to_png(40)


def test_saving_says_what_a_format_cannot_hold(tmp_path):
    fig = _lines()
    for name, kw in (('a', {}), ('a.pptx', {'source': True, 'press': True}), ('a.pdf', {'source': True, 'press': True}),
                     ('a.png', {'dark_when': 'body.x'}), ('a.svg', {'build': 'series', 'themes': True})):
        with pytest.raises((TypeError, ValueError)):
            fig.save(tmp_path / name, **kw)
        assert not (tmp_path / name).exists()
    # Characters that no XML can hold leave every format readable
    import xml.dom.minidom
    import zipfile
    fig, ax = vc.subplots(palette = 'aura')
    ax.scatter([1, 2], [1, 2], names = ['a\x0bb', 'c'], label = 'x\x0cy')
    ax.set_title('T\x0b1')
    ax.legend()
    fig.suptitle('S\x0b')
    xml.dom.minidom.parseString(fig.to_svg(interactive = True).encode())
    slide = zipfile.ZipFile(fig.save(tmp_path / 'c.pptx')).read('ppt/slides/slide1.xml')
    assert b'a' in slide and xml.dom.minidom.parseString(slide)


def test_math_takes_arguments_without_braces_and_capitals_leave_symbols_alone():
    from viscose import text
    read = lambda s: ''.join(t for t, _, _ in runs(s))
    assert read(r'$k_\mathrm{B}T$') == 'kBT' and read(r'$x^\frac{1}{2}$') == 'x1/2'
    assert read(r'$\sqrt x$') == '√x' and read(r'$\frac 1 2$') == read(r'$\frac12$') == '1/2'
    couture = get_palette('couture')
    assert text.spaced(couture, 'dose (µM)') == 'DOSE (µM)' and text.spaced(couture, 'α2-3 link') == 'α2-3 LINK'
    assert text.spaced(couture, r'$\log_2$ change') == r'$\log_2$ CHANGE'
    # A micrometer is no micromolar, and a linkage has its own case
    for kept, shown in (('Length (µm)', 'LENGTH (µm)'), ('Dose (mM)', 'DOSE (mM)'), ('Time (h)', 'TIME (h)'),
                        ('Titer (mg/mL)', 'TITER (mg/mL)'), ('Wavenumber (cm^{-1})', 'WAVENUMBER (cm^{-1})'),
                        ('Signal (a.u.)', 'SIGNAL (a.u.)'), ('pH of the buffer', 'pH OF THE BUFFER'),
                        ('Gal(b1-3)', 'Gal(b1-3)'), ('Neu5Ac(a2-6) linked', 'Neu5Ac(a2-6) LINKED'),
                        ('Six wells at 37 °C with 5 mg/mL', 'SIX WELLS AT 37 °C WITH 5 mg/mL'),
                        ('Change (log_{2} fold change)', 'CHANGE (LOG_{2} FOLD CHANGE)'),
                        ('O-glycans (%)', 'O-GLYCANS (%)'), ('Group(s)', 'GROUP(S)'),
                        ('12 patients in 3 groups', '12 PATIENTS IN 3 GROUPS'), ('Time (days)', 'TIME (DAYS)'),
                        ("2'-FL", "2'-FL"), ('Top 5 hits', 'TOP 5 HITS'),
                        ('Share of all (by mass)', 'SHARE OF ALL (BY MASS)')):
        assert text.spaced(couture, kept) == shown
    with pytest.warns(UserWarning, match = 'No-Such-Font'):
        vc.subplots(palette = dataclasses.replace(couture, font = ('No-Such-Font', 'nope.ttf', 'nopebd.ttf'),
                                                  name = 'fontless'))[0].to_svg()


@pytest.mark.parametrize('palette', NAMES)
def test_a_wide_lines_dashes_stay_apart(palette):
    fig, ax = vc.subplots(figsize = (4, 3), palette = palette)
    pal = fig.pal
    for i, dash in enumerate(('--', '-.', ':', (6, 6), (4, 3))):
        ax.plot([0, 1], [i, i], dash = dash, lw = 0.8 if i == 4 else None)
    lines = [op for op in fig._canvas().ops if op.get('stroke') and op.get('dash') and op['dash'][0]]
    # Its slab and its crust are dashed with the line
    k = 1 + bool(pal.lip) + bool(pal.crust)
    assert len(lines) == 5 * k
    for op in lines[:4 * k]:
        on, off, cap = op['dash'][0][::2], op['dash'][0][1::2], op['line_width'] if op['cap'] else 0.0
        # What shows of a gap is what the round ends leave of it
        assert min(off) - cap >= (0.4 * pal.line_width if cap else 1.0)
        assert min(on) + cap >= min(1.0, pal.line_width)
    # A thin line keeps the dash it was given, to the point
    assert all(tuple(op['dash'][0]) == (4, 3) for op in lines[4 * k:])


def test_a_palette_of_ones_own_is_kept_and_checked():
    larger = dataclasses.replace(get_palette('aura'), tick_size = 20.0)
    try:
        vc.set_palette(larger)
        assert get_palette() is larger
    finally:
        vc.set_palette(None)
    with pytest.raises(ValueError, match = 'hex color'):
        dataclasses.replace(larger, ink = '#12')
    for kw in (dict(dark = False, dark_when = 'body.dark'), dict(prefix = 'a b'), dict(dark_when = 'a{b')):
        with pytest.raises(ValueError):
            larger.stylesheet(**kw)


def test_an_animation_of_figures_for_a_medium_plays_at_the_size_they_print(tmp_path):
    def bars(values):
        fig, ax = vc.subplots(figsize = (5, 4), palette = 'aura')
        ax.bar(['a', 'b'], values)
        return fig.for_medium('nature-1')
    first = bars([1, 2])
    svg = vc.animate([first, bars([2, 1])], tmp_path / 'm.svg').read_text(encoding = 'utf-8')
    size = lambda s: [float(v) for v in re.search(r'<svg[^>]*? width="([\d.]+)[^"]*" height="([\d.]+)', s).groups()]
    assert np.allclose(size(svg), size(first.to_svg()), atol = 0.01)
    # Two animations on one page share no id
    ids = lambda s: set(re.findall(r'\bid="([^"]+)"', s))
    assert not ids(svg) & ids(vc.animate(bars([3, 1]), tmp_path / 'n.svg').read_text(encoding = 'utf-8'))
    for kw in (dict(fps = 0), dict(hold = -1), dict(step = True)):
        with pytest.raises(ValueError):
            vc.animate([first], tmp_path / 'z.png', **kw)


def test_the_pandas_backend_says_which_arguments_a_kind_leaves_out():
    pd = pytest.importorskip('pandas')
    df = pd.DataFrame({'a': [1.0, 2, 3, 2], 'b': [2.0, 1, 4, 3], 'e': [0.1, 0.2, 0.1, 0.3]}, index = list('xyxz'))
    pd.options.plotting.backend = 'viscose'
    try:
        for kind, kw in (('bar', dict(lw = 2)), ('line', dict(width = 0.4)), ('hist', dict(bw_method = 0.3)),
                         ('box', dict(bins = 4)), ('kde', dict(stacked = True)), ('line', dict(c = 'a'))):
            with pytest.raises(ValueError, match = next(iter(kw))):
                df.plot(kind = kind, **kw)
        # Rows of one name keep a place each on a line
        ax = df[['a', 'b']].plot()
        ax.figure.layout()
        assert list(ax.artists[0]['x']) == [0.0, 1.0, 2.0, 3.0] and ax.xlabels == list('xyxz')
        assert {a['kind'] for a in df.reset_index(drop = True).plot(y = 'a', yerr = 'e').artists} == {'line', 'errors'}
        with pytest.raises(ValueError, match = 'nope'):
            df.plot(y = 'a', yerr = 'nope')
        shades = lambda ax: len(set(map(tuple, ax.artists[0]['rgb'])))
        assert shades(df[['a', 'b']].plot.box(color = 'b1')) == 1 and shades(df[['a', 'b']].plot.box(
            color = ['a0', 'b0'])) == 2
        assert df.plot.bar(stacked = True, alpha = 0.4).artists[0]['alpha'] == 0.4
    finally:
        pd.options.plotting.backend = 'matplotlib'


def test_the_editor_changes_only_what_was_typed_and_a_log_axis_pans_with_the_mouse():
    pytest.importorskip('PySide6.QtWidgets')
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication, QLineEdit
    from viscose import qt
    app = QApplication.instance() or QApplication([])
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'aura')
    ax.scatter([1.23456789, 1000], [1, 2])
    ax.set_xlabel('x')
    ax.set_xlim(1.23456789, 1234567.891)
    editor = qt.FigureEditor(fig)
    editor.select(next(e for e in fig.elements() if e.kind == 'axes'))
    shown = [w for w in editor.findChildren(QLineEdit) if w.text()]
    assert {'1.23456789', '1234567.891'} <= {w.text() for w in shown}
    before = editor.figure
    for field in shown:
        field.editingFinished.emit()
    assert editor.figure is before
    # A line break is typed as \n, and a command of math that starts so stays one
    editor.select(next(e for e in fig.elements() if e.kind not in ('axes', 'figure') and
                       fig.properties(e).get('text') == 'x'))
    field = [w for w in editor.findChildren(QLineEdit) if w.text() == 'x'][-1]
    field.setText(r'$\nu$ (Hz)\nsecond')
    field.editingFinished.emit()
    assert editor.figure.axes[0].xlabel == '$\\nu$ (Hz)\nsecond'
    editor.deleteLater()
    # What the mouse takes hold of stays under it, on a log axis too
    fig = vc.Figure(5, 4, 'aura')
    ax = fig.add_subplot()
    ax.plot([1, 1000], [1, 5])
    ax.set_xscale('log')
    canvas = qt.Canvas(fig)
    canvas.resize(500, 400)
    bar = qt.Toolbar(canvas)
    bar.set_mode('pan', True)
    x0, y0, w, h = ax.rect
    def send(kind, share):
        at = QPointF(*canvas.to_widget(x0 + share * w, y0 + h / 2))
        return QMouseEvent(kind, at, at, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    held = ax.data(x0 + 0.3 * w, y0 + h / 2)[0]
    canvas.mousePressEvent(send(QEvent.MouseButtonPress, 0.3))
    canvas.mouseMoveEvent(send(QEvent.MouseMove, 0.6))
    assert abs(math.log10(ax.data(x0 + 0.6 * w, y0 + h / 2)[0] / held)) < 1e-6
    canvas.mouseReleaseEvent(send(QEvent.MouseButtonRelease, 0.6))
    # A dot in a name starts no suffix unless what follows reads as one
    png = next(kind for kind, _ in qt.SAVE_FORMATS if '*.png' in kind)
    def saved(name):
        with patch.object(qt.QFileDialog, 'getSaveFileName', lambda *a: (name, png)):
            return Path(qt.save_dialog(None, 'Save', 'chart.pdf')[0]).name
    assert [saved(v) for v in ('volcano_p0.05', 'a', 'a.svg')] == ['volcano_p0.05.png', 'a.png', 'a.svg']
    app.processEvents()


def test_a_violin_on_a_log_axis_shows_every_value_and_ends_at_the_axis():
    rng = np.random.default_rng(3)
    values = rng.lognormal(2.0, 1.4, 60)
    for orient in ('v', 'h'):
        fig, ax = vc.subplots(figsize = (4, 3), palette = 'poster')
        ax.violinplot({'a': values}, orient = orient)
        (ax.set_xscale if orient == 'h' else ax.set_yscale)('log')
        fig.layout()
        lo, hi = ax.get_xlim() if orient == 'h' else ax.get_ylim()
        assert lo < values.min() and hi > values.max()
        # A kernel's end at zero or below has no place there, so the violin is cut at the axis
        violin = next(op for op in fig.display_list() if op.get('mark'))
        along = [seg[2 - (orient == 'h')] for seg in violin['path'] if seg[0] in 'ml']
        start = ax.rect[0] if orient == 'h' else ax.rect[1]
        assert abs(min(along) - start) < 1e-6 and max(along) < start + ax.rect[2 if orient == 'h' else 3] + 1e-6


def test_bars_errors_and_shapes_take_dates_and_spans_of_time_and_come_back(tmp_path):
    import datetime
    pd = pytest.importorskip('pandas')
    start = pd.to_datetime(['2024-01-03', '2024-01-10'])
    day = (np.datetime64('2024-01-03') - np.datetime64('1970-01-01')) / np.timedelta64(1, 'D')
    for spans in (pd.to_timedelta([7, 20], unit = 'D'), np.array([7, 20], 'timedelta64[D]'),
                  [datetime.timedelta(days = 7), datetime.timedelta(days = 20)]):
        fig, ax = vc.subplots(figsize = (5, 3))
        ax.barh(['Digest', 'Enrich'], spans, left = start)
        assert ax.artists[0]['h'].tolist() == [7.0, 20.0] and ax.artists[0]['b'].tolist() == [day, day + 7]
        ax.errorbar(start, [0, 1], xerr = np.timedelta64(36, 'h'))
        assert (ax.artists[-1]['hi'] - ax.artists[-1]['lo']).tolist() == [3.0, 3.0]
        ax.rectangle(start[0], 0.2, datetime.timedelta(days = 2), 0.5)
        ax.axline((start[0], 0), xy2 = (start[1], 1))
        ax.axline((start[0], 0), slope = 0.5)
        fig.layout()
        assert ax.xlabels[0].endswith('\n2024')
        # The source and the script hold the spans with their unit
        path = tmp_path / 'schedule.pdf'
        fig.save(path)
        space = {}
        exec(fig.to_code(), space)
        assert vc.open(path).to_png(60) == space['fig'].to_png(60) == fig.to_png(60)
    fig, (ax, bx) = vc.subplots(1, 2, figsize = (8, 3))
    ax.bar(start, [1, 2], width = datetime.timedelta(days = 5))
    assert ax.artists[0]['w'].tolist() == [5.0, 5.0]
    bx.contour(pd.date_range('2024-01-01', periods = 8), np.arange(6.0), np.add.outer(np.arange(6.0), np.arange(8.0)))
    fig.layout()
    assert bx.xlabels[0].endswith('\n2024')


def test_bins_periods_and_dates_name_groups_and_keep_the_source(tmp_path):
    pd = pytest.importorskip('pandas')
    counts = pd.Series(pd.cut(np.arange(20.0), 4)).value_counts(sort = False)
    quarters = pd.period_range('2024Q1', periods = 4, freq = 'Q')
    for index, first in ((counts.index, '(-0.019, 4.75]'), (quarters, '2024Q1')):
        fig, ax = vc.subplots(figsize = (5, 3))
        ax.bar(index, counts.to_numpy())
        fig.save(tmp_path / 'bins.svg')
        assert ax.xlabels[0] == first
        space = {}
        exec(fig.to_code(), space)
        assert vc.open(tmp_path / 'bins.svg').to_png(60) == space['fig'].to_png(60) == fig.to_png(60)
    # Groups by date come in order of time and say it as a reader does, and an order can name them
    table = pd.DataFrame({'day': pd.to_datetime(['2024-03-01', '2024-01-01', None, '2024-03-01']),
                          'v': [1.0, 2.0, 3.0, 4.0]})
    for order, said in ((None, ['Jan 1, 2024', 'Mar 1, 2024']),
                        (list(pd.to_datetime(['2024-03-01', '2024-01-01'])), ['Mar 1, 2024', 'Jan 1, 2024'])):
        fig, ax = vc.subplots()
        ax.boxplot(table, x = 'day', y = 'v', order = order)
        fig.layout()
        assert ax.xlabels == said


def test_turned_tick_labels_clear_the_axis_and_stay_on_the_page():
    names = ['Complex biantennary', 'High mannose', 'Hybrid', 'Sialylated core 1']
    def corners(op, wide, tall):
        a, b, c, d, e, f = op['ctm']
        x, y = op['x'], op['y']
        return [(a * u + c * v + e, b * u + d * v + f) for u in (x, x + wide) for v in (y, y + tall)]
    for turn in (30, 45, -45, 90):
        fig, ax = vc.subplots(figsize = (3.5, 3), palette = 'poster')
        ax.bar(names, [3, 5, 2, 4])
        ax.set_xticks(names, names, rotation = turn)
        shapes = [op for op in fig._shapes() if op['kind'] == 'text' and str(op.get('name')).startswith('x label')]
        assert len(shapes) == 4
        size = fig.pal.tick_size
        for op in shapes:
            spots = corners(op, width(op['text'], size, fig.pal.tick_bold), 0.7 * size)
            assert max(y for _, y in spots) < ax.rect[1] - 2.0
            assert min(y for _, y in spots) > 0
        ink = np.flatnonzero((fig.to_rgba(144)[..., :3].min(-1) < 200).any(0)) / 2
        assert ink.min() > 1.0 and ink.max() < fig.width - 1.0


def test_long_titles_headings_and_corner_legends_break_at_their_words():
    title = 'A long title that says what the whole figure shows, in more words than a narrow page holds on one line'
    def ends(fig):
        found = []
        for op in fig._shapes():
            if op['kind'] == 'text':
                found.append((op['ctm'][4] + op['x'] + width(op['text'], op['size'], 'Bold' in op['font']), op))
        return found
    # On a page held to its size or to a medium's column, and past three times the size asked for
    for name in ('aura', 'ember'):
        for prepare in (lambda f: f.set_size(4, 4), lambda f: f.for_medium('nature-1'), lambda f: f):
            fig, ax = vc.subplots(figsize = (3, 3), palette = name)
            ax.plot([1, 2, 3], [1, 4, 2])
            fig.suptitle(title, title)
            fig = prepare(fig)
            assert max(right for right, _ in ends(fig)) < fig.width
            lines = [op['text'] for _, op in ends(fig) if op.get('name') == 'title']
            assert len(lines) > 1 and ' '.join(lines) == title
    # A panel's heading keeps to its panel, with its subtitle under it, and one that fits stays on one line
    def panel(said):
        fig, ax = vc.subplots(figsize = (3, 3), palette = 'aura')
        ax.plot([1, 2, 3], [1, 4, 2])
        fig.suptitle(said, 'Tumor vs. healthy tissue, 412 glycans')
        return fig
    fig = vc.compose([panel('Differential abundance of glycans in tumor tissue'), panel('Short')])
    first = [(right, op) for right, op in ends(fig) if op.get('name') == 'panel a']
    assert max(right for right, _ in first) < fig.axes[1]._room[0]
    assert len({round(op['ctm'][5] + op['y'], 3) for _, op in first}) > 2
    wide = vc.compose([panel('Short')], figsize = (8, 3))
    assert len({round(op['ctm'][5] + op['y'], 3) for _, op in ends(wide) if op.get('name') == 'panel a'}) == 1
    fig, ax = vc.subplots(figsize = (3.5, 3), palette = 'aura')
    ax.plot([1, 2, 3], [1, 4, 2], label = 'A series with a long name that would run past the plot it lies in')
    ax.legend('upper right')
    named = [right for right, op in ends(fig) if str(op.get('name')).startswith('legend')]
    assert len(named) > 1 and max(named) < ax.rect[0] + ax.rect[2]


def test_long_titles_leave_the_plot_its_room_on_a_page_held_to_its_size():
    title = 'Colorectal cancer glycomics across many tissue samples'
    long = title + ', by stage and by site, before and after treatment, with every sample that passed quality control'
    def held(name, size, *said):
        fig, ax = vc.subplots(figsize = size, palette = name)
        ax.bar(['a', 'b'], [1, 2])
        fig.suptitle(*said)
        fig.set_size(*size).layout()
        heads = [op for op in fig._shapes() if op.get('name') in ('title', 'subtitle')]
        # Lines keep to the page, and the plot starts under the last one
        assert max(op['ctm'][4] + op['x'] + width(op['text'], op['size'], 'Bold' in op['font'],
                                                  op.get('char_space', 0.0)) for op in heads) < fig.width
        assert min(op['ctm'][5] + op['y'] for op in heads) > ax.rect[1] + ax.rect[3]
        return fig, ax.rect[3] / fig.height, [op for op in heads if op['name'] == 'title']
    for name, pal in vc.palettes.items():
        for size in ((3, 2.6), (4, 3), (5, 3.5)):
            fig, share, lines = held(name, size, title)
            # The title shrinks no further than the axis names, and is all there
            assert share > 0.35 and pal.label_size <= lines[0]['size'] <= pal.title_size
            assert ' '.join(op['text'] for op in lines) == title
            for said in ((long * 2, ), ('Glycans', long * 2), (long, long)):
                assert held(name, size, *said)[1] > 0.2
        # A title that fits is set as ever
        assert [op['size'] for op in held(name, (4, 3), 'Glycans')[2]] == [pal.title_size]
    # What is left out ends in an ellipsis on the page alone: the figure keeps its whole title
    fig, _, lines = held('aura', (3, 2.6), long * 2)
    assert lines[-1]['text'].endswith('…') and fig._title == long * 2 and long in fig.alt_text
    # A page that can grow makes the room instead
    fig, ax = vc.subplots(figsize = (3, 2.6), palette = 'aura')
    ax.bar(['a', 'b'], [1, 2])
    fig.suptitle(title).layout()
    assert {op['size'] for op in fig._shapes() if op.get('name') == 'title'} == {fig.pal.title_size}


def test_mistakes_that_drew_something_else_raise_where_they_are_made():
    pd = pytest.importorskip('pandas')
    _, ax = vc.subplots()
    for draw, said in ((lambda: ax.hist([[1, 2, 3], [2, 3, 4]]), 'one sample'),
                       (lambda: ax.hist([[1, 2, 3], [2, 3]]), 'one sample'),
                       (lambda: ax.boxplot({'a': [1, 2]}, order = ['a', 'zz']), 'order names zz'),
                       (lambda: ax.set_xticks(fmt = '%.2f'), 'format string'),
                       (lambda: ax.set_yticks([1, 2], fmt = '.2f'), 'format string'),
                       (lambda: ax.plot([1, 2], [1, 2], color = '#ff000080'), 'as alpha'),
                       (lambda: ax.plot([1, 2], [1, 2], color = (1, 0, 0, 0.5)), 'as alpha')):
        with pytest.raises(ValueError, match = said):
            draw()
    ax.hist(np.arange(4.0)[:, None])
    ax.plot([1, 2], [1, 2], color = '#FF0000FF')
    ax.plot([1, 2], [1, 2], color = (1, 0, 0, 1.0))
    # viscose's own name for an argument, only where the method takes it
    with pytest.raises(TypeError, match = 'viscose calls it lw'):
        ax.plot([1, 2], [1, 2], linewidth = 2)
    with pytest.raises(TypeError) as err:
        ax.bar([1], [1], linewidth = 2)
    assert 'viscose calls it' not in str(err.value)
    # A pandas Series takes a list of colors bar by bar
    drawn = pd.Series([1, 2, 3], index = list('abc')).plot.bar(color = ['a1', 'b1', 'a3'], backend = 'viscose')
    assert drawn.artists[0]['rgb'] == [drawn.pal.color(c) for c in ('a1', 'b1', 'a3')]


def test_points_sized_by_nothing_known_and_a_greek_title_save_in_every_format(tmp_path):
    for size in ([], [np.nan, np.nan], [np.inf, 1.0]):
        fig, ax = vc.subplots(figsize = (4, 3))
        ax.scatter(np.arange(len(size)), np.arange(len(size)), size = size, size_label = 'n',
                   hue = list('ab')[:len(size)], hue_label = 'group')
        fig.to_png(50)
        said = [e[0] for e in ax.legend_items if e[2] == 'header']
        assert said == (['group', 'n'] if np.isfinite(size).any() else ['group'] if len(size) else [])
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.plot([1, 2], [1, 2])
    fig.suptitle('α2-3 sialylation')
    fig.save(tmp_path / 'greek.eps')
    assert b'%%Title: (?2-3 sialylation)' in (tmp_path / 'greek.eps').read_bytes()


def test_slabs_look_alike_in_every_format_and_never_mislead():
    rng = np.random.default_rng(0)
    pal = vc.get_palette('relief')
    dark = marks.slab(pal, pal.color('b1'))
    # Past a batch of stamps too, a cloud's points lie over all its slabs, as one path's do
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'relief')
    ax.scatter(rng.normal(size = 600), rng.normal(size = 600), color = 'b1')
    shown = (np.abs(fig.to_rgba(150)[..., :3] / 255.0 - dark).max(-1) < 0.05).sum()
    with patch.object(marks, 'STAMP_MIN', 10 ** 9):
        assert abs(shown / (np.abs(fig.to_rgba(150)[..., :3] / 255.0 - dark).max(-1) < 0.05).sum() - 1) < 0.1
    # The disc that lights up under the pointer lies over the point, not over its slab
    fig, ax = vc.subplots(palette = 'relief')
    ax.scatter([1, 2], [1, 2], s = 120, color = 'b1', names = ['p', 'q'])
    fig.layout()
    disc = next(op for op in fig._canvas(hover = True).ops if op.get('hit'))
    xs = [v for seg in disc['path'] if seg[0] in 'mlc' for v in seg[1::2]]
    assert abs((min(xs) + max(xs)) / 2 - float(ax.page(1, 1)[0])) < 0.01
    # A translucent mark has none, as it would show through and darken its color
    def slabbed(draw):
        fig, ax = vc.subplots(palette = 'relief')
        draw(ax)
        ax.set_ylim(-1, 3)
        fig.layout()
        found = [op for op in fig.display_list() if op.get('mark') and op['kind'] == 'path']
        return ax, [[v for seg in op['path'] if seg[0] in 'mlc' for v in seg[2::2]] for op in found]
    for draw in (lambda ax, a: ax.bar([0], [1], alpha = a), lambda ax, a: ax.plot([0, 1], [0, 1], alpha = a),
                 lambda ax, a: ax.scatter([0], [1], alpha = a),
                 lambda ax, a: ax.violinplot([[0, 1, 2]], inner = None, alpha = a)):
        assert [len(slabbed(lambda ax: draw(ax, a))[1]) for a in (1.0, 0.5)] == [2, 1]
    # It never reaches past the axis a stack or a stem stands on, and a stem of zero has none
    ax, found = slabbed(lambda ax: ax.stacked_bar(['a'], [[1.0, 2.0]]))
    assert min(found[0]) == float(ax.page(0, 0)[1])
    ax, found = slabbed(lambda ax: ax.stem([1, 2], [0, 0.001]))
    assert min(min(ys) for ys in found) >= float(ax.page(0, 0)[1])
    # A slender violin's stays within its reach
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'relief')
    ax.violinplot([rng.normal(size = 100), 12 * rng.normal(size = 100)], inner = None)
    slab, violin = [[v for seg in op['path'] if seg[0] in 'mlc' for v in seg[1::2]]
                    for op in fig.display_list() if op.get('mark')][2:]
    assert 0 < min(slab) - min(violin) <= 0.3 * (max(violin) - min(violin)) + 1e-6
    # Darker than its mark on any page, by enough to be seen under every shade, receded or not, and on a dark page
    # still lighter than the page
    for page in (pal, pal.dark(), pal.dark('#2B2B2B')):
        for c in [h + str(i) for h in 'ab' for i in range(4)] + ['ink']:
            for rgb in (page.color(c), page.recede(c)):
                mark, under = _oklch(rgb)[0], _oklch(page.color(marks.slab(page, rgb)))[0]
                assert under < 0.93 * mark and (not page.is_dark or under > _oklch(page.color('paper'))[0] + 0.08)


def test_a_stack_across_the_page_or_below_zero_keeps_its_gaps_between_its_pieces():
    def pieces(draw):
        fig, ax = vc.subplots(palette = 'poster')
        draw(ax)
        fig.layout()
        ops = [op for op in fig.display_list() if op.get('mark')]
        return [[(min(v), max(v)) for v in ([u for seg in op['path'] if seg[0] in 'ml' for u in seg[k::2]]
                                            for k in (1, 2))] for op in ops]
    def across(ax):
        ax.barh(['a'], [2.0], stacked = True)
        ax.barh(['a'], [1.0], left = [2.0], stacked = True)
    gap = max(vc.get_palette('poster').heat_gap, 0.8)
    (x0, y0), (x1, y1) = pieces(across)
    assert abs(x1[0] - x0[1] - gap) < 1e-6 and y0 == y1
    (_, y0), (_, y1) = pieces(lambda ax: ax.stacked_bar(['a'], [[-1.0, -2.0]]))
    assert abs(y0[0] - y1[1] - gap) < 1e-6


def test_a_figure_draws_the_same_whatever_was_receded_before_it():
    # A palette of its own each time, as the first highlight fills its table of receded colors
    rng = np.random.default_rng(0)
    for _ in range(6):
        fig, ax = vc.subplots(figsize = (4, 3), palette = dataclasses.replace(vc.palettes['lumen'].dark()))
        ax.violinplot({k: {'h1': rng.normal(size = 9), 'h2': rng.normal(size = 9)} for k in 'ab'})
        ax.hist(rng.normal(size = 30), label = 'hh')
        ax.highlight(['h1'])
        assert fig.to_png(40) == fig.to_png(40)
    shades = [h + str(i) for h in 'ab' for i in range(4)] + ['ink']
    for name in NAMES:
        ahead, behind = (dataclasses.replace(vc.palettes[name].dark()) for _ in range(2))
        one = {c: ahead.recede(c) for c in shades}
        assert one == {c: behind.recede(c) for c in reversed(shades)}
        assert len(set(one.values())) == len({ahead.color(c) for c in shades})


def test_a_reopened_dark_figure_knows_its_light_palette(tmp_path):
    for name in NAMES:
        fig, ax = vc.subplots(figsize = (3, 2), palette = name + '-dark')
        ax.bar(['a'], [1])
        fig.save(tmp_path / 'dark.svg')
        back = vc.open(tmp_path / 'dark.svg')
        assert back.to_pdf() == fig.to_pdf() and 'prefers-color-scheme' in back.to_svg(themes = True)
        assert repr(name + '-dark') in fig.to_code() and 'vc.Palette(' not in fig.to_code()
        # A file that spells the palette out, as earlier versions wrote it, finds the light one too
        with patch.object(sys.modules['viscose.figure'], 'SHIPPED', {}):
            fig.save(tmp_path / 'older.svg')
        assert 'prefers-color-scheme' in vc.open(tmp_path / 'older.svg').to_svg(themes = True)


def test_edits_of_a_composed_clustermap_reach_its_script(tmp_path):
    tree, _ = vc.clustermap(np.random.default_rng(0).normal(size = (5, 4)), xticklabels = list('abcd'),
                            yticklabels = list('vwxyz'))
    bars, ax = vc.subplots()
    ax.bar(['x'], [1])
    page = vc.compose([[bars, tree]])
    for fig in (page, page.for_medium('nature-2'), vc.compose([[page, bars]])):
        heat = next(e for e in fig.elements() if e.kind == 'marks' and fig._calls[e.call][1] == 'heatmap')
        area = next(e for e in fig.elements() if e.kind == 'axes' and e.axes == heat.axes)
        key = next(e for e in fig.elements() if e.kind == 'colorbar')
        for e, change, said in ((key, dict(text = 'z score'), "'z score'"), (heat, dict(highlight = ['a']), "['a']"),
                                (area, dict(highlight = ['v']), "['v']")):
            edited, space = fig.edit(e, **change), {}
            assert said in edited.to_code() and said not in fig.to_code()
            exec(edited.to_code(), space)
            edited.save(tmp_path / 'edited.pdf')
            assert space['fig'].to_pdf() == vc.open(tmp_path / 'edited.pdf').to_pdf() == edited.to_pdf()


def test_a_series_renamed_keeps_its_highlight_and_its_labels_place():
    fig, ax = vc.subplots()
    ax.plot([1, 2], [1, 2], label = 'one')
    ax.plot([1, 2], [2, 3], label = 'two')
    ax.legend(nudge = {'one': (5, 5)})
    ax.highlight(['one'])
    entry = next(e for e in fig.elements() if e.key == 'one')
    marks_of = next(e for e in fig.elements() if e.kind == 'marks' and fig.properties(e)['label'] == 'one')
    for e, change in ((entry, dict(text = 'uno')), (marks_of, dict(label = 'uno'))):
        ax = fig.edit(e, **change).axes[0]
        assert ax._focus == {'uno'} and ax._nudge == {'uno': (5.0, 5.0)}
    # Without its name nothing is left to highlight, rather than everything receding
    assert fig.edit(marks_of, label = None).axes[0]._focus is None
    # A name that another series has too stays in the highlight
    fig, ax = vc.subplots()
    for y in (1, 2):
        ax.plot([1, 2], [y, y + 1], label = 'one')
    ax.highlight(['one'])
    first = next(e for e in fig.elements() if e.kind == 'marks')
    assert fig.edit(first, label = 'uno').axes[0]._focus == {'one'}
    fig, ax = vc.subplots()
    ax.bar(['x', 'y'], [1, 2], label = 'n', highlight = ['n'])
    assert fig.edit(next(e for e in fig.elements() if e.kind == 'marks'), label = 'count').axes[0].artists[0][
        'focus'] == {'count'}


def test_editing_on_two_threads_leaves_the_figure_alone():
    from threading import Thread
    fig, ax = vc.subplots()
    ax.plot(range(9), range(9))
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    found, was, wrong = {e.kind: e for e in fig.elements()}, [c[1:] for c in fig._calls], []
    interval = sys.getswitchinterval()
    def edit(kind):
        for i in range(60):
            ax = fig.edit(found[kind], text = f'{kind}{i}').axes[0]
            if {'xname': ax.xlabel, 'yname': ax.ylabel}[kind] != f'{kind}{i}':
                wrong.append((kind, i))
    sys.setswitchinterval(1e-6)
    try:
        threads = [Thread(target = edit, args = (kind, )) for kind in ('xname', 'yname')]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(interval)
    assert [c[1:] for c in fig._calls] == was and not wrong


def test_another_palette_keeps_a_mediums_type_and_width(tmp_path):
    fig, ax = vc.subplots()
    ax.plot([1, 2], [1, 2])
    fig = fig.for_medium('nature-1')
    fig.save(tmp_path / 'column.pdf')
    for name in ('couture', 'poster', 'ember'):
        for other in (fig.in_palette(name), vc.open(tmp_path / 'column.pdf', palette = name)):
            assert abs(other._zoom * other.pal.tick_size - vc.media['nature-1'].type) < 1e-9
            other.layout()
            assert abs(other.width * other._zoom / 72 * 25.4 - 89) < 1e-6
            space = {}
            exec(other.to_code(), space)
            assert space['fig'].to_pdf() == other.to_pdf()
    # A page of another width stays that wide, in another palette and in its script, and a height above the medium's
    # stays too
    small = vc.open(tmp_path / 'column.pdf', palette = 'couture', size = (70, 180), unit = 'mm')
    space = {}
    exec(small.to_code(), space)
    small.save(tmp_path / 'small.pdf')
    for other in (small, small.in_palette('poster'), space['fig'], vc.open(tmp_path / 'small.pdf')):
        other.layout()
        assert np.allclose(np.array([other.width, other.height]) * other._zoom / 72 * 25.4, (70, 180))
    assert space['fig'].to_pdf() == small.to_pdf()


def test_an_animated_image_keeps_to_its_axes(tmp_path):
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.heatmap(np.random.default_rng(0).normal(size = (60, 60)))
    ax.set_xlim(20, 30)
    ax.set_ylim(20, 30)
    vc.animate([fig, fig.in_palette('ember')], tmp_path / 'heat.svg')
    svg = (tmp_path / 'heat.svg').read_text(encoding = 'utf-8')
    # The heatmap reaches past its axes on every side, so its image is cut there, unlike the shadow's, a page wide
    found = re.findall(r'(?:<g clip-path="url\(#(\w+)\)">)?<image[^>]*? transform="matrix\(([\d.]+) ', svg)
    cuts = [cut for cut, across in found if float(across) > fig.width]
    assert len(cuts) == 2 and all(cut and f'<clipPath id="{cut}">' in svg for cut in cuts)


def test_the_editor_takes_a_color_per_point(qt):
    app = qt.QApplication.instance() or qt.QApplication([])
    pd = pytest.importorskip('pandas')
    for colors in (np.array(['a0', 'b1']), pd.Series(['a0', 'b1']), np.array([[1.0, 0, 0], [0, 1.0, 0]])):
        fig, ax = vc.subplots()
        ax.scatter([1, 2], [1, 2], color = colors)
        editor = qt.FigureEditor(fig)
        editor.select(next(e for e in fig.elements() if e.kind == 'marks'))
        editor.change('color', 'b1')
        assert editor.figure.axes[0].artists[0]['rgb'] == fig.pal.color('b1')
        editor.deleteLater()
    app.processEvents()


def test_every_layout_of_a_responsive_svg_names_its_own_description():
    fig, ax = vc.subplots()
    ax.scatter([1, 2], [1, 2])
    svg = fig.to_svg(responsive = ['phone'])
    ids, said = set(re.findall(r'\bid="([^"]+)"', svg)), re.findall(r'aria-labelledby="([^"]+)"', svg)
    assert len(said) == 2 and said[0] != said[1] and all(v in ids for names in said for v in names.split())


def test_odd_spaces_and_decimals_draw_and_save_as_plain_ones(tmp_path):
    from decimal import Decimal
    names = ['a', '\u2009', '10\u202f000', 'x\ty', 'z\u200bz\ufeff', 'S\u00adG']
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig, ax = vc.subplots(figsize = (6, 3))
        ax.bar(names, range(1, 7))
        said = [op['text'] for op in fig.display_list() if op['kind'] == 'text'][:6]
        ttf = pdfmetrics.fonts[fig.display_list()[-1].get('font') or 'CenturyGothic'].ttf
        assert all(ttf.gid(ch) for s in said for ch in s) and said[4:] == ['zz', 'SG'] and said[3] == 'x y'
        assert '<svg' in fig.to_svg(interactive = True) and '<svg' in fig.to_svg(themes = True)
        fig, ax = vc.subplots()
        ax.plot([1, 2], [Decimal('1.5'), 2])
        ax.bar([1, 2], np.array([Decimal(1), None], dtype = object))
        fig.save(tmp_path / 'exact.pdf')
        space = {}
        exec(fig.to_code(), space)
        assert vc.open(tmp_path / 'exact.pdf').to_pdf() == space['fig'].to_pdf() == fig.to_pdf()


def test_a_page_of_many_colors_prints_its_paper_exactly():
    from viscose.palettes import IMAGE_GRID, press
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'lumen-dark')
    ax.scatter(*np.random.default_rng(0).normal(size = (2, 400)))
    ax.plot([0, 1], [0, 1])
    page = fig.to_rgba(100)[..., :3]
    assert len(np.unique(page.reshape(-1, 3), axis = 0)) > IMAGE_GRID ** 3 // 4
    Image = pytest.importorskip('PIL.Image')
    sheet = np.asarray(Image.open(BytesIO(fig.to_tiff(100, press = True))))
    ink = press(True).separate([fig.pal.color('paper')])[0]
    assert (sheet[0, 0] == (ink * 255 + 0.5).astype(int)).all()


def replicates(n = 6):
    """Three groups of values, whose samples run in the same order."""
    rng = np.random.default_rng(1)
    return {k: rng.normal(m, 1, n) for k, m in (('a', 3), ('b', 5), ('c', 4))}


def drawn(ax, kind):
    return [a for a in ax.artists if a['kind'] == kind]


def two_tissues():
    """Eight samples of three motifs in two tissues, in long form."""
    rng = np.random.default_rng(3)
    motif, tissue, sample = (v.ravel() for v in np.meshgrid(['x', 'y', 'z'], ['Control', 'Tumor'], np.arange(8)))
    return pytest.importorskip('pandas').DataFrame({'motif': motif, 'tissue': tissue, 'v': rng.normal(4, 1, 48),
                                                    'sample': [f'S{k}' for k in sample]})


def test_intervals_of_means_and_medians_match_scipy():
    stats = pytest.importorskip('scipy.stats')
    rng = np.random.default_rng(0)
    for n in (2, 3, 4, 7, 30, 101, 1500):
        v = rng.lognormal(size = n)
        for level in (80, 95, 99.9):
            ax = vc.subplots()[1].barplot({'a': v}, errorbar = ('ci', level))
            a, sem = drawn(ax, 'interval')[0], stats.sem(v)
            ends = stats.t.interval(level / 100, n - 1, v.mean(), sem)
            assert np.allclose((a['lo'][0], a['hi'][0]), ends, rtol = 1e-6)
            ax = vc.subplots()[1].pointplot({'a': v}, estimator = 'median', errorbar = ('ci', level))
            a = drawn(ax, 'interval')[0]
            ends = stats.quantile_test(v, p = 0.5).confidence_interval(level / 100)
            assert np.allclose((a['lo'][0], a['hi'][0]), (ends.low, ends.high), equal_nan = True)
    for kind, reach in (('sd', np.std(v, ddof = 1)), ('sem', stats.sem(v)), ('se', stats.sem(v))):
        a = drawn(vc.subplots()[1].barplot({'a': v}, errorbar = kind), 'interval')[0]
        assert np.allclose((a['est'][0], a['lo'][0], a['hi'][0]), (v.mean(), v.mean() - reach, v.mean() + reach))
    a = drawn(vc.subplots()[1].barplot({'a': v}, estimator = 'median', errorbar = 'iqr'), 'interval')[0]
    assert np.allclose((a['est'][0], a['lo'][0], a['hi'][0]), np.percentile(v, (50, 25, 75)))


def test_too_few_values_for_an_interval_go_without_one():
    odd = {'none': [], 'one': [3.0], 'gaps': [np.nan, 4.0, 5.0, None], 'same': [2.0] * 5}
    fig, ax = vc.subplots()
    ax.barplot(odd, number = True)
    a = drawn(ax, 'interval')[0]
    assert np.isnan(a['est'][0]) and np.isnan(a['lo'][:2]).all() and a['n'] == [0, 1, 2, 5]
    assert a['est'][1:].tolist() == [3.0, 4.5, 2.0] and a['lo'][3] == a['hi'][3] == 2.0
    assert not re.search(r'[" ,(]nan', fig.to_svg()) and len(ax._number_spots(drawn(ax, 'numbers')[0])) == 3
    for empty in ({}, {'a': [], 'b': []}):
        for plot in ('barplot', 'pointplot'):
            fig, ax = vc.subplots()
            getattr(ax, plot)(empty, number = True)
            assert '<svg' in fig.to_svg(interactive = True)
    fig, ax = vc.subplots()
    ax.lineplot(x = [], y = [])
    assert '<svg' in fig.to_svg()


@pytest.mark.parametrize('name', NAMES)
def test_estimates_draw_in_every_format_and_come_back_from_a_file(name, tmp_path):
    long, days = two_tissues(), np.repeat(np.arange(5.0), 4)
    def draw(palette):
        fig, ((a, b), (c, d)) = vc.subplots(2, 2, figsize = (9, 7), palette = palette)
        a.barplot(long, x = 'motif', y = 'v', hue = 'tissue', names = 'sample', paired = True, number = True)
        a.bracket(('x', 'Control'), ('x', 'Tumor'), 0.02)
        b.pointplot(replicates(), estimator = 'median', errorbar = 'iqr', number = '{:.1f}', orient = 'h')
        c.lineplot({'k': np.outer(np.arange(1, 6), [1, 1.2, 0.7]), 'w': np.ones((5, 2))}, x = np.arange(5) * 2.0,
                   paired = True)
        d.lineplot(x = days, y = days + np.tile([0.0, 1, 2, 4], 5), band = False, marker = True, errorbar = 'sem')
        return fig
    fig = draw(name)
    svg = fig.to_svg()
    assert svg == fig.to_svg() and fig.save(tmp_path / 'a.png', dpi = 50).stat().st_size > 1000
    fig.save(tmp_path / 'a.pptx'), fig.save(tmp_path / 'a.eps')
    assert vc.open(fig.save(tmp_path / 'a.pdf')).to_svg() == svg
    space = {}
    exec(fig.to_code(), space)
    assert space['fig'].to_svg() == svg
    other = NAMES[(NAMES.index(name) + 1) % len(NAMES)]
    assert fig.in_palette(other).to_svg() == draw(other).to_svg()
    assert np.isfinite(np.concatenate([ax.boxes() for ax in fig.axes])).all()


def test_bars_under_points_take_the_paler_shade_as_boxes_do():
    fig, ax = vc.subplots()
    ax.barplot(replicates())
    ax.boxplot(replicates())
    bars, (dots, box) = drawn(ax, 'bars')[0], drawn(ax, 'box')
    assert [bars['rgb'], dots['rgb']] == [list(v) for v in zip(*(ax._paired(rgb) for rgb in box['rgb']))]
    plain = vc.subplots()[1].barplot(replicates(), points = False)
    assert drawn(plain, 'bars')[0]['rgb'] == box['rgb'] and not drawn(plain, 'box')


def test_paired_joins_samples_by_name_index_or_place():
    pd = pytest.importorskip('pandas')
    pairs = lambda ax: {(i, j): list(zip(p.tolist(), q.tolist())) for i, j, p, q in drawn(ax, 'box')[0]['pairs']}
    for plot in ('boxplot', 'stripplot', 'barplot', 'pointplot'):
        by_place = getattr(vc.subplots()[1], plot)({'a': [1, 2, 3], 'b': [4, np.nan, 6]}, paired = True)
        assert pairs(by_place) == {(0, 1): [(0, 0), (2, 1)]}
        by_index = getattr(vc.subplots()[1], plot)({'a': pd.Series([1, 2], ['p', 'q']),
                                                    'b': pd.Series([5, 6, 7], ['q', 'r', 'p'])}, paired = True)
        assert sorted(pairs(by_index)[0, 1]) == [(0, 2), (1, 0)]
    long = two_tissues()
    within = vc.subplots()[1].barplot(long, x = 'motif', y = 'v', hue = 'tissue', names = 'sample', paired = True)
    assert sorted(pairs(within)) == [(0, 1), (2, 3), (4, 5)]
    apart = long.assign(sample = long['tissue'] + long['sample'])
    across = vc.subplots()[1].barplot(apart, x = 'motif', y = 'v', hue = 'tissue', names = 'sample', paired = True)
    assert sorted(pairs(across)) == [(0, 2), (1, 3), (2, 4), (3, 5)]


def test_numbers_stand_on_all_their_group_draws_and_brackets_clear_them():
    long = two_tissues()
    for plot in ('barplot', 'pointplot'):
        fig, ax = vc.subplots(figsize = (7, 4))
        getattr(ax, plot)(long, x = 'motif', y = 'v', hue = 'tissue', number = True)
        for m in 'xyz':
            ax.bracket((m, 'Control'), (m, 'Tumor'), 0.01)
        fig.layout()
        values, ends = drawn(ax, 'box')[0]['values'], drawn(ax, 'interval')[0]['hi']
        spots, plan = ax._number_spots(drawn(ax, 'numbers')[0]), ax._bracket_plan(1.0, ax._bracket_floors(), True)
        assert len(spots) == 6
        for i, _, _, y, size, _ in spots:
            line, top = plan[id(drawn(ax, 'bracket')[i // 2])][2:]
            assert float(ax._ty(max(values[i].max(), ends[i]))) < y < y + CAP_HEIGHT * size < line
            assert top <= ax.rect[1] + ax.rect[3]


def test_numbers_beside_bars_across_the_page_stay_within_the_plot():
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.barplot(replicates(), orient = 'h', number = '{:.4f} units')
    fig.layout()
    a, right = drawn(ax, 'numbers')[0], ax.rect[0] + ax.rect[2]
    ends = [x + width(s, size, fig.pal.text_bold) for _, s, x, _, size, _ in ax._number_spots(a)]
    assert max(ends) <= right and ax._lift['x'] > 1.0 and ax._lift['y'] == 1.0


def test_numbers_take_three_digits_a_format_or_a_function():
    said = lambda v, **kw: [s.replace('\u2212', '-') for s in
                            drawn(vc.subplots()[1].barplot(v, errorbar = None, **kw), 'numbers')[0]['s']]
    assert said({'a': [12.34], 'b': [3.0]}, number = True) == ['12.3', '3.0']
    assert said({'a': [0.1234]}, number = True) == ['0.123'] and said({'a': [1234.5]}, number = True) == ['1234']
    assert said({'a': [0.5]}, number = '{:.0%}') == ['50%']
    assert said({'a': [0.5]}, number = lambda v: f'{v:.1f} nM') == ['0.5 nM']
    assert not drawn(vc.subplots()[1].barplot({'a': [1.0]}), 'numbers')


def test_a_line_runs_through_the_estimates_of_its_x():
    y = np.random.default_rng(5).normal(3, 1, (6, 4))
    fig, ax = vc.subplots()
    ax.lineplot(y = y, x = np.arange(6) * 2.0)
    line, band, dots = drawn(ax, 'line')[0], drawn(ax, 'band')[0], drawn(ax, 'points')[0]
    assert np.allclose(line['y'], y.mean(1)) and line['x'].tolist() == [0, 2, 4, 6, 8, 10] and len(dots['x']) == 24
    long = vc.subplots()[1]
    long.lineplot(x = np.repeat(np.arange(6) * 2.0, 4)[::-1], y = y.ravel()[::-1])
    assert np.allclose(drawn(long, 'line')[0]['y'], line['y']) and np.allclose(drawn(long, 'band')[0]['y1'], band['y1'])
    ax = vc.subplots()[1]
    ax.lineplot(x = ['lo', 'lo', 'hi', 'hi'], y = [1, 2, 5, 6], order = ['lo', 'hi'], band = False)
    assert drawn(ax, 'line')[0]['y'].tolist() == [1.5, 5.5] and drawn(ax, 'interval') and not drawn(ax, 'band')
    fig, ax = vc.subplots()
    ax.lineplot({'k': y, 'w': y + 2}, paired = True)
    assert [item[0] for item in ax.legend_items] == ['k', 'w'] and len(drawn(ax, 'line')) == 2 * (4 + 1)


def test_log_axes_take_intervals_that_reach_below_zero():
    fig, axes = vc.subplots(1, 3)
    low = {'a': [0.1, 0.2, 3], 'b': [1, 2, 3], 'c': [-1, 0, 5]}
    axes[0].barplot(low, number = True).set_yscale('log')
    axes[1].pointplot(low, orient = 'h', number = True).set_xscale('log')
    axes[2].lineplot(y = np.exp(np.random.default_rng(0).normal(0, 2, (6, 4)))).set_yscale('log')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert not re.search(r'[" ,(]nan', fig.to_svg())
        assert np.isfinite(np.concatenate([ax.boxes() for ax in axes])).all()


def test_estimates_say_what_they_show_in_alt_text_hover_and_source(tmp_path):
    long = two_tissues()
    fig, ax = vc.subplots()
    ax.barplot(long, x = 'motif', y = 'v', hue = 'tissue', names = 'sample', paired = True, number = True)
    fig.layout()
    said = ax._describe()
    assert 'bar chart of the means of 6 groups, with 95% confidence intervals, every value as a point' in said
    assert "each sample's values joined" in said and 'box plot' not in said
    svg = fig.to_svg(interactive = True)
    mean = long[(long['motif'] == 'x') & (long['tissue'] == 'Control')]['v'].mean()
    assert f'mean {mean:.4g}' in svg and '95% CI' in svg and '"n 8"' in svg
    kept = vc.subplots()[0]
    kept.axes[0].barplot(long.assign(spare = 1), x = 'motif', y = 'v')
    assert 'spare' not in vc.open(kept.save(tmp_path / 'a.svg')).to_code()
    fig, ax = vc.subplots()
    ax.stripplot(replicates())
    fig.layout()
    assert ax._describe().startswith('The values of 3 groups as points')


def test_highlights_reach_the_groups_levels_and_samples_of_estimates():
    long = two_tissues()
    plain, lit = vc.subplots(), vc.subplots()
    for (fig, ax), keep in ((plain, None), (lit, 'S3')):
        ax.barplot(long, x = 'motif', y = 'v', hue = 'tissue', names = 'sample', paired = True, highlight = keep)
    assert plain[0].to_svg() != lit[0].to_svg()
    later = vc.subplots()
    later[1].barplot(long, x = 'motif', y = 'v', hue = 'tissue', names = 'sample', paired = True)
    later[1].highlight('S3')
    assert later[0].to_png(60) == lit[0].to_png(60)


def test_wrong_estimates_raise_at_the_call():
    pd, ax = pytest.importorskip('pandas'), vc.subplots()[1]
    long = pd.DataFrame({'c': ['x', 'x', 'y'], 'v': [1.0, 2, 3], 's': ['p', 'p', 'q']})
    for said, call in (("errorbar of a mean is 'sd'", lambda: ax.barplot({'a': [1, 2]}, errorbar = 'iqr')),
                       ('between 0 and 100', lambda: ax.barplot({'a': [1, 2]}, errorbar = ('ci', 100))),
                       ("'mean' or 'median'", lambda: ax.pointplot({'a': [1, 2]}, estimator = 'mode')),
                       ('hold 2 and 3', lambda: ax.barplot({'a': [1, 2], 'b': [1, 2, 3]}, paired = True)),
                       ('which names tells', lambda: ax.barplot(long, x = 'c', y = 'v', paired = True)),
                       ('p has several', lambda: ax.barplot(long, x = 'c', y = 'v', names = 's', paired = True)),
                       ('no sample in two', lambda: ax.boxplot(long[1:], x = 'c', y = 'v', names = 's', paired = True)),
                       ('points = False', lambda: ax.barplot({'a': [1]}, paired = True, points = False)),
                       ('format string', lambda: ax.barplot({'a': [1]}, number = '%.2f')),
                       ('a row per x', lambda: ax.lineplot(x = [1, 2], y = np.ones((3, 2)))),
                       ('takes x and y', lambda: ax.lineplot(x = [1, 2])),
                       ("no column 'w'", lambda: ax.lineplot(long, x = 'c', y = 'w'))):
        with pytest.raises(ValueError, match = re.escape(said)):
            call()
    with pytest.raises(TypeError, match = 'viscose calls it errorbar'):
        ax.barplot({'a': [1, 2]}, ci = 95)
    assert not ax.artists


def in_long_form(n = 60):
    """Values of two groups in three tissues, with gaps in none of them, as a table with one row per value."""
    rng = np.random.default_rng(5)
    return pytest.importorskip('pandas').DataFrame({
        'tissue': np.tile(['Liver', 'Colon', 'Brain'], n // 3), 'state': np.repeat(['Healthy', 'Tumor'], n // 2),
        'x': rng.normal(size = n), 'y': rng.normal(size = n), 'mass': rng.gamma(3, 2, n), 'left out': range(n)})


def test_plot_methods_take_columns_of_a_table():
    pd, t = pytest.importorskip('pandas'), in_long_form()
    by = t.state == 'Tumor'
    def same(draw, spelled, **kwargs):
        figs = []
        for f in (draw, spelled):
            fig, ax = vc.subplots()
            f(ax)
            figs.append([{k: v for k, v in a.items() if k != 'call'} for a in ax.artists])
        assert repr(figs[0]) == repr(figs[1])
    same(lambda ax: ax.scatter(t, x = 'x', y = 'y', s = 'mass'), lambda ax: ax.scatter(t.x, t.y, s = t.mass))
    same(lambda ax: ax.plot(t, x = 'x', y = 'y'), lambda ax: ax.plot(t.x, t.y))
    same(lambda ax: ax.plot('x', 'y', data = t), lambda ax: ax.plot(t.x, t.y))
    same(lambda ax: ax.step(t, x = 'left out', y = 'y'), lambda ax: ax.step(t['left out'], t.y))
    same(lambda ax: ax.hist(t, x = 'mass'), lambda ax: ax.hist(t.mass))
    same(lambda ax: ax.stem(t, x = 'left out', y = 'mass'), lambda ax: ax.stem(t['left out'], t.mass))
    same(lambda ax: ax.errorbar(t, x = 'x', y = 'y', yerr = 'mass'), lambda ax: ax.errorbar(t.x, t.y, t.mass))
    same(lambda ax: ax.fill_between(t, x = 'left out', y1 = 'x', y2 = 'y'),
         lambda ax: ax.fill_between(t['left out'], t.x, t.y))
    # A dict of columns is a table too, and a line per hue draws in the order of their first values
    same(lambda ax: ax.scatter({'x': [1, 2], 'y': [3, 4]}, x = 'x', y = 'y'), lambda ax: ax.scatter([1, 2], [3, 4]))
    ax = vc.subplots()[1].plot(t, x = 'left out', y = 'y', hue = 'state')
    assert np.array_equal(drawn(ax, 'line')[1]['y'], t.y[by])
    assert [e[0] for e in ax.legend_items] == ['Healthy', 'Tumor']
    wide = pd.DataFrame({'day': [0, 1, 2], 'N': [3, 4, 5.0], 'O': [1, 1, 2.0], 'word': list('abc')})
    ax = vc.subplots()[1].plot(wide, x = 'day')
    assert [e[0] for e in ax.legend_items] == ['N', 'O'] and drawn(ax, 'line')[0]['x'].tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match = "no column 'mas'"):
        vc.subplots()[1].scatter(t, x = 'x', y = 'mas')


def test_bars_take_summaries_by_category_and_hue():
    pd, t = pytest.importorskip('pandas'), in_long_form()
    s = t.groupby(['tissue', 'state'], as_index = False).mass.agg(['mean', 'sem', 'size'])
    ax = vc.subplots()[1].bar(s, x = 'tissue', y = 'mean', hue = 'state', yerr = 'sem', number = True,
                              order = ['Liver', 'Colon', 'Brain'])
    bars, whiskers = drawn(ax, 'bars')[0], drawn(ax, 'interval')[0]
    want = s.set_index(['tissue', 'state'])
    assert bars['groups'] == [(k, h) for k in ('Liver', 'Colon', 'Brain') for h in ('Healthy', 'Tumor')]
    assert np.allclose(bars['h'], [want['mean'][k] for k in bars['groups']])
    assert np.allclose(whiskers['hi'] - bars['h'], [want['sem'][k] for k in bars['groups']])
    assert (np.diff(bars['x']) > bars['w'][0]).all() and len(set(bars['rgb'])) == 2
    ax = vc.subplots()[1].barh(s, y = 'tissue', x = 'size', hue = 'state', stacked = True)
    assert np.allclose(drawn(ax, 'bars')[1]['b'], drawn(ax, 'bars')[0]['h']) and ax._yinv
    # A category whose level has no row leaves its place empty
    ax = vc.subplots()[1].bar(s.iloc[1:], x = 'tissue', y = 'mean', hue = 'state', order = ['Brain', 'Colon'])
    assert np.isnan(drawn(ax, 'bars')[0]['h']).sum() == 1
    for given in ({'a': 3, 'b': 5}, pd.Series({'a': 3, 'b': 5})):
        ax = vc.subplots()[1].bar(given, number = True)
        assert drawn(ax, 'bars')[0]['h'].tolist() == [3, 5] and drawn(ax, 'numbers')[0]['s'] == ['3', '5']
    for wrong, said in ((lambda ax: ax.bar(t, x = 'tissue', y = 'mass', hue = 'state'), 'barplot draws the mean'),
                        (lambda ax: ax.bar(s, x = 'tissue', y = 'mean', hue = 'state', stacked = True, yerr = 'sem'),
                         'side by side'),
                        (lambda ax: ax.bar([1, 2], [3, 4], yerr = [1, 2, 3]), 'one error for all'),
                        (lambda ax: ax.bar(), 'a position and a height'),
                        (lambda ax: ax.barh([1, 2], [3, 4, 5]), '2 bars and 3 widths')):
        fig, ax = vc.subplots()
        with pytest.raises(ValueError, match = said):
            wrong(ax)
        assert not ax.artists and not fig._calls


def test_numbers_in_stacks_stand_in_segments_that_hold_them():
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.stacked_bar(['a', 'b'], [[50, 40], [60, 0.5]], number = True)
    fig.layout()
    spots = [ax._number_spots(a) for a in drawn(ax, 'numbers')]
    assert [len(v) for v in spots] == [2, 1]
    for a, b in zip(drawn(ax, 'numbers'), drawn(ax, 'bars')):
        for i, _, _, y, size, _ in ax._number_spots(a):
            low, high = ax._ty(b['b'][i]), ax._ty(b['b'][i] + b['h'][i])
            assert low < y - 0.4 * size and y + 0.4 * size < high


def test_levels_of_a_histogram_add_up_to_that_of_all_values():
    t = in_long_form()
    whole = drawn(vc.subplots()[1].hist(t.mass, bins = 8), 'bars')[0]
    ax = vc.subplots()[1].hist(t, x = 'mass', hue = 'state', bins = 8)
    parts = drawn(ax, 'bars')
    assert np.allclose(sum(a['h'] for a in parts), whole['h']) and np.allclose(parts[1]['b'], parts[0]['h'])
    ax = vc.subplots()[1].hist(t, x = 'mass', hue = 'state', bins = 8, density = True)
    assert np.isclose(sum((a['h'] * a['w'] / 0.94).sum() for a in drawn(ax, 'bars')), 1.0)


def test_one_legend_stands_for_the_page():
    fig, axes = vc.subplots(1, 3, figsize = (10, 3))
    for ax, names in zip(axes, (('a', 'b'), ('b', 'c'), ())):
        for k in names:
            ax.plot([1, 2], [2, 3], label = k, color = {'a': 'a0', 'b': 'b1', 'c': 'a2'}[k])
        ax.legend()
    fig.legend()
    def names_at(fig):
        return {op['text']: (op['ctm'][4] + op['x'], op['ctm'][5] + op['y']) for op in fig._canvas().ops
                if op['kind'] == 'text' and op['text'] in 'abc'}
    texts = [op['text'] for op in fig._canvas().ops if op['kind'] == 'text']
    assert all(texts.count(k) == 1 for k in 'abc') and all(ax._merged for ax in axes[:2])
    left, _, width, _ = axes[2].rect
    assert min(x for x, _ in names_at(fig).values()) > left + width
    # Below all plots in another palette, in one row
    below = fig.in_palette('poster')
    below.legend('below')
    spots = names_at(below)
    assert len(spots) == 3 and len({round(y, 6) for _, y in spots.values()}) == 1 and spots['a'][0] < spots['c'][0]
    # A legend of its own again
    axes[2].legend('direct')
    fig.layout()
    assert not axes[2]._items() and not any(ax._merged for ax in fig.axes)
    with pytest.raises(ValueError, match = "'right', 'below', 'above', or to"):
        fig.legend('direct')
    with pytest.raises(ValueError, match = 'axes'):
        vc.Figure().legend()


@pytest.mark.parametrize('name', NAMES)
def test_small_multiples_share_axes_colors_and_a_legend(name, tmp_path):
    t = in_long_form(120)
    # A level that one panel lacks keeps its color in the others
    t = t[~((t.tissue == 'Liver') & (t.state == 'Healthy'))]
    fig, axes = vc.facet(t, 'scatter', col = 'tissue', x = 'x', y = 'y', hue = 'state', size = 'mass', palette = name,
                         col_order = ['Liver', 'Colon', 'Brain'])
    assert axes.shape == (3, ) and len({(ax.get_xlim(), ax.get_ylim()) for ax in axes}) == 1
    shade = {tuple(ax.pal.color(e[1])) if e[0] == 'Tumor' else None for ax in axes for e in ax.legend_items
             if e[1] is not None} - {None}
    assert len(shade) == 1 and [ax.title_text for ax in axes] == ['Liver', 'Colon', 'Brain']
    grid, axes = vc.facet(t, 'boxplot', col = 'tissue', row = 'state', x = 'tissue', y = 'y', palette = name)
    assert axes.shape == (2, 3) and axes[0, 0].title_text == 'Healthy, Colon'
    assert len(drawn(axes[1, 1], 'box')[0]['groups']) == 3
    wrapped, axes = vc.facet(t, lambda ax, part, **kw: ax.hist(part, **kw), col = 'tissue', wrap = 2, x = 'mass',
                             sharex = 'col', sharey = False, legend = 'below', hue = 'state', palette = name)
    assert [ax._cell for ax in axes] == [(0, 0), (0, 1), (1, 0)] and axes[0].get_ylim() != axes[1].get_ylim()
    for k, f in enumerate((fig, grid, wrapped)):
        for ext in ('png', 'pdf', 'svg', 'pptx'):
            f.save(tmp_path / f'f{k}.{ext}')
        assert vc.open(tmp_path / f'f{k}.svg').to_svg() == f.to_svg()
        spelled = {}
        exec(f.to_code(), spelled)
        assert spelled['fig'].to_svg() == f.to_svg()


def test_panel_titles_take_one_size_and_stay_off_their_neighbors(tmp_path):
    """Titles once shrank each on its own, and one too long for its column ran into the next."""
    names = ['Short', 'A title that is a good deal longer than its column is wide', 'Unbreakable' * 5, 'Last']
    fig, axes = vc.subplots(1, 4, figsize = (10, 3), palette = 'lumen', sharey = True)
    for ax, name in zip(axes, names):
        ax.plot([0, 1], [0, 1])
        ax.set_title(name)
    fig.layout()
    with vc.text.family(fig.pal.font, *fig._type_range()):
        assert len({ax._title_size() for ax in axes}) == 1
        for ax, beside in zip(axes, axes[1:]):
            assert ax.rect[0] + ax._title_extent()[0] <= beside.rect[0]
    assert axes[1].title_text.count('\n') and axes[1]._title_raw == names[1]
    first = fig.to_svg()
    assert fig.to_svg() == first
    fig.save(tmp_path / 'titles.svg')
    assert vc.open(tmp_path / 'titles.svg').to_svg() == first
    # A size of its own stays
    axes[0].set_title('Short', size = 13)
    fig.layout()
    assert axes[0]._title_size() == 13


@pytest.mark.parametrize('name', [*vc.palettes, 'aura-dark'])
def test_drawings_title_the_panels_of_a_facet(name, tmp_path):
    vc.register_glyphs('beads', _beads)
    kinds = ['a', 'b', 'c', 'd', 'e']
    table = {'x': np.tile(np.arange(4.0), 5), 'y': np.arange(20.0), 'kind': np.repeat(kinds, 4)}
    fig, axes = vc.facet(table, 'scatter', col = 'kind', x = 'x', y = 'y', glyphs = 'beads', palette = name)
    svg = fig.to_svg()
    with vc.text.family(fig.pal.font, *fig._type_range()):
        assert all(ax._title_glyph() is not None for ax in axes)
        # Root symbols of one row stand on one level, clear of the plots below
        assert len({(ax._cell[0], round(ax.rect[1] + ax.rect[3] + ax._title_drop(), 6)) for ax in axes}) == 2
        for ax in axes:
            assert ax._title_drop() >= -ax._title_glyph().extent(ax._title_size(), ax._cut)[1] - 1e-9
    fig.save(tmp_path / 'f.svg')
    assert vc.open(tmp_path / 'f.svg').to_svg() == svg and "glyph = 'beads'" in fig.to_code()
    # A title the maker draws nothing for stays text, and editing one draws its new text
    plain, ax = vc.subplots(palette = name)
    ax.plot([0, 1], [0, 1])
    ax.set_title('No beads here', glyph = 'beads')
    assert 'No beads here' in plain.to_svg()
    with pytest.raises(ValueError, match = 'Glyphs come from'):
        ax.set_title('a', glyph = 'pearls')


def test_lines_of_many_numbers_keep_their_colors_across_panels():
    rows = [(site, mouse, t, mouse + t) for site, mice in (('North', range(1, 10)), ('South', range(5, 14)))
            for mouse in mice for t in range(3)]
    table = dict(zip(('site', 'mouse', 't', 'y'), map(list, zip(*rows))))
    fig, axes = vc.facet(table, 'plot', col = 'site', x = 't', y = 'y', hue = 'mouse')
    north, south = ({name: rgb for name, rgb, *_ in ax.legend_items} for ax in np.ravel(axes))
    assert len(north) == 13 and north == south
    # While points take many numbers as one scale
    assert not vc.facet(table, 'scatter', col = 'site', x = 't', y = 'y', hue = 'mouse')[1][0].legend_items
    # Each panel's alt text reads the axis that they share
    assert fig.alt_text.count('y: y, from') == 1 and len(set(re.findall(r'y: (?:y, )?(from \S+ to [^.]+)\.',
                                                                       fig.alt_text))) == 1


def test_wrong_facets_raise():
    t = in_long_form()
    for kwargs, said in ((dict(kind = 'scatter'), 'splits a table'),
                         (dict(kind = 'scater', col = 'tissue'), 'by its name'),
                         (dict(kind = 'scatter', col = 'organ'), "no column 'organ'"),
                         (dict(kind = 'scatter', col = 'tissue', row = 'state', wrap = 2), 'without row'),
                         (dict(kind = 'hist', col = 'tissue', x = 'x', sharex = 'yes'), 'sharex has to be')):
        with pytest.raises(ValueError, match = said):
            vc.facet(t, **kwargs)


def test_files_keep_only_the_columns_a_call_names(tmp_path):
    t = in_long_form()
    fig, axes = vc.subplots(1, 3)
    axes[0].scatter(t, x = 'x', y = 'y', hue = 'state')
    axes[1].plot(t[['x', 'y', 'mass']], x = 'x')
    axes[2].errorbar(t, x = 'x', y = 'y', yerr = ['mass', 'mass'])
    fig.save(tmp_path / 'f.svg')
    back = vc.open(tmp_path / 'f.svg')
    kept = [list(kwargs.get('data', args and args[0]).columns) for _, name, args, kwargs in back._calls if name in (
        'scatter', 'plot', 'errorbar')]
    assert kept == [['x', 'y', 'state'], ['x', 'y', 'mass'], ['x', 'y', 'mass']] and back.to_svg() == fig.to_svg()


def test_regressions_match_scipy_and_numpy():
    stats = pytest.importorskip('scipy.stats')
    rng = np.random.default_rng(2)
    x = rng.uniform(1000, 1010, 40)
    y = 3 * x + rng.normal(0, 4, 40)
    for level in (95, 99):
        ax = vc.subplots()[1].regplot(x = x, y = y, errorbar = ('ci', level))
        line, band = drawn(ax, 'line')[0], drawn(ax, 'band')[0]
        fit = stats.linregress(x, y)
        assert np.allclose(line['y'], fit.intercept + fit.slope * line['x']) and line['x'][0] == x.min()
        spread = np.sqrt(np.sum((y - fit.intercept - fit.slope * x) ** 2) / 38)
        half = stats.t.ppf(0.5 + level / 200, 38) * spread * np.sqrt(1 / 40 + (line['x'] - x.mean()) ** 2 /
                                                                      np.sum((x - x.mean()) ** 2))
        assert np.allclose(band['y2'] - line['y'], half, rtol = 1e-6)
    ax = vc.subplots()[1].regplot(x = x, y = y, degree = 3, errorbar = None, points = False)
    line = drawn(ax, 'line')[0]
    assert np.allclose(line['y'], np.poly1d(np.polyfit(x - 1005, y, 3))(line['x'] - 1005))
    assert not drawn(ax, 'band') and not drawn(ax, 'points')
    # On logarithmic axes, a power law is a straight line on the page, with no band where nothing scatters
    fig, ax = vc.subplots()
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.regplot(x = [1, 10, 100, 1000, -5], y = [2, 200, 2e4, 2e6, 3])
    line = drawn(ax, 'line')[0]
    assert np.allclose(np.log10(line['y']), np.log10(2) + 2 * np.log10(line['x']))
    # Too few points for a line leave the points
    ax = vc.subplots()[1].regplot(x = [1, 1, np.nan], y = [2, 3, 4])
    assert not drawn(ax, 'line') and drawn(ax, 'points')
    ax = vc.subplots()[1].regplot(x = [1, 2], y = [2, 3])
    assert drawn(ax, 'line') and not drawn(ax, 'band')


def test_densities_match_scipy():
    stats = pytest.importorskip('scipy.stats')
    rng = np.random.default_rng(3)
    for n in (20, 700):
        v = rng.gamma(2, 2, n)
        a = drawn(vc.subplots()[1].kdeplot(v, bw_adjust = 0.8), 'density')[0]
        kernel = stats.gaussian_kde(v, lambda k: k.scotts_factor() * 0.8)
        assert np.allclose(a['y'], kernel(a['x']), rtol = 1e-6)
        assert abs(np.trapezoid(a['y'], a['x']) - 1.0) < 0.02
        w = 0.6 * v + rng.normal(0, 1, n)
        gx, gy, m = vc.axes._kde_map(v, w, 1.0, 2.0, ((None, None), (None, None)))
        exact = stats.gaussian_kde([v, w])(np.array(np.meshgrid(gx, gy)).reshape(2, -1)).reshape(m.shape)
        assert np.abs(m - exact).max() < 0.01 * exact.max()
    # Groups share an area of one by their sizes, or have one each
    two = {'a': rng.normal(size = 30), 'b': rng.normal(size = 90)}
    for common, share in ((True, 0.25), (False, 1.0)):
        a = drawn(vc.subplots()[1].kdeplot(two, common_norm = common, cut = 4), 'density')[0]
        assert abs(np.trapezoid(a['y'], a['x']) - share) < 0.01
    a = drawn(vc.subplots()[1].kdeplot(two['a'], clip = (-0.5, None)), 'density')[0]
    assert a['x'][0] == -0.5
    # Points that all lie on a line, or are few or equal, have no density to draw but stay
    for x, y in (([1, 2], [1, 2]), ([1, 1, 1, 1], [1, 2, 3, 4])):
        ax = vc.subplots()[1].kdeplot(x = x, y = y)
        assert not drawn(ax, 'field') and len(drawn(ax, 'points')[0]['x']) == len(x)
    assert drawn(vc.subplots()[1].kdeplot(x = np.arange(9), y = np.arange(9)), 'field')


def test_the_bands_of_a_density_hold_their_shares_of_the_points():
    rng = np.random.default_rng(4)
    x, y = rng.normal(size = (2, 4000))
    ax = vc.subplots()[1].kdeplot(x = x, y = y, levels = [0.1, 0.5, 0.9])
    bands = drawn(ax, 'field')[0]['bands']
    # Of a round normal cloud, the share within a radius r is 1 - exp(-r^2 / 2)
    for loops, left_out in zip(bands, (0.1, 0.5, 0.9)):
        xs, ys = max(loops, key = lambda loop: len(loop[0]))
        assert abs(np.median(np.hypot(xs, ys)) - np.sqrt(-2 * np.log(left_out))) < 0.15
    out = drawn(ax, 'points')[-1]
    assert abs(len(out['x']) / 4000 - 0.1) < 0.02
    ax = vc.subplots()[1].kdeplot(x = x, y = y, points = False)
    assert not drawn(ax, 'points') and len(drawn(ax, 'field')[0]['bands']) == 5


def test_cumulative_distributions_step_at_every_value():
    ax = vc.subplots()[1].ecdfplot([3, 1, 2, 2, np.nan])
    a = drawn(ax, 'line')[0]
    assert a['x'].tolist() == [1, 1, 2, 2, 3, 3] and a['y'].tolist() == [0, 0.25, 0.25, 0.75, 0.75, 1]
    a = drawn(vc.subplots()[1].ecdfplot(y = [1, 2], stat = 'count', complementary = True), 'line')[0]
    assert a['y'].tolist() == [1, 1, 2, 2] and a['x'].tolist() == [2, 1, 1, 0]
    ax = vc.subplots()[1].ecdfplot(in_long_form(), x = 'mass', hue = 'state', stat = 'percent')
    assert [a['y'][-1] for a in drawn(ax, 'line')] == [100, 100]


@pytest.mark.parametrize('name', NAMES)
def test_fits_and_densities_draw_in_every_format_and_come_back(name, tmp_path):
    t = in_long_form()
    def draw(palette):
        fig, axes = vc.subplots(2, 3, figsize = (12, 7), palette = palette)
        axes[0, 0].regplot(t, x = 'x', y = 'y', hue = 'state')
        axes[0, 1].kdeplot(t, x = 'mass', hue = 'state', rug = True)
        axes[0, 2].kdeplot(t, y = 'mass', fill = False, label = 'all')
        axes[1, 0].kdeplot(t, x = 'x', y = 'y', hue = 'state', highlight = 'Tumor')
        axes[1, 1].ecdfplot(t, x = 'mass', hue = 'state')
        axes[1, 2].hist(t, y = 'mass', hue = 'state')
        return fig
    fig = draw(name)
    svg = fig.to_svg()
    assert svg == draw(name).to_svg() and not re.search(r'[" ,(]nan', svg)
    for ext in ('png', 'pdf', 'svg', 'pptx', 'eps', 'tiff'):
        fig.save(tmp_path / f'f.{ext}')
    for ext in ('png', 'pdf', 'svg', 'pptx'):
        assert vc.open(tmp_path / f'f.{ext}').to_svg() == svg
    spelled = {}
    exec(fig.to_code(), spelled)
    assert spelled['fig'].to_svg() == svg and '<svg' in fig.to_svg(interactive = True)
    assert '<svg' in draw(vc.palettes[name].dark()).to_svg() and '<svg' in fig.in_palette('aura').to_svg()
    joint, axes = vc.jointplot(t, 'x', 'y', 'state', kind = 'kde', marginal = 'hist', palette = name)
    assert axes[0].get_xlim() == axes[1].get_xlim() and axes[0].get_ylim() == axes[2].get_ylim()
    exec(joint.to_code(), spelled)
    assert spelled['fig'].to_svg() == joint.to_svg()


def test_fits_and_densities_say_what_they_show():
    t = in_long_form()
    said = lambda draw: draw(vc.subplots()[1]).figure.layout()._told()
    assert 'points and 2 regression lines with 50, 80, and 95% confidence bands' in said(
        lambda ax: ax.regplot(t, x = 'x', y = 'y', hue = 'state'))
    assert 'a polynomial fit of degree 2.' in said(
        lambda ax: ax.regplot(t, x = 'x', y = 'y', degree = 2, errorbar = None))
    assert said(lambda ax: ax.kdeplot(t, x = 'x', hue = 'state')).startswith('2 density curves')
    assert said(lambda ax: ax.kdeplot(t.x, fill = False)).startswith('A density curve')
    assert said(lambda ax: ax.kdeplot(t, x = 'x', y = 'y')).startswith('A density map')
    assert said(lambda ax: ax.ecdfplot(t.x)).startswith('A cumulative distribution, the proportion of values up to')


def test_wrong_fits_and_densities_raise_at_the_call():
    t = in_long_form()
    for wrong, said in ((lambda ax: ax.regplot(t, x = 'x'), 'takes x and y'),
                        (lambda ax: ax.regplot(t, x = 'x', y = 'y', degree = 0), 'whole number'),
                        (lambda ax: ax.regplot(t, x = 'x', y = 'y', errorbar = 'sd'), "errorbar is 'ci'"),
                        (lambda ax: ax.kdeplot(t, x = 'x', bw_adjust = 0), 'bw_adjust'),
                        (lambda ax: ax.kdeplot(t.x, hue = t.state), 'long-form'),
                        (lambda ax: ax.kdeplot(t, x = 'x', y = 'y', thresh = 1), 'thresh'),
                        (lambda ax: ax.kdeplot(t, x = 'x', y = 'y', levels = [0.2, 1.4]), 'shares'),
                        (lambda ax: ax.ecdfplot(t.x, stat = 'density'), 'stat has to be'),
                        (lambda ax: ax.hist(x = [1], y = [2]), 'hist takes its values')):
        fig, ax = vc.subplots()
        with pytest.raises(ValueError, match = said):
            wrong(ax)
        assert not ax.artists and not fig._calls
    with pytest.raises(TypeError, match = 'degree'):
        vc.subplots()[1].regplot(t, x = 'x', y = 'y', order = 2)
    with pytest.raises(ValueError, match = 'kind has to be'):
        vc.jointplot(t, 'x', 'y', kind = 'hex')


TISSUES = {'Liver': range(0, 120), 'Colon': range(70, 190), 'Brain': [*range(100, 140), *range(300, 360)]}


def test_venn_regions_have_the_areas_of_their_counts():
    from viscose import layouts
    rng = np.random.default_rng(4)
    for n in (2, 2, 2, 3, 3):
        keys = [tuple(map(bool, k)) for k in np.ndindex(*[2] * n) if any(k)]
        counts = {k: int(v) if sum(k) == 1 else int(v) // 3 for k, v in zip(keys, rng.integers(20, 60, len(keys)))}
        circles, off = layouts.venn(counts)
        found, whole = layouts.regions(circles), sum(counts.values())
        # Against counting points of a fine grid
        x, y = np.meshgrid(np.linspace(-1.5, 1.5, 1500), np.linspace(-1.5, 1.5, 1500))
        held = [np.hypot(x - u, y - v) < r for u, v, r in circles]
        for k in keys:
            exact = layouts.area(circles, found[k])
            grid = np.logical_and.reduce([h == wanted for h, wanted in zip(held, k)]).mean() * 9
            assert exact == pytest.approx(grid, abs = 2e-3) and abs(exact - counts[k] / whole) <= off + 1e-6
            px, py, room = layouts.heart(circles, k)
            assert room > 0 and all((np.hypot(px - u, py - v) < r) == wanted for (u, v, r), wanted in zip(circles, k))
        assert off == 0 or n == 3 and off < 0.05
    # Where circles leave a region with members no place, all are of one size and hold every region
    circles, off = layouts.venn(dict(zip([k for k in np.ndindex(2, 2, 2) if any(k)], (49, 10, 32, 20, 140, 10, 71))))
    assert off is None and len({r for _, _, r in circles}) == 1 and len(layouts.regions(circles)) == 7
    # One set within another, two apart, and two the same
    for counts, wanted in (((180, 0, 20), 2), ((30, 60, 0), 2), ((0, 0, 50), 1)):
        counts = dict(zip([(True, False), (False, True), (True, True)], counts))
        circles, _ = layouts.venn(counts)
        found = layouts.regions(circles)
        assert len(found) == wanted
        assert all(layouts.area(circles, v) == pytest.approx(counts[k] / sum(counts.values())) for k, v in
                   found.items())


@pytest.mark.parametrize('name', list(vc.palettes))
def test_venn_diagrams_save_reopen_and_spell_out_in_every_palette(name, tmp_path):
    fig, axes = vc.subplots(1, 3, figsize = (12, 4), palette = name)
    axes[0].venn({'cis': {1, 2, 3, 4}, 'trans': {3, 4, 5}})
    axes[1].venn(TISSUES, highlight = 'Liver and Colon')
    axes[2].venn({('A', ): 105, ('B', ): 10, ('A', 'B'): 725}, colors = {'A': 'b1', 'B': 'a1'}, number = '{:.0f}×')
    svg = fig.to_svg()
    for ext in ('png', 'pdf', 'svg', 'pptx', 'eps'):
        fig.save(tmp_path / f'f.{ext}')
        if ext in ('png', 'pdf', 'svg'):
            assert vc.open(tmp_path / f'f.{ext}').to_svg() == svg
    spelled = {}
    exec(fig.to_code(), spelled)
    assert spelled['fig'].to_svg() == svg and not re.search(r'[" ,(]nan', svg)
    assert '<svg' in fig.to_svg(interactive = True) and '<svg' in fig.in_palette(vc.palettes[name].dark()).to_svg()


def test_venn_diagrams_name_every_set_and_write_every_count():
    fig, axes = vc.subplots(1, 4, figsize = (14, 3.5))
    axes[0].venn({'A': range(100), 'B': range(97, 160)})
    axes[1].venn(TISSUES)
    axes[2].venn(TISSUES, number = False)
    axes[3].venn({'A': range(5), 'B': range(3), 'C': []})
    fig.layout()
    with vc.text.family(fig.pal.font, *fig._type_range()):
        plans = [ax._venn_plan(ax.artists[0]) for ax in axes]
    says = [[v[0] for v in labels] for _, labels in plans]
    assert says[0][:4] == ['A', '100', 'B', '63'] and sorted(says[0][4:]) == ['3', '60', '97']
    assert len(says[1]) == 13 and says[2] == ['Liver', '120', 'Colon', '120', 'Brain', '100']
    # The circles lie within their axes, and those that cannot be to scale are of one size
    for ax, (circles, _) in zip(axes, plans):
        x0, y0, w, h = ax.rect
        assert all(x - r > x0 - 1 and x + r < x0 + w + 1 and y - r > y0 - 1 and y + r < y0 + h + 1
                   for x, y, r in circles)
    assert len({round(r, 6) for _, _, r in plans[3][0]}) == 1
    told = fig._told()
    assert 'A Venn diagram of A (100) and B (63): 97 in A alone, 60 in B alone, 3 in A and B' in told
    assert 'its areas not to scale' in told and '20 in Liver, Colon, and Brain' in told and 'from -0.05' not in told


def test_overlaps_come_as_members_counts_or_a_table():
    pd = pytest.importorskip('pandas')
    from viscose.axes import _overlaps
    members = {'A': ['x', 'y', 'y', None], 'B': pd.Series(['y', 'z', 'w'])}
    counts = {(True, False): 1, (False, True): 2, (True, True): 1}
    assert _overlaps(members) == (['A', 'B'], counts)
    assert _overlaps({'A': 1, ('B', ): 2, ('B', 'A'): 1}) == (['A', 'B'], counts)
    assert _overlaps(pd.DataFrame({'A': [1, 1, 0, 0, 0], 'B': [False, True, True, True, False]})) == (
        ['A', 'B'], counts)


def test_wrong_overlaps_raise_at_the_call():
    for wrong, said in (({'A': 'abc', 'B': [1]}, 'needs its members'), ({('A', ): -1, ('B', ): 2}, 'from 0 on, got -1'),
                        ({('A', 'B'): 1, ('B', 'A'): 2}, 'twice'), ([{1}, {2}], 'Sets come as'),
                        ({k: [1] for k in 'ABCD'}, 'vc.upset shows more')):
        fig, ax = vc.subplots()
        with pytest.raises(ValueError, match = said):
            ax.venn(wrong)
        assert not ax.artists and not fig._calls
    with pytest.raises(ValueError, match = "'Lung' to highlight"):
        vc.upset(TISSUES, highlight = 'Lung')
    with pytest.raises(ValueError, match = 'order has to be'):
        vc.upset(TISSUES, order = 'name')
    with pytest.raises(ValueError, match = 'at least 500 members'):
        vc.upset(TISSUES, min_size = 500)


def test_upset_shows_the_largest_overlaps_of_any_number_of_sets(tmp_path):
    rng = np.random.default_rng(1)
    sets = {k: np.flatnonzero(rng.random(300) < p) for k, p in zip('abcde', (0.2, 0.5, 0.4, 0.3, 0.1))}
    fig, (sizes, dots, whole) = vc.upset(sets, top = 9, title = 'Overlaps', highlight = 'b and c')
    fig.layout()
    held = {k: set(v.tolist()) for k, v in sets.items()}
    heights = drawn(sizes, 'bars')[0]['h']
    named = [v[0] for v in sizes._own(drawn(sizes, 'bars')[0])]
    assert len(heights) == 9 and (np.diff(heights) <= 0).all()
    for tag, h in zip(named, heights):
        own = tag.split(' and ')
        rest = set().union(*(v for k, v in held.items() if k not in own))
        assert h == len(set.intersection(*(held[k] for k in own)) - rest)
    # The sets by size, named between their bars and their dots
    assert dots.ylabels == sorted(held, key = lambda k: -len(held[k])) and whole.ylabels == []
    assert drawn(whole, 'bars')[0]['h'].tolist() == sorted(map(len, held.values()), reverse = True)
    fig.save(tmp_path / 'f.svg')
    spelled = {}
    exec(fig.to_code(), spelled)
    assert vc.open(tmp_path / 'f.svg').to_svg() == spelled['fig'].to_svg() == fig.to_svg()
    ranks = [len(v[0].split(' and ')) for v in (lambda ax: ax._own(drawn(ax, 'bars')[0]))(
        vc.upset(sets, order = 'degree')[1][0])]
    assert ranks == sorted(ranks)


def test_numbers_stand_past_the_marks_on_a_turned_axis():
    fig, axes = vc.subplots(1, 2, figsize = (8, 3))
    axes[0].barh(['a', 'b'], [310, 91], number = True).invert_xaxis()
    axes[1].bar(['a', 'b'], [310, 91], number = True).invert_yaxis()
    fig.layout()
    with vc.text.family(fig.pal.font, *fig._type_range()):
        for ax, place, k in ((axes[0], axes[0]._tx, 2), (axes[1], axes[1]._ty, 3)):
            spots = ax._number_spots(drawn(ax, 'numbers')[0])
            assert all(v[k] < float(place(h)) for v, h in zip(spots, (310, 91)))
            assert all(v[k] >= ax.rect[k - 2] for v in spots) and min(ax.get_xlim() if k == 2 else ax.get_ylim()) == 0


MILK = [('Gal(b1-4)Glc', 'GlcNAc(b1-3)Gal(b1-4)Glc', 'GlcNAc(b1-3)'),
        ('Gal(b1-4)Glc', 'Fuc(a1-2)Gal(b1-4)Glc', 'Fuc(a1-2)'),
        ('Gal(b1-4)Glc', 'Neu5Ac(a2-3)Gal(b1-4)Glc', 'Neu5Ac(a2-3)'),
        ('GlcNAc(b1-3)Gal(b1-4)Glc', 'Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc', 'Gal(b1-4)'),
        ('GlcNAc(b1-3)Gal(b1-4)Glc', 'Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)Glc', 'Gal(b1-3)'),
        ('Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)Glc', 'Fuc(a1-2)Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)Glc', 'Fuc(a1-2)')]
GENES = [('MYC', 'CDK4'), ('MYC', 'CCND1'), ('CCND1', 'CDK4'), ('CDK4', 'RB1'), ('RB1', 'E2F1'), ('E2F1', 'MYC'),
         ('TP53', 'CDKN1A'), ('CDKN1A', 'CDK4'), ('TP53', 'MDM2'), ('MDM2', 'TP53'), ('MYC', 'MYC'), ('BAX', 'BCL2')]


def beads(label, vertical):
    """A drawing of as many circles in a row as a label has letters, so that no test of drawings needs glycowork."""
    n = min(len(label), 5)
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d 20">' % (30 * n) + ''.join(
        f'<circle cx="{15 + 30 * i}" cy="10" r="8" fill="#0072BC" stroke="#000"/>' for i in range(n)) + '</svg>')


def network_plan(ax):
    """The page plan of an axes' network."""
    fig = ax.figure
    fig.layout()
    with vc.text.family(fig.pal.font, *fig._type_range()):
        return ax._net_plan(drawn(ax, 'nodes')[0]['net'])


def test_layers_follow_the_edges_and_leave_room():
    from viscose import layouts
    rng = np.random.default_rng(2)
    n = 60
    edges = [(int(u), v) for v in range(1, n) for u in rng.choice(v, min(v, 1 + v % 2), replace = False)]
    spans = rng.uniform(5, 40, n).tolist()
    rank, place, routes = layouts.layered(spans, edges, 10.0, 6.0)
    assert all(rank[u] < rank[v] for u, v in edges) and not any(back for _, back in routes)
    held = {}
    for i, r in enumerate(rank):
        held.setdefault(r, []).append((place[i], spans[i], i))
    for (u, v), (passed, _) in zip(edges, routes):
        assert len(passed) == rank[v] - rank[u] - 1
        for r, x in zip(range(rank[u] + 1, rank[v]), passed):
            held[r].append((x, 6.0, None))
    # Nothing overlaps within a layer, the lanes of edges that pass it included
    for row in held.values():
        row.sort(key = lambda v: v[0])
        for (x, w, a), (y, q, b) in zip(row, row[1:]):
            assert y - x >= (w + q) / 2 + (5.0 if a is None or b is None else 10.0) - 1e-6
    # A tree draws without a crossing, and a parent over the middle of its two children
    tree = [(0, 1), (0, 2), (1, 5), (2, 3), (1, 4), (2, 6)]
    rank, place, _ = layouts.layered([10.0] * 7, tree, 10.0, 6.0)
    rows = [sorted((i for i in range(7) if rank[i] == r), key = lambda i: place[i]) for r in range(3)]
    below = [[v for u, v in tree if u == i] for i in range(7)]
    assert layouts._crossings(rows, below) == 0
    assert place[0] == pytest.approx((place[1] + place[2]) / 2, abs = 0.1)
    # Cycles, loops, parts, and lone nodes all find a layer
    rank, place, routes = layouts.layered([1.0] * 7, [(0, 1), (1, 2), (2, 0), (4, 5), (3, 3)], 1.0, 1.0)
    assert rank[:3] == [0, 1, 2] and [back for _, back in routes] == [False, False, True, False, False]
    assert len({(r, round(p, 3)) for r, p in zip(rank, place)}) == 7


def test_springs_place_nodes_by_how_many_edges_lie_between_them():
    from viscose import layouts
    path = layouts.sprung(5, [(i, i + 1) for i in range(4)])
    assert np.ptp(path[:, 0]) == pytest.approx(4.0, abs = 0.05) and np.ptp(path[:, 1]) < 0.1
    ring = layouts.sprung(6, [(i, (i + 1) % 6) for i in range(6)])
    radii = np.hypot(*(ring - ring.mean(0)).T)
    assert np.ptp(radii) < 0.05 * radii.mean()
    parts = layouts.sprung(5, [(0, 1), (2, 3)])
    gaps = np.hypot(*(parts[:, None] - parts[None]).transpose(2, 0, 1))[np.triu_indices(5, 1)]
    assert gaps.min() > 0.9 and np.array_equal(parts, layouts.sprung(5, [(0, 1), (2, 3)]))


@pytest.mark.parametrize('layout', ['layered', 'spring', 'circle'])
def test_networks_keep_their_drawings_apart_and_their_edges_off_them(layout):
    rng = np.random.default_rng(5)
    edges = [(f'n{int(u)}', f'n{v}') for v in range(1, 24) for u in rng.choice(v, 1 + (v % 3 == 0) * (v > 1),
                                                                             replace = False)]
    fig, ax = vc.subplots(figsize = (9, 7))
    ax.network(edges, layout, glyphs = beads, directed = True)
    nodes, _, boxes, lines, _, _ = network_plan(ax)
    x0, y0, w, h = ax.rect
    boxes = np.array(boxes)
    assert (boxes[:, :2] >= [x0 - 1, y0 - 1]).all() and (boxes[:, 2:] <= [x0 + w + 1, y0 + h + 1]).all()
    meet = ((boxes[:, None, :2] < boxes[None, :, 2:] - 0.1) & (boxes[None, :, :2] < boxes[:, None, 2:] - 0.1)).all(2)
    assert meet.sum() == len(boxes)
    if layout != 'layered':
        return
    # An edge keeps clear of every drawing it does not join
    t = np.linspace(0, 1, 30)[:, None]
    for (u, v), (steps, tips, _) in zip(drawn(ax, 'nodes')[0]['net']['pairs'], lines):
        at, points = np.array(steps[0]), [np.array([steps[0]])]
        for step in steps[1:]:
            step = np.array(step).reshape(-1, 2)
            points.append(at + t * (step[-1] - at) if len(step) == 1 else (1 - t) ** 3 * at + t ** 3 * step[2] +
                          3 * t * (1 - t) ** 2 * step[0] + 3 * t * t * (1 - t) * step[1])
            at = step[-1]
        points = np.concatenate(points)
        inside = ((points[:, None] > boxes[None, :, :2]) & (points[:, None] < boxes[None, :, 2:])).all(2).any(0)
        assert not np.delete(inside, [u, v]).any() and len(tips) == 1


@pytest.mark.parametrize('name', list(vc.palettes))
def test_networks_save_reopen_and_spell_out_in_every_palette(name, tmp_path):
    nx, pd = pytest.importorskip('networkx'), pytest.importorskip('pandas')
    graph = nx.DiGraph()
    graph.add_edges_from((u, v, {'enzyme': e, 'steps': 1 + len(e), 'kept out': [1]}) for u, v, e in MILK)
    nx.set_node_attributes(graph, {v: len(v) for v in graph}, 'mass')
    fig, axes = vc.subplots(2, 2, figsize = (10, 8), palette = name)
    axes[0, 0].network(graph, edge_labels = 'enzyme', size = 'mass', edge_width = 'steps', edge_hue = 'enzyme')
    axes[0, 1].network(GENES, hue = {'MYC': 'Oncogene', 'TP53': 'Suppressor'}, highlight = ['MYC', 'CDK4'])
    axes[1, 0].network(pd.DataFrame(MILK, columns = ['source', 'target', 'enzyme']), 'layered', edge_labels = 'enzyme',
                       direction = 'right')
    axes[1, 1].network(GENES, {k: (i % 3, i // 3) for i, k in enumerate(dict.fromkeys(sum(GENES, ())))}, color = 'b1')
    svg = fig.to_svg()
    assert not re.search(r'[" ,(]nan', svg)
    # The figure keeps the network as it was at the call, without what is no plain value
    graph.add_edge('late', 'later')
    assert fig.in_palette(name).to_svg() == svg and b'kept out' not in fig._source()[0]
    for ext in ('png', 'pdf', 'svg', 'pptx', 'eps'):
        fig.save(tmp_path / f'f.{ext}')
        if ext in ('png', 'pdf', 'svg'):
            assert vc.open(tmp_path / f'f.{ext}').to_svg() == svg
    spelled = {}
    exec(fig.to_code(), spelled)
    assert spelled['fig'].to_svg() == svg
    assert '<svg' in fig.to_svg(interactive = True) and '<svg' in fig.in_palette(vc.palettes[name].dark()).to_svg()


def test_a_highlight_keeps_nodes_and_the_edges_between_them():
    fig, ax = vc.subplots()
    ax.network([(u, v, {'enzyme': e}) for u, v, e in MILK], directed = True, edge_labels = 'enzyme')
    nodes, edges = drawn(ax, 'nodes')[0], drawn(ax, 'edges')[0]
    ax.highlight([MILK[0][0], MILK[0][1]])
    assert ax._focused(nodes, 7).sum() == 2 and ax._focused(edges, 6).tolist() == [True] + [False] * 5
    ax.highlight('Fuc(a1-2)')
    assert not ax._focused(nodes, 7).any()
    assert ax._focused(edges, 6).tolist() == [False, True, False, False, False, True]
    # The pointer over a node lights its edges, which name it as their series, and an edge those of its label
    svg = fig.to_svg(interactive = True)
    assert 'GlcNAc(b1-3)Gal(b1-4)Glc → Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)Glc' in svg


def test_networks_say_what_they_hold_and_grow_their_page():
    fig, ax = vc.network([(u, v) for u, v, _ in MILK], directed = True, title = 'Milk')
    assert 'A network of 7 nodes and 6 edges: Gal(b1-4)Glc, ' in fig._told()
    small = fig.width * fig.height
    rng = np.random.default_rng(1)
    many = [(f'node {int(rng.integers(v))}', f'node {v}') for v in range(1, 80)]
    fig, ax = vc.network(many, directed = True)
    assert fig.width * fig.height > 2 * small
    # At full size, up to the page's own margins
    _, labels, *_ = network_plan(ax)
    assert labels[0][3] > 0.9 * fig.pal.tick_size
    fig, _ = vc.network(many, figsize = (5, 4))
    assert (fig.width, fig.height) == (360, 288)
    # An undirected edge given both ways is one
    ax = vc.subplots()[1]
    ax.network([('a', 'b'), ('b', 'a'), ('a', 'b')])
    assert len(drawn(ax, 'nodes')[0]['net']['pairs']) == 1
    ax.network({'nodes': ['x', 'y'], 'edges': []})


def test_a_layered_network_stays_within_a_page_wider_than_it_needs():
    """Narrow nodes at the sides once went over the edge of a page that a long title had widened, as the room between
    nodes was worked out from the widest of them."""
    edges = [('The widest name of them all, by far', v) for v in 'abcdefghijkl']
    for size in ((5, 3), (6, 3), (8, 3), (12, 6)):
        fig, ax = vc.subplots(figsize = size, palette = 'lumen')
        ax.network(edges, layout = 'layered', direction = 'down')
        fig.layout()
        with vc.text.family(fig.pal.font, *fig._type_range()):
            borders = ax._net_plan(ax.artists[-1]['net'])[2]
        assert min(b[0] for b in borders) >= ax.rect[0] - 0.01
        assert max(b[2] for b in borders) <= ax.rect[0] + ax.rect[2] + 0.01


def test_wrong_networks_raise_at_the_call():
    for wrong, said in ((lambda ax: ax.network([('a', )]), 'An edge is'),
                        (lambda ax: ax.network([('a', 'b', 3)]), 'An edge is'),
                        (lambda ax: ax.network({'a': 'b'}), "holds its 'edges'"),
                        (lambda ax: ax.network(GENES, 'dot'), 'layout is'),
                        (lambda ax: ax.network(GENES, {'MYC': (0, 0)}), 'no place for node'),
                        (lambda ax: ax.network(GENES, direction = 'up'), 'direction has to be'),
                        (lambda ax: ax.network(GENES, size = 'mass'), "attribute 'mass'"),
                        (lambda ax: ax.network(GENES, hue = {'EGFR': 1}), 'no node of the network'),
                        (lambda ax: ax.network(GENES, edge_labels = ['x']), 'one value per edge')):
        fig, ax = vc.subplots()
        with pytest.raises(ValueError, match = said):
            wrong(ax)
        assert not ax.artists and not fig._calls


EPO = ('APPRLICDSRVLERYLLEAKEAENITTGCAEHCSLNENITVPDTKVNFYAWKRMEVGQQAVEVWQGLALLSEAVLRGQALLVNSSQPWEPLQLHVDKA'
       'VSGLRSLTTLLRALGAQKEAISPPDAASAAPLRTITADTFRKLFRVYSNFLRGKLKLYTGEACRTGDR')
HELICES = [(8, 26, 'Helix A'), (55, 83, 'Helix B'), (92, 112, 'Helix C'), (138, 161, 'Helix D')]


def track_plan(ax):
    """The page plan of an axes' protein track."""
    fig = ax.figure
    fig.layout()
    with vc.text.family(fig.pal.font, *fig._type_range()):
        return ax._track_plan(drawn(ax, 'track')[0]['track'])


def test_sites_stand_at_their_residues_and_clear_of_each_other():
    fig, ax = vc.subplots(figsize = (9, 4))
    ax.protein(EPO, HELICES, {24: 'abc', 38: 'abcde', 83: 'abcde', 126: 'a'}, glyphs = beads,
               motifs = {'Sequon': 'N[^P][ST]'})
    plan, track = track_plan(ax), drawn(ax, 'track')[0]['track']
    assert track['marked'] == [(0, 'Sequon', [24, 38, 83])]
    assert [v[3] for v in track['pins']] == ['N24', 'N38', 'N83', 'S126']
    assert ax.xlabel == 'Residue' and ax.xlim[0] == pytest.approx(0.5) and ax.xlim[1] == pytest.approx(166.5)
    ends = []
    for (_, r, *_), (x, _, head, _, _, g, scale, *_, box) in zip(track['pins'], plan['pins']):
        assert x == pytest.approx(float(ax._tx(r)))
        ends.append((head + box[0], head + box[2]))
    assert all(a[1] < b[0] for a, b in zip(ends, ends[1:]))
    # Every site has its own column however many there are, within the axes
    rng = np.random.default_rng(1)
    fig, ax = vc.subplots(figsize = (7, 3))
    at = sorted(rng.choice(np.arange(1, 851), 40, replace = False).tolist())
    ax.protein(850, sites = at)
    plan, (x0, _, w, _) = track_plan(ax), ax.rect
    heads = [v[2] for v in plan['pins']]
    assert plan['fits'] and heads == sorted(heads) and min(np.diff(heads)) > 2 * plan['pins'][0][4]
    assert heads[0] - plan['pins'][0][4] >= x0 - 0.1 and heads[-1] + plan['pins'][-1][4] <= x0 + w + 0.1


def test_what_lies_under_a_protein_never_meets():
    fig, ax = vc.subplots(figsize = (8, 3))
    ax.protein(850, [(100, 420, 'Mucin domain'), (520, 530, 'Transmembrane'), (535, 545, 'Linker')],
               spans = [(120, 150, 'S120–T150'), (140, 190, 'T140–S190'), (820, 845, 'open'), (300, 310, None)])
    plan = track_plan(ax)
    assert [n[1] for n in plan['names'] if n[3] > -plan['half']] == ['Mucin domain']
    size = plan['size']
    with vc.text.family(fig.pal.font, *fig._type_range()):
        wide = lambda s: vc.text.width(s, size, fig.pal.text_bold)
        held = [(x - wide(s) / 2, x + wide(s) / 2, y + plan['cap'] / 2) for _, s, x, y, _ in plan['names'][1:]]
        for _, left, right, y, label, x, side in plan['spans']:
            reach = wide(label) if label else 0.0
            held.append((min(left, x - reach * (side == 'right')), max(right, x + reach * (side == 'left')), y))
    x0, _, w, _ = ax.rect
    assert len(held) == 6 and all(left >= x0 - 1 and right <= x0 + w + 4 for left, right, _ in held)
    assert not any(abs(a[2] - b[2]) < 1 and a[0] < b[1] and b[0] < a[1] for a, b in itertools.combinations(held, 2))


@pytest.mark.parametrize('name', list(vc.palettes))
def test_protein_tracks_save_reopen_and_spell_out_in_every_palette(name, tmp_path):
    pd = pytest.importorskip('pandas')
    rows = {'NanJ': 1173, 'NanI': 694, 'Tap': EPO}
    table = pd.DataFrame({'protein': ['NanJ', 'NanJ', 'NanI', 'Tap'], 'first': [40, 400, 250, 8],
                          'last': [180, 850, 690, 26], 'name': ['CBM32', 'GH33', 'GH33', None]})
    sites = pd.DataFrame({'protein': ['NanI', 'Tap', 'Tap'], 'residue': [291, 24, 126], 'label': ['Asp box', None, 'O'],
                          'hue': ['a', 'b', None], 'size': [3.0, 8.0, np.nan]})
    fig, axes = vc.subplots(3, 1, figsize = (9, 10), palette = name, sharex = False)
    axes[0].protein(rows, table, sites, {'NanJ': [(900, 1100, 'open')]}, highlight = ['NanI', 'CBM32'])
    axes[1].protein(EPO, HELICES, {'N24': 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc', 'S126': 'Gal(b1-3)GalNAc'},
                    motifs = {'Sequon': 'N[^P][ST]'})
    axes[2].protein(166, HELICES, [24, 38, 83], hue = {24: 'N', 38: 'N', 83: 'O'}, size = {24: 1, 38: 5, 83: 3})
    svg = fig.to_svg()
    assert not re.search(r'[" ,(]nan', svg) and fig.in_palette(name).to_svg() == svg
    for ext in ('png', 'pdf', 'svg', 'pptx', 'eps'):
        fig.save(tmp_path / f'f.{ext}')
        if ext in ('png', 'pdf', 'svg'):
            assert vc.open(tmp_path / f'f.{ext}').to_svg() == svg
    spelled = {}
    exec(fig.to_code(), spelled)
    assert spelled['fig'].to_svg() == svg
    live = fig.to_svg(interactive = True)
    assert '400–850' in live and '1,173 residues' in live
    assert '<svg' in fig.in_palette(vc.palettes[name].dark()).to_svg()
    told = fig._told()
    assert '3 proteins, NanJ, NanI, and Tap, with 4 domains, 3 sites, and 1 span (CBM32, GH33, ' in told
    assert 'A protein of 166 residues, with 4 domains and 2 sites (' in told and 'y: from' not in told
    a = drawn(axes[0], 'track')[0]
    assert axes[0]._focused(a, len(axes[0]._own(a))).tolist() == [False, True, False, True, False, True, False] + [
        True, False, False] + [False]


def test_bars_over_a_protein_share_its_residues():
    fig, (top, low) = vc.subplots(2, 1, figsize = (8, 4), sharex = True)
    top.stacked_bar([24, 38], [[9, 5], [22, 19]], ['Complex', 'Sialylated'], width = 2.4)
    low.protein(EPO, HELICES, [24, 38])
    fig.layout()
    assert top.xlim == low.xlim and float(top._tx(24)) == pytest.approx(track_plan(low)['pins'][0][0])


def test_wrong_proteins_raise_at_the_call():
    for wrong, said in ((lambda ax: ax.protein(''), 'its sequence or its length'),
                        (lambda ax: ax.protein({}), 'at least one protein'),
                        (lambda ax: ax.protein({'A': 0}), 'got 0 for A'),
                        (lambda ax: ax.protein(100, [(5, 120, 'x')]), 'from 1 to 100'),
                        (lambda ax: ax.protein(100, [(20, 5, 'x')]), 'from 1 to 100'),
                        (lambda ax: ax.protein(100, sites = [101]), 'from 1 to 100'),
                        (lambda ax: ax.protein(100, sites = [2.5]), 'from 1 to 100'),
                        (lambda ax: ax.protein(100, sites = ['site 4']), 'from 1 to 100'),
                        (lambda ax: ax.protein(EPO, sites = ['N25']), 'Residue 25 of the sequence is I, not N'),
                        (lambda ax: ax.protein(100, motifs = {'Sequon': 'N'}), 'only a length'),
                        (lambda ax: ax.protein({'A': 100}, [(1, 5, 'x')]), 'a dict by protein'),
                        (lambda ax: ax.protein({'A': 100}, {'B': [(1, 5, 'x')]}), 'none of the proteins'),
                        (lambda ax: ax.protein(100, sites = [5], glyphs = 'sketch'), 'Glyphs come from')):
        fig, ax = vc.subplots()
        with pytest.raises(ValueError, match = said):
            wrong(ax)
        assert not ax.artists and not fig._calls


def test_polar_axes_place_x_around_a_circle_and_y_outward():
    fig, ax = vc.subplots(figsize = (5, 4))
    ax.scatter([0, 6, 12, 18, 30], [1, 2, 3, 4, 2], legend = False)
    ax.set_polar(24)
    fig.layout()
    x0, y0, w, h = ax.rect
    assert w == h and ax.ylim == (0.0, 4.0) and ax.xlim == (0.0, 24.0)
    px, py = ax.page([0, 6, 12, 18, 30], [1, 2, 3, 4, 2])
    R, cx, cy = w / 2, x0 + w / 2, y0 + w / 2
    assert np.allclose(px, [cx, cx + R / 2, cx, cx - R, cx + R / 2])
    assert np.allclose(py, [cy + R / 4, cy, cy - 3 * R / 4, cy, cy])
    assert np.allclose(ax.data(px, py), [[0, 6, 12, 18, 6], [1, 2, 3, 4, 2]])
    # Counterclockwise from another start, as a compass has it with 90 at the top
    ax.set_polar(360, 90, clockwise = False)
    fig.layout()
    px, py = ax.page([90, 180, 0], [4, 4, 4])
    R, cx, cy = ax.rect[2] / 2, ax.rect[0] + ax.rect[2] / 2, ax.rect[1] + ax.rect[2] / 2
    assert np.allclose(px, [cx, cx - R, cx + R]) and np.allclose(py, [cy + R, cy, cy])


def test_polar_ticks_split_a_turn_evenly_and_name_each_place_once():
    from viscose.axes import _turn_ticks
    for turn, wanted in ((24, range(0, 24, 3)), (360, range(0, 360, 45)), (12, range(12)), (7, range(7)),
                         (100, range(0, 100, 10)), (52, range(0, 50, 10))):
        assert _turn_ticks(turn, 0.0, 12)[0] == list(wanted), turn
    assert _turn_ticks(math.tau, 0.0, 12)[1][2] == 'π/2' and len(_turn_ticks(24, 0.0, 6)[0]) == 6
    fig, ax = vc.subplots()
    ax.set_polar(24)
    ax.set_xticks([0, 6, 12, 18, 24])
    fig.layout()
    assert ax.xlabels == ['0', '6', '12', '18']
    # Categories share the turn, the first at the top
    fig, ax = vc.subplots()
    ax.bar(['a', 'b', 'c', 'd', 'e'], [1, 2, 3, 4, 5])
    ax.set_polar()
    fig.layout()
    assert ax.xlabels == list('abcde') and ax.xlim == (0.0, 5.0)
    assert float(ax.page(0, 5)[0]) == pytest.approx(ax.rect[0] + ax.rect[2] / 2)
    # No label meets its neighbor or the circle, whatever its length
    fig, ax = vc.subplots(figsize = (4, 4))
    ax.bar(['GalNAc', 'Neu5Ac', 'GlcNAc', 'Fucose', 'Mannose', 'Sulfate', 'Galactose'], np.arange(1, 8))
    ax.set_polar()
    fig.layout()
    with vc.text.family(fig.pal.font, *fig._type_range()):
        labels, R = ax._rim()[0], ax.rect[2] / 2
    for _, _, x, y, tw, th in labels:
        assert math.hypot(max(abs(x) - tw / 2, 0), max(abs(y) - th / 2, 0)) >= R
        assert ax.rect[0] + R + x - tw / 2 >= 0 and ax.rect[0] + R + x + tw / 2 <= fig.width


def rhythms(ax):
    """Every kind of mark that polar axes take."""
    t = np.linspace(0, 24, 25)
    ax.axvspan(12, 24, color = 'muted', alpha = 0.12)
    ax.axhspan(1.0, 1.2)
    ax.hist(np.random.default_rng(1).normal(8, 2, 60) % 24, bins = np.arange(25), density = True)
    ax.fill_between(t, np.full(25, 2.0), 2.5 + np.cos(t / 24 * math.tau))
    ax.plot(t, 2 + np.cos(t / 24 * math.tau), label = 'Control', marker = True)
    ax.scatter([1, 5, 9], [1, 2, 3], label = 'Genes', names = ['Mgat1', 'Fut8', 'St3gal4'])
    ax.stem([2, 14], [3.0, 2.0])
    ax.vlines([3, 15], 0.0, 2.5)
    ax.hlines([2.8], [4], [9])
    ax.errorbar([20, 22], [2.0, 2.4], yerr = [0.3, 0.2])
    ax.axvline(6)
    ax.axhline(1.5, dash = '--')
    ax.arrow(5, 2.0, 11, 1.0)
    ax.annotate('noon', (12, 3.0))
    ax.legend()
    ax.set_xlabel('ZT (h)')
    ax.set_ylabel('Amplitude')


@pytest.mark.parametrize('name', list(vc.palettes))
def test_polar_axes_save_reopen_and_spell_out_in_every_palette(name, tmp_path):
    fig, axes = vc.subplots(1, 3, figsize = (14, 5), palette = name)
    rhythms(axes[0])
    axes[0].set_polar(24)
    axes[1].set_polar()
    axes[1].stacked_bar(['a', 'b', 'c', 'd'], [[1, 2], [2, 1], [3, 1], [1, 1]], ['x', 'y'])
    axes[1].legend('right')
    axes[2].set_polar(24)
    axes[2].kdeplot(np.random.default_rng(3).normal(9, 2, 200))
    axes[2].set_ylim(0, 0.1)
    axes[2].highlight('nothing')
    svg = fig.to_svg()
    assert not re.search(r'[" ,(]nan', svg) and fig.in_palette(name).to_svg() == svg
    for ext in ('png', 'pdf', 'svg', 'pptx', 'eps'):
        fig.save(tmp_path / f'f.{ext}')
        if ext in ('png', 'pdf', 'svg'):
            assert vc.open(tmp_path / f'f.{ext}').to_svg() == svg
    spelled = {}
    exec(fig.to_code(), spelled)
    assert spelled['fig'].to_svg() == svg
    assert 'Mgat1' in fig.to_svg(interactive = True) and '<svg' in fig.in_palette(vc.palettes[name].dark()).to_svg()
    # Nothing leaves the circle, values past the limits included, but for a raised slab
    fig, ax = vc.subplots(palette = name)
    rhythms(ax)
    ax.set_polar(24)
    ax.set_ylim(0, 2.2)
    ops, (x0, y0, w, _) = fig._canvas().ops, ax.rect
    ends = [(x + op['ctm'][4], y + op['ctm'][5]) for op in ops if op.get('mark') and op['kind'] in ('path', 'strokes')
            and op['ctm'][0] == 1.0 for seg in op['path'] for x, y in zip(seg[1::2], seg[2::2])]
    assert len(ends) > 500
    assert max(math.hypot(x - x0 - w / 2, y - y0 - w / 2) for x, y in ends) < w / 2 + 6.0


def test_a_bar_on_polar_axes_is_a_wedge_of_its_height():
    fig, ax = vc.subplots(palette = 'poster')
    ax.bar([0, 6], [2, 4], width = 3)
    ax.set_polar(24)
    c = fig._canvas()
    x0, y0, w, _ = ax.rect
    wedges = [op for op in c.ops if op.get('mark')]
    assert len(wedges) == 2
    for op, tall in zip(wedges, (0.5, 1.0)):
        at = np.array([seg[1:3] for seg in op['path'] if len(seg) > 1], dtype = float) - [x0 + w / 2, y0 + w / 2]
        r, angle = np.hypot(*at.T), np.degrees(np.arctan2(at[:, 0], at[:, 1]))
        assert r.max() == pytest.approx(tall * w / 2) and r.min() == pytest.approx(0.0, abs = 1e-6)
        assert np.ptp(angle[r > 1]) == pytest.approx(45.0)


def test_polar_axes_take_only_what_bends():
    fig, ax = vc.subplots()
    ax.set_polar(24)
    for wrong in (lambda: ax.boxplot([[1, 2, 3]]), lambda: ax.barh([1, 2], [3, 4]), lambda: ax.heatmap([[1, 2]]),
                  lambda: ax.plot([1, 2], [0.1, 0.2], y_fraction = True),
                  lambda: ax.barplot(['a', 'b'], [[1, 2], [3, 4]])):
        calls = len(fig._calls)
        with pytest.raises(ValueError, match = 'Polar axes take scatter, plot'):
            wrong()
        assert len(fig._calls) == calls and not ax.artists
    fig, ax = vc.subplots()
    ax.boxplot([[1, 2, 3]])
    with pytest.raises(ValueError, match = 'and no box mark'):
        ax.set_polar(24)
    for wrong in (0, -1, math.nan, math.inf, 'day'):
        with pytest.raises(ValueError, match = 'a number above zero'):
            vc.subplots()[1].set_polar(wrong)


def chromatogram(**kwargs):
    fig, ax = vc.subplots(figsize = (6, 4), **kwargs)
    x = np.linspace(0, 60, 401)
    for k, name in enumerate(('Control', 'Knockout')):
        ax.plot(x, 9 * np.exp(-(x - 20) ** 2) + (4 + k) * np.exp(-(x - 31.05) ** 2), label = name)
    return fig, ax


def test_an_inset_enlarges_its_axes_marks_where_it_covers_none():
    fig, ax = chromatogram(palette = 'poster')
    sub = ax.inset((29, 34))
    fig.layout()
    # As wide as asked with its labels, inside the plot area, away from the curves and from the part it enlarges
    x0, y0, w, h = ax.rect
    left, right, bottom, top = sub._margins()
    x, y, wide, tall = sub.rect
    assert x0 <= x - left and x + wide + right <= x0 + w + 1e-6
    assert y0 <= y - bottom and y + tall + top <= y0 + h + 1e-6
    ink = np.concatenate([ax.boxes(), sub._part()])
    across = np.minimum(ink[:, 2], x + wide) - np.maximum(ink[:, 0], x)
    up = np.minimum(ink[:, 3], y + tall) - np.maximum(ink[:, 1], y)
    assert not ((across > 0) & (up > 0)).any()
    # Its y axis fits what shows there, not the taller peak elsewhere
    assert sub.xlim == (29.0, 34.0) and 5.0 < sub.ylim[1] < 6.0 < ax.ylim[1]
    # The enlarged curve runs through the inset at its limits, whatever is plotted after the call
    ax.scatter([31], [2.0])
    c = fig._canvas()
    dot = [op for op in c.ops if op['kind'] == 'path' and len(op['path']) == 6 and op.get('fill')]
    px, py = sub.page(31, 2.0)
    assert any(abs(np.mean([s[1] for s in op['path'][:-1]]) + op['ctm'][4] - px) < 2 and
               abs(np.mean([s[2] for s in op['path'][:-1]]) + op['ctm'][5] - py) < 2 for op in dot)
    # A scale set by hand from zero holds there too, and an inset's own limits come first
    ax.set_ylim(0)
    fig.layout()
    assert sub.ylim[0] == 0.0
    sub.set_ylim(1, 3)
    fig.layout()
    assert sub.ylim == (1.0, 3.0)
    assert 'An inset enlarges x from 29 to 34 and y from 1 to 3.' in fig.alt_text


def test_an_inset_covers_the_labels_of_its_axes():
    """Labels once stood through an inset that covered their points."""
    fig, ax = vc.subplots(palette = 'lumen')
    ax.scatter([0, 5, 10], [0, 5, 10])
    ax.annotate('Under it', (5, 5))
    ax.annotate('Beside it', (0, 0))
    inner = ax.inset(rect = (0.3, 0.3, 0.5, 0.5))
    inner.plot([0, 1], [0, 1])
    inner.annotate('On it', (0, 1))
    ops = fig._canvas(shapes = True).ops
    at = {op['text']: i for i, op in enumerate(ops) if op['kind'] == 'text'}
    ground = next(i for i, op in enumerate(ops) if op.get('name') == 'inset')
    assert max(at['Under it'], at['Beside it']) < ground < at['On it']
    assert sum(op['kind'] == 'text' and op['text'] == 'Beside it' for op in ops) == 1


def test_an_inset_goes_where_it_is_told_and_takes_plots_of_its_own():
    fig, ax = vc.subplots(figsize = (6, 4))
    ax.scatter(range(50), range(50))
    sub = ax.inset(rect = (0.1, 0.6, 0.3, 0.3))
    sub.hist(np.arange(50) % 7, bins = 7)
    fig.layout()
    (x0, y0, w, h), rect = ax.rect, sub.rect
    assert np.allclose(rect, (x0 + 0.1 * w, y0 + 0.6 * h, 0.3 * w, 0.3 * h))
    assert 'Inset: A bar chart of 7 bars.' in fig.alt_text and sub._tick_sizes()[0] < ax._tick_sizes()[0]
    # Left to itself, it keeps clear of a legend inside the axes too
    fig, ax = chromatogram()
    ax.legend('upper right')
    sub = ax.inset(size = (0.3, 0.3))
    sub.plot([1, 2], [1, 2])
    fig.layout()
    tw, th = ax._legend_grid()[1]
    left, top = ax._legend_corner(tw, th)
    x, y, wide, tall = sub.rect
    assert x + wide < left or y + tall < top - th


def test_an_inset_says_what_it_cannot_take():
    fig, ax = chromatogram()
    calls = len(fig._calls)
    for wrong in (dict(rect = (0, 0, 1)), dict(rect = (0, 0, 0, 1)), dict(size = 0.4), dict(size = (0.4, math.nan)),
                  dict(xlim = (1, 2, 3)), dict(xlim = (math.nan, 2))):
        with pytest.raises((ValueError, TypeError)):
            ax.inset(**wrong)
        assert len(fig.axes) == 1 and len(fig._calls) == calls
    with pytest.raises(ValueError, match = 'no inset of its own'):
        ax.inset().inset()
    ax.set_polar(60)
    with pytest.raises(ValueError, match = 'not of polar ones'):
        ax.inset((1, 2))


@pytest.mark.parametrize('name', list(vc.palettes))
def test_insets_save_reopen_and_spell_out_in_every_palette(name, tmp_path):
    fig, axes = vc.subplots(1, 3, figsize = (15, 5), palette = name)
    rng = np.random.default_rng(5)
    axes[0].stem(np.arange(100, 1000, 9), rng.gamma(1, 10, 100))
    axes[0].inset((400, 500), rect = (0.5, 0.6, 0.45, 0.3)).annotate('peak', (451, 10))
    axes[1].scatter(rng.lognormal(0, 1, 300), rng.lognormal(0, 1, 300), hue = ['a', 'b'] * 150)
    axes[1].set_xscale('log')
    axes[1].inset((1, 2), (0, 2))
    axes[2].heatmap(rng.normal(size = (8, 8)))
    axes[2].inset(rect = (0.5, 0.5, 0.3, 0.3)).bar(['u', 'v'], [1, 2])
    svg = fig.to_svg()
    assert not re.search(r'[" ,(]nan', svg) and fig.to_svg() == svg and fig.in_palette(name).to_svg() == svg
    for ext in ('png', 'pdf', 'svg', 'pptx', 'eps'):
        fig.save(tmp_path / f'f.{ext}')
        if ext in ('png', 'pdf', 'svg'):
            assert vc.open(tmp_path / f'f.{ext}').to_svg() == svg
    spelled = {}
    exec(fig.to_code(), spelled)
    assert spelled['fig'].to_svg() == svg and '.inset(' in fig.to_code()
    assert '<svg' in fig.to_svg(interactive = True) and '<svg' in fig.in_palette(fig.pal.dark()).to_svg()
    page = vc.compose([[fig, chromatogram(palette = name)[0]]], figsize = (180, 60), unit = 'mm')
    page.save(tmp_path / 'page.png')
    assert vc.open(tmp_path / 'page.png').to_svg() == page.to_svg()


def test_polar_axes_stay_whole_under_the_widgets_wheel():
    pytest.importorskip('anywidget')
    fig, axes = vc.subplots(1, 2)
    axes[0].scatter([1, 2], [3, 4])
    axes[1].scatter([1, 2], [3, 4])
    axes[1].set_polar(24)
    assert [len(a['rect']) for a in fig.widget().axes] == [4, 0]


def test_a_networks_edges_stay_readable_and_cast_no_shadow():
    from viscose.palettes import apca
    pairs = [(f'n{i}', f'n{i + 1}', {'step': f'e{i}'}) for i in range(9)]
    for name in vc.palettes:
        fig, ax = vc.network(pairs, palette = name, edge_hue = 'step', directed = True)
        ops = [op for op in fig._canvas(shapes = True).ops if (op.get('artist') or '').startswith('edges')]
        edges = next(a for a in ax.artists if a['kind'] == 'edges')
        assert min(apca(v, fig.pal.color('paper')) for v in edges['rgb']) >= 30, name
        assert ops and not any(op.get('mark') for op in ops)
    # Colors given by hand stay, as long as a thin line in them can be seen
    fig, ax = vc.network(pairs[:2], edge_hue = 'step', edge_colors = ['b1', 'a2'], directed = True)
    fig.layout()
    assert ax.artists[0]['rgb'] == [fig.pal.color('b1'), fig.pal.color('a2')]


def test_edge_labels_keep_clear_of_nodes_and_each_other():
    pairs = [('root', f'n{i}', {'step': f'Neu5Ac(a2-{i})'}) for i in range(5)]
    fig, ax = vc.network(pairs, edge_labels = 'step', directed = True)
    fig.layout()
    with vc.text.family(fig.pal.font, *fig._type_range()):
        _, _, borders, _, notes, _ = ax._net_plan(ax.artists[-1]['net'])
        boxes = [b[:4] for b in borders] + [(x, y, x + width(v['step'], size, fig.pal.text_bold), y + CAP_HEIGHT * size)
                                            for (_, x, y, size), (_, _, v) in zip(notes, pairs)]
    for a, b in itertools.combinations(boxes, 2):
        assert min(a[2], b[2]) - max(a[0], b[0]) < 0.1 or min(a[3], b[3]) - max(a[1], b[1]) < 0.1


def test_scatter_writes_names_beside_their_points_without_overlap():
    rng = np.random.default_rng(8)
    x, y = rng.normal(0, 1, 300), rng.normal(0, 1, 300)
    genes = [f'Gene{i}' for i in range(300)]
    top = [genes[i] for i in np.argsort(-y)[:25]]
    fig, ax = vc.subplots(figsize = (7, 6))
    ax.scatter(x, y, names = genes, annotate = top)
    svg = fig.to_svg()
    assert fig.to_svg() == svg
    notes = [a for a in ax.artists if a['kind'] == 'text']
    assert sorted(a['s'] for a in notes) == sorted(top)
    x0, y0, w, h = ax.rect
    with vc.text.family(fig.pal.font, *fig._type_range()):
        spots, boxes = ax._place_names(), []
        for a in notes:
            left, middle, leader, _ = spots[id(a)]
            tw, size = ax._note_size(a)[0], a['size']
            boxes.append((left, middle - 0.6 * size, left + tw, middle + 0.4 * size))
            # Inside the plot, beside its point or joined to it by a hairline
            px, py = ax.page(a['x'], a['y'])
            assert x0 <= left and left + tw <= x0 + w and y0 <= middle <= y0 + h
            away = math.hypot(max(left - px, 0, px - left - tw), max(abs(middle - py) - 0.5 * size, 0))
            assert leader is not None or away < 14
    for a, b in itertools.combinations(boxes, 2):
        assert min(a[2], b[2]) <= max(a[0], b[0]) or min(a[3], b[3]) <= max(a[1], b[1])
    # Few points are all named with True, right of each where nothing is in the way
    fig, ax = vc.subplots()
    ax.scatter([1, 2, 3], [1, 2, 3], names = ['a', 'b', None], annotate = True)
    fig.layout()
    with vc.text.family(fig.pal.font, *fig._type_range()):
        spots = ax._place_names()
    for a in (a for a in ax.artists if a['kind'] == 'text'):
        px, py = ax.page(a['x'], a['y'])
        assert a['s'] in 'ab' and 0 < spots[id(a)][0] - px < 12 and abs(spots[id(a)][1] - py) < 1
    with pytest.raises(ValueError, match = "'z', which none of the points"):
        ax.scatter([1], [2], names = ['a'], annotate = ['z'])
    with pytest.raises(ValueError, match = 'the names of points'):
        ax.scatter([1], [2], annotate = True)
    with pytest.raises(ValueError, match = "True, False, or 'free'"):
        ax.annotate('a', (1, 1), spread = 'around')


def test_free_labels_keep_clear_of_drawings_legends_and_zoomed_out_points(tmp_path):
    fig, ax = vc.subplots(figsize = (6, 5))
    rng = np.random.default_rng(2)
    x, y = rng.normal(0, 1, 60), rng.normal(0, 1, 60)
    ax.scatter(x, y, hue = ['a'] * 30 + ['b'] * 30, names = [str(i) for i in range(60)], annotate = ['3', '40'])
    ax.annotate('bead', (x[5], y[5]), glyph = beads, spread = True)
    ax.annotate('note', (x[9], y[9]), spread = 'free')
    svg = fig.to_svg()
    for ext in ('png', 'svg', 'pptx', 'pdf'):
        fig.save(tmp_path / f'f.{ext}')
    assert vc.open(tmp_path / 'f.png', functions = {'beads': beads}).to_svg() == svg == fig.to_svg()
    assert len(ax.boxes()) > 60
    # A label whose point leaves the limits goes with it
    ax.set_xlim(x[9] - 0.01, x[9] + 0.01)
    ax.set_ylim(y[9] - 0.01, y[9] + 0.01)
    fig.layout()
    with vc.text.family(fig.pal.font, *fig._type_range()):
        assert len(ax._place_names()) == 1
    # A figure editor's drag pins it where it was dropped
    fig, ax = vc.subplots()
    ax.scatter([1, 2], [1, 2])
    ax.annotate('note', (1, 1), spread = 'free')
    fig.layout()
    e = next(e for e in fig.elements() if e.kind == 'note')
    moved = fig.drag(e, 30, 20)
    assert moved._calls[-1][3]['pin'] is True and not moved._calls[-1][3].get('spread')
    after = next(e for e in moved.elements() if e.kind == 'note')
    assert np.allclose(np.subtract(after.box, e.box)[:2], (30, 20), atol = 1)


def test_stars_write_p_values_as_papers_do():
    assert [vc.stars(p) for p in (0.2, 0.049, 0.0099, 1e-9, math.nan)] == ['', '*', '**', '***', '']
    assert vc.stars(0.2, ns = 'ns') == 'ns' and vc.stars(None) == ''
    assert vc.stars([[0.2, 0.04], [None, 0.0004]]).tolist() == [['', '*'], ['', '***']]
    assert vc.stars(0.04, levels = (0.1, 0.05)) == '**'


def test_heatmap_cells_take_a_table_of_labels_and_outlines(tmp_path):
    import pandas as pd
    m = pd.DataFrame([[1.0, -2.0], [np.nan, 0.5]], ['r', 's'], ['u', 'v'])
    p = pd.DataFrame([[0.2, 0.0001], [0.01, 0.04]], ['r', 's'], ['u', 'v'])
    fig, ax = vc.subplots(palette = 'ember')
    ax.heatmap(m, m.columns, m.index, annot = m.round(1).astype(str) + vc.stars(p), boxed = p < 0.05)
    # An empty cell takes neither label nor outline
    assert [a['s'] for a in ax.artists if a['kind'] == 'text'] == ['1.0', '-2.0***', '0.5*']
    assert ax.artists[1]['kind'] == 'boxes' and ax.artists[1]['cells'].tolist() == [[0, 1], [1, 1]]
    assert 'Outlined: r by v and s by v.' in fig.alt_text
    svg = fig.to_svg()
    fig.save(tmp_path / 'h.svg')
    held = {}
    exec(fig.to_code(), held)
    assert vc.open(tmp_path / 'h.svg').to_svg() == svg == held['fig'].to_svg()
    # Numbers are formatted as the values themselves are
    fig, ax = vc.subplots()
    ax.heatmap([[1, 2]], annot = [[10.0, None]], fmt = 'd')
    assert [a['s'] for a in ax.artists if a['kind'] == 'text'] == ['10']
    for wrong in (dict(annot = [['a']]), dict(boxed = [True, False])):
        with pytest.raises(ValueError, match = 'the cells of a table of shape'):
            ax.heatmap([[1, 2]], **wrong)


def test_bars_take_a_text_each_for_their_number():
    import pandas as pd
    said = lambda ax: [a['s'] for a in ax.artists if a['kind'] == 'numbers']
    _, ax = vc.subplots()
    ax.bar(['a', 'b', 'c'], [3, 1, 2], bottom = [0, 3, 0], number = ['3', '+1', None])
    assert said(ax) == [['3', '+1', '']]
    # From a table's column, each text with its bar, whatever the order
    table = pd.DataFrame({'x': ['a', 'b', 'a', 'b'], 'y': [1.0, 2, 3, 4], 'h': ['u', 'u', 'v', 'v'], 'n': list('pqrs')})
    _, ax = vc.subplots()
    ax.bar(table[:2], 'x', 'y', order = ['b', 'a'], number = 'n')
    assert said(ax) == [['q', 'p']]
    _, ax = vc.subplots()
    ax.bar(table, 'x', 'y', hue = 'h', number = 'n')
    assert said(ax) == [['p', 'r', 'q', 's']]
    _, ax = vc.subplots()
    ax.barh(table, 'x', 'y', hue = 'h', stacked = True, number = 'n')
    assert said(ax) == [['p', 'q'], ['r', 's']]
    _, ax = vc.subplots()
    ax.stacked_bar(['a', 'b'], [[1, 2], [3, 4]], number = [['p', 'q'], ['r', '']])
    assert said(ax) == [['p', 'r'], ['q', '']]
    with pytest.raises(ValueError, match = 'one text per bar'):
        ax.bar(['a', 'b'], [1, 2], number = ['1'])
    with pytest.raises(ValueError, match = 'format string'):
        ax.barplot({'a': [1, 2], 'b': [2, 3]}, number = ['1', '2'])
    held = {}
    fig, ax = vc.subplots()
    ax.bar(['a', 'b'], [3, 1], number = ['3', '+1'])
    exec(fig.to_code(), held)
    assert held['fig'].to_svg() == fig.to_svg()


def test_column_names_may_come_before_their_table():
    import pandas as pd
    table = pd.DataFrame({'a': [1.0, 2, 3, 4], 'b': [2.0, 3, 5, 4], 'c': list('uuvv')})
    for method, args in (('regplot', ('a', 'b')), ('lineplot', ('a', 'b')), ('barplot', ('c', 'b')),
                         ('kdeplot', ('a', )), ('boxplot', ('c', 'b')), ('ecdfplot', ('a', ))):
        found = []
        for given in (lambda f: f(*args, data = table), lambda f: f(table, **dict(zip('xy', args)))):
            fig, ax = vc.subplots()
            given(getattr(ax, method))
            found.append(fig.to_svg())
            held = {}
            exec(fig.to_code(), held)
            assert held['fig'].to_svg() == found[-1]
        assert found[0].count('<path') == found[1].count('<path') > 0
        assert fig.edit(next(e for e in fig.elements() if e.kind == 'marks'), alpha = 0.5) is not None


def test_names_take_smaller_type_before_any_goes():
    names = ['Gene%d' % i for i in range(26)]
    fig, ax = vc.subplots(figsize = (4, 5), palette = 'lumen')
    ax.barh(names, range(26))
    svg = fig.to_svg()
    assert ax.ylabels == names and fig.pal.tick_size * 0.8 <= ax._tick_sizes()[1] < fig.pal.tick_size
    assert fig.to_svg() == svg
    # Far too many still thin, as does a size set by hand, and numbers never shrink
    for n, options in ((80, {}), (26, {'labelsize': fig.pal.tick_size})):
        fig, ax = vc.subplots(figsize = (4, 5), palette = 'lumen')
        ax.barh(['Gene%d' % i for i in range(n)], range(n))
        ax.tick_params('y', **options)
        fig.layout()
        assert len(ax.ylabels) < n and ax._tick_sizes()[1] == fig.pal.tick_size
    # Names broken into lines stay level where a little smaller type lets them
    fig, ax = vc.subplots(figsize = (6, 4.2), palette = 'lumen')
    ax.bar(['glycowork\nv1.9', 'Welch\n+ flat', '+ variance\nmoderation', '+ implied\ncalls', 'Approach\n1'], [1] * 5)
    ax.set_ylabel('Estimated true positives')
    ax.set_yticks([0, 1], ['0', '1,000'])
    fig.layout()
    assert ax.xrot == 0.0 and 0.8 <= ax._tick_sizes()[0] / fig.pal.tick_size < 1.0


def test_a_color_bars_long_name_stays_on_the_page():
    for name in ('log2 fold change in flux share', 'log2 fold change in flux share, KO against WT'):
        fig, ax = vc.subplots(figsize = (4, 2.8), palette = 'poster')
        ax.heatmap(np.eye(4), colorbar = True, colorbar_label = name)
        box = next(e for e in fig.elements() if e.kind == 'colorbar').box
        # Its top tick label stands half a line over the bar
        assert box[3] <= ax.rect[1] + ax.rect[3] + 5 and box[1] >= 0


def test_edge_labels_stand_where_no_other_edge_runs():
    # Six reactions leave one node along a common trunk, where a label could belong to any of them
    graph = [('root', f'leaf {i}', {'diffs': f'Fuc(a1-{i})'}) for i in range(6)]
    fig, ax = vc.subplots(figsize = (9, 4), palette = 'lumen')
    ax.network(graph, edge_labels = 'diffs', layout = 'layered', direction = 'down')
    _, _, _, edges, notes, _ = network_plan(ax)
    with vc.text.family(fig.pal.font, *fig._type_range()):
        for i, (_, x, y, size) in enumerate(notes):
            w, h = vc.text.width(f'Fuc(a1-{i})', size), vc.text.CAP_HEIGHT * size
            for j, (steps, _, _) in enumerate(edges):
                px, py = vc.marks.traced(steps).T
                inside = ((px > x) & (px < x + w) & (py > y) & (py < y + h)).any()
                assert inside if i == j else not inside
    # The head of a thick edge stays in proportion to it
    fig, ax = vc.subplots(palette = 'lumen')
    ax.network([('a', 'b'), ('b', 'c')], edge_width = [1, 9], directed = True)
    thin, thick = [(math.hypot(*tips[0][2:]), lw) for _, tips, lw in network_plan(ax)[3]]
    assert thin[0] < thick[0] < 4 * thick[1]
    # Nothing left of a filtered network draws as nothing
    fig, ax = vc.network([])
    assert not ax.artists and '<svg' in fig.to_svg()
    # An edge breaks off for its label, so that a thick one does not run on between the letters
    gaps = []
    for label in ('binds', ''):
        fig, ax = vc.subplots(palette = 'poster')
        ax.network([('a', 'b')], edge_labels = [label], widths = (9, 9), edge_width = [1])
        gaps.append([v for v in fig.to_svg().split('\n') if 'fill="#FFFFFF" /></g>' in v and 'transform' not in v])
    assert [len(v) for v in gaps] == [1, 0]


def test_a_protein_track_settles_in_its_rows(tmp_path):
    # How much a row needs over its backbone follows from the page, which the first layout does not know yet
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'lumen')
    ax.protein(500, domains = [(1, 100, 'A'), (400, 500, 'B')], spans = [(20, 60, 'pep'), (40, 90, 'pep2')])
    svg = fig.to_svg()
    fig.save(tmp_path / 'track.svg')
    assert fig.to_svg() == svg and vc.open(tmp_path / 'track.svg').to_svg() == svg
    # A name that the chart gave its axis changes like one given by hand
    named = next(e for e in fig.elements() if e.kind == 'xname')
    assert fig.edit(named, text = 'Position').axes[0].xlabel == 'Position'
    # One motif needs no name
    ax.protein('ANVTANAT', motifs = 'N[^P][ST]')
    assert ax.artists[-1]['track']['marked'] == [(0, 'N[^P][ST]', [2, 6])]


def test_empty_axes_become_interactive_svgs():
    from xml.etree import ElementTree
    fig, ax = vc.subplots()
    ax.off()
    for svg in (fig.to_svg(interactive = True), fig.to_svg(themes = True)):
        assert ElementTree.fromstring(svg).tag.endswith('svg')


def test_a_table_keeps_its_columns_and_edits_find_their_place(tmp_path):
    pd = pytest.importorskip('pandas')
    data = pd.DataFrame({'day': [1, 2, 3, 1, 2, 3], 'count': [2, 4, 3, 5, 6, 9], 'site': list('aaabbb'), 'rest': 0})
    for draw in (lambda ax: ax.step('day', 'count', data = data), lambda ax: ax.step(data, 'day', 'count'),
                 lambda ax: ax.plot(data, 'day', 'count', hue = 'site')):
        fig, ax = vc.subplots(palette = 'lumen')
        draw(ax)
        svg = fig.to_svg()
        fig.save(tmp_path / 'table.svg')
        assert vc.open(tmp_path / 'table.svg').to_svg() == svg and 'rest' not in fig.to_code()
        for e in fig.elements():
            if e.kind == 'marks':
                assert fig.edit(e, color = 'a3').to_svg() != svg


def test_an_ecdf_of_many_values_stays_exact_to_the_page():
    v = np.exp(np.random.default_rng(4).normal(0, 2, 60_000))
    at = np.quantile(v, np.linspace(0.001, 0.999, 500))
    below = np.searchsorted(np.sort(v), at, side = 'right')
    for scale in ('linear', 'log'):
        fig, ax = vc.subplots(palette = 'lumen')
        ax.set_xscale(scale)
        # What is zero or below has no place on a logarithmic axis, but counts
        off = 2 * (scale == 'log')
        ax.ecdfplot(np.r_[v, [0.0, -1.0][:off]])
        true = (below + off) / (v.size + off)
        line = ax.artists[-1]
        assert 100 < len(line['x']) < 9000 and line['y'][0] == off / (v.size + off) and line['y'][-1] == 1
        assert np.abs(line['y'][np.searchsorted(line['x'], at, side = 'right') - 1] - true).max() <= 1 / 2000


@pytest.mark.parametrize('method', ['scatter', 'plot', 'lineplot', 'regplot', 'kdeplot', 'ecdfplot', 'hist'])
def test_a_group_takes_a_color_of_its_own_in_the_editor(method):
    pd = pytest.importorskip('pandas')
    x = np.random.default_rng(2).normal(size = (2, 30))
    data = pd.DataFrame({'x': x[0], 'y': x[1], 'site': ['one', 'two', 'three'] * 10})
    fig, ax = vc.subplots(palette = 'lumen')
    getattr(ax, method)(data, 'x', hue = 'site', **({} if method in ('kdeplot', 'ecdfplot', 'hist') else {'y': 'y'}))
    groups = {e.key: e for e in fig.elements() if e.kind == 'marks'}
    assert list(groups) == ['one', 'two', 'three'] and all(
        fig.properties(e)['color'] is None and 'label' not in fig.properties(e) for e in groups.values())
    edited = fig.edit(groups['two'], color = 'a3')
    assert edited._calls[0][3]['colors'] == {'one': 'a1', 'two': 'a3', 'three': 'a0'}
    assert edited.properties(groups['two'])['color'] == 'a3' and edited.edit(groups['two'], color = None).to_png(
        40) == fig.to_png(40) != edited.to_png(40)
    assert fig.edit(groups['two'], highlit = True).axes[0]._focus == {'two'}


def test_no_color_is_offered_that_would_do_nothing():
    fig, axes = vc.subplots(1, 3, palette = 'lumen')
    axes[0].scatter([1, 2], [3, 4], c = [5, 6])
    axes[1].bar(['p', 'q'] * 2, [1, 2, 3, 4], hue = ['h', 'h', 'i', 'i'])
    axes[2].network([('a', 'b')], hue = {'a': 'one', 'b': 'two'})
    assert not any('color' in fig.properties(e) for e in fig.elements() if e.kind == 'marks')


@pytest.mark.parametrize('method', ['boxplot', 'violinplot', 'barplot', 'pointplot', 'kdeplot', 'ecdfplot'])
def test_a_wide_table_keeps_every_column_it_draws(method, tmp_path):
    """A word that is also a column's name, such as highlight's, once threw the other columns out of the file."""
    pd = pytest.importorskip('pandas')
    wide = pd.DataFrame(np.random.default_rng(0).normal(5, 1, (20, 3)), columns = ['ctl', 'trt', 'h'])
    fig, ax = vc.subplots(palette = 'lumen')
    kwargs = {'colors': {'ctl': 'a1', 'trt': 'b1', 'h': 'a3'}} if method == 'ecdfplot' else {'highlight': 'trt'}
    getattr(ax, method)(wide, **kwargs, **({'orient': 'h'} if method in ('boxplot', 'barplot') else {}))
    fig.save(tmp_path / 'w.svg')
    assert vc.open(tmp_path / 'w.svg').to_svg() == fig.to_svg()
    space = {}
    exec(fig.to_code(), space)
    assert space['fig'].to_svg() == fig.to_svg()
    # A list of columns as an Index counts as naming them
    fig, ax = vc.subplots(palette = 'lumen')
    ax.plot(wide.assign(t = np.arange(20.0), rest = 'x' * 1000), x = 't', y = wide.columns[:2])
    fig.save(tmp_path / 'y.svg')
    assert vc.open(tmp_path / 'y.svg').to_svg() == fig.to_svg() and 'x' * 1000 not in fig.to_code()


def test_facets_give_a_level_one_marker_and_one_area():
    data = {'p': ['P1'] * 4 + ['P2'] * 4, 'x': range(8), 'y': range(8), 'kind': list('ababbccb')}
    for by in ('style', 'size'):
        _, axes = vc.facet(data, 'scatter', col = 'p', x = 'x', y = 'y', palette = 'lumen', **{by: 'kind'})
        given = [{i[0]: i[3:5] for i in ax.legend_items} for ax in axes]
        assert given[0]['b'] == given[1]['b'] and given[0]['b'] != given[0]['a']
    ax = vc.subplots()[1].scatter([1, 2], [1, 2], size = ['s', 'l'], sizes = {'s': 10, 'l': 90})
    assert sorted(float(np.max(a['s'])) for a in ax.artists) == [10.0, 90.0] or float(np.max(ax.artists[0]['s'])) == 90
    with pytest.raises(ValueError, match = 'sizes has nothing for l'):
        vc.subplots()[1].scatter([1, 2], [1, 2], size = ['s', 'l'], sizes = {'s': 10})


def test_facets_keep_places_and_bins():
    years = {'p': list('aabb'), 'year': [2000, 2010, 2001, 2010], 'n': [1, 2, 3, 4]}
    for kind, along in (('bar', 'x'), ('barh', 'y')):
        _, axes = vc.facet(years, kind, col = 'p', **{along: 'year', 'xy'.replace(along, ''): 'n'})
        assert [np.asarray(ax.artists[0]['x']).tolist() for ax in axes] == [[2000, 2010], [2001, 2010]]
    values = np.r_[np.linspace(0, 1, 50), np.linspace(0, 10, 50)]
    _, axes = vc.facet({'p': ['a'] * 50 + ['b'] * 50, 'v': values}, 'hist', col = 'p', x = 'v', bins = 10)
    first, second = (ax.artists[0] for ax in axes)
    assert np.allclose(first['x'], second['x']) and np.allclose(first['w'], second['w']) and len(first['x']) == 10
    with pytest.raises(ValueError, match = "no column 'nope'"):
        vc.facet(years, 'bar', col = 'p', x = 'year', y = 'nope')


def test_numbers_among_missing_ones_stay_numbers():
    pd = pytest.importorskip('pandas')
    given = [0, 1, 24, None]
    ax = vc.subplots()[1].lineplot(x = given, y = [1, 2, 3, 4])
    assert ax.artists[-1]['x'].tolist() == [0, 1, 24]
    wide = pd.DataFrame({'a': [1.0, 2.0, 3.0], 'b': pd.Series([1, None, 3], dtype = object)})
    assert [len(v) for v in vc.subplots()[1].barplot(wide).artists[0]['groups']] == [2, 2]
    for method in ('kdeplot', 'ecdfplot', 'hist'):
        getattr(vc.subplots()[1], method)([1.0, 2.0, pd.NA, 4.0])
    # A filtered column has no first entry by the label 0
    column = pd.Series(np.arange(20.0))
    for method in ('kdeplot', 'ecdfplot'):
        assert getattr(vc.subplots()[1], method)(column[column > 6]).artists


def test_mistakes_with_tables_raise_at_the_call():
    table = {'k': ['a', 'a', 'b'], 'v': [1, 2, 3], 'w': ['x', 'y', 'z']}
    for method, args, said in (
            ('lineplot', dict(x = 'k', y = 'v'), 'no table'), ('barplot', dict(x = 'k', y = 'v'), 'no table'),
            ('kdeplot', dict(x = 'v'), 'no table'), ('kdeplot', dict(x = 'k', y = 'v'), 'no table'),
            ('regplot', dict(x = 'k', y = 'v'), 'no table'), ('hist', dict(x = 'v'), 'no table'),
            ('bar', dict(x = 'k', height = 'v'), 'no table'), ('barh', dict(y = 'k', width = 'v'), 'no table'),
            ('fill_between', dict(x = 'k', y1 = 'v'), 'no table'),
            ('barplot', dict(data = table, x = 'k', y = 'w'), 'numbers, got text'),
            ('lineplot', dict(data = table, x = 'v', y = 'w'), 'numbers, got text'),
            ('bar', dict(data = table, x = 'k', y = 'v'), 'one value per bar, and a has 2'),
            ('barplot', dict(data = table, x = 'k', y = 'v', errorbar = ('sd', 2)), 'Only a confidence interval')):
        with pytest.raises(ValueError, match = said):
            getattr(vc.subplots()[1], method)(**args)


def test_columns_named_by_numbers_work_as_any(tmp_path):
    pd = pytest.importorskip('pandas')
    table = pd.DataFrame(np.arange(8.0).reshape(4, 2))
    fig, axes = vc.subplots(1, 3, palette = 'lumen')
    axes[0].plot(table)
    axes[1].scatter(table, x = 0, y = 1)
    axes[2].bar(table, x = 0, y = 1)
    assert len(axes[0].artists) == 2 and axes[1].artists[0]['y'].tolist() == [1, 3, 5, 7]
    assert axes[2].artists[0]['h'].tolist() == [1, 3, 5, 7] and list(table.columns) == [0, 1]
    fig.save(tmp_path / 'n.svg')
    assert vc.open(tmp_path / 'n.svg').to_svg() == fig.to_svg()
    assert len(vc.facet(table.assign(p = list('aabb')), 'scatter', col = 'p', x = 0, y = 1)[1]) == 2


def test_a_lone_interval_of_a_line_shows():
    """A band needs two neighbors, so an interval between points without one drew nothing."""
    ax = vc.subplots()[1].lineplot(x = [1, 1, 1, 2, 3, 3, 3], y = [1, 2, 3, 2, 3, 4, 5])
    kinds = {a['kind']: a for a in ax.artists}
    assert 'band' not in kinds and np.isfinite(kinds['interval']['lo']).tolist() == [True, False, True]
    ax.figure.to_svg()
    ax = vc.subplots()[1].lineplot(x = [1, 1, 2, 2, 3, 4, 4], y = [1, 2, 3, 2, 3, 4, 5])
    kinds = {a['kind']: a for a in ax.artists}
    assert np.isfinite(kinds['band']['y1']).tolist() == [True, True, False, False]
    assert np.isfinite(kinds['interval']['lo']).tolist() == [False, False, False, True]


def test_a_level_without_data_leaves_the_others_their_colors():
    pd = pytest.importorskip('pandas')
    hue = pd.Categorical(['a', 'b'] * 10, categories = ['a', 'none', 'b'])
    table = pd.DataFrame({'x': np.arange(20.0), 'y': np.random.default_rng(1).normal(size = 20), 'g': hue})
    for method, args in (('scatter', 'xy'), ('lineplot', 'xy'), ('regplot', 'xy'), ('kdeplot', 'x'), ('ecdfplot', 'x')):
        fig, ax = vc.subplots(palette = 'lumen')
        getattr(ax, method)(table, **{k: k for k in args}, hue = 'g')
        fig.to_svg()
        made = fig.edit(next(e for e in fig.elements() if e.kind == 'marks' and e.key == 'b'), color = 'a3')
        assert made._calls[0][3]['colors']['b'] == 'a3'


def test_a_hue_along_a_scale_keeps_the_sides_of_a_jointplot():
    rng = np.random.default_rng(3)
    _, axes = vc.jointplot(x = rng.normal(size = 30), y = rng.normal(size = 30), hue = rng.normal(size = 30))
    assert [len(ax.artists) > 0 for ax in axes] == [True] * 3
    assert sum(a['kind'] == 'density' for a in axes[1].artists) == 1


def test_dates_bound_a_density_along_their_own_axis():
    days = np.datetime64('2024-01-01') + np.arange(60)
    ax = vc.subplots()[1].kdeplot(y = days, clip = (np.datetime64('2024-01-05'), None))
    assert ax._dates == {'x': False, 'y': True}
    vc.subplots()[1].kdeplot(x = days, y = np.arange(60.0) ** 1.5, clip = ((np.datetime64('2024-01-05'), None), None))


def test_an_ecdf_counts_what_a_logarithmic_axis_leaves_out():
    for before in (True, False):
        ax = vc.subplots()[1]
        for step in (lambda: ax.set_xscale('log'), lambda: ax.ecdfplot([0, 0, 1, 10, 100]))[::1 if before else -1]:
            step()
        line = ax.artists[-1]
        at = np.searchsorted(line['x'], 1.0, side = 'right') - 1
        assert line['y'][at] == 0.6
        ax.figure.to_svg()


def test_a_number_clears_the_whisker_on_a_turned_axis_with_a_bracket():
    fig, ax = vc.subplots(palette = 'lumen')
    ax.barplot({'a': [3.0, 4.0, 5.0], 'b': [6.0, 7.0, 9.0]}, number = True)
    ax.bracket('a', 'b', 0.01)
    ax.invert_yaxis()
    fig.layout()
    whisker = next(a for a in ax.artists if a['kind'] == 'interval')
    with vc.text.family(fig.pal.font, *fig._type_range()):
        for i, _, _, y, size, _ in ax._number_spots(next(a for a in ax.artists if a['kind'] == 'numbers')):
            foot, head = sorted(float(ax._ty(whisker[k][i])) for k in ('lo', 'hi'))
            assert y >= head or y + vc.text.CAP_HEIGHT * size <= foot


@pytest.mark.parametrize('name', NAMES)
def test_one_grouping_as_color_shape_and_area_takes_one_entry_per_level(name):
    x, k = np.arange(9.0), list('abc') * 3
    ax = vc.subplots(palette = name)[1].scatter(x, x, hue = k, style = k, size = k, legend = 'right')
    assert [(i[0], i[4]) for i in ax.legend_items] == [('a', 20), ('b', 90), ('c', 160)]
    assert len({i[3] for i in ax.legend_items}) == len({i[1] for i in ax.legend_items}) == 3
    ax.figure.to_svg()
    ax = vc.subplots(palette = name)[1].scatter(x, x, style = k, size = k)
    assert [(i[0], i[4]) for i in ax.legend_items] == [('a', 20), ('b', 90), ('c', 160)]
    # Two groupings that differ in one point stay apart, each under its own name
    other = ['b', *k[1:]]
    ax = vc.subplots(palette = name)[1].scatter(x, x, hue = k, style = other)
    assert [i[0] for i in ax.legend_items] == ['Color', 'a', 'b', 'c', 'Shape', 'b', 'c', 'a']
    fig, _ = vc.facet({'x': x, 'k': k, 'p': list('ppppppqqq')}, 'scatter', col = 'p', x = 'x', y = 'x', hue = 'k',
                      style = 'k', palette = name)
    assert [e.key for e in fig.elements() if e.kind == 'legend' and e.key] == list('abc')


@pytest.mark.parametrize('method', ['boxplot', 'stripplot', 'violinplot', 'barplot', 'pointplot'])
def test_group_plots_take_their_columns_right_after_the_table(method, tmp_path):
    table = {'g': list('aabb') * 3, 'v': np.arange(12.0)}
    drawn = []
    for args, kwargs in (((table, 'g', 'v'), {}), (('g', 'v'), {'data': table}), ((table, ), {'x': 'g', 'y': 'v'})):
        fig, ax = vc.subplots(palette = 'lumen')
        getattr(ax, method)(*args, **kwargs)
        drawn.append(fig.to_svg())
    assert len(set(drawn)) == 1
    fig.save(tmp_path / 'g.svg')
    assert vc.open(tmp_path / 'g.svg').to_svg() == drawn[0]


def test_pandas_splits_by_the_column_it_names():
    """df.plot.hist(column = 'a', by = 'g'), as pandas' own manual calls it, met an error about its arguments."""
    pd = pytest.importorskip('pandas')
    table = pd.DataFrame(np.random.default_rng(0).normal(size = (60, 3)), columns = list('abc')).assign(
        g = list('xyz') * 20, h = list('pq') * 30)
    titles = lambda axes: [ax.title_text for ax in axes if ax.title_text]
    assert titles(table.plot.hist(column = 'a', by = 'g', backend = 'viscose')) == ['x', 'y', 'z']
    assert titles(table.plot.hist(column = ['a', 'b'], by = ['g', 'h'], backend = 'viscose')) == [
        'x, p', 'x, q', 'y, p', 'y, q', 'z, p', 'z, q']
    assert titles(table.plot.box(column = ['a', 'b'], by = ['g', 'h'], backend = 'viscose')) == ['a', 'b']
    assert len(table.plot.box(column = ['a', 'b'], backend = 'viscose').artists[0]['groups']) == 2
    assert len(table.plot.hist(column = 'a', backend = 'viscose').artists) == 1


def test_sets_come_as_a_table_with_gaps_and_counts_are_written_in_full():
    pd = pytest.importorskip('pandas')
    fig, ax = vc.subplots(palette = 'lumen')
    ax.venn(pd.DataFrame({'A': [1.0, np.nan, 0], 'B': [0, 1.0, np.nan]}))
    assert '1 in A alone, 1 in B alone, 0 in A and B' in fig.alt_text
    for wrong in ({'A': ['yes', 'no'], 'B': ['no', 'yes']}, {'A': [1, -1], 'B': [1, 0]}):
        with pytest.raises(ValueError, match = 'A table of sets says by yes or no'):
            vc.subplots()[1].venn(pd.DataFrame(wrong))
    for count in (math.nan, math.inf):
        with pytest.raises(ValueError, match = 'from 0 on, got'):
            vc.subplots()[1].venn({('A', ): count, ('B', ): 4})
    said = lambda fig: {op.get('text') for op in fig._canvas().ops} | set(fig.alt_text.replace(',', '').split())
    fig, ax = vc.subplots(palette = 'lumen')
    ax.venn({('A', ): 100000, ('B', ): 3, ('A', 'B'): 12})
    assert {'100000', '12', '3'} <= said(fig)
    fig, ax = vc.subplots(palette = 'lumen')
    ax.venn({('A', ): 0.1, ('B', ): 0.2, ('A', 'B'): 0.7})
    assert '0.8' in fig.to_svg() + fig.alt_text and '0.7999' not in fig.to_svg() + fig.alt_text
    for colors in (['none', 'a1'], [None, 'none']):
        with pytest.raises(ValueError, match = 'fills its circles'):
            vc.subplots()[1].venn({'A': {1, 2}, 'B': {2, 3}}, colors = colors)


@pytest.mark.parametrize('name', NAMES)
def test_circles_hold_their_size_beside_long_names_and_an_empty_set(name):
    def circles(sets, **kwargs):
        fig, ax = vc.subplots(palette = name, **kwargs)
        ax.venn(sets)
        fig.to_svg()
        return ax, ax.artists[0]['_plan'][1]
    long = {'A very long name of a set of glycans': {1, 2}, 'Another very long name of glycans': {2, 3}}
    ax, (found, labels) = circles(long, figsize = (5, 4))
    assert max(r for _, _, r in found) > 0.18 * ax.rect[3]
    fig = ax.figure
    with vc.text.family(fig.pal.font, *fig._type_range()):
        spans = {}
        for s, x, y, size, ha, rgb, bold, _, k in labels:
            if bold:
                tw = vc.text.width(s, size, fig.pal.title_bold)
                left = x - {'left': 0.0, 'center': tw / 2, 'right': tw}[ha]
                spans.setdefault(k, []).append((left, left + tw))
                assert left > -0.5 and left + tw < fig.width + 0.5
    (a, b), (c, d) = ((min(v[0] for v in spans[k]), max(v[1] for v in spans[k])) for k in (0, 1))
    assert b < c or d < a
    # One word that fits no page is cut, and the circles stay on it
    ax, (found, _) = circles({'Pneumonoultramicroscopicsilicovolcanoconiosis': range(50), 'B': range(30, 90)},
                             figsize = (3, 2.4))
    x0, y0, w, h = ax.rect
    assert all(r > 5 and x0 - 1 <= x - r and x + r <= x0 + w + 1 for x, _, r in found)
    _, (found, _) = circles({'A': {1, 2}, 'B': set()})
    assert found[0][2] == pytest.approx(found[1][2])


def test_overlaps_go_by_their_sets_in_any_order():
    sets = {'A': range(100), 'B': range(50, 180)}
    # The alt text names the combination as asked, and the names of gradients and shadows come from the alt text
    untold = lambda fig: re.sub('<desc.*?</desc>|grad[0-9a-z]+', '', fig.to_svg())
    one, other, plain = (untold(vc.upset(sets, highlight = v, palette = 'lumen')[0]) for v in (
        'A and B', 'B and A', None))
    assert one == other != plain
    drawn = []
    for held in ('A and B', 'B and A'):
        fig, ax = vc.subplots(palette = 'lumen')
        ax.venn(sets, highlight = held)
        drawn.append(untold(fig))
    fig, ax = vc.subplots(palette = 'lumen')
    ax.venn(sets)
    assert drawn[0] == drawn[1] != untold(fig)
    with pytest.raises(ValueError, match = 'found no set or combination'):
        vc.upset(sets, highlight = 'A and C')


def test_an_edge_without_an_end_leaves_its_node():
    pd = pytest.importorskip('pandas')
    table = pd.DataFrame({'source': ['a', 'b', 'c'], 'target': ['b', np.nan, np.nan], 'l': ['p', None, np.nan]})
    fig, _ = vc.network(table, edge_labels = 'l', palette = 'lumen')
    assert fig.alt_text.startswith('A network of 3 nodes and 1 edge: ') and 'nan' not in fig.alt_text + fig.to_svg()
    # A table's ends are its first two columns unless it has both a source and a target
    fig, _ = vc.network(pd.DataFrame({'protein': ['a', 'b'], 'source': ['x', 'y']}), palette = 'lumen')
    assert '4 nodes and 2 edges' in fig.alt_text
    for kwargs in ({'size': [1, 2, math.inf]}, {'edge_width': [1, math.inf]}):
        fig, ax = vc.subplots()
        ax.network([('a', 'b'), ('b', 'c')], **kwargs)
        fig.to_svg()


def test_edges_between_the_same_nodes_stand_apart_unless_they_are_one():
    nx = pytest.importorskip('networkx')
    graph = nx.MultiGraph()
    graph.add_edge('a', 'b', w = 1)
    graph.add_edge('b', 'a', w = 1)
    assert '2 edges' in vc.network(graph, edge_width = 'w', palette = 'lumen')[0].alt_text
    graph = nx.MultiDiGraph()
    for said in 'xyz':
        graph.add_edge('a', 'b', l = said)
    graph.add_edge('b', 'a', l = 'back')
    fig, ax = vc.network(graph, layout = 'spring', edge_labels = 'l', palette = 'lumen')
    edges, notes = network_plan(ax)[3:5]
    assert len({tuple(steps[1][:2]) for steps, _, _ in edges}) == 4
    assert len({(round(x), round(y)) for _, x, y, _ in notes}) == 4
    # Listed from either end, with one value for each as listed
    fig, ax = vc.subplots(palette = 'lumen')
    ax.network([('a', 'b'), ('b', 'a'), ('b', 'c')], edge_labels = ['p', 'p', 'q'])
    net = drawn(ax, 'nodes')[0]['net']
    assert net['pairs'] == [(0, 1), (1, 2)] and net['notes'] == ['p', 'q']
    for key in (('a', 'b'), ('b', 'a')):
        ax = vc.subplots()[1]
        ax.network([('b', 'a')], edge_labels = {key: 'x'})
        assert drawn(ax, 'nodes')[0]['net']['notes'] == ['x']


def test_a_loops_label_stands_beside_its_loop_within_the_page():
    fig, ax = vc.subplots(palette = 'lumen', figsize = (5, 4))
    ax.network([('a', 'b'), ('a', 'a')], edge_labels = ['x', 'autophosphorylation'])
    _, _, _, edges, notes, _ = network_plan(ax)
    loop = max(v for step in edges[1][0] for v in step[::2])
    with vc.text.family(fig.pal.font, *fig._type_range()):
        _, x, _, size = notes[1]
        right = x + vc.text.width('autophosphorylation', size, fig.pal.text_bold)
    # The curve reaches less far than the points that bend it
    assert x < loop < right <= ax.rect[0] + ax.rect[2] + 1


def test_edges_in_a_set_come_out_in_one_order():
    made = [vc.network(v, palette = 'lumen')[0].to_svg() for v in (
        {('b', 'c'), ('a', 'b'), ('c', 'd')}, [('a', 'b'), ('b', 'c'), ('c', 'd')])]
    assert made[0] == made[1]


def test_diagrams_from_sets_come_out_the_same_in_every_run():
    """The order of a set changes with each start of Python, and the drawing must not."""
    code = ('import hashlib, viscose as vc\n'
            'W = ["alpha", "beta", "gamma", "delta", "eps", "zeta"]\n'
            'pairs = set(zip(W, W[1:]))\n'
            'for draw in (lambda ax: ax.network(pairs), lambda ax: ax.network({"nodes": set(W), "edges": [W[:2]]}),\n'
            '             lambda ax: ax.protein("N" * 200, sites = {"N10", "N50", "N51", "N120"}),\n'
            '             lambda ax: ax.venn({"A": set(W[:4]), "B": set(W[2:])}, highlight = {"A", "B"})):\n'
            '    fig, ax = vc.subplots(palette = "lumen")\n'
            '    draw(ax)\n'
            '    print(hashlib.md5((fig.to_svg() + fig.to_code()).encode()).hexdigest())\n')
    told = {subprocess.run([sys.executable, '-c', code], capture_output = True, text = True, check = True, env = {
        **os.environ, 'PYTHONHASHSEED': seed, 'VISCOSE_NO_VIEWER': '1'}).stdout for seed in ('0', '1', '2')}
    assert len(told) == 1


def test_large_networks_take_seconds():
    rng = np.random.default_rng(1)
    edges = [(int(rng.integers(v)), v) for v in range(1, 300)] + [tuple(sorted(v)) for v in rng.choice(300, (300, 2))
                                                                   .tolist() if v[0] != v[1]]
    for layout in ('spring', 'layered'):
        start = time.perf_counter()
        vc.network(edges, layout = layout, figsize = (8, 8), palette = 'lumen')[0].to_svg()
        # About a second on a desktop, and a minute and more before
        assert time.perf_counter() - start < 20


def test_a_protein_shows_what_lies_within_its_limits_either_way_around():
    fig, ax = vc.subplots(palette = 'lumen', figsize = (8, 3))
    ax.protein(300, sites = [20, 150, 290], domains = [(50, 150, 'Fc')])
    ax.set_xlim(100, 200)
    fig.to_svg()
    pins = ax.artists[0]['track']['_plan'][1]['pins']
    assert [p is not None for p in pins] == [False, True, False]
    fig, ax = vc.subplots(palette = 'lumen', figsize = (8, 3))
    ax.protein(300, sites = [20, 150], domains = [(50, 150, 'Fc')], spans = [(200, 250, 'Tail')])
    ax.invert_xaxis()
    fig.to_svg()
    plan = ax.artists[0]['track']['_plan'][1]
    assert plan['pins'][0][0] > plan['pins'][1][0] and plan['fits']
    assert ax.rect[0] <= ax._reach(50, 150)[0] < ax._reach(50, 150)[1] <= ax.rect[0] + ax.rect[2]


@pytest.mark.parametrize('palette', list(vc.palettes))
def test_domains_are_as_tall_as_their_names_on_a_small_page(palette):
    fig, ax = vc.subplots(figsize = (12, 2.6), palette = palette)
    ax.protein(166, [(8, 60, 'Helix A'), (92, 150, 'Helix B')], {38: 'A', 83: 'B'})
    small = fig.for_medium(vc.Medium('card', 155, 11, min_type = 9))
    small.to_svg()
    own = small.axes[0]
    plan, pitch = own._track_plan(own.artists[0]['track']), abs(float(own._ty(1.0) - own._ty(0.0)))
    assert plan['size'] >= small._type_range()[1] - 1e-9 and 2 * plan['half'] > 1.5 * plan['size']
    assert plan['up'] + plan['down'] <= pitch + 0.1


def test_a_site_named_by_its_letter_keeps_it_along_a_length():
    fig, ax = vc.subplots(figsize = (6, 3))
    ax.protein(380, sites = ['N36', 68, 'S103'])
    assert all(f'|{v}|' in written(fig) for v in ('N36', '68', 'S103'))


def test_motifs_come_per_protein_and_with_flags():
    chains = {'P1': 'NASNGT' * 9, 'P2': 'NGSAAA' * 9}
    marked = lambda ax: [(row, name, len(starts)) for row, name, starts, *_ in ax.artists[0]['track']['marked']]
    for motifs in ({'P1': {'Sequon': 'N[^P][ST]'}, 'P2': {'Sequon': 'N[^P][ST]'}}, {'Sequon': 'N[^P][ST]'}):
        ax = vc.subplots()[1]
        ax.protein(chains, motifs = motifs)
        assert marked(ax) == [(0, 'Sequon', 18), (1, 'Sequon', 9)]
    ax = vc.subplots()[1]
    ax.protein('NGT' * 20, motifs = '(?i)n[^p][st]')
    assert [v[2] for v in marked(ax)] == [20]
    with pytest.raises(ValueError):
        vc.subplots()[1].protein('NGT' * 20, motifs = 'N[^P')
    with pytest.raises(ValueError, match = 'hue names residue 10'):
        vc.subplots()[1].protein(300, sites = [5, 9], hue = {5: 'p', 10: 'q'})


def test_an_enlarged_part_takes_its_heights_from_what_shows_in_it():
    fig, ax = vc.subplots(palette = 'lumen')
    ax.plot([0, 100], [0, 100])
    inset = ax.inset(xlim = (40, 60))
    fig.layout()
    assert inset.ylim == pytest.approx((39, 61))
    fig, ax = vc.subplots(palette = 'lumen')
    ax.scatter([1, 2, 3, 90], [1, 2, 3, 90])
    ax.errorbar([1, 2, 3, 90], [1, 2, 3, 90], [0.1, 0.2, 0.3, 40])
    inset = ax.inset(xlim = (0, 4))
    fig.layout()
    assert 0.5 < inset.ylim[0] < 0.9 and 3.3 < inset.ylim[1] < 3.6
    for change in ('set_yscale', 'set_xscale', 'invert_yaxis', 'invert_xaxis'):
        with pytest.raises(ValueError, match = 'enlarges a part'):
            getattr(inset, change)(*['log'] * change.startswith('set'))


def test_insets_keep_clear_of_each_other_and_of_names_beside_lines(tmp_path):
    fig, ax = vc.subplots(palette = 'lumen', figsize = (5, 4))
    ax.scatter(np.arange(20), np.arange(20) ** 2)
    a, b = ax.inset(xlim = (2, 5)), ax.inset(xlim = (10, 12))
    fig.save(tmp_path / 'a.svg')
    fig.save(tmp_path / 'b.svg')
    assert (tmp_path / 'a.svg').read_bytes() == (tmp_path / 'b.svg').read_bytes()
    (l, b0, r, t), (k, c, s, u) = a._ground, b._ground
    assert r <= k + 1 or s <= l + 1 or t <= c + 1 or u <= b0 + 1
    fig, ax = vc.subplots(palette = 'lumen', figsize = (5, 4))
    ax.plot([0, 10], [0, 9], label = 'Series one')
    ax.legend()
    ax.inset(rect = (0.55, 0.4, 0.45, 0.6)).plot([0, 1], [1, 0])
    fig.layout()
    [left, *_] = next(v for a, v in ((a, ax._boxes({id(b) for b in ax.artists if b is not a})) for a in ax.artists)
                      if a.get('direct') == 'end')[0]
    sheets = [[x for step in op['path'] for x in step[1::2]] for op in fig._canvas().ops if op['kind'] == 'path' and
              op['fill'] and op['fill_rgb'] == vc.palettes['lumen'].color('paper')]
    # The first lies under the marks of the axes, and the last over them
    sheet = [v for v in sheets if 50 < max(v) - min(v) < 0.9 * fig.width][-1]
    assert 0 < min(sheet) < left and left - 3 < max(sheet) < left


def test_polar_axes_take_a_linear_turn_and_name_the_hours_of_a_day():
    fig, ax = vc.subplots(palette = 'lumen')
    ax.set_polar(24, top = 12)
    ax.scatter([3], [1])
    fig.layout()
    assert ax.xlabels == ['12', '15', '18', '21', '0', '3', '6', '9']
    with pytest.raises(ValueError, match = 'linear'):
        ax.set_xscale('log')
    ax.set_yscale('log')
    fig.to_svg()
    fig, ax = vc.subplots()
    ax.plot([1, 2, 3], [1, 2, 3])
    inset = ax.inset(xlim = (1, 2))
    for wrong in (ax, inset):
        with pytest.raises(ValueError, match = 'no inset that enlarges'):
            wrong.set_polar(24)


def test_a_line_that_leaves_polar_axes_ends_at_their_rim():
    def farthest(draw):
        fig, ax = vc.subplots(palette = 'poster', figsize = (4, 4))
        ax.set_polar(24)
        draw(ax)
        ax.set_ylim(0, 6)
        x0, y0, w, h = (fig.layout(), ax.rect)[1]
        reached = 0.0
        for op in fig._canvas().ops:
            if op.get('mark') and op['kind'] == 'path':
                m = op['ctm']
                for step in op['path']:
                    for x, y in zip(step[1::2], step[2::2]) if isinstance(step[0], str) else zip(step[::2], step[1::2]):
                        reached = max(reached, math.hypot(m[0] * x + m[2] * y + m[4] - x0 - w / 2,
                                                          m[1] * x + m[3] * y + m[5] - y0 - h / 2))
        return reached, min(w, h) / 2
    for draw in (lambda ax: ax.vlines([3], 0, [8]), lambda ax: ax.plot([3, 3], [0, 8])):
        reached, rim = farthest(draw)
        assert 0.9 * rim < reached < rim + 6


def test_limits_left_open_keep_a_turned_axis_turned():
    fig, ax = vc.subplots(palette = 'lumen')
    ax.plot([0, 1, 2], [0, 1, 2])
    ax.invert_yaxis()
    ax.invert_xaxis()
    ax.set_xlim(None, None)
    ax.set_ylim(None, None)
    fig.layout()
    assert ax.xlim[0] > ax.xlim[1] and ax.ylim[0] > ax.ylim[1]


def test_axes_over_a_protein_come_out_the_same_as_a_copy():
    fig = vc.Figure(8, 5, 'lumen')
    ax = fig.add_subplot(2, 1, 1)
    ax.protein(100)
    fig.add_subplot(2, 1, 2, sharex = ax).bar([2, 5], [1, 2])
    assert fig.to_svg() == fig.in_palette('lumen').to_svg()


def test_brackets_leave_with_the_groups_they_join():
    """Taking out a box plot under a bracket met an error about its groups, in the editor too."""
    groups = {'u': [1, 2, 3], 'v': [2, 3, 4]}
    fig, ax = vc.subplots(palette = 'lumen')
    ax.boxplot(groups)
    ax.bracket('u', 'v', 0.01)
    marks_of = lambda fig: [e for e in fig.elements() if e.kind == 'marks']
    bare = fig.edit(marks_of(fig)[0], shown = False)
    assert not [call for call in bare._calls if call[1] in ('boxplot', 'bracket')]
    bare.to_svg()
    # Where another plot gives the same groups, they stay
    fig, ax = vc.subplots(palette = 'lumen')
    ax.boxplot(groups)
    ax.stripplot(groups)
    ax.bracket('u', 'v', 0.01)
    left = fig.edit(marks_of(fig)[0], shown = False)
    assert [call[1] for call in left._calls] == ['stripplot', 'bracket']
    left.to_svg()


@pytest.mark.parametrize('name', NAMES)
@pytest.mark.parametrize('layout', ['down', 'right', 'spring', 'circle'])
def test_loops_and_names_stand_clear_of_edges(name, layout):
    fig, ax = vc.subplots(palette = name, figsize = (5, 4))
    flow = {'direction': layout, 'layout': 'layered'} if layout in ('down', 'right') else {'layout': layout}
    ax.network([('Lactase', 'Kinase one'), ('Kinase one', 'End'), ('End', 'Lactase'), ('Kinase one', 'Kinase one'),
                ('End', 'End')], directed = True, edge_labels = ['cuts', 'makes', 'turns', 'itself', 'folds'], **flow)
    nodes, labels, borders, edges, notes, _ = network_plan(ax)
    x0, y0, w, h = ax.rect
    with vc.text.family(fig.pal.font, *fig._type_range()):
        widths = [vc.text.width(s, size, fig.pal.text_bold) for s, (*_, size) in zip(
            ('cuts', 'makes', 'turns', 'itself', 'folds'), notes)]
        names = [(x, y, x + vc.text.width(s, size, fig.pal.text_bold), y + CAP_HEIGHT * size) for s, (_, x, y, size, _)
                 in zip(('Lactase', 'Kinase one', 'End'), labels)]
    traced = [marks.traced(steps) for steps, _, _ in edges]
    for j, line in enumerate(traced):
        # No edge, its head included, runs through a name, nor off the axes
        line = np.concatenate([line, [(tx, ty) for tx, ty, _, _ in edges[j][1]]])
        assert (line[:, 0] > x0 - 1).all() and (line[:, 0] < x0 + w + 1).all()
        assert (line[:, 1] > y0 - 1).all() and (line[:, 1] < y0 + h + 1).all()
        for l, b, r, t in names:
            assert not ((line[:, 0] > l) & (line[:, 0] < r) & (line[:, 1] > b) & (line[:, 1] < t)).any()
    for j, home in ((3, 1), (4, 2)):
        _, x, y, size = notes[j]
        box = x, y, x + widths[j], y + CAP_HEIGHT * size
        assert box[2] <= x0 + w + 1 and not any(box[0] < r and l < box[2] and box[1] < t and b < box[3]
                                                for l, b, r, t in names)
        # Its loop passes the label, and no other edge runs through the loop
        assert abs(traced[j][:, 0].max() - box[0]) < 15
        (l, b), (r, t) = traced[j].min(0), traced[j].max(0)
        middle = np.array([(l + r) / 2, (b + t) / 2])
        for other in (v for i, v in enumerate(traced) if i != j):
            assert np.hypot(*(other - middle).T).min() > 0.2 * min(r - l, t - b)


def test_loops_of_one_node_list_their_labels():
    fig, ax = vc.subplots(palette = 'lumen')
    ax.network([('a', 'a', {'l': s}) for s in ('one', 'two', 'three')] + [('a', 'b', {'l': 'x'})], directed = True,
               edge_labels = 'l', layout = 'spring')
    notes = network_plan(ax)[4][:3]
    assert len({round(x) for _, x, _, _ in notes}) == 1
    heights = sorted(y for _, _, y, _ in notes)
    assert min(np.diff(heights)) > CAP_HEIGHT * notes[0][3]


@pytest.mark.parametrize('name', NAMES)
def test_arrows_stop_at_a_name_from_every_side(name):
    for turn in np.linspace(0, math.tau, 48, endpoint = False):
        fig, ax = vc.subplots(palette = name, figsize = (5, 4))
        spots = {'a': (math.cos(turn), math.sin(turn)), 'Kinase': (0, 0)}
        ax.network([('a', 'Kinase')], directed = True, layout = spots)
        (_, (_, x, y, size, _)), ((steps, tips, _), ) = [network_plan(ax)[i] for i in (1, 3)]
        with vc.text.family(fig.pal.font, *fig._type_range()):
            right, top = x + vc.text.width('Kinase', size, fig.pal.text_bold), y + CAP_HEIGHT * size
        # The whole head, from where the line ends to its tip
        px, py = np.linspace(steps[-1][-2:], tips[0][:2], 40).T
        assert not ((px > x) & (px < right) & (py > y) & (py < top)).any()


def test_symmetric_networks_lie_the_same_on_every_machine():
    from viscose import layouts
    real, rng = np.linalg.eigh, np.random.default_rng(3)
    def another(matrix):
        """Axes of equal length turned any way, and any axis the other way around, which is as right an answer."""
        values, vectors = real(matrix)
        for v in np.unique(values.round(6)):
            alike = np.flatnonzero(values.round(6) == v)
            vectors[:, alike] = vectors[:, alike] @ np.linalg.qr(rng.normal(size = (len(alike), len(alike))))[0]
        return values, vectors
    rings = {n: [(i, (i + 1) % n) for i in range(n)] for n in (3, 4, 5, 6, 9)}
    stars = [(n + 1, [(0, i) for i in range(1, n + 1)]) for n in (3, 4, 6)]
    cube = [(i, i ^ b) for i in range(8) for b in (1, 2, 4) if i < i ^ b]
    for n, edges in [*rings.items(), *stars, (8, cube), (5, rings[5][:-1]), (5, rings[3] + [(2, 3), (3, 4)])]:
        spots = layouts.sprung(n, edges)
        for _ in range(5):
            with patch('numpy.linalg.eigh', another):
                assert np.allclose(layouts.sprung(n, edges), spots, atol = 1e-6)
    for n, edges in rings.items():
        # As a circle layout does, from the top and clockwise
        spots = layouts.sprung(n, edges)
        assert spots[0, 1] == spots[:, 1].max() and spots[1, 0] > spots[0, 0] > spots[-1, 0]


def _cohort(seed = 0, groups = ('WT', 'KO', 'Rescue'), n = 12, shift = 0.0):
    """A table of `n` samples in each of some groups, as one version of an experiment's data, with its random state."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    group = np.repeat(groups, n)
    x, y = rng.normal(size = (2, len(group)))
    return pd.DataFrame({'group': group, 'sex': np.tile(['m', 'f'], len(group) // 2), 'x': x,
                         'y': y + 3 + shift * (group == 'KO'),
                         'gene': [f'GENE{i}' for i in range(len(group))]})


def _quiet(call):
    """What a call gives, and what it warned of."""
    with warnings.catch_warnings(record = True) as said:
        warnings.simplefilter('always')
        out = call()
    return out, '\n'.join(str(w.message) for w in said)


@pytest.mark.parametrize('name', NAMES)
def test_a_figure_drawn_again_from_the_same_data_is_the_same(name, tmp_path):
    data = _cohort()
    wide = data.pivot_table(index = 'group', columns = 'sex', values = 'y')
    sets = {k: set(v.index[v.y > 2.5] % 12) for k, v in data.groupby('group')}
    def box(ax):
        ax.boxplot(data, 'group', 'y', hue = 'sex')
        ax.bracket('WT', 'KO', 0.01)
        ax.text('KO', 6, 'a')
    def points(ax):
        ax.scatter(data = data, x = 'x', y = 'y', hue = 'group', names = 'gene', annotate = ['GENE3'])
        ax.annotate('GENE5', (data.x[5], data.y[5]), offset = (8, 4))
        ax.set_xlim(-1, 1)
    draws = [(box, data), (points, data), (lambda ax: ax.barplot(data, 'group', 'y'), data),
             (lambda ax: ax.heatmap(wide, yticklabels = ['A', 'B', 'C']), wide), (lambda ax: ax.venn(sets), sets)]
    figs = []
    for draw, table in draws:
        fig, ax = vc.subplots(palette = name, figsize = (4, 3))
        draw(ax)
        figs.append((fig, table))
    figs.append((vc.facet(data, 'boxplot', col = 'sex', x = 'group', y = 'y', palette = name)[0], data))
    figs.append((vc.upset(sets, palette = name)[0], sets))
    figs.append((vc.clustermap(wide, palette = name, figsize = (4, 4))[0], wide))
    for fig, table in figs:
        drawn = fig.to_svg()
        fig.save(tmp_path / 'f.svg')
        for f in (fig, vc.open(tmp_path / 'f.svg')):
            again, said = _quiet(lambda: f.with_data(table))
            assert again.to_svg() == drawn and not said
        assert vc.compare(fig, tmp_path / 'f.svg') == []
    page = vc.compose([[figs[0][0], figs[5][0]], [figs[7][0], figs[1][0]]], palette = name)
    assert page.with_data(data, wide).to_svg() == page.to_svg() == page.with_data(a = data, c = wide).to_svg()


def test_groups_keep_their_order_and_colors_in_new_data():
    old, new = _cohort(), _cohort(1, ('New', 'KO', 'WT'))
    fig, axes = vc.subplots(1, 3, palette = 'lumen', figsize = (12, 4))
    axes[0].boxplot(old, 'group', 'y')
    axes[1].scatter(data = old, x = 'x', y = 'y', hue = 'group')
    axes[2].boxplot(old, 'group', 'y', order = ['KO', 'WT'], colors = {'KO': 'b1', 'WT': 'a2'})
    again = fig.with_data(new)
    from viscose.revision import _shades
    assert list(again.axes[0]._cats['x']) == ['WT', 'KO', 'New']
    was, now = (_shades(f, 0) for f in (fig, again))
    assert (now['WT'], now['KO']) == (was['WT'], was['KO']) and now['New'] not in (was['WT'], was['KO'])
    # The same group has the same color everywhere, and an order that left a group out goes on choosing
    assert _shades(again, 1) == now
    assert list(again.axes[2]._cats['x']) == ['KO', 'WT']
    assert _shades(again, 2) == _shades(fig, 2)
    # A group that comes back has its color again
    assert _shades(again.with_data(old), 0)['KO'] == was['KO']


def test_labels_follow_their_points_and_texts_stay_above_their_groups():
    old, new = _cohort(), _cohort(1, ('KO', 'WT'), shift = 3).iloc[::-1].reset_index(drop = True)
    fig, (a, b) = vc.subplots(1, 2, palette = 'poster', figsize = (8, 4))
    a.scatter(data = old, x = 'x', y = 'y', names = 'gene')
    for i, said in ((5, 'GENE5'), (7, 'the seventh'), (30, 'GENE30')):
        a.annotate(said, (old.x[i], old.y[i]))
    b.boxplot(old, 'group', 'y')
    for i, k in enumerate(('WT', 'KO', 'Rescue')):
        b.text(i, old.y[old.group == k].max() + 0.2, k.lower())
    again, said = _quiet(lambda: fig.with_data(new))
    placed = {c[2][0]: c[2][1] for c in again._calls if c[1] == 'annotate'}
    assert set(placed) == {'GENE5', 'the seventh'}
    for name, gene in (('GENE5', 'GENE5'), ('the seventh', 'GENE7')):
        row = new[new.gene == gene].iloc[0]
        assert placed[name] == (row.x, row.y)
    texts = {c[2][2]: c[2][:2] for c in again._calls if c[1] == 'text'}
    for name, k in (('wt', 'WT'), ('ko', 'KO')):
        top = new.y[new.group == k].max()
        assert texts[name][0] == again.axes[1]._cats['x'][k] and top < texts[name][1] < top + 1
    assert set(texts) == {'wt', 'ko'} and "'GENE30' was left out" in said and "'rescue' was left out" in said


def test_brackets_leave_unless_the_new_data_give_theirs():
    old, new = _cohort(), _cohort(1, shift = 2)
    fig, ax = vc.subplots(palette = 'lumen')
    ax.boxplot(old, 'group', 'y')
    ax.bracket('WT', 'KO', 0.01)
    ax.bracket(1, 2, '**')
    def brackets(f):
        return [a['s'] for ax in f.axes for a in ax.artists if a['kind'] == 'bracket']
    again, said = _quiet(lambda: fig.with_data(new))
    assert brackets(again) == [] and "brackets = {('WT', 'KO'): ...}" in said and "{('KO', 'Rescue'): ...}" in said
    again, said = _quiet(lambda: fig.with_data(new, brackets = {('KO', 'WT'): 'ns', ('KO', 'Rescue'): 0.5}))
    assert brackets(again) == ['ns', 'p = 0.5'] and not said
    with pytest.raises(ValueError, match = 'No bracket joins'):
        fig.with_data(new, brackets = {('WT', 'Other'): 1})
    with pytest.raises(ValueError, match = 'brackets goes by'):
        fig.with_data(new, brackets = {'WT': 1})
    page = vc.compose([[fig, fig.in_palette('lumen')]])
    again, said = _quiet(lambda: page.with_data(new, brackets = {('b', 'WT', 'KO'): 'ns'}))
    assert brackets(again) == ['ns'] and "brackets = {('a', 'WT', 'KO'): ...}" in said
    with pytest.raises(ValueError, match = 'Several panels'):
        page.with_data(new, brackets = {('WT', 'KO'): 'ns'})
    # A panel whose data stay keeps its brackets
    assert len(brackets(_quiet(lambda: page.with_data(b = new))[0])) == 2


def test_edits_by_hand_come_along_to_the_figure_drawn_again(tmp_path):
    def draw(seed, n):
        rng = np.random.default_rng(seed)
        fig, ax = vc.subplots(palette = 'aura', figsize = (5, 4))
        x, y = rng.normal(size = (2, n))
        names = np.array([f'G{i}' for i in range(n)])
        ax.scatter(x[y < 1], y[y < 1], color = 'a3', names = names[y < 1], label = 'rest')
        ax.scatter(x[y >= 1], y[y >= 1], color = 'a1', names = names[y >= 1], label = f'up ({(y >= 1).sum()})')
        ax.annotate('G1', (x[1], y[1]))
        ax.annotate('G2', (x[2], y[2]))
        ax.set(title = f'{n} points', xlabel = 'x')
        ax.legend()
        return fig
    def part(fig, kind, name = ''):
        return next(e for e in fig.elements() if e.kind == kind and name in e.name)
    fig = draw(0, 60)
    fig = fig.edit(part(fig, 'title'), text = 'Secret, then public')
    fig = fig.edit(part(fig, 'marks', 'up'), color = 'b1').edit(part(fig, 'axes'), ylim = (-4, 9))
    fig = fig.edit(palette = 'ember')
    series = next(e for e in fig.elements() if e.kind in ('label', 'legend') and 'up' in e.name)
    fig = fig.edit(series, text = 'Secret series')
    fig = fig.edit(part(fig, 'title'), text = 'My title').edit(part(fig, 'xname'), text = 'Secret axis')
    fig = fig.edit(next(e for e in fig.elements() if e.key == 'Secret series'), text = 'q < 0.01')
    fig = fig.edit(part(fig, 'xname'), text = 'x')
    fig = fig.drag(part(fig, 'note', 'G1'), 30, 20).edit(part(fig, 'note', 'G2'), shown = False)
    fig = fig.edit(size = (4, 3))
    fig.save(tmp_path / 'old.pdf')
    draw(1, 80).save(tmp_path / 'new.pdf')
    again, said = _quiet(lambda: vc.open(tmp_path / 'old.pdf').with_data(tmp_path / 'new.pdf'))
    assert again.pal.name == 'ember' and again._base == (288.0, 216.0)
    assert again.axes[0]._title_raw == 'My title' and again.axes[0]._ylim == (-4, 9)
    calls = {c[1]: c for c in again._calls}
    assert [c[3]['color'] for c in again._calls if c[1] == 'scatter'] == ['a3', 'b1']
    assert sum(c[1] == 'annotate' for c in again._calls) == 1 and calls['annotate'][3]['pin']
    assert calls['annotate'][3]['offset'] == next(c for c in fig._calls if c[1] == 'annotate')[3]['offset']
    assert "'q < 0.01' was written by hand" in said and 'My title' not in said
    assert sum(len(a['x']) for a in again.axes[0].artists if a['kind'] == 'points') == 80
    # Edits are noted by marks of what they changed, so that no replaced text stays in the file
    source = repr(vc.open(tmp_path / 'old.pdf')._edits)
    assert 'Secret' not in source and '60 points' not in source and len(fig._edits) == 8
    assert b'Secret' not in (tmp_path / 'old.pdf').read_bytes()
    fig.save(tmp_path / 'old.svg')
    assert 'Secret' not in (tmp_path / 'old.svg').read_text(encoding = 'utf8')
    # The same figure drawn again takes every edit as it was
    drawn, said = _quiet(lambda: fig.with_data(draw(0, 60)))
    assert drawn.to_svg() == fig.to_svg() and not said
    with pytest.raises(ValueError, match = 'drawn from bare values'):
        fig.with_data(_cohort())


def test_an_edit_gives_way_to_the_next_and_leaves_no_text_behind():
    fig, ax = vc.subplots(palette = 'relief', figsize = (5, 4))
    ax.scatter([1, 2, 3], [1, 2, 3], names = ['A', 'B', 'C'], label = 's')
    ax.annotate('A', (1, 1))
    ax.annotate('B', (2, 2))
    ax.set(title = 'Before', xlabel = 'x', ylabel = 'y')
    ax.legend()
    fig.text(10, 10, 'foot')
    def part(f, kind, name = ''):
        return next(e for e in f.elements() if e.kind == kind and (name in e.name or name in str(e.key)))
    series = {e.kind for e in fig.elements() if e.key == 's'}.pop()
    for kind, hides in (('note', True), ('xtick', True), ('text', True), (series, False), ('title', False)):
        # Its text, then something else, then the thing again by its new text, and then another text or none
        f = fig.edit(part(fig, kind, 'A' if kind == 'note' else ''), text = 'Secret')
        f = f.edit(part(f, 'yname'), text = 'q').edit(part(f, 'note', 'B'), shown = False)
        named = part(f, kind, 'Secret' if kind != 'title' else '')
        f = (f.drag(named, 9, 9) if kind in ('note', 'text') else f.edit(named, color = 'b1') if kind == 'xtick' else
             f.edit(named, highlit = True) if kind == series else f)
        named = part(f, kind, 'Secret' if kind != 'title' else '')
        for last in [dict(text = 'Public')] + [dict(shown = False)] * hides:
            done = f.edit(named, **last)
            assert 'Secret' not in repr(done._edits) + repr(done._source()), (kind, last)
            again, said = _quiet(lambda: done.with_data(fig))
            assert again.to_svg() == done.to_svg() and not said, (kind, last)
    # The name of a series is one thing, by its marks and by its label, and so is the page's title
    f = fig.edit(part(fig, 'marks'), label = 'Secret', color = 'b1')
    f = f.edit(part(f, 'yname'), text = 'q')
    f = f.edit(part(f, series, 'Secret'), text = 'Public')
    assert 'Secret' not in repr(f._edits) and f.with_data(fig).to_svg() == f.to_svg()
    # The new name of a series is for that one alone
    other, bx = vc.subplots(palette = 'relief', figsize = (5, 4))
    bx.scatter([1, 2, 3], [1, 2, 3], label = 'another')
    again, said = _quiet(lambda: f.with_data(other))
    assert again._calls[0][3]['label'] == 'another' and "('Public') was left out" in said
    f = fig.edit(title = 'Secret')
    f = f.edit(part(f, 'yname'), text = 'q')
    assert 'Secret' not in repr(f.edit(part(f, 'suptitle'), text = 'Public')._edits)
    # A title by hand may be about the old data, which only other data make untrue
    f = fig.edit(part(fig, 'title'), text = 'Trial, 7 patients')
    other, bx = vc.subplots(palette = 'relief', figsize = (5, 4))
    bx.scatter([1, 2, 4], [1, 2, 3], label = 's')
    bx.set_title('Before')
    assert not _quiet(lambda: f.with_data(fig))[1]
    assert "'Trial, 7 patients' was written by hand" in _quiet(lambda: f.with_data(other))[1]


def test_figures_made_in_one_call_are_made_again_with_what_came_after():
    old, new = _cohort(), _cohort(1, ('WT', 'KO', 'New'))
    fig, _ = vc.facet(old, 'scatter', col = 'group', x = 'x', y = 'y', hue = 'sex', palette = 'lumen')
    fig.axes[1].axhline(3)
    fig.axes[2].axhline(4)
    again, said = _quiet(lambda: fig.with_data(new))
    assert [ax._title_raw for ax in again.axes] == ['WT', 'KO', 'New'] and "no 'Rescue'" in said
    assert [[a['v'] for a in ax.artists if a['kind'] == 'hline'] for ax in again.axes] == [[], [3], []]
    # A panel is known by the title that the data gave it, whatever was written over that by hand or by a call
    titles = [e for e in fig.elements() if e.kind == 'title']
    renamed = fig.edit(titles[1], text = 'Knockout')
    renamed.axes[0].set_title('Wild type')
    renamed = renamed.edit(next(e for e in renamed.elements() if e.kind == 'title' and e.axes == 0), text = 'Wild')
    again, said = _quiet(lambda: renamed.with_data(old))
    assert again.to_svg() == renamed.to_svg() and not said
    assert [ax._title_raw for ax in _quiet(lambda: renamed.with_data(new))[0].axes] == ['Wild', 'Knockout', 'New']
    told = ["Panel 'Wild': title: 'Wild', was 'WT'",
            "Panel 'Knockout': title: 'Knockout', was 'KO'"]
    assert vc.compare(fig, renamed) == told
    wide = old.pivot_table(index = 'group', columns = 'sex', values = 'y')
    fig, axes = vc.clustermap(wide, palette = 'lumen', yticklabels = ['Knockout', 'Rescued', 'Wild type'])
    again = fig.with_data(wide.iloc[[2, 0]] * 2)
    heat = next(a for ax in again.axes for a in ax.artists if a['kind'] == 'heat')
    assert sorted(heat['rows']) == ['Knockout', 'Wild type']
    assert np.nanmax(heat['m']) == wide.iloc[[0, 2]].max().max() * 2
    with pytest.raises(ValueError, match = 'row_linkage'):
        linked = vc.linkage(wide.to_numpy())
        vc.clustermap(wide, row_linkage = linked, palette = 'lumen')[0].with_data(wide)
    sets = {'A': {1, 2, 3}, 'B': {2, 3, 4}}
    again = vc.upset(sets, palette = 'lumen')[0].with_data({**sets, 'C': {3, 9}})
    assert any('C' in ax._cats['y'] for ax in again.axes)


def test_panels_of_a_page_take_new_data_by_their_letters(tmp_path):
    old, new = _cohort(), _cohort(1, shift = 2)
    def box(data):
        fig, ax = vc.subplots(palette = 'poster', figsize = (4, 3))
        ax.boxplot(data, 'group', 'y')
        return fig
    def bare(k):
        fig, ax = vc.subplots(palette = 'poster', figsize = (4, 3))
        ax.plot([1, 2, 3], [k, 2, 3])
        ax.set_title('Line')
        return fig
    page = vc.compose([[box(old), bare(1)], [vc.facet(old, 'barplot', col = 'sex', x = 'group', y = 'y')[0], box(old)]],
                      palette = 'couture', title = 'n = 36')
    page = page.edit(next(e for e in page.elements() if e.kind == 'title' and e.axes == 1), text = 'My line')
    page.save(tmp_path / 'page.svg')
    def tops(f, kind = 'box'):
        return [max(float(np.max(v)) for v in a['values']) for ax in f.axes for a in ax.artists if a['kind'] == kind]
    for f in (page, vc.open(tmp_path / 'page.svg')):
        again, said = _quiet(lambda: f.with_data(a = new, b = bare(9)))
        assert again.pal.name == 'couture' and again._base == page._base and "'n = 36'" in said
        assert tops(again)[0] == new.y.max() and tops(again)[-1] == old.y.max()
        line = next(a for a in again.axes[1].artists if a['kind'] == 'line')
        assert line['y'][0] == 9 and again.axes[1]._title_raw == 'My line'
        # One table for all plots that share it, in which the facet's hold some of its rows each
        again = _quiet(lambda: f.with_data(new))[0]
        assert tops(again)[0::len(tops(page)) - 1] == [new.y.max()] * 2 and len(again.axes) == 5
    with pytest.raises(ValueError, match = 'draws from 1 table'):
        page.with_data(new, old)
    with pytest.raises(ValueError, match = "no panel 'z'"):
        page.with_data(z = new)
    with pytest.raises(ValueError, match = 'not both'):
        page.with_data(new, a = new)


def test_edits_stay_with_their_panels_however_often_the_data_change():
    old, new = _cohort(), _cohort(1, ('KO', 'New'))
    def part(f, kind, axes = None, said = ''):
        return next(e for e in f.elements() if e.kind == kind and e.axes == axes and (
            kind != 'text' or said == f._texts[e.key]['s']))
    facets = vc.facet(old, 'scatter', col = 'group', x = 'x', y = 'y', palette = 'lumen')[0]
    box, ax = vc.subplots(palette = 'lumen')
    ax.boxplot(old, 'sex', 'y')
    ax.set_title('Box')
    box.text(8, 8, 'Secret note')
    box = box.edit(part(box, 'title', 0), text = 'Secret title')
    page = vc.compose([[facets], [box]], palette = 'aura')
    page = page.edit(part(page, 'title', 1), text = 'Knockout').edit(part(page, 'yname', 0), text = 'Value')
    page = page.edit(part(page, 'title', 3), text = 'Box').edit(part(page, 'text', said = 'Secret note'), text = 'Note')
    # A text changed on the page was to go from its panel's own edits too
    assert 'Secret' not in repr(page._edits) + repr(page._made) + repr(page._source())
    again, said = _quiet(lambda: page.with_data(old))
    assert again.to_svg() == page.to_svg() and not said
    # The panel renamed is the first one now, and the axis name at the edge stays there
    for data, titles in ((new, ['Knockout', 'New', 'Box']), (old, ['Knockout', 'WT', 'Rescue', 'Box'])):
        again = _quiet(lambda: again.with_data(a = data))[0]
        assert [ax._title_raw for ax in again.axes] == titles and again.axes[0].ylabel == 'Value'
        assert [t['s'] for t in again._texts if not t.get('lead')] == ['Note']
    # On a page within a page, a text changes at every level, also in its code
    outer = vc.compose([[page], [vc.subplots(palette = 'lumen')[0]]], palette = 'ember')
    edited = outer.edit(part(outer, 'text', said = 'Note'), text = 'Outer note')
    edited = edited.drag(part(edited, 'text', said = 'Outer note'), 5, 5)
    script = {}
    exec(edited.to_code(), script)
    assert script['fig'].to_svg() == edited.to_svg() == _quiet(lambda: edited.with_data(old))[0].to_svg()


def test_new_data_warn_of_what_was_about_the_old_and_wrong_data_raise():
    old, new = _cohort(), _cohort(1, shift = 4)
    fig, ax = vc.subplots(palette = 'lumen')
    ax.boxplot(old, 'group', 'y', highlight = ['Rescue'])
    ax.axhline(float(old.y.mean()))
    ax.text(0.1, 0.9, 'r = 0.3', axes_fraction = True)
    ax.text(0, old.y.max() + 1, 'ab')
    ax.set_ylim(0, 6)
    ax.set_title('IL6 in 2 cohorts')
    ax.plot([0, 1], [1, 1], label = 'limit')
    fig.set_alt('Three groups') if hasattr(fig, 'set_alt') else None
    _, said = _quiet(lambda: fig.with_data(new[new.group != 'Rescue']))
    for part in ("'r = 0.3' was written", "'ab' was written", "'IL6 in 2 cohorts' was written", 'the mean of the old',
                 'The y limits 0 to 6 cut off', "no longer names 'Rescue'", "plot 'limit' drew values of its own"):
        assert part in said, part
    # The 2 of a column that is called 'Core 2' is part of its name, while that of a count is not
    told = []
    for title in ('Core 2 (%)', 'Core 2 in 12 samples'):
        f, a = vc.subplots()
        a.boxplot(old.rename(columns = {'y': 'Core 2'}), 'group', 'Core 2')
        a.set_ylabel(title)
        told.append(_quiet(lambda: f.with_data(new.rename(columns = {'y': 'Core 2'})))[1])
    assert 'by hand' not in told[0] and "'Core 2 in 12 samples' was written by hand" in told[1]
    with pytest.raises(ValueError, match = "column 'y'"):
        fig.with_data(old.rename(columns = {'y': 'z'}))
    with pytest.raises(ValueError, match = 'takes the new data'):
        fig.with_data()
    fig, ax = vc.subplots()
    ax.scatter(data = old, x = 'x', y = 'y', c = np.arange(36.0))
    with pytest.raises(ValueError, match = 'took c as values'):
        fig.with_data(new)


def test_compare_tells_what_changed():
    old, new = _cohort(), _cohort(1, ('WT', 'KO', 'New'), shift = 2)
    fig, (a, b) = vc.subplots(1, 2, palette = 'lumen', figsize = (8, 4))
    a.boxplot(old, 'group', 'y')
    a.bracket('WT', 'KO', '*')
    b.scatter(data = old, x = 'x', y = 'y', hue = 'group', names = 'gene')
    b.annotate('GENE1', (old.x[1], old.y[1]))
    a.set_ylabel('y')
    assert vc.compare(fig, fig.in_palette('lumen')) == []
    again = fig.with_data(new, brackets = {('WT', 'KO'): 'ns'})
    told = vc.compare(fig, again)
    assert "Panel a: the bracket over 'WT' and 'KO': 'ns', was '*'" in told
    assert "Panel a: boxplot, 'Rescue' is gone" in told
    ko = [f'{np.median(t.y[t.group == "KO"]):.4g} (n = 12)' for t in (new, old)]
    assert f"Panel a: boxplot, 'KO': median {ko[0]}, was {ko[1]}" in told
    assert any(v.startswith("Panel b: 12 points went from 'Rescue' to 'New'") for v in told)
    assert any(v.startswith('Panel b: 36 of 36 points moved') for v in told)
    look = fig.edit(palette = 'poster', size = (6, 3)).edit(next(e for e in fig.elements() if e.kind == 'yname'),
                                                             text = 'Signal')
    assert vc.compare(fig, look) == ["Palette: 'poster', was 'lumen'", 'Page: 6 × 3 in, was 8 × 4 in',
                                     "Panel a: the y axis's name: 'Signal', was 'y'"]
    m = np.arange(12.0).reshape(3, 4)
    (f, x), (g, y) = vc.subplots(), vc.subplots()
    x.heatmap(m)
    y.heatmap(m + (m == 6) * 5)
    assert vc.compare(f, g)[0].startswith('Heatmap, 1 of 12 cells changed')
    y.set_title('Before')
    one, two = vc.compose([[f]]), vc.compose([[g, f]])
    assert 'Panel a is new' in vc.compare(one, two)


def _cells(deep = True):
    """A micrograph of bright cells on a dark field, in 16 bits or in 8."""
    yy, xx = np.mgrid[:200, :300]
    v = sum(np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / r ** 2) ** 2) for x, y, r in ((70, 60, 30), (190, 120, 40)))
    return (v * 50000 + 800).clip(0, 65535).astype(np.uint16) if deep else (v * 200 + 20).clip(0, 255).astype(np.uint8)


def _tiff_of(px, order = '<', big = False, strip = None, extra = ()):
    """A TIFF of one picture or, given a list, of a stack, uncompressed, its entries written by hand."""
    pages = px if isinstance(px, list) else [px]
    code, size = ('Q', 8) if big else ('I', 4)
    mark = b'II' if order == '<' else b'MM'
    out = bytearray(mark + (struct.pack(order + 'HHHQ', 43, 8, 0, 0) if big else struct.pack(order + 'HI', 42, 0)))
    last = len(out) - size
    for a in pages:
        h, w = a.shape[:2]
        rows, data = strip or h, a.astype(a.dtype.newbyteorder(order))
        parts = [data[y:y + rows].tobytes() for y in range(0, h, rows)]
        starts = []
        for part in parts:
            starts.append(len(out))
            out += part
        kind = {'u': 1, 'i': 2, 'f': 3}[a.dtype.kind]
        tags = [(256, 'I', [w]), (257, 'I', [h]), (258, 'H', [8 * a.itemsize] * (a.size // (h * w))), (259, 'H', [1]),
                (262, 'H', [2 if a.ndim == 3 else 1]), (273, code, starts), (277, 'H', [a.size // (h * w)]),
                (278, 'I', [rows]), (279, code, [len(v) for v in parts]), (339, 'H', [kind] * (a.size // (h * w))),
                *extra]
        entries = b''
        for tag, form, values in sorted(tags, key = lambda v: v[0]):
            body = values if form == 's' else struct.pack(f'{order}{len(values)}{form[0]}', *values)
            number, count = {'s': 2, 'H': 3, 'I': 4, 'II': 5, 'Q': 16}[form], len(values) // len(form)
            if len(body) > size:
                place, out = len(out), out + body
                body = struct.pack(order + code, place)
            entries += struct.pack(f'{order}HH{code}', tag, number, count) + body.ljust(size, b'\0')
        struct.pack_into(order + code, out, last, len(out))
        out += struct.pack(order + ('Q' if big else 'H'), len(tags)) + entries
        last = len(out)
        out += bytes(size)
    return bytes(out)


def _pictured(palette = 'lumen', **kw):
    """A gel with all that stands beside it, and a micrograph with what lies on it."""
    gel = 255 - _cells(False)
    fig, (a, b) = vc.subplots(1, 2, figsize = (8, 3.4), palette = palette)
    a.picture(gel, crop = (20, 10, 260, 180))
    a.ladder({250: 40, 100: 90, 50: 150}).bands({'RBM12': 60, 'smear': (100, 140)})
    a.lanes({'PNGase F': '-+-+', 'Cells': ['WT', 'WT', 'KO', 'KO']}, span = (30, 270)).set_title('Blot')
    b.picture(_cells(), pixel_size = 0.5, **kw).scale_bar(20).annotate('mitotic', (70, 60))
    b.arrow(120, 20, 90, 45)
    return fig


def test_picture_reads_what_a_tiff_holds(tmp_path):
    deep, shallow = _cells(), _cells(False)
    color = np.dstack([shallow, shallow[::-1], shallow[:, ::-1]])
    for px, kw in ((deep, {}), (deep, dict(order = '>')), (deep, dict(big = True, strip = 7)),
                   (shallow, dict(strip = 64)), (color, {}),
                   ((deep / 7).astype(np.float32), dict(order = '>')), (deep.astype(np.int32) - 9000, {})):
        pic = pictures.read(_tiff_of(px, **kw))
        shown = px if px.dtype == np.uint8 else np.round((px - float(px.min())) / (float(px.max()) - px.min()) * 255)
        assert pic.size == (300, 200) and np.abs(pic.pixels.astype(float) - shown).max() <= 1, (px.dtype, kw)
        assert pic.levels == (None if px.dtype == np.uint8 else (float(px.min()), float(px.max())))
    # What a pixel measures, by ImageJ, as pixels to the unit, and by OME
    (tmp_path / 'cells.tif').write_bytes(_tiff_of(deep, extra = [(270, 's', b'ImageJ=1.53\nunit=\\u00B5m\n\0'), (
        282, 'II', [4, 1]), (283, 'II', [4, 1])]))
    pic = pictures.read(tmp_path / 'cells.tif')
    assert pic.pixel_size == (0.25, 'µm') and pic.file == 'cells.tif' and len(pic.sha256) == 64
    ome = b'<OME><Image><Pixels PhysicalSizeX="0.1" PhysicalSizeXUnit="nm"/></Image></OME>\0'
    assert pictures.read(_tiff_of(deep, extra = [(270, 's', ome)])).pixel_size == (0.1, 'nm')
    stack = _tiff_of([deep, deep // 2])
    assert pictures.read(stack, page = 1).levels[1] == deep.max() // 2
    with pytest.raises(ValueError, match = 'stack of 2 pictures'):
        pictures.read(stack)
    for crop in ((250, 0, 60, 20), (-1, 0, 9, 9)):
        with pytest.raises(ValueError, match = 'reaches past the picture'):
            pictures.read(deep, crop = crop)
    with pytest.raises(ValueError, match = 'export it as an SVG'):
        pictures.read(b'%PDF-1.4 drawn by something else')


def test_picture_reads_pngs_and_jpegs_as_pillow_does(tmp_path):
    Image = pytest.importorskip('PIL.Image')
    gray = _cells(False)
    color = np.dstack([gray, gray[::-1], gray[:, ::-1]])
    clear = np.dstack([color, np.where(gray > 99, 255, 120).astype(np.uint8)])
    # Large enough that Pillow reads it where it is installed, and then without it
    large = np.tile(clear, (5, 6, 1))
    for px in (gray, color, clear, _cells(), large):
        Image.fromarray(px).save(tmp_path / 'a.png')
        data = (tmp_path / 'a.png').read_bytes()
        for installed in ({}, {'PIL': None}):
            with patch.dict(sys.modules, installed):
                assert np.array_equal(pictures._opened(data, 'a.png', None)[0], px)
    Image.fromarray(color).quantize(16).save(tmp_path / 'few.png')
    assert np.array_equal(pictures.read(tmp_path / 'few.png').pixels, np.asarray(Image.open(
        tmp_path / 'few.png').convert('RGB')))
    # A phone writes a photo on its side and says so
    turned = Image.Exif()
    turned[0x0112] = 6
    Image.fromarray(color).save(tmp_path / 'phone.jpg', exif = turned, quality = 95)
    pic = pictures.read(tmp_path / 'phone.jpg')
    assert pic.size == (200, 300) and np.abs(pic.pixels.astype(int) - np.rot90(color, -1)).mean() < 4
    with patch.dict(sys.modules, {'PIL': None}), pytest.raises(ImportError, match = 'pip install pillow'):
        pictures.read(tmp_path / 'phone.jpg')


def test_a_pictures_pixels_are_the_originals(tmp_path):
    import zipfile
    gray = np.random.default_rng(1).integers(0, 256, (90, 120), dtype = np.uint8)
    want = np.repeat(gray[10:70, 20:100, None], 3, axis = 2).tobytes()
    for palette in ('lumen', 'poster'):
        fig, ax = vc.picture(gray, crop = (20, 10, 80, 60), palette = palette)
        for suffix in ('pdf', 'svg'):
            path = fig.save(tmp_path / f'a.{suffix}')
            assert want in [rgb for rgb, _ in pictures.held(path.read_bytes()).values()], suffix
            assert vc.open(path).to_png(100) == fig.to_png(100)
        with zipfile.ZipFile(fig.save(tmp_path / 'a.pptx')) as deck:
            media = [pictures._png(deck.read(v)) for v in deck.namelist() if v.startswith('ppt/media/')]
        assert want in [np.ascontiguousarray(px[:, :, :3]).tobytes() for px in media if px.ndim == 3]
    # In place, and at its own size pixel for pixel
    point = 25.4 / 72
    fig = vc.Figure(3, 2)
    fig.add_axes((36 * point, 36 * point, 120 * point, 90 * point), unit = 'mm').picture(gray)
    px = pictures._png(fig.to_png(72))
    spots = [(y, x) for y in range(px.shape[0] - 89) for x in range(px.shape[1] - 119) if np.array_equal(
        px[y:y + 90, x:x + 120, 0], gray)]
    assert spots == [(36, 36)]
    # Smaller than its pixels, each pixel of the page is the mean of all that it covers, so that fine bands stay gray
    fine = np.zeros((400, 400), np.uint8)
    fine[::2] = 255
    fig = vc.Figure(2, 2)
    fig.add_axes((12.7, 12.7, 25.4, 25.4), unit = 'mm').picture(fine)
    px = pictures._png(fig.to_png(72 * 2))[74:212, 74:212, 0].astype(float)
    assert 90 < px.min() and px.max() < 165 and abs(px.mean() - 127.5) < 1


def test_what_stands_beside_a_picture(tmp_path):
    fig = _pictured()
    a, b = fig.axes
    fig.layout()
    # In the picture's own proportions, with room for what stands beside it
    assert a.rect[2] / a.rect[3] == pytest.approx(260 / 180) and b.rect[2] / b.rect[3] == pytest.approx(1.5)
    bar = next(v for v in b.artists if v['kind'] == 'scalebar')
    assert b._bar(bar)[1] == pytest.approx(b.rect[2] * 20 / (300 * 0.5)) and b._bar(bar)[2] == '20 µm'
    texts = [op['text'] for op in fig._canvas().ops if op['kind'] == 'text']
    for said in ('250', 'kDa', 'RBM12', 'smear', 'PNGase F', 'WT', 'KO', 'Blot', '20 µm', 'mitotic'):
        assert said in texts, said
    # Neighbors of one word share it
    assert texts.count('WT') == 1 and texts.count('+') == 2 and 'Scale bar: 20 µm' in fig.alt_text
    for call, said in ((lambda ax: ax.scale_bar(900), 'longer than the picture is wide'),
                       (lambda ax: ax.scale_bar(5, loc = 'middle'), 'loc is a corner'),
                       (lambda ax: ax.lanes({'a': '+-', 'b': '+'}), 'one entry per lane'),
                       (lambda ax: ax.lanes('ab', at = [3]), '2 lanes need as many places'),
                       (lambda ax: ax.bands({'X': 900}), 'outside the picture'),
                       (lambda ax: ax.ladder({10: 5}, side = 'top'), "side is 'left' or 'right'"),
                       (lambda ax: ax.picture(_cells()), 'show a picture already')):
        with pytest.raises(ValueError, match = said):
            call(vc.picture(_cells(), pixel_size = 0.5)[1])
    with pytest.raises(ValueError, match = 'what a pixel measures'):
        vc.picture(_cells())[1].scale_bar(5)
    with pytest.raises(ValueError, match = 'call picture first'):
        vc.subplots()[1].scale_bar(5)


def test_text_on_a_picture_shows_against_it():
    fig, ax = vc.picture(_cells(), pixel_size = 0.5)
    ax.annotate('field', (240, 20)).annotate('cell', (180, 120)).annotate('from one to the other', (190, 120))
    fig.layout()
    field, cell, both = (v for v in ax.artists if v['kind'] == 'text')
    assert min(field['rgb']) > 0.9 and max(cell['rgb']) < 0.5
    assert field['halo'] == cell['halo'] == 0 and both['halo'] > 0
    assert abs(sum(both['rgb']) - sum(both['halo_rgb'])) > 1.5
    # Laid out again, it is as it was
    assert fig.to_png(80) == fig.to_png(80)


def test_pictures_come_back_from_files_and_code(tmp_path):
    fig = _pictured()
    want = fig.to_png(90)
    for name in ('a.pdf', 'a.svg', 'a.pptx'):
        path = fig.save(tmp_path / name)
        again = path.read_bytes()
        fig.save(path)
        assert path.read_bytes() == again, name
        assert vc.open(path).to_png(90) == want, name
    for given in ({}, dict(themes = True), dict(interactive = True), dict(responsive = ['phone'])):
        assert fig.to_svg(**given).count('<image') >= 2
    assert fig.in_palette('poster').to_png(90) == _pictured('poster').to_png(90)
    assert fig.in_palette('poster').in_palette('lumen').to_png(90) == want
    fig.to_code(tmp_path / 'fig.py')
    code = (tmp_path / 'fig.py').read_text(encoding = 'utf-8')
    space = {'__file__': str(tmp_path / 'fig.py')}
    exec(compile(code, 'fig.py', 'exec'), space)
    assert 'vc.Picture(' in code and space['fig'].to_png(90) == want
    said = fig.for_medium('nature-1').check()
    assert any(v.startswith('Pictures under 300 dpi: 300 x 200 pixels of') and 'enough for a width of 25 mm' in v
               for v in said)
    assert [v.size for v in fig.pictures] == [(300, 200)] * 2 and fig.pictures[1].levels[0] == _cells().min()


def test_compose_takes_pictures_and_drawings(tmp_path):
    (tmp_path / 'cells.tif').write_bytes(_tiff_of(_cells()))
    (tmp_path / 'scheme.svg').write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 60" fill="none" stroke="#123456">'
        '<defs><style>.x{fill:white}</style>'
        '<clipPath id="c"><rect x="60" y="10" width="40" height="40"/></clipPath></defs>'
        '<rect class="x" width="120" height="60" stroke="none"/><path d="M10 10h30v30h-30z"/>'
        '<g transform="translate(10 5)"><rect x="55" y="0" width="50" height="60" fill="gray" clip-path="url(#c)"/></g>'
        '<text x="60" y="34" font-family="Arial" font-size="12" fill="black">Golgi</text></svg>', encoding = 'utf-8')
    plot, ax = vc.subplots(figsize = (3, 3))
    ax.bar(['a', 'b'], [1, 2])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig = vc.compose([[str(tmp_path / 'cells.tif'), tmp_path / 'scheme.svg'], [plot, plot]])
    assert [v.file for v in fig.pictures] == ['cells.tif', 'scheme.svg']
    fig.layout()
    (x0, y0, w, h), (x1, y1, wide, high) = (ax.rect for ax in fig.axes[:2])
    assert w / h == pytest.approx(1.5) and wide / high == pytest.approx(2.0) and y0 + h == pytest.approx(y1 + high)
    # The outline takes its paint from the outermost element, which has no fill
    ops = pictures.drawing((tmp_path / 'scheme.svg').read_text(encoding = 'utf-8'), *fonts()[:2])[0]
    assert not next(op for op in ops if op['kind'] == 'path' and op['stroke'])['fill']
    assert [op['text'] for op in ops if op['kind'] == 'text'] == ['Golgi']
    assert fig.in_palette('poster').pictures[1].svg == fig.pictures[1].svg
    assert fig.in_palette(fig.pal.dark()).to_png(60) != fig.to_png(60)
    (tmp_path / 'other.pdf').write_bytes(b'%PDF-1.4 drawn by something else')
    with pytest.raises(ValueError, match = 'no figure source|did not draw'):
        vc.compose([tmp_path / 'other.pdf', plot])


def test_a_drawings_images_keep_to_their_clip():
    import base64
    px = np.full((40, 80, 3), 30, np.uint8)
    data = base64.b64encode(raster.encode_png(px)).decode()
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100">'
           '<clipPath id="c"><path d="m40 20l60 0l0 40l-60 0z"/></clipPath>'
           '<g transform="translate(20 10)"><image x="0" y="0" width="160" height="80" '
           f'clip-path="url(#c)" href="data:image/png;base64,{data}"/></g></svg>')
    fig = vc.Figure(3, 2)
    point = 25.4 / 72
    fig.add_axes((18 * point, 18 * point, 200 * point, 100 * point), unit = 'mm').picture(svg.encode())
    dark = np.argwhere(pictures._png(fig.to_png(72))[:, :, 0] < 100) - 18
    assert dark.min(axis = 0).tolist() == [30, 60] and (dark.max(axis = 0) + 1).tolist() == [70, 120]


def test_a_new_picture_takes_the_place_of_the_old():
    gel = vc.picture(255 - _cells(False), crop = (20, 10, 260, 180))[0]
    cells, ax = vc.picture(_cells(), levels = (500, 40000), pixel_size = 0.5)
    ax.scale_bar(20).annotate('mitotic', (70, 60)).arrow(120, 20, 90, 45)
    whole = vc.compose([gel, cells])
    again, said = _quiet(lambda: whole.with_data(b = (_cells()[::-1] * 0.5).astype(np.uint16)))
    old, pic = whole.pictures[1], again.pictures[1]
    assert (pic.crop, pic.levels, pic.pixel_size) == (old.crop, old.levels, old.pixel_size)
    assert not np.array_equal(pic.pixels, old.pixels) and again.pictures[0].key == whole.pictures[0].key
    assert 'Panel b: the annotation and the arrow stand where they stood' in said
    assert vc.compare(whole, again) == ['Panel b: picture shows another picture']
    other = vc.picture(_cells(), crop = (0, 0, 150, 100), pixel_size = 0.5)[0]
    assert 'Picture, crop: (0, 0, 150, 100), was (0, 0, 300, 200)' in vc.compare(cells, other)


def test_a_part_of_a_picture_enlarged_stays_on_it():
    gel = vc.picture(255 - _cells(False), width = 5)[0]
    cells, ax = vc.picture(_cells(), pixel_size = 0.5, width = 5)
    part = ax.inset((40, 100), (100, 30), (0.6, 0.5, 0.38, 0.48))
    part.scale_bar(10)
    for ratios in ([1, 1], [1, 4]):
        fig = vc.compose([[gel, cells]], width_ratios = ratios, figsize = (9, 3))
        fig.to_png(50)
        (x, y, w, h), (left, bottom, wide, high) = (v.rect for v in fig.axes[1:])
        assert w / h == pytest.approx(1.5)
        assert ((left - x) / w, (bottom - y) / h, wide / w, high / h) == pytest.approx((0.6, 0.5, 0.38, 0.48))


def test_the_editor_moves_and_changes_what_lies_on_a_picture():
    fig = _pictured()
    found = {e.name: e for e in fig.elements()}
    bar, want = found['scale_bar'], fig.to_png(50)
    assert 'shown' not in fig.properties(found['picture']) and not fig.moves(found['picture'])
    for name, change in (('scale_bar', dict(label = 'ten cells')), ('scale_bar', dict(color = 'a1')),
                         ('scale_bar', dict(shown = False)), ('ladder', dict(color = 'b2')),
                         ('bands', dict(color = 'b1')), ('lanes', dict(shown = False)),
                         ('annotate mitotic', dict(text = 'dividing'))):
        assert fig.edit(found[name], **change).to_png(50) != want, (name, change)
    moved = fig.drag(bar, -200, 150)
    place = lambda f: [v['loc'] for v in f.axes[1].artists if v['kind'] == 'scalebar']
    assert place(moved) == ['upper left'] and moved.drag(bar, 200, -150).to_png(50) == want
    # What was changed by hand stays when a new picture takes the old one's place
    assert place(_quiet(lambda: moved.with_data(b = _cells()[::-1]))[0]) == ['upper left']


@pytest.mark.parametrize('method', ['boxplot', 'violinplot', 'stripplot', 'barplot', 'pointplot'])
def test_a_hue_that_is_the_category_colors_each_group_in_place(method):
    table = {'cells': ['WT', 'KO', 'Rescue'] * 5, 'signal': np.arange(15.0) ** 1.5}
    (fig, ax), (bare, other) = vc.subplots(), vc.subplots()
    getattr(ax, method)(table, x = 'cells', y = 'signal', hue = 'cells')
    getattr(other, method)(table, x = 'cells', y = 'signal')
    assert not ax.legend_items and not ax._dodged and fig.to_png(50) == bare.to_png(50)


def _sheets(path):
    """What an Excel workbook holds, as {sheet: {cell: value}}, read by its XML alone, with a cell's look beside it."""
    main = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    with zipfile.ZipFile(path) as z:
        names = [v.get('name') for v in ElementTree.fromstring(z.read('xl/workbook.xml')).iter(main + 'sheet')]
        out = {}
        for i, name in enumerate(names, 1):
            cells = ElementTree.fromstring(z.read(f'xl/worksheets/sheet{i}.xml')).iter(main + 'c')
            out[name] = {v.get('r'): (v.find(f'.//{main}t').text if v.get('t') == 'inlineStr' else
                                      float(v.find(main + 'v').text), v.get('t'), v.get('s')) for v in cells}
    return out


def _drafted(fig, *args, **kwargs):
    """A figure's drafted legend, and what it warns of as missing."""
    with warnings.catch_warnings(record = True) as told:
        warnings.simplefilter('always')
        said = fig.legend_text(*args, **kwargs)
    return said, ' '.join(str(v.message) for v in told)


def test_source_data_hold_every_value_and_what_the_plot_makes_of_them(tmp_path):
    data = _cohort()
    data.loc[4, 'y'] = np.nan
    fig, (a, b) = vc.subplots(1, 2, figsize = (8, 3))
    a.barplot(data, 'group', 'y', hue = 'sex', errorbar = 'sem', names = 'gene')
    a.bracket(('WT', 'm'), ('KO', 'f'), 0.004)
    a.set_ylabel('Sialylation (%)')
    b.boxplot(data, 'group', 'x', whis = 1.0)
    found = fig.source_data(name = 'Fig. 2')
    assert list(found) == ['Fig. 2a', 'Fig. 2b']
    values, means, tests = (found['Fig. 2a'][k] for k in ('Values', 'Mean and SEM', 'Comparisons'))
    known = data.dropna()
    assert list(values) == ['group', 'sex', 'gene', 'Sialylation (%)']
    assert {*zip(*values.values())} == {*zip(known.group, known.sex, known.gene, known.y)}
    for g, s, n, mean, sem in zip(*means.values()):
        own = known[(known.group == g) & (known.sex == s)].y
        assert n == len(own) and (mean, sem) == pytest.approx((own.mean(), own.sem()), rel = 1e-12)
    assert tests == {'Group 1': ['WT, m'], 'Group 2': ['KO, f'], 'p': [0.004]}
    boxes = found['Fig. 2b']['Quartiles']
    assert boxes['Median'] == pytest.approx(data.groupby('group', sort = False).x.median().tolist())
    for g, low, high in zip(boxes['group'], boxes['Lower whisker'], boxes['Upper whisker']):
        own = data[data.group == g].x
        q1, q3 = own.quantile([0.25, 0.75])
        held = own[(own >= q1 - (q3 - q1)) & (own <= q3 + (q3 - q1))]
        assert (low, high) == (held.min(), held.max())
    # A file keeps all of it, and drawing changes none
    fig.save(tmp_path / 'figure.pdf')
    assert vc.open(tmp_path / 'figure.pdf').source_data(name = 'Fig. 2') == found
    assert vc.source_data({'Fig. 2': tmp_path / 'figure.pdf', 'Fig. 3': fig}).keys() == {
        'Fig. 2a', 'Fig. 2b', 'Fig. 3a', 'Fig. 3b'}


def test_bars_alone_still_give_the_values_they_are_of():
    data = _cohort()
    for method in ('barplot', 'pointplot'):
        fig, ax = vc.subplots()
        getattr(ax, method)(data, 'group', 'y', points = False)
        found = fig.source_data()['Figure']
        assert sorted(found['Values']['Value' if 'Value' in found['Values'] else 'y']) == sorted(data.y)
        assert found['Mean and 95% CI']['n'] == [12, 12, 12]
        assert 'points' not in _drafted(fig)[0]


def test_a_workbook_keeps_text_as_text_and_dates_as_dates_and_is_the_same_twice(tmp_path):
    fig, ax = vc.subplots()
    ax.scatter([1.1, 2.2, 3.3], [0.1, 0.2, 1 / 3], names = ['SEPT2', '=1+1', ' <a> & "b"'])
    ax.set(xlabel = 'x [a/b]', ylabel = 'y')
    days, other = vc.subplots()
    other.plot(np.array(['2024-01-01', '2024-03-01'], 'datetime64[D]'), [1, 2])
    path = tmp_path / 'data.xlsx'
    found = vc.source_data({"Fig. 1: what's [new]?": fig, 'Extended Data Fig. 10, a name that is long': days}, path)
    sheets = _sheets(path)
    assert list(sheets) == ["Fig. 1  what's  new", 'Extended Data Fig. 10, a name t'] and list(found) == list(sheets)
    cells = sheets["Fig. 1  what's  new"]
    assert [cells[k][:2] for k in ('A6', 'A7', 'A8')] == [(v, 'inlineStr') for v in ('SEPT2', '=1+1', ' <a> & "b"')]
    assert [cells[k][0] for k in ('B5', 'C4', 'C8') if k in cells] == ['x [a/b]', 1 / 3] and cells['A5'][2] == '1'
    assert cells['A1'][0] == "Fig. 1  what's  new | Y against x [a/b]"
    # A day of Excel's, which counts from the end of 1899
    assert sheets['Extended Data Fig. 10, a name t']['A6'] == (45292.0, None, '2')
    before = path.read_bytes()
    found.save(path)
    assert path.read_bytes() == before
    found.save(tmp_path / 'data.zip')
    with zipfile.ZipFile(tmp_path / 'data.zip') as z:
        assert len(z.namelist()) == 2
        rows = z.read(z.namelist()[0]).decode('utf-8-sig').splitlines()
    assert rows[0].split(',')[1:] == ['x [a/b]', 'y'] and rows[1] == 'SEPT2,1.1,0.1'


def test_what_source_data_and_a_legend_cannot_take_says_why(tmp_path):
    fig, ax = vc.subplots()
    with pytest.raises(ValueError, match = 'draws nothing that has numbers'):
        fig.source_data(tmp_path / 'data.xlsx')
    ax.scatter([1, 2], [1, 2])
    for path in ('data.csv', 'data.pdf', 'data'):
        with pytest.raises(ValueError, match = '.xlsx or as a .zip'):
            fig.source_data(tmp_path / path)
    with pytest.raises(ValueError, match = 'written as .docx'):
        fig.legend_text(tmp_path / 'legend.txt')
    with pytest.raises(ValueError, match = "names panel 'c'"):
        fig.legend_text(n = {'c': 'mice'})
    for figures in ({}, [fig], fig):
        with pytest.raises(ValueError, match = 'figures by their names'):
            vc.source_data(figures)
    assert not list(tmp_path.iterdir())


def test_every_plot_that_draws_data_has_its_numbers_in_the_source_data():
    from viscose import journal
    # What frames, labels, or points at data holds no numbers of its own
    others = {'axvspan', 'axhspan', 'image', 'scale_bar', 'lanes', 'ladder', 'bands', 'arrow', 'axline', 'rectangle',
              'axhline', 'axvline', 'colorbar', 'dendrogram', 'text', 'annotate', 'bracket', 'tick_params', 'margins',
              'grid', 'legend', 'highlight', 'off', 'invert_xaxis', 'invert_yaxis', 'set'}
    plots = {k for k, v in vars(vc.Axes).items() if hasattr(v, '__wrapped__') and not k.startswith(('_', 'set_'))}
    assert plots - others == {*journal.DRAWN} and {*journal.MEANT} <= {*journal.DRAWN}


def test_lines_bars_and_curves_give_their_numbers_by_series():
    t = np.arange(5.0)
    fig, axes = vc.subplots(2, 3, figsize = (10, 6))
    a, b, c, d, e, f = axes.ravel()
    a.plot(t, t ** 2, label = 'Fed', marker = True)
    a.plot(t, t, label = 'Fasted', marker = True)
    b.fill_between(t, t - 1, t + 1)
    b.errorbar(t, t, yerr = [t / 10, t / 5])
    c.stacked_bar(['Liver', 'Lung'], [[1.0, 3.0], [2.0, 4.0]], labels = ['N', 'O'])
    d.hist(np.array([0.5, 1.5, 1.6, 2.5]), bins = [0, 1, 2, 3])
    e.regplot(x = t, y = 2 * t + 1)
    f.step(t, t, color = 'a1')
    f.vlines([1, 2], 0, [3, 4])
    found = fig.source_data()
    assert found['a'] == {'Lines': {'Series': ['Fed'] * 5 + ['Fasted'] * 5, 'x': [*t, *t], 'y': [*t ** 2, *t]}}
    assert found['b']['Bands'] == {'x': [*t], 'Lower': [*t - 1], 'Upper': [*t + 1]}
    assert found['b']['Error bars']['Lower'] == pytest.approx(t * 0.9)
    assert found['b']['Error bars']['Upper'] == pytest.approx(t * 1.2)
    assert list(zip(*found['c']['Bars'].values())) == [('N', 'Liver', 1.0), ('N', 'Lung', 2.0), ('O', 'Liver', 3.0),
                                                       ('O', 'Lung', 4.0)]
    assert list(zip(*found['d']['Bins'].values())) == [(0, 1, 1), (1, 2, 2), (2, 3, 1)]
    assert found['e']['Points']['y'] == [*2 * t + 1]
    assert [*found['e']['Fit']][2:] == [f'{v}% CI, {end}' for v in (95, 80, 50) for end in ('lower', 'upper')]
    assert found['e']['Fit']['y'] == pytest.approx(2 * np.array(found['e']['Fit']['x']) + 1)
    assert found['f']['Steps'] == {'x': [*t], 'y': [*t]} and found['f']['Sticks'] == {'x': [1, 2], 'y': [3, 4]}


def test_a_grid_of_panels_one_call_made_gives_one_table():
    import pandas as pd
    data = _cohort()
    fig, _ = vc.facet(data, 'boxplot', col = 'sex', x = 'group', y = 'y')
    values = fig.source_data()['Figure']['Values']
    assert {*zip(values['sex'], values['group'], [*values.values()][-1])} == {*zip(data.sex, data.group, data.y)}
    assert 'n = 6 per group' in _drafted(fig)[0] and 'for each sex' in _drafted(fig)[0]
    wide = pd.DataFrame(np.random.default_rng(0).normal(size = (5, 3)), index = list('abcde'), columns = list('xyz'))
    fig, _ = vc.clustermap(wide, method = 'complete', colorbar_label = 'z-score')
    table = fig.source_data()['Figure']['z-score']
    assert {k: dict(zip(table['Row'], table[k])) for k in 'xyz'} == wide.to_dict()
    assert 'color, z-score; rows and columns in the order of hierarchical clustering (complete linkage' in (
        fig.legend_text())
    fig, _ = vc.upset({'N': {1, 2, 3}, 'O': {3, 4}})
    tables = fig.source_data()['Figure']
    assert dict(zip(*tables['Combinations'].values())) == {'N': 2, 'O': 1, 'N and O': 1}
    assert dict(zip(*tables['Sets'].values())) == {'N': 3, 'O': 2}


def test_diagrams_and_pictures_give_what_they_show(tmp_path):
    fig, (a, b, c) = vc.subplots(1, 3, figsize = (12, 4))
    a.venn({'N': {'p', 'q'}, 'O': {'q', 'r', 's'}})
    b.network([('A', 'B', {'flux': 2.0}), ('B', 'C', {'flux': 1.0})], edge_width = 'flux')
    c.protein('MNASKNPTAANIT', domains = [(1, 5, 'Ig')], sites = [2, 11], hue = {2: 'high', 11: 'low'},
              motifs = {'Sequon': 'N[^P][ST]'})
    found = fig.source_data()
    assert list(zip(*found['a']['Regions'].values())) == [(True, False, 1), (False, True, 2), (True, True, 1)]
    assert dict(zip(found['a']['Members']['Member'], found['a']['Members']['O'])) == {
        'p': False, 'q': True, 'r': True, 's': True}
    assert found['b']['Edges'] == {'From': ['A', 'B'], 'To': ['B', 'C'], 'flux': [2.0, 1.0]}
    assert found['c']['Domains'] == {'Domain': ['Ig'], 'First': [1], 'Last': [5]}
    assert found['c']['Sites'] == {'Residue': [2, 11], 'Site': ['N2', 'N11'], 'Group': ['high', 'low']}
    assert found['c']['Motifs']['Residue'] == [2, 11]
    fig = _pictured()
    shown = fig.source_data()['b']['Picture']
    assert shown['Width (pixels)'] == [300] and shown['Pixel size (µm)'] == [0.5]
    assert 'Scale bar, 20 µm' in _drafted(fig)[0]


def test_bars_drawn_by_hand_are_known_by_their_points_and_by_nothing_else():
    rng = np.random.default_rng(4)
    groups = rng.normal(3, 1, (3, 7))
    def drawn(heights, errors):
        fig, ax = vc.subplots()
        ax.bar([0, 1, 2], heights, yerr = errors)
        for i, v in enumerate(groups):
            ax.scatter(i + rng.uniform(-0.2, 0.2, 7), v)
        ax.set_xticks([0, 1, 2], ['WT', 'KO', 'Rescue'])
        return fig
    sd = groups.std(axis = 1, ddof = 1)
    for heights, errors, said in ((groups.mean(axis = 1), sd, 'Bars: mean; error bars, SD; points, every value'),
                                  (np.median(groups, axis = 1), sd / 7 ** 0.5,
                                   'Bars: median; error bars, SEM; points, every value')):
        legend, missing = _drafted(drawn(heights, errors), n = 'mice')
        assert f'{said}; n = 7 mice per group.' in legend and not missing
    for heights, errors in ((groups.mean(axis = 1) * 1.01, sd), (groups.mean(axis = 1), sd * 1.01)):
        legend, missing = _drafted(drawn(heights, errors))
        assert 'SD' not in legend and "What the error bars are: errorbar = 'sem'" in missing
    assert 'mean' not in _drafted(drawn(groups.max(axis = 1), sd))[0]
    points = drawn(groups.mean(axis = 1), sd).source_data()['Figure']['Points']
    assert [*points] == ['Group', 'y'] and points['Group'] == ['WT'] * 7 + ['KO'] * 7 + ['Rescue'] * 7
    fig, ax = vc.subplots()
    ax.boxplot(list(groups), points = False, fliers = False)
    ax.scatter(np.repeat([1.0, 2, 3], 7) + 0.1, groups.ravel())
    assert 'points, every value; n = 7 per group' in _drafted(fig)[0] and 'n = 21' not in _drafted(fig)[0]


def test_samples_joined_by_hand_keep_their_pairs():
    before, after = np.array([1.0, 2, 3]), np.array([2.0, 4, 3.5])
    fig, ax = vc.subplots()
    for u, v in zip(before, after):
        ax.plot([0, 1], [u, v], color = 'muted')
    ax.scatter([0] * 3, before, color = 'a1')
    ax.scatter([1] * 3, after, color = 'b1')
    ax.set_xticks([0, 1], ['Before', 'After'])
    found = fig.source_data()['Figure']
    assert list(found) == ['Points'] and found['Points']['Group'] == ['Before'] * 3 + ['After'] * 3
    assert found['Points']['Joined by line'] == [1, 2, 3] * 2


def test_letters_headings_and_keys_written_by_hand_name_panels_and_colors():
    fig, (a, b) = vc.subplots(1, 2, figsize = (6, 3))
    a.bar([0, 1], [1, 2], color = ['a1', 'b1'])
    b.bar([0, 1], [3, 4], color = ['b1', 'a1'])
    for x, letter, heading in ((0.01, 'c', 'Fewer calls'), (0.51, 'd', 'More glycans ***')):
        fig.text(x, 0.99, letter)
        fig.text(x + 0.03, 0.985, heading)
    for x, color, name in ((0.2, 'a1', 'Old'), (0.6, 'b1', 'New')):
        fig.text(x, 0.02, '●', color = color)
        fig.text(x + 0.02, 0.02, name)
    found = fig.source_data(name = 'Fig. 1')
    assert list(found) == ['Fig. 1c', 'Fig. 1d'] and found.about['Fig. 1d'][0] == 'More glycans ***'
    assert found['Fig. 1c']['Bars']['Series'] == ['Old', 'New'] and found['Fig. 1d']['Bars']['Series'] == ['New', 'Old']
    assert _drafted(fig, name = 'Fig. 1')[0] == 'Fig. 1. c, Fewer calls. d, More glycans. ***p < 0.001.'


def test_a_drafted_legend_defines_each_mark_once_and_says_what_it_still_needs():
    data = _cohort()
    data.loc[4, 'y'] = np.nan
    fig, (a, b, c) = vc.subplots(1, 3, figsize = (12, 3))
    for ax in (a, b):
        ax.boxplot(data, 'group', 'y' if ax is a else 'x')
        ax.bracket('WT', 'KO', '**')
    c.barplot(data, 'group', 'y', errorbar = 'sd')
    c.bracket('WT', 'KO', 'ns')
    fig.suptitle('Three readouts')
    box = ('Box plots: center line, median; box, first and third quartiles; whiskers, farthest values within 1.5 times '
           'the interquartile range; points, every value')
    said, missing = _drafted(fig, name = 'Fig. 4')
    assert said == (f'Fig. 4 | Three readouts. a, Y by group. {box}; n = 11 (WT), 12 (KO), and 12 (Rescue). b, X by '
                    'group. Box plots as in a; n = 12 per group. c, Y by group. Bars: mean; error bars, SD; points, '
                    'every value; n = 11 (WT), 12 (KO), and 12 (Rescue). **p < 0.01, ns, not significant.')
    assert "What n counts in panels a, b, and c: n = 'mice'" in missing
    assert 'The test behind the p-values in panels a, b, and c: test = ' in missing
    said, missing = _drafted(fig, test = "two-sided Welch's t-test", n = {None: 'mice', 'c': 'wells'},
                             stars = (0.01, 0.001))
    assert not missing and "Two-sided Welch's t-test. b," in said and 'P-values as in a. c,' in said
    assert '12 (Rescue) mice. ' in said and '12 (Rescue) wells. ' in said and '**p < 0.001' in said
    # Points can be of anything, so only their own panel's word is theirs
    fig, ax = vc.subplots()
    ax.scatter([1, 2, 3], [1, 2, 3])
    assert _drafted(fig, n = 'mice') == ('n = 3 points.', '')
    fig, axes = vc.subplots(1, 2)
    axes[0].scatter([1, 2, 3], [1, 2, 3])
    assert 'n = 3 glycans.' in _drafted(fig, n = {'a': 'glycans'})[0]
    # Bars of given heights hold no n, which comes in whole
    fig, ax = vc.subplots()
    ax.bar(['WT', 'KO'], [1, 2], yerr = [0.1, 0.2])
    assert "What n the error bars stand for: n = '5 mice per group'" in _drafted(fig, n = 'mice')[1]
    assert _drafted(fig, errorbar = 'sd', n = '5 mice per group') == ('Error bars, SD; n = 5 mice per group.', '')


def test_a_legend_follows_its_journal_and_its_word_file_has_the_look(tmp_path):
    def bars():
        fig, ax = vc.subplots()
        ax.barplot(_cohort(), 'group', 'y', errorbar = 'sem')
        ax.bracket('WT', 'KO', '*')
        ax.set_ylabel('log_{2} signal')
        return fig
    given = dict(name = 'Fig. 1', test = "Welch's t-test", n = 'mice')
    for medium, error, p, title in (('nature-2', 's.e.m.', 'P', 'Fig. 1 | Blood. '), ('cell-2', 'SEM', 'p',
                                                                                     'Fig. 1. Blood. ')):
        fig = vc.compose([[bars(), bars()]], title = 'Blood', medium = medium)
        said = fig.legend_text(**given)
        assert f'error bars, {error};' in said and f'*{p} < 0.05.' in said and said.startswith(title + 'a, ')
    path = tmp_path / 'legend.docx'
    assert fig.legend_text(path, **given) == said
    with zipfile.ZipFile(path) as z:
        page = z.read('word/document.xml').decode()
        assert 'Aptos' in z.read('word/styles.xml').decode()
    assert '<w:b/></w:rPr><w:t xml:space="preserve">a, </w:t>' in page
    assert '<w:i/></w:rPr><w:t xml:space="preserve">n</w:t>' in page
    assert '<w:vertAlign w:val="subscript"/></w:rPr><w:t xml:space="preserve">2</w:t>' in page
    assert ' '.join(''.join(re.findall(r'<w:t [^>]*>([^<]*)', page)).replace('&lt;', '<').split()) == said


def test_groups_of_one_name_stand_apart_and_stay_apart_in_the_source_data():
    groups = [[1.0, 2, 3], [2.0, 3, 4], [1.0, 2, 2.5, 3], [4.0, 5, 6]]
    for method in ('boxplot', 'violinplot', 'stripplot', 'barplot', 'pointplot'):
        fig, ax = vc.subplots()
        getattr(ax, method)(groups, labels = ['Ordinary', 'Modified'] * 2)
        other, by_hand = vc.subplots()
        getattr(by_hand, method)(groups)
        by_hand.set_xticks([0, 1, 2, 3], ['Ordinary', 'Modified'] * 2)
        assert ax._xtl == ['Ordinary', 'Modified'] * 2 and fig.to_svg() == other.to_svg()
        for one in (ax, by_hand):
            one.bracket('Ordinary', 3, 0.01)
            found = one.figure.source_data()['Figure']
            assert list(dict.fromkeys(found['Values']['Group'])) == ['Ordinary (1)', 'Modified (1)', 'Ordinary (2)',
                                                                     'Modified (2)']
            assert (found['Comparisons']['Group 1'], found['Comparisons']['Group 2']) == (['Ordinary (1)'],
                                                                                          ['Modified (2)'])
            assert ('n = 3 [Ordinary (1)], 3 [Modified (1)], 4 [Ordinary (2)], and 3 [Modified (2)]' in
                    _drafted(one.figure)[0])


def test_what_a_network_was_given_by_node_and_edge_is_in_its_source_data():
    edges = [('A', 'B'), ('B', 'C'), ('B', 'A')]
    fig, (a, b) = vc.subplots(1, 2, figsize = (8, 4))
    a.network(edges[:2], size = [1, 2, 3], hue = {'A': 'x', 'B': 'y'}, edge_width = {('B', 'A'): 2, ('B', 'C'): 3})
    b.network(edges, directed = True, edge_labels = {('A', 'B'): 'adds Gal'})
    found = fig.source_data()
    assert found['a']['Nodes'] == {'Node': ['A', 'B', 'C'], 'Size': [1, 2, 3], 'Group': ['x', 'y', None]}
    assert found['a']['Edges'] == {'From': ['A', 'B'], 'To': ['B', 'C'], 'Width': [2, 3]}
    assert found['b']['Edges']['Label'] == ['adds Gal', None, None]


def _texts_on(fig):
    """The page's texts as drawn, each with its left end and baseline in points."""
    return [(op['text'], op['ctm'][4] + op['x'], op['ctm'][5] + op['y']) for op in fig._canvas().ops if
            op['kind'] == 'text']


def _comes_back(fig, tmp_path):
    """The same drawing from its file, from its script, and from another palette and back."""
    svg, space = fig.to_svg(), {}
    fig.save(tmp_path / 'back.svg')
    exec(fig.to_code(), space)
    return (fig.to_svg() == svg and vc.open(tmp_path / 'back.svg').to_svg() == svg and space['fig'].to_svg() == svg and
            fig.in_palette('poster').in_palette(fig.pal.name).to_svg() == svg)


def _series_page(rows = 1, cols = 2, **given):
    fig, axes = vc.subplots(rows, cols, figsize = (180, 70 * rows), unit = 'mm', palette = 'lumen', **given)
    for k, ax in enumerate(np.ravel(axes)):
        for name, color, marker in (('one', 'b1', 'o'), ('two', 'a1', 's'), ('three', 'a3', 'D')):
            ax.scatter(np.arange(5), np.arange(5) * (k + 1) + len(name), color = color, marker = marker, label = name)
        ax.set_title(f'Plot {k + 1}')
    return fig, axes


def test_a_key_goes_above_its_plots_and_several_share_a_page(tmp_path):
    fig, axes = _series_page(2, 2)
    fig.layout()
    bare = [ax.rect for ax in axes.ravel()]
    fig.legend('above', of = axes[0])
    fig.legend('above', of = axes[1, 1], columns = 2)
    fig.layout()
    found = _texts_on(fig)
    first, second = ([v for v in found if v[0] == s] for s in ('one', 'three'))
    assert len(first) == len(second) == 2
    # Over the titles of the plots it stands for, inside the page, with the plots lower than before
    for (_, x, y), ax, was in zip(sorted(first, key = lambda v: -v[2]), (axes[0, 0], axes[1, 1]), (bare[0], bare[3])):
        left, bottom, wide, high = ax.rect
        title = next(v[2] for v in found if v[0] == ax._title_raw)
        assert title < y < fig.height and left <= x < left + wide
        assert high < was[3]
    # Two columns, so the third name starts a row under the first
    (_, x1, y1), (_, x3, y3) = min(first, key = lambda v: v[2]), min(second, key = lambda v: v[2])
    assert abs(x1 - x3) < 0.5 and y3 < y1 - 8
    assert _comes_back(fig, tmp_path)
    # A plot served by another key leaves it
    fig.legend('above', of = axes[0, 1])
    fig.layout()
    assert [v is axes[0, 0] for v in axes[0, 0]._served] == [True]
    for call in (lambda: fig.legend('above', columns = 0), lambda: fig.legend('above', size = -1),
                 lambda: fig.legend('above', width = 0), lambda: fig.legend('top'), lambda: fig.legend((1, 2, 3)),
                 lambda: fig.legend('above', of = [3]), lambda: axes[0, 0].legend(entries = ['one']),
                 lambda: fig.legend('above', entries = {'a': 'no color'})):
        with pytest.raises(ValueError):
            call()


def test_a_key_lies_where_it_is_put_on_the_page(tmp_path):
    fig = vc.Figure(160, 80, unit = 'mm', palette = 'lumen')
    for k in range(2):
        ax = fig.add_axes((15 + 75 * k, 15, 60, 40), unit = 'mm')
        ax.plot([1, 2, 3], [1, 3, 2], label = 'rise', color = 'b1')
        ax.plot([1, 2, 3], [3, 2, 1], label = 'fall', color = 'a1')
    mm = 72 / 25.4
    for place, ha, at in (((20, 8), None, 'rise'), ((80, 8), 'center', None), ((155, 8), 'right', 'fall')):
        fig.legend(place, ha = ha)
        found = {s: (x, y) for s, x, y in _texts_on(fig) if s in ('rise', 'fall')}
        assert len(found) == 2 and found['rise'][1] == found['fall'][1]
        # The names' tops lie at the height asked for
        assert abs(fig.height - 8 * mm - found['rise'][1] - 0.7 * (fig.pal.tick_size - 0.5)) < 1.5
        left, right = min(x for x, _ in found.values()), max(x for x, _ in found.values())
        if at == 'rise':
            assert 0 < left - 20 * mm < 24
        elif at == 'fall':
            assert 0 < 155 * mm - right < 40
        else:
            assert left < 80 * mm < right + 20
    # As a fraction of the page from its lower left, and dragged from there
    fig.legend((0.1, 0.9), unit = 'fraction')
    assert _comes_back(fig, tmp_path)
    key = next(e for e in fig.elements() if e.kind == 'legend')
    moved = fig.drag(key, 30, -20)
    after = next(e for e in moved.elements() if e.kind == 'legend')
    assert np.allclose(np.subtract(after.box, key.box)[:2], (30, -20), atol = 0.5) and _comes_back(moved, tmp_path)


def test_a_key_takes_entries_in_any_order_with_their_marks_and_emphasis(tmp_path):
    fig, axes = _series_page()
    fig.legend('above', of = axes, entries = ['three', 'one', 'absent'], emphasis = 'one', size = 7)
    drawn = [v for v in _texts_on(fig) if v[0] in ('one', 'two', 'three', 'absent')]
    assert [s for s, *_ in sorted(drawn, key = lambda v: v[1])] == ['three', 'one']
    inks = {op['text']: (op['font'], op['fill_rgb']) for op in fig._canvas().ops if op['kind'] == 'text' and
            op['text'] in ('one', 'three')}
    assert inks['one'][0] != inks['three'][0] and inks['one'][1] != inks['three'][1]
    assert _comes_back(fig, tmp_path)
    # Names of its own, with a color, a marker, or a dash, which another palette draws in its own shades
    fig.legend('above', of = axes, entries = {'Found': 'b1', 'Kept': ('a1', 'D'), 'Goal': ('a2', '--'), 'two': None})
    fig.layout()
    found = {item[0]: item for item in axes[0]._items()}
    assert list(found) == ['Found', 'Kept', 'Goal', 'two']
    assert found['Found'][1] == fig.pal.color('b1') and found['Kept'][3] == 'D' and found['Goal'][2] == 'line'
    other = fig.in_palette('couture')
    other.layout()
    assert other.axes[0]._items()[0][1] == other.pal.color('b1')
    assert _comes_back(fig, tmp_path)
    # A series renamed on the page is renamed in its key
    e = next(e for e in fig.elements() if e.kind == 'legend' and e.key == 'two')
    assert 'second' in [s for s, *_ in _texts_on(fig.edit(e, text = 'second'))]


def test_lines_that_markers_tell_apart_show_them_in_their_key():
    def drawn(markers):
        # What a key adds to the drawing
        counts = []
        for place in ('above', False):
            fig, ax = vc.subplots(palette = 'lumen')
            for k, m in enumerate(markers):
                ax.plot([1, 2, 3], [k, k + 1, k], marker = m, label = f'line {k}', color = ('a1', 'b1')[k])
            if place:
                ax.legend(place)
            counts.append(len([op for op in fig._canvas().ops if op['kind'] != 'text']))
        return counts[0] - counts[1]
    # A marker more for each entry than where both lines carry the same
    assert drawn('os') >= drawn('oo') + 2


def test_panels_take_letters_headings_and_subtitles_over_their_plots(tmp_path):
    fig, axes = _series_page(2, 3)
    fig.panel(axes[0, :2], 'Two plots', 'What they share, told in a sentence of its own that is long enough to break')
    fig.panel(axes[0, 2], 'A third with a heading too long for the width of its plot')
    fig.panel(axes[1], 'The row below', letter = 'x')
    fig.legend('above', of = axes[0, :2])
    fig.layout()
    found = _texts_on(fig)
    at = {s: (x, y) for s, x, y in found}
    assert {'a', 'b', 'x', 'Two plots', 'The row below'} <= {*at}
    # Headings start under each other, on their letters' baselines, and the key under the subtitle with them
    near = lambda u, v: abs(u - v) < 1.5
    assert near(at['Two plots'][0], at['The row below'][0]) and at['Two plots'][1] == at['a'][1]
    told = [v for v in found if v[0].startswith('What they') or 'long enough' in v[0]]
    key = min((v for v in found if v[0] == 'one'), key = lambda v: -v[2])
    assert all(near(v[1], at['Two plots'][0]) for v in told) and key[2] < min(v[2] for v in told)
    assert 0 < key[1] - at['Two plots'][0] < 24
    # Everything lies over the titles of the plots, whose tops line up along the row
    assert all(v[2] > at['Plot 1'][1] for v in (*told, key)) and len({round(ax.rect[1] + ax.rect[3], 3) for ax in
                                                                     axes[0]}) == 1
    # No line of a heading runs past its panel
    assert sum(v[0].startswith('A third') or 'width of' in v[0] for v in found) == 2
    assert _comes_back(fig, tmp_path)
    assert 'Panel a, Two plots, What they share' in fig.alt_text and 'Panel x, The row below' in fig.alt_text
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert fig.legend_text().startswith('a, Two plots. What they share, told in a sentence')
    # The same plots again take the new heading and keep their letter, and the next panel takes one that none has
    fig.panel(axes[1], 'Another', 'With a word under it')
    texts = [s for s, *_ in _texts_on(fig)]
    assert 'Another' in texts and 'The row below' not in texts and 'x' in texts
    fig.panel(axes[1, 2], 'Within it')
    assert [t['s'] for t in fig._texts] == ['a', 'b', 'x', 'c']
    e = next(e for e in fig.elements() if e.kind == 'text' and fig.properties(e)['title'] == 'Another')
    assert not fig.moves(e)
    edited = fig.edit(e, title = 'By hand', subtitle = '')
    texts = [s for s, *_ in _texts_on(edited)]
    assert 'By hand' in texts and 'With a word under it' not in texts and _comes_back(edited, tmp_path)
    free = vc.Figure(60, 40, unit = 'mm')
    with pytest.raises(ValueError, match = 'letter sets one'):
        free.panel(free.add_axes((10, 10, 40, 20), unit = 'mm'), 'No grid')


def test_text_breaks_at_the_width_it_is_given():
    fig, ax = vc.subplots(figsize = (120, 80), unit = 'mm', palette = 'lumen')
    ax.plot([0, 1], [0, 1])
    said = 'A note of several words that takes more than one line of this page'
    ax.annotate(said, (0.5, 0.5), width = 80)
    ax.text(0.1, 0.9, said, width = 100)
    fig.text(5, 75, said, size = 8, unit = 'mm', width = 50)
    fig.letter(5, 3, 'a', 'Found', subtitle = said, width = 60)
    lines = [s for s, *_ in _texts_on(fig) if s in said and len(s) > 1]
    assert ' '.join(lines) == ' '.join([said] * 4)
    with vc.text.family(fig.pal.font, *fig._type_range()):
        starts = [i for i, s in enumerate(lines) if s.startswith('A note')] + [len(lines)]
        on_page = lines[starts[2]:starts[3]]
        # No wider than asked, and about as long as each other, as no last line holds a word alone
        assert len(on_page) > 1 and max(width(s, 8) for s in on_page) <= 50 * 72 / 25.4
        assert min(width(s, 8) for s in on_page) > 0.5 * max(width(s, 8) for s in on_page)
    for call in (lambda: fig.text(1, 1, 'a', width = 0), lambda: ax.annotate('a', (0, 0), width = -2)):
        with pytest.raises(ValueError, match = 'width has to be a number over zero'):
            call()


def test_brackets_clear_what_is_written_over_their_groups():
    def line(said):
        fig, ax = vc.subplots()
        ax.bar(['WT', 'KO', 'KD'], [3, 5, 2])
        if said:
            ax.annotate('5.0', ('KO', 5), offset = (0, 14), ha = 'center', va = 'bottom')
        ax.bracket('WT', 'KO', '**')
        fig.layout()
        with vc.text.family(fig.pal.font, *fig._type_range()):
            _, _, low, _ = next(iter(ax._bracket_plan().values()))
        top = next((ax.page(a['x'], a['y'])[1] + 14 + CAP_HEIGHT * a['size'] for a in ax.artists if
                    a['kind'] == 'text'), 0.0)
        return low, top, ax.page(1, 5)[1]
    low, top, bar = line(True)
    assert low > top > bar
    low, _, bar = line(False)
    assert low - bar < 14


def test_pages_with_keys_and_headings_are_composed_take_a_medium_and_new_data(tmp_path):
    pd = pytest.importorskip('pandas')
    def table(seed):
        rng = np.random.default_rng(seed)
        return pd.DataFrame({'x': rng.normal(size = 60), 'y': rng.normal(size = 60), 'g': rng.choice(['p', 'q'], 60)})
    first, second = table(0), table(1)
    fig, axes = vc.subplots(1, 3, figsize = (150, 60), unit = 'mm', palette = 'lumen')
    for ax in axes:
        ax.scatter('x', 'y', data = first, hue = 'g')
    fig.panel(axes[:2], 'Two plots', 'One key over both')
    fig.panel(axes[2], 'A third')
    fig.legend('above', of = axes[:2], entries = ['q', 'p'])
    fig.legend((110, 50), of = axes[2])
    new = fig.with_data(second)
    assert [t['title'] for t in new._texts] == ['Two plots', 'A third'] and new._texts[0]['panel'] == list(new.axes[:2])
    assert _comes_back(new, tmp_path) and [i[0] for i in new.axes[0]._items()] == ['q', 'p']
    # By the letters of its headings
    part = fig.with_data(b = second)
    assert np.allclose(part.axes[2].artists[0]['x'], new.axes[2].artists[0]['x'])
    assert np.allclose(part.axes[0].artists[0]['x'], fig.axes[0].artists[0]['x'])
    # Composed with another, a page keeps its keys, and a key of the page stands for all
    page = vc.compose([[fig, _series_page(1, 1)[0]]])
    page.legend('below')
    assert _comes_back(page, tmp_path) and _comes_back(page.with_data(second), tmp_path)
    assert _comes_back(fig.for_medium('nature-2'), tmp_path)
    for ext in ('pdf', 'pptx', 'png'):
        page.save(tmp_path / f'page.{ext}')


def test_free_labels_stand_right_beside_their_points_and_read_as_theirs():
    fig, ax = vc.subplots(figsize = (80, 60), unit = 'mm', palette = 'lumen')
    x, y = np.array([1.0, 2, 3, 4, 5]), np.array([1.0, 3, 2.6, 4.4, 4])
    ax.plot(x, y, marker = True, color = 'b1')
    ax.plot(x, y + 1.6, marker = True, color = 'a1')
    for n, px, py in zip((3, 6, 12, 25, 50), x, y):
        ax.annotate(str(n), (px, py), spread = 'free', size = 6)
    fig.layout()
    with vc.text.family(fig.pal.font, *fig._type_range()):
        spots = ax._place_names()
        points = np.array([ax.page(u, v) for shift in (0, 1.6) for u, v in zip(x, y + shift)])
        curves = [np.column_stack([np.interp(np.linspace(0, 4, 400), range(5), c) for c in zip(*run)]) for run in
                  (points[:5], points[5:])]
        for a in (a for a in ax.artists if a['kind'] == 'text'):
            left, middle, leader, _ = spots[id(a)]
            right = left + ax._note_size(a)[0]
            low, high = middle - 0.5 * CAP_HEIGHT * 6, middle + 0.5 * CAP_HEIGHT * 6
            gaps = lambda p: np.hypot(np.maximum(np.maximum(left - p[:, 0], p[:, 0] - right), 0),
                                      np.maximum(np.maximum(low - p[:, 1], p[:, 1] - high), 0))
            own = np.hypot(*(points - ax.page(a['x'], a['y'])).T).argmin()
            away = gaps(points)
            # Nearer its own point than any other, off every line, and with no hairline, as none stands apart
            assert leader is None and away.argmin() == own and away[own] < 9
            assert min(gaps(c).min() for c in curves) > 0.3


def test_the_editor_says_where_a_key_on_the_page_lies(qt):
    from PySide6.QtWidgets import QComboBox, QFormLayout
    fig, _ = _series_page()
    fig.legend((12, 5))
    editor = qt.FigureEditor(fig)
    editor.select(next(e for e in editor.figure.elements() if e.kind == 'legend'))
    fields = [editor.form.itemAt(i, QFormLayout.FieldRole) for i in range(editor.form.rowCount())]
    boxes = [v.widget() for v in fields if v and isinstance(v.widget(), QComboBox)]
    place = next(w for w in boxes if w.findText('above') >= 0)
    assert place.currentText() == '12, 5 mm'
    place.activated.emit(place.findText('above'))
    assert editor.figure.axes[0]._legend_opts == 'above'


def test_names_keep_clear_of_a_slanted_line_and_of_reading_as_one():
    fig, ax = vc.subplots(figsize = (5, 4), palette = 'couture')
    at = np.array([1.0, 2.0, 3.0, 4.0])
    ax.scatter(at, at, names = list(map('Sample {}'.format, 'abcd')), annotate = list(map('Sample {}'.format, 'abcd')))
    ax.axline((0, 0), slope = 1)
    fig.layout()
    line = np.array([ax.page(v, v) for v in np.linspace(0, 5, 400)])
    with vc.text.family(fig.pal.font):
        spots = [(ax._place_names()[id(a)], ax._note_size(a)[0], a['size']) for a in ax.artists if a.get('free')]
    assert len(spots) == 4
    for (x, y, leader, _), wide, size in spots:
        inside = (line[:, 0] > x) & (line[:, 0] < x + wide) & (abs(line[:, 1] - y) < size / 2)
        assert leader is None and not inside.any()
    # Two points a name's width apart take names that do not run on into each other
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'lumen')
    ax.scatter([1, 1.33, 3], [1, 1, 2], names = ['GNA', 'ASA', 'far'], annotate = ['GNA', 'ASA'])
    fig.layout()
    with vc.text.family(fig.pal.font):
        (a, b) = [(*ax._place_names()[id(v)][:2], ax._note_size(v)[0], v['size']) for v in ax.artists if v.get('free')]
    assert abs(a[1] - b[1]) > a[3] or max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2]) > 0.9 * a[3]
    # A line whose point lies far outside the axes crosses them all the same
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'lumen')
    ax.scatter([100, 102], [100, 102])
    ax.axline((0, 0), slope = 1)
    fig.layout()
    assert len(ax.boxes()) > 100 and ax.boxes()[:, 2].max() > ax.rect[0] + 0.9 * ax.rect[2]


def test_a_key_placed_by_hand_stays_on_a_page_whose_type_grows():
    fig, ax = vc.subplots(figsize = (4, 4), palette = 'lumen')
    for k in range(6):
        ax.plot([1, 2], [k, k + 1], label = f'Series {k}')
    fig.legend((50, 80), columns = 1)
    for page in (fig, fig.for_medium('slide')):
        names = [op for op in page._canvas().ops if op['kind'] == 'text' and op['text'].startswith('Series')]
        assert len(names) == 6 and min(op['ctm'][5] + op['y'] for op in names) > 0


def test_a_subtitle_is_never_larger_than_its_heading():
    for name in ('lumen', 'couture', 'poster', 'aura', 'relief', 'ember'):
        fig, ax = vc.subplots(palette = name)
        ax.plot([1, 2], [1, 2])
        fig.panel(ax, 'A heading', 'And a word under it')
        sizes = {op['text'].lower(): op['size'] for op in fig._canvas().ops if op['kind'] == 'text'}
        assert sizes['and a word under it'] < sizes['a heading'], name


def test_a_page_key_names_a_group_once_and_outlives_the_plot_that_held_it(tmp_path):
    pd = pytest.importorskip('pandas')
    rng = np.random.default_rng(1)
    table = pd.DataFrame({'x': rng.normal(size = 90), 'y': rng.normal(size = 90), 'g': ['p', 'q'] * 45,
                          'c': ['u', 'v', 'w'] * 30})
    named = lambda fig: [s for s, *_ in _texts_on(fig)].count('p')
    # Filled curves beside the plot and points in it are one group
    fig = vc.jointplot(table, x = 'x', y = 'y', hue = 'g', palette = 'lumen')[0]
    fig.legend('above')
    assert named(fig) == 1
    # A build-up shows the entry with the first marks of its group, and it steps back once they do on every plot
    assert [named(step) for step in fig.build('series')] == [0, 1, 1]
    def entry():
        # The swatch's colors, which the entry's name follows
        ops = fig._canvas().ops
        at = next(i for i, op in enumerate(ops) if op['kind'] == 'text' and op['text'] == 'q')
        return [(op['fill_rgb'], op['stroke_rgb'], op['fill_alpha']) for op in ops[at - 1:at + 1]]
    lit = entry()
    fig.axes[0].highlight('p')
    assert entry() == lit
    for ax in fig.axes[1:]:
        ax.highlight('p')
    assert entry() != lit
    for place in ('above', 'right'):
        fig = vc.facet(table, 'scatter', x = 'x', y = 'y', hue = 'g', col = 'c', palette = 'lumen')[0]
        fig.legend(place)
        fig.panel(fig.axes, 'Three plots')
        for gone in 'uw':
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                new = fig.with_data(table[table.c != gone])
            assert named(new) == 1 and len(new._texts[0]['panel']) == 2 and _comes_back(new, tmp_path)


WORKFLOW = ['Serum', {'Wet lab': ['Denaturation', 'PNGase F', 'Clean-up']},
            ['N-glycans', ['O-glycans', 'Permethylation']], 'LC-MS/MS', 'Data']


def _laid(ax):
    """The boxes (x, y, width, height) of a schematic's steps and of its groups' grounds by name, the (from, to,
    points, whether dashed, label) of its arrows, and the size of its type, on the page as laid out."""
    flow = next(a['flow'] for a in ax.artists if a['kind'] == 'steps')
    plan = ax._flow_plan(flow)
    steps = {p.name: v['box'] for p, v in zip(flow['steps'], plan['steps'])}
    grounds = {p.name: v['box'] for p, v in zip(flow['groups'], plan['grounds'])}
    arrows = [(*(p.name for p in link['of']), [v[-2:] for v in way['steps']], way['back'], way['label'])
              for link, way in zip(flow['links'], plan['ways'])]
    return steps, grounds, arrows, plan['em']


def _inside(box, outer, slack = 0.01):
    return (box[0] >= outer[0] - slack and box[1] >= outer[1] - slack and
            box[0] + box[2] <= outer[0] + outer[2] + slack and box[1] + box[3] <= outer[1] + outer[3] + slack)


@pytest.mark.parametrize('size', [(7, None), (7, 2), (3, 6), (2.5, None)])
@pytest.mark.parametrize('name', NAMES)
def test_a_schematic_finds_room_for_every_step_and_arrow(name, size):
    fig, ax = vc.schematic(WORKFLOW, size, name, links = [('Data', 'Wet lab', 'Repeat')])
    fig.layout()
    steps, grounds, arrows, em = _laid(ax)
    boxes = list(steps.values())
    assert all(_inside(b, (0, 0, fig.width, fig.height)) for b in [*boxes, *grounds.values()])
    for i, (x, y, w, h) in enumerate(boxes):
        for u, v, p, q in boxes[i + 1:]:
            assert x + w <= u + 0.01 or u + p <= x + 0.01 or y + h <= v + 0.01 or v + q <= y + 0.01
    for s, box in steps.items():
        assert _inside(box, grounds['Wet lab']) == (s in ('Denaturation', 'PNGase F', 'Clean-up'))
    # No arrow crosses a step, and each starts and ends at what it joins
    def far(p, box):
        return math.hypot(max(box[0] - p[0], 0, p[0] - box[0] - box[2]), max(box[1] - p[1], 0, p[1] - box[1] - box[3]))
    for a, b, points, _, _ in arrows:
        both = {**grounds, **steps}
        assert far(points[0], both[a]) < em and far(points[-1], both[b]) < em
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            for t in np.linspace(0, 1, 40):
                at = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
                assert not any(x + 0.5 < at[0] < x + w - 0.5 and y + 0.5 < at[1] < y + h - 0.5 for x, y, w, h in
                               boxes), (a, b)


def test_a_list_branches_a_dict_groups_and_arrows_follow_the_order():
    ax = vc.schematic(WORKFLOW, (9, 3))[1]
    ax.figure.layout()
    joined = {(a, b) for a, b, *_ in _laid(ax)[2]}
    # An arrow reaches a group at its ground, and each branch runs through its own steps
    assert joined == {('Serum', 'Wet lab'), ('Denaturation', 'PNGase F'), ('PNGase F', 'Clean-up'),
                      ('Wet lab', 'N-glycans'), ('Wet lab', 'O-glycans'), ('O-glycans', 'Permethylation'),
                      ('N-glycans', 'LC-MS/MS'), ('Permethylation', 'LC-MS/MS'), ('LC-MS/MS', 'Data')}
    bare = vc.schematic(WORKFLOW, arrows = False, links = [('Serum', 'Data')])[1]
    bare.figure.layout()
    assert [v[:2] for v in _laid(bare)[2]] == [('Serum', 'Data')]


def test_an_arrow_back_is_dashed_and_its_label_stays_clear():
    fig, ax = vc.schematic(['A step', 'Another', 'A third'], (6, None), links = [
        ('A third', 'A step', 'until it fits'), ('A step', 'Another', 'always')])
    fig.layout()
    steps, _, arrows, _ = _laid(ax)
    by = {v[:2]: v[2:] for v in arrows}
    # A label for neighbors goes on the arrow that is there already
    assert len(arrows) == 3 and by['A step', 'Another'][2][0] == 'always' and not by['A step', 'Another'][1]
    points, back, label = by['A third', 'A step']
    assert back and label[0] == 'until it fits' and not by['Another', 'A third'][1]
    # It goes around the steps, and the label is clear of them
    assert min(y for _, y in points) < min(b[1] for b in steps.values())
    assert label[2] < min(b[1] for b in steps.values())


def test_a_schematic_runs_as_it_is_told_and_else_as_it_fits():
    ups = {}
    for how in ('right', 'down'):
        ax = vc.schematic(['A', 'B', 'C'], (5, 5), direction = how)[1]
        ax.figure.layout()
        ups[how] = np.array(list(_laid(ax)[0].values()))
    assert np.ptp(ups['right'][:, 1]) < 0.01 < np.ptp(ups['right'][:, 0])
    assert np.ptp(ups['down'][:, 0]) < 0.01 < np.ptp(ups['down'][:, 1])
    for size, side in (((8, 2), 0), ((2, 8), 1)):
        ax = vc.schematic(['Sample', 'Release', 'Measure', 'Annotate'], size)[1]
        ax.figure.layout()
        spots = np.array(list(_laid(ax)[0].values()))
        assert np.ptp(spots[:, side]) > 10 * np.ptp(spots[:, 1 - side])
    # A group runs as it is told within a whole that runs otherwise
    ax = vc.schematic(['A', {'G': ['B', 'C']}, 'D'], (8, 4), direction = {'': 'right', 'G': 'down'})[1]
    ax.figure.layout()
    at = _laid(ax)[0]
    assert at['B'][0] == pytest.approx(at['C'][0]) and at['A'][0] < at['B'][0] < at['D'][0]


def test_a_schematic_takes_the_page_it_needs():
    low = vc.schematic(['A', 'B', 'C'], (180, None), unit = 'mm')[0]
    tall = vc.schematic(['Alpha', 'Beta', 'Gamma'], (25, None), unit = 'mm')[0]
    for fig in (low, tall):
        fig.layout()
    assert low.height < low.width and tall.height > tall.width and tall.width <= 25 / 25.4 * 72 + 0.01
    one = vc.schematic(['Alone'])[0]
    assert one.width < 200 and one.height < 200
    with pytest.raises(ValueError, match = 'width and a height above zero'):
        vc.schematic(['A'], (-3, 2))


def test_steps_take_notes_numbers_and_colors_and_say_them(tmp_path):
    fig, ax = vc.schematic(['Serum', {'Lab': ['PNGase F', 'PGC']}], (7, 2), 'aura', notes = {'Serum': 'n = 12'},
                           colors = {'Lab': 'b1', 'PGC': 'a2'}, number = True)
    fig.layout()
    said = [op['text'] for op in fig.display_list() if op['kind'] == 'text']
    assert {'n = 12', '1', '2', '3'} <= set(said)
    shades = dict(zip(['Serum', 'PNGase F', 'PGC'], next(a for a in ax.artists if a['kind'] == 'steps')['rgb']))
    assert [shades[k] for k in shades] == [fig.pal.color(v) for v in ('a1', 'b1', 'a2')]
    assert fig.alt_text == 'A schematic of 3 steps: Serum, PNGase F, and PGC.'
    fig.save(tmp_path / 'flow.png')
    assert vc.open(tmp_path / 'flow.png').to_svg() == fig.to_svg()


def test_text_on_a_color_shows_against_it_in_every_palette():
    for pal in (made for name in NAMES for made in (get_palette(name), get_palette(name).dark())):
        for shade in ('a0', 'a1', 'a2', 'a3', 'b0', 'b1', 'b2', 'b3'):
            assert apca(pal.color(pal.text_on(shade)), pal.color(shade)) > 50, (pal.name, shade)


@pytest.mark.parametrize('kwargs, said', [
    (dict(steps = []), 'holds no step'), (dict(steps = ['A', {'G': []}]), "'G' of a schematic holds no step"),
    (dict(steps = ['A', None]), 'goes by its name'), (dict(steps = ['A', '']), 'goes by its name'),
    (dict(links = [('A', 'Q')]), "'Q', which is no step or group"), (dict(links = [('A', )]), 'A link is'),
    (dict(links = [('G', 'B')]), 'holds the other'), (dict(links = [('A', 'A')]), 'holds the other'),
    (dict(steps = ['A', 'B', 'A'], links = [('B', 'A')]), 'several steps are called'),
    (dict(steps = ['A', 'B', 'A'], plots = ['A']), 'several steps are called'),
    (dict(notes = {'Q': 'x'}), "'Q', which is no step or group"), (dict(plots = ['G']), "'G', which is no step of"),
    (dict(plots = {'A': (0, 2)}), 'width, height'), (dict(colors = {'A': 'zz'}), "Unknown color 'zz'"),
    (dict(direction = 'up'), "'right' or 'down'"), (dict(direction = {'A': 'down'}), "'A', which is no step"),
    (dict(plots = ['A'], glyphs = {'A': _beads('ab')}), 'a drawing already')])
def test_a_schematic_says_what_it_cannot_take(kwargs, said):
    with pytest.raises(ValueError, match = re.escape(said)):
        vc.schematic(**{'steps': ['A', {'G': ['B', 'C']}], **kwargs})


def _with_plots(palette = 'lumen', size = (183, 60), **more):
    glycan = re.sub('<text.*?</text>', '', _beads('abc|d'))
    fig, ax = vc.schematic(['Run', 'Glycan', 'Abundances'], size, palette, 'mm', plots = {'Run': None,
                           'Abundances': (9, 7)}, glyphs = {'Glycan': glycan}, notes = {'Run': 'negative mode'}, **more)
    ax.inset(at = 'Run').plot([0, 1, 2, 3], [0, 4, 1, 3]).off()
    ax.inset(at = 'Abundances').bar(['A', 'B', 'C'], [3, 5, 2]).set_ylabel('%')
    return fig, ax


def test_steps_hold_drawings_and_plots_in_their_own_room():
    fig, ax = _with_plots()
    fig.layout()
    steps, _, arrows, _ = _laid(ax)
    for plot, name in zip(fig.axes[1:], ('Run', 'Abundances')):
        assert _inside(plot.rect, steps[name])
        # Its type is smaller than the page's, and its marks with it
        assert plot.pal.tick_size < ax.pal.tick_size and plot.pal.line_width < ax.pal.line_width
    beads = _symbols(fig.display_list())
    x, y, w, h = steps['Glycan']
    assert len(beads) == 4 and all(x <= u <= x + w and y <= v <= y + h for u, v, _ in beads)
    assert len(arrows) == 2
    with pytest.raises(ValueError, match = "No step 'Glycan' of a schematic on these axes holds a plot"):
        ax.inset(at = 'Glycan')


def test_a_schematic_with_all_it_holds_comes_back_from_files_and_code(tmp_path):
    fig, ax = _with_plots('aura', highlight = ['Run'])
    svg = fig.to_svg()
    assert fig.to_svg() == svg and fig.in_palette('aura').to_svg() == svg
    assert fig.in_palette('poster').to_svg() == _with_plots('poster', highlight = ['Run'])[0].to_svg()
    for kind in ('svg', 'png', 'pdf'):
        fig.save(tmp_path / f'flow.{kind}')
        assert vc.open(tmp_path / f'flow.{kind}').to_svg() == svg
    made = {}
    exec(fig.to_code(), made)
    assert made['fig'].to_svg() == svg


def test_a_schematic_reads_an_svg_file_once_and_keeps_its_text(tmp_path):
    (tmp_path / 'icon.svg').write_text(_beads('ab'), encoding = 'utf-8')
    fig = vc.schematic(['Tube', 'Data'], glyphs = {'Tube': str(tmp_path / 'icon.svg')})[0]
    svg = fig.to_svg()
    (tmp_path / 'icon.svg').unlink()
    assert fig.in_palette('lumen').to_svg() == svg and len(_symbols(fig.display_list())) == 2


@pytest.mark.parametrize('medium', ['nature-1', 'nature-2', 'slide'])
def test_a_schematic_grows_as_tall_as_its_type_needs_in_a_medium(medium):
    for fig in (vc.schematic(WORKFLOW, (183, 40), unit = 'mm')[0], _with_plots()[0]):
        assert fig.for_medium(medium).check() == []


@pytest.mark.parametrize('before, after', [(['N', 'O'], 'Data'), ('Protein', ['N', 'O']), (['N', 'O'], ['PGC', 'CE'])])
def test_arrows_of_branches_at_a_break_run_beside_them(before, after):
    links = [('N', 'Data', 'by PGC')] if after == 'Data' else []
    fig, ax = vc.schematic(['Serum', before, after, 'End'], (2.6, 3), direction = 'right', links = links)
    fig.layout()
    steps, _, arrows, em = _laid(ax)
    assert len({round(y + h / 2) for s, (_, y, _, h) in steps.items() if s in ('Serum', 'End')}) == 2
    for a, b, points, _, label in arrows:
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            for x, y, w, h in steps.values():
                assert not (min(x0, x1) < x + w - 0.5 and max(x0, x1) > x + 0.5 and min(y0, y1) < y + h - 0.5 and
                            max(y0, y1) > y + 0.5), (a, b)
        if label:
            # Over the run beside its own branch, and on the page
            x, y, w, h = steps['N']
            half = width(label[0], label[3], fig.pal.text_bold) / 2
            assert x + w < label[1] - half and label[1] + half < fig.width and y < label[2] < y + h + em


def test_a_schematic_is_a_panel_as_any_plot_is():
    chart = vc.subplots(figsize = (3, 3))[0]
    chart.axes[0].bar(['A', 'B'], [1, 2])
    page = vc.compose('aa;bc', dict(a = _with_plots(size = (183, 45))[0], b = chart, c = chart), (183, 140),
                      unit = 'mm', medium = 'nature-2')
    assert page.check() == []
    made = {}
    exec(page.to_code(), made)
    assert made['fig'].to_svg() == page.to_svg()


def test_a_highlight_fades_the_other_steps_with_their_plots_and_no_ground_hides_them():
    fig, ax = vc.schematic(['Run', {'Model': ['One', 'Two']}], (7, 2), 'aura', plots = ['Run'], highlight = ['Two'])
    ax.inset(at = 'Run').plot([0, 1], [0, 1]).off()
    whole = fig.in_palette('aura')
    whole.axes[0].highlight(None)
    fig.layout()
    ops = fig._shapes()
    # Both steps are drawn over their ground
    at = {name: next(i for i, op in enumerate(ops) if op.get('part') == name) for name in ('Model', 'One', 'Two')}
    assert at['Model'] < at['One'] < at['Two']
    lines = [[op['stroke_rgb'] for op in f._shapes() if op.get('scope') == ('a1', 'marks') and op['kind'] == 'path' and
              op['stroke']] for f in (fig, vc.schematic(['Run'], (7, 2), 'aura')[0])]
    own = fig.pal.color('a1')
    assert lines[0] and all(np.linalg.norm(np.subtract(v, own)) > 0.2 for v in lines[0])


def test_blocks_cast_their_shadow_on_their_ground():
    fig, ax = vc.schematic([{'Wet lab': ['Lysis', 'Digestion']}], (5, 2), 'lumen')
    dpi, (x, y, w, h) = 144, (fig.layout(), _laid(ax)[0]['Lysis'])[1]
    flat = vc.schematic([{'Wet lab': ['Lysis', 'Digestion']}], (5, 2), dataclasses.replace(vc.get_palette('lumen'),
                                                                                         shadow = 0.0))[0]
    at = (int((fig.height - y + 2.0) * dpi / 72), int((x + w / 2) * dpi / 72))
    shaded, plain = (f.to_rgba(dpi)[at][:3].astype(int) for f in (fig, flat))
    assert (plain - shaded).max() > 4
    # Threads drawing it at once agree with one alone
    alone = fig.to_rgba(dpi)
    assert all((fig.to_rgba(dpi) == alone).all() for _ in range(3))


def test_steps_are_edited_by_name_and_the_edits_carry_over():
    fig, ax = _with_plots(links = [('Abundances', 'Run', 'again')], colors = {'Run': 'b1'})
    step = lambda f, name: next(e for e in f.elements() if e.kind == 'step' and e.key == name)
    e = step(fig, 'Run')
    assert fig.properties(e) == {'text': 'Run', 'note': 'negative mode', 'color': 'b1', 'highlit': False}
    assert fig.find((e.box[0] + e.box[2]) / 2, e.box[3] - 2)[:4] == ('step', 0, 0, 'Run')
    new = fig.edit(e, text = 'LC-MS/MS', note = 'PGC', color = 'a2')
    flow = new.axes[0].artists[-1]['flow']
    assert flow['text'] == ['LC-MS/MS', 'Glycan', 'Abundances'] and flow['notes'] == {'LC-MS/MS': 'PGC'}
    # All that named the step goes with it: its color, its plot, and the arrow back to it
    assert new.properties(step(new, 'LC-MS/MS'))['color'] == 'a2' and len(new.axes) == 3
    assert ('Abundances', 'LC-MS/MS') in {v[:2] for v in _laid(new.axes[0])[2]}
    lit = new.edit(step(new, 'Glycan'), highlit = True)
    assert lit.properties(step(lit, 'Glycan'))['highlit'] and lit.axes[0]._focus == {'Glycan'}
    assert lit.edit(step(lit, 'Glycan'), highlit = False).to_svg() == new.to_svg()
    assert fig.edit(e, note = '').axes[0].artists[-1]['flow']['notes'] == {}
    with pytest.raises(ValueError, match = 'goes by its name'):
        fig.edit(e, text = '')
    # A longer name makes the whole smaller, its plots too, at any medium, and a figure drawn again takes the name
    for f in (fig, fig.for_medium('nature-1')):
        long = f.edit(step(f, 'Run'), text = 'Liquid chromatography and mass spectrometry')
        assert [ax._inset[2] for ax in long.axes[1:]] == ['Liquid chromatography and mass spectrometry', 'Abundances']
        assert {ax._inset[3] for ax in long.axes[1:]} == {long.axes[0]._flow_scaled()}
        exec(long.to_code(), ns := {})
        assert ns['fig'].to_svg() == long.to_svg()
        assert long.edit(step(long, long.axes[1]._inset[2]), text = 'Run').to_svg() == f.to_svg()
    again = new.with_data(_with_plots(links = [('Abundances', 'Run', 'again')], colors = {'Run': 'b1'})[0])
    assert again.to_svg() == new.to_svg()


def test_the_editor_renames_a_step_and_keeps_it_selected(qt):
    fig, _ = vc.schematic(['Serum', 'PGC'], (5, 2))
    editor = qt.FigureEditor(fig)
    editor.select(next(e for e in fig.elements() if e.kind == 'step' and e.key == 'PGC'))
    editor.change('text', 'RPLC')
    assert editor.selection.key == 'RPLC' and editor.figure.axes[0].artists[-1]['flow']['text'] == ['Serum', 'RPLC']


def test_an_interactive_schematic_tells_its_steps_and_arrows():
    fig, _ = vc.schematic(['Serum', {'Lab': ['PNGase F', 'PGC']}], (7, 2), links = [('Lab', 'Serum', 'again')])
    svg = fig.to_svg(interactive = True)
    assert ElementTree.fromstring(svg) is not None
    for said in ('PNGase F', 'Lab → Serum', 'Serum → Lab', 'PNGase F → PGC'):
        assert said in svg
    assert 'PNGase F → PGC' not in fig.to_svg()


def test_what_changed_in_a_schematic_is_told_by_its_steps():
    old = vc.schematic(['Serum', 'PNGase F', 'PGC'], notes = {'Serum': 'n = 12'})[0]
    def told(*args, **kwargs):
        return ' '.join(vc.compare(old, vc.schematic(*args, **kwargs)[0]))
    assert vc.compare(old, old.in_palette('lumen')) == []
    assert "'Serum' says 'n = 20', and said 'n = 12'" in told(['Serum', 'PNGase F', 'PGC'], notes = {'Serum': 'n = 20'})
    # What a step holds is told by its name too, and a new name alone is no other plot
    assert "'PGC' holds a plot of 9 by 7, and held no plot" in told(['Serum', 'PNGase F', 'PGC'],
                                                                    plots = {'PGC': (9, 7)})
    fig = _with_plots()[0]
    e = next(e for e in fig.elements() if e.kind == 'step' and e.key == 'Run')
    assert vc.compare(fig, fig.edit(e, text = 'Scan')) == ["Panel a: schematic, 1 step is gone: 'Run'",
                                                           "Panel a: schematic, 1 step is new: 'Scan'"]
    green, red = (vc.schematic(['Run', 'Glycan'], glyphs = {'Glycan': v})[0] for v in (
        _beads('ab'), _beads('ab').replace('#058F60', '#C23537')))
    assert vc.compare(green, red) == ["Schematic, 'Glycan' shows another drawing"]
    fresh = told(['Serum', 'PNGase F', 'RPLC', 'Data'], notes = {'Serum': 'n = 12'})
    assert "1 step is gone: 'PGC'" in fresh and "2 steps are new: 'RPLC' and 'Data'" in fresh
    assert 'another order' in told(['PNGase F', 'Serum', 'PGC'], notes = {'Serum': 'n = 12'})
    more = told(['Serum', 'PNGase F', 'PGC'], notes = {'Serum': 'n = 12'}, links = [('PGC', 'Serum')],
                colors = {'PGC': 'b1'})
    assert "1 arrow is new: 'PGC to Serum'" in more and "color of 'PGC': b1, was none" in more


def test_the_source_data_and_legend_of_a_schematic_are_those_of_its_plots():
    fig, _ = _with_plots(number = True, links = [('Abundances', 'Run')])
    (_, sheets), = fig.source_data().items()
    assert list(sheets) == ['Run, lines', 'Abundances, bars']
    said = fig.legend_text()
    assert 'numbers, the order of the steps' in said and 'dashed arrow, return to an earlier step' in said
    assert 'Abundances: A bar chart of 3 bars.' in fig.alt_text


def test_a_schematic_builds_up_by_highlights_with_its_plots_following():
    fig, ax = _with_plots()
    first, last = fig.build([['Run'], None])
    assert first.axes[0]._focus == {'Run'} and all(a._focus is None for a in first.axes[1:])
    assert last.to_svg() == fig.to_svg()


def test_slides_carry_their_figures(tmp_path, monkeypatch):
    def draw(top, palette = 'lumen'):
        fig, ax = vc.subplots(figsize = (4, 3), palette = palette)
        ax.bar(['a', 'b'], [1, top], label = 'one')
        ax.plot(['a', 'b'], [top, 1], label = 'two')
        ax.set_title('Top & <b> %d' % top)
        return fig
    fig, other = draw(3), draw(5, 'ember')
    path = fig.save(tmp_path / 'one.pptx')
    data = path.read_bytes()
    assert fig.save(path).read_bytes() == data
    assert vc.open(path).to_png(60) == vc.open(data, slide = 1).to_png(60) == fig.to_png(60)
    assert vc.open(path, 'couture').to_svg() == fig.in_palette('couture').to_svg()
    assert vc.compare(path, fig) == [] and vc.compare(path, other) == vc.compare(fig, other)
    assert vc.compose([[path, other]]).to_svg() == vc.compose([[fig, other]]).to_svg()
    # Without its source a file holds exactly the slide, as bytes do unless asked
    assert fig.save(tmp_path / 'bare.pptx', source = False).read_bytes() == fig.to_pptx() == vc.deck(fig)
    assert vc.deck(fig, source = True) == data
    with pytest.raises(ValueError, match = 'carries no figure source'):
        vc.open(tmp_path / 'bare.pptx')
    with pytest.raises(ValueError, match = 'PowerPoint deck'):
        vc.open(fig.save(tmp_path / 'a.pdf'), slide = 1)
    # The parts that PowerPoint asks for: the presentation lists each source as its slide does
    deck = vc.deck([fig, other, fig], tmp_path / 'deck.pptx')
    parts, slides, _ = _deck(deck.read_bytes())
    for n, slide in enumerate(slides, 1):
        assert slide.count('<p:custData r:id="rIdc"/>') == 1
        assert f'"../../customXml/item{n}.xml"' in parts[f'ppt/slides/_rels/slide{n}.xml.rels'].decode()
        assert f'"../customXml/item{n}.xml"' in parts['ppt/_rels/presentation.xml.rels'].decode()
        assert f'"/customXml/itemProps{n}.xml"' in parts['[Content_Types].xml'].decode()
    assert len(set(re.findall(r'itemID="([^"]+)"', ''.join(v.decode() for k, v in parts.items() if 'Props' in k)))) == 3
    assert vc.open(deck, slide = 2).to_png(60) == other.to_png(60) and vc.open(deck, slide = 3).to_svg() == fig.to_svg()
    with pytest.raises(ValueError, match = "holds 3 figures; vc.open's slide picks one of 1, 2, and 3"):
        vc.open(deck)
    with pytest.raises(ValueError, match = 'on slide 4'):
        vc.open(deck, slide = 4)
    steps = fig.build('series')
    built = fig.save(tmp_path / 'build.pptx', build = 'series')
    assert [vc.open(built, slide = i).to_png(60) for i in range(1, len(steps) + 1)] == [v.to_png(60) for v in steps]
    # A source larger than its slide stays out, and the warning says of which slides
    monkeypatch.setattr(vc.figure, 'SOURCE_FLOOR', 1000)
    large, ax = vc.subplots()
    ax.heatmap(np.random.default_rng(0).normal(size = (150, 150)))
    with pytest.warns(UserWarning, match = 'on slides 2 and 3, .* larger than its slide .* source = True keeps it'):
        mixed = vc.deck([fig, large, large], tmp_path / 'mixed.pptx')
    assert vc.open(mixed).to_png(60) == fig.to_png(60)
    kept = vc.deck([fig, large], tmp_path / 'kept.pptx', source = True)
    assert vc.open(kept, slide = 2).to_png(60) == large.to_png(60)


def test_figures_come_back_from_a_deck_that_others_changed(tmp_path):
    pptx = pytest.importorskip('pptx')
    figs = [vc.subplots(figsize = (4, 3), palette = p)[0] for p in ('lumen', 'aura', 'poster')]
    for i, fig in enumerate(figs):
        fig.axes[0].bar(['a', 'b'], [1, 2 + i])
    path = vc.deck(figs, tmp_path / 'deck.pptx')
    # Slides count as they stand in the deck, whatever their files are called, and one may hold two figures
    deck = pptx.Presentation(str(path))
    order = deck.slides._sldIdLst
    order.insert(0, order[2])
    deck.slides.add_slide(deck.slide_layouts[0])
    first, last = deck.slides[0], deck.slides[1]
    last.part.relate_to(first.part.rels['rIdc'].target_part, first.part.rels['rIdc'].reltype)
    extra = next(r.rId for r in last.part.rels.values() if r.target_part is first.part.rels['rIdc'].target_part)
    shape = copy.deepcopy(first.shapes[0]._element)
    shape.xpath('.//p:custData')[0].set(next(k for k in shape.xpath('.//p:custData')[0].attrib), extra)
    last.shapes._spTree.append(shape)
    deck.save(str(path))
    assert vc.open(path, slide = 1).to_png(60) == figs[2].to_png(60)
    assert vc.open(path, slide = (2, 1)).to_png(60) == figs[0].to_png(60)
    assert vc.open(path, slide = (2, 2)).to_png(60) == figs[2].to_png(60)
    with pytest.raises(ValueError, match = r'1, \(2, 1\), \(2, 2\), and 3'):
        vc.open(path, slide = 2)


def test_steps_and_arrows_are_named_shapes_in_powerpoint(tmp_path):
    pptx = pytest.importorskip('pptx')
    vc.schematic(['Serum', {'Lab': ['PNGase F', 'PGC']}], (7, 2))[0].save(tmp_path / 'flow.pptx')
    shapes = list(pptx.Presentation(str(tmp_path / 'flow.pptx')).slides[0].shapes)
    names, said = [s.name for s in shapes], [s.text_frame.text for s in shapes if s.has_text_frame]
    assert any(n.endswith('steps 0 PNGase F') for n in names) and any('PNGase F → PGC' in n for n in names)
    assert {'Serum', 'Lab', 'PNGase F', 'PGC'} <= set(said)


def test_fill_draws_an_area_with_holes_in_every_format(tmp_path):
    fig = vc.Figure(3, 3)
    ax = fig.add_subplot()
    x = np.array([0, 4, 4, 0, np.nan, 1, 3, 3, 1, np.nan, 6, 8, 7])
    y = np.array([0, 0, 4, 4, np.nan, 1, 1, 3, 3, np.nan, 0, 0, 2])
    ax.fill(x, y, 'a1', alpha = 1.0, label = 'Area')
    for inside in ((0.5, 2), (3.5, 2), (7, 0.7)):
        np.testing.assert_allclose(_pixel(fig, ax, *inside), 255 * np.array(ax.pal.color('a1')), atol = 3)
    assert min(_pixel(fig, ax, 2, 2).min(), _pixel(fig, ax, 5, 2).min()) > 225
    for name in ('f.svg', 'f.pdf', 'f.pptx'):
        fig.save(tmp_path / name)
    assert vc.open(tmp_path / 'f.svg').to_svg() == fig.to_svg()
    assert list(fig.source_data()['Figure']) == ['Outlines']
    with pytest.raises(ValueError):
        ax.fill([0, 1], [0, 1, 2])


def test_an_outline_once_around_a_polar_plot_holds_its_middle():
    fig = vc.Figure(3, 3)
    ax = fig.add_subplot()
    ax.set_polar(period = 360)
    turn = np.linspace(0, 360, 73)
    ax.fill(turn, np.full(73, 2.0), 'a1', alpha = 1.0)
    ax.set_ylim(0, 3)
    np.testing.assert_allclose(_pixel(fig, ax, 50, 0.3), 255 * np.array(ax.pal.color('a1')), atol = 3)
    assert _pixel(fig, ax, 50, 2.6).min() > 200


@pytest.mark.parametrize('name', NAMES)
def test_a_shade_between_two_is_named_by_its_place(name):
    pal = get_palette(name)
    np.testing.assert_allclose(pal.color('a1.5'), (np.array(pal.color('a1')) + pal.color('a2')) / 2, atol = 1e-9)
    np.testing.assert_allclose(pal.color('b2.0'), pal.color('b2'), atol = 1e-9)
    dark, mid, light = (_oklch(c)[0] for c in pal.shades('b1.5'))
    assert dark < mid < light and pal.shades('b1.5') is pal.shades('b1.5')
    # Points and ridges on a scale keep the rims that they have had
    assert _oklch(pal.shades('b1.5', mixed = True)[0])[0] < mid
    for wrong in ('a3.5', 'c1.5', 'a1.'):
        with pytest.raises(ValueError, match = 'between two'):
            pal.color(wrong)


def test_boxes_and_violins_of_known_numbers_equal_those_of_their_values():
    rng = np.random.default_rng(0)
    values = [rng.normal(k, 1, 60) for k in range(3)]
    fig, axes = vc.subplots(1, 4)
    axes[0].boxplot(values)
    boxes = axes[0].artists[0]
    stats = [(*s[:5], v[(v < s[0]) | (v > s[4])]) for s, v in zip(boxes['stats'], values)]
    axes[1].boxplot(stats = stats)
    assert [list(map(float, s[:5])) for s in axes[1].artists[0]['stats']] == [
        list(map(float, s[:5])) for s in boxes['stats']]
    assert [len(v) for v in axes[1].artists[0]['values']] == [len(s[5]) for s in stats]
    axes[2].violinplot(values)
    shapes = axes[2].artists[0]['shapes']
    axes[3].violinplot(shapes = shapes, stats = [s[:5] for s in stats])
    for known, drawn in zip(shapes, axes[3].artists[0]['shapes']):
        np.testing.assert_allclose(known, drawn)
    # Nothing is claimed of how they were worked out
    said = fig.legend_text()
    assert said.count('1.5 times the interquartile range') == 1 and said.count("Scott's bandwidth") == 1
    tables = fig.source_data()
    assert list(tables['d']) == ['Outlines', 'Quartiles'] and 'n' not in tables['b']['Quartiles']
    for wrong in (dict(stats = [(1, 2, 3, 2, 5)]), dict(stats = [(0, 1, 2, 3, 4)], data = values)):
        with pytest.raises(ValueError):
            axes[0].boxplot(**wrong)
    with pytest.raises(ValueError):
        axes[0].violinplot(shapes = [([0, 1, 2], [1, 1])])


def test_clustermap_writes_into_its_cells_in_their_own_order():
    m = np.random.default_rng(0).normal(size = (5, 4))
    said = np.array([[f'{r}{c}' for c in range(4)] for r in range(5)])
    fig, heat = vc.clustermap(m, annot = said)
    drawn = next(a for a in heat.artists if a['kind'] == 'heat')
    np.testing.assert_allclose(drawn['m'], m[fig.row_order][:, fig.col_order])
    svg = fig.to_svg()
    found = list(dict.fromkeys(s for s in _texts(fig._canvas()) if s in said))
    assert sorted(found) == sorted(said.ravel())
    rows = list(dict.fromkeys(int(s[0]) for s in found))
    assert list(fig.row_order) in (rows, rows[::-1])
    plain, _ = vc.clustermap(m, annot = True, fmt = '.3f')
    plain.to_svg()
    assert f'{m[0, 0]:.3f}'.lstrip('-') in ' '.join(_texts(plain._canvas()))
    space = {}
    exec(fig.to_code(), space)
    assert space['fig'].to_svg() == svg
    with pytest.raises(ValueError, match = 'annot'):
        vc.clustermap(m, annot = said[:2])


def test_add_subplot_spans_cells_and_comes_back_from_code():
    fig = vc.Figure(8, 5)
    wide = fig.add_subplot(2, 3, (1, 2), width_ratios = [1, 1, 2])
    tall = fig.add_subplot(2, 3, (3, 6))
    low = fig.add_subplot(2, 3, 4, sharex = wide)
    for ax in (wide, tall, low):
        ax.plot([1, 2, 3], [1, 3, 2])
    svg = fig.to_svg()
    assert wide._span == (1, 2) and tall._span == (2, 1) and wide.rect[2] > 1.5 * low.rect[2]
    assert tall.rect[3] > 1.8 * low.rect[3]
    space = {}
    exec(fig.to_code(), space)
    assert space['fig'].to_svg() == svg
    for wrong in ((3, 4), (2, 1), (1, 7)):
        with pytest.raises(ValueError):
            vc.Figure(8, 5).add_subplot(2, 3, wrong)


def test_an_asinh_scale_runs_over_decades_on_both_sides_of_zero(tmp_path):
    fig, axes = vc.subplots(1, 3, figsize = (12, 4))
    values = np.r_[-10.0 ** np.arange(5), 0, 10.0 ** np.arange(7)]
    axes[0].plot(np.arange(13), np.sort(values))
    axes[0].set_yscale('asinh')
    axes[1].plot([0, 1], [-1e-3, 1e-3])
    axes[1].set_yscale('asinh', width = 1e-5)
    axes[2].plot([0, 1], [-0.4, 0.5])
    axes[2].set_yscale('asinh')
    svg = fig.to_svg()
    ticks = axes[0].yticks
    assert 0.0 in ticks and min(ticks) < -10 and max(ticks) > 1e4 and len(ticks) <= 8
    gaps = np.diff([float(axes[0]._ty(v)) for v in (1e3, 1e4, 1e5)])
    np.testing.assert_allclose(*gaps, rtol = 1e-3)
    assert {-1e-3, 0.0, 1e-3} <= set(np.round(axes[1].yticks, 12)) and len(axes[2].yticks) > 3
    fig.save(tmp_path / 'f.svg')
    assert vc.open(tmp_path / 'f.svg').to_svg() == svg
    for wrong in (('asinh', None, 0), ('log', None, 2.0), ('asinh', (np.sqrt, np.square))):
        with pytest.raises(ValueError):
            axes[0].set_yscale(*wrong)


@pytest.mark.parametrize('name', NAMES)
def test_points_apart_from_one_another_take_one_pass_and_the_same_pixels(name):
    fig = vc.Figure(4, 3, name)
    x, y = np.meshgrid(np.arange(8), np.arange(5))
    fig.add_subplot().scatter(x.ravel(), y.ravel(), c = np.arange(40), s = 20)
    fig.to_svg()
    apart, one = fig._canvas().ops, fig._canvas(stamp_dpi = 72).ops
    assert len(one) < len(apart) if fig.axes[0].pal.point in ('sphere', 'crust') else len(one) == len(apart)
    page = [raster.render(ops, fig.width, fig.height, 1.0, 1.0, (1.0, 1.0, 1.0)) for ops in (apart, one)]
    assert np.array_equal(*page)


@pytest.fixture
def plt():
    pytest.importorskip('matplotlib').use('Agg')
    from matplotlib import pyplot
    yield pyplot
    pyplot.close('all')
    pyplot.rcdefaults()


def of(ax, kind):
    return [a for a in ax.artists if a['kind'] == kind]


def written(fig):
    """Every text on the page, as one string."""
    fig.to_svg()
    return '|' + '|'.join(_texts(fig._canvas())) + '|'


def shade(ax, a, i = 0):
    """The name of the palette's shade that an artist has."""
    rgb = a['rgb'][i] if isinstance(a['rgb'], list) else a['rgb']
    return next((k for k in ('a0', 'a1', 'a2', 'a3', 'b0', 'b1', 'b2', 'b3', 'ink', 'muted', 'paper') if np.allclose(
        ax.pal.color(k), rgb, atol = 2e-3)), rgb)


def test_lines_of_matplotlib_keep_their_numbers_names_and_dashes(plt):
    fig, ax = plt.subplots(figsize = (5, 4))
    x = np.linspace(0, 10, 40)
    ax.plot(x, np.sin(x), 'r--', label = 'sine')
    ax.plot(x, np.cos(x), color = 'navy', marker = 's', label = 'cosine')
    ax.axhline(0, color = 'k', ls = ':')
    ax.axvspan(2, 3, color = 'gray', alpha = 0.2)
    ax.set(xlabel = 'Time (h)', ylabel = r'Signal $\alpha_2$', ylim = (-2, 2), title = 'Two waves')
    ax.legend()
    out = vc.from_matplotlib(fig)
    v, = out.axes
    sine, cosine = (a for a in of(v, 'line') if len(a['x']) == 40)
    np.testing.assert_allclose(sine['y'], np.sin(x))
    np.testing.assert_allclose(cosine['x'], x)
    assert sine['dash'] and not cosine['dash'] and (shade(v, sine), shade(v, cosine)) == ('b1', 'a1')
    said = written(out)
    assert v.ylim == (-2.0, 2.0) and out.width / out.height == pytest.approx(5 / 4)
    assert all(s in said for s in ('Time (h)', 'Two waves', 'sine', 'cosine', 'α'))


def test_bars_of_matplotlib_keep_their_errors_numbers_and_stacks(plt):
    fig, axes = plt.subplots(1, 3)
    bars = axes[0].bar(['x', 'y', 'z'], [3, 5, 4], yerr = [0.3, 0.4, 0.2], capsize = 3)
    axes[0].bar_label(bars, fmt = '%.1f')
    axes[1].bar([0, 1], [1, 2], label = 'low')
    axes[1].bar([0, 1], [2, 1], bottom = [1, 2], label = 'high')
    axes[1].legend()
    axes[2].hist(np.random.default_rng(0).normal(size = 300), bins = 12, color = 'teal')
    out = vc.from_matplotlib(fig)
    first, second, third = out.axes
    np.testing.assert_allclose(of(first, 'bars')[0]['h'], [3, 5, 4])
    np.testing.assert_allclose(of(first, 'interval')[0]['hi'], [3.3, 5.4, 4.2])
    assert all(f'|{s}|' in written(out) for s in ('3.0', '5.0', '4.0', 'low', 'high'))
    assert first.xlabels == ['x', 'y', 'z']
    bottom, top = of(second, 'bars')
    np.testing.assert_allclose(top['b'], [1, 2])
    assert shade(second, bottom) != shade(second, top)
    assert np.sum(of(third, 'bars')[0]['h']) == 300


def test_points_of_seaborn_bring_their_legend(plt):
    sns, pd = pytest.importorskip('seaborn'), pytest.importorskip('pandas')
    rng = np.random.default_rng(0)
    data = pd.DataFrame(dict(dose = rng.random(60), value = rng.random(60), stage = ['Healthy', 'Early', 'Late'] * 20,
                             sex = ['F', 'M'] * 30))
    v, = vc.from_matplotlib(sns.scatterplot(data, x = 'dose', y = 'value', hue = 'stage', style = 'sex')).axes
    said = written(v.figure)
    assert all(f'|{s}|' in said for s in ('Healthy', 'Early', 'Late', 'F', 'M', 'stage', 'sex', 'dose', 'value'))
    found = np.concatenate([np.ravel(a['x']) for a in of(v, 'points')])
    np.testing.assert_allclose(np.sort(found), np.sort(data['dose']))
    table = next(iter(v.figure.source_data()['Figure'].values()))
    assert [table['stage'][table['dose'].index(u)] for u in data['dose'][:6]] == list(data['stage'][:6])


@pytest.mark.parametrize('kind', ('matplotlib', 'seaborn', 'pandas', 'patches', 'flat'))
def test_boxes_of_every_library_keep_their_quartiles(plt, kind):
    rng = np.random.default_rng(1)
    values = [np.r_[rng.normal(k, 1, 50), 9.0] for k in range(3)]
    if kind in ('seaborn', 'pandas'):
        sns, pd = pytest.importorskip('seaborn'), pytest.importorskip('pandas')
        data = pd.DataFrame({'group': np.repeat(list('abc'), 51), 'value': np.concatenate(values)})
        ax = sns.boxplot(data, x = 'group', y = 'value') if kind == 'seaborn' else data.boxplot('value', by = 'group')
    else:
        _, ax = plt.subplots()
        ax.boxplot(values, patch_artist = kind == 'patches', **({'orientation': 'horizontal'} if kind == 'flat' else
                                                                         {}))
    v = vc.from_matplotlib(ax).axes[0]
    box, = of(v, 'box')
    assert box['horizontal'] == (kind == 'flat')
    for s, own, beyond in zip(box['stats'], values, box['values']):
        np.testing.assert_allclose(s[1:4], np.percentile(own, [25, 50, 75]))
        assert 9.0 in beyond


def test_violins_of_matplotlib_and_seaborn_keep_their_outlines(plt):
    sns = pytest.importorskip('seaborn')
    rng = np.random.default_rng(1)
    values = [rng.normal(k, 1, 80) for k in range(2)]
    fig, axes = plt.subplots(1, 2)
    axes[0].violinplot(values)
    sns.violinplot(values, ax = axes[1])
    first, second = vc.from_matplotlib(fig).axes
    for v in (first, second):
        found, = of(v, 'violin')
        assert len(found['shapes']) == 2
        for (at, half), own in zip(found['shapes'], values):
            assert at.min() <= own.min() and at.max() >= own.max()
            assert 0.15 < half.max() < 0.45 and abs(at[half.argmax()] - own.mean()) < 0.7
    np.testing.assert_allclose(of(second, 'violin')[0]['stats'][0][1:4], np.percentile(values[0], [25, 50, 75]))


def test_heatmaps_of_matplotlib_keep_their_cells_texts_and_names(plt):
    sns, pd = pytest.importorskip('seaborn'), pytest.importorskip('pandas')
    m = pd.DataFrame(np.random.default_rng(0).normal(size = (4, 3)), index = list('pqrs'), columns = list('xyz'))
    fig, axes = plt.subplots(1, 3, figsize = (12, 4))
    sns.heatmap(m, annot = True, cmap = 'vlag', center = 0, ax = axes[0], cbar_kws = {'label': 'z-score'})
    axes[1].imshow(m.to_numpy(), cmap = 'viridis', origin = 'lower')
    axes[2].pcolormesh(np.arange(4), [1, 10, 100, 1000, 10000], m.to_numpy(), cmap = 'Blues')
    first, second, third = vc.from_matplotlib(fig).axes
    np.testing.assert_allclose(of(first, 'heat')[0]['m'], m)
    np.testing.assert_allclose(of(second, 'heat')[0]['m'], m.to_numpy()[::-1])
    np.testing.assert_allclose(of(third, 'heat')[0]['m'], m.to_numpy()[::-1])
    said = written(first.figure)
    assert all(f'|{s}|' in said for s in (*'pqrsxyz', 'z-score', f'{m.iloc[0, 0]:.2g}'))


def test_areas_of_matplotlib_become_fills_with_their_scale(plt):
    rng = np.random.default_rng(0)
    u, w = np.meshgrid(np.linspace(-2, 2, 30), np.linspace(-2, 2, 30))
    fig, axes = plt.subplots(1, 3, figsize = (12, 4))
    fig.colorbar(axes[0].contourf(u, w, np.exp(-u ** 2 - w ** 2)), ax = axes[0], label = 'height')
    axes[1].hexbin(rng.normal(size = 500), rng.normal(size = 500), gridsize = 10)
    axes[2].fill_between([0, 1, 2], [1, 2, 1], [2, 3, 2], alpha = 0.3)
    axes[2].fill([0, 1, 1], [0, 0, 0.5])
    first, second, third = vc.from_matplotlib(fig).axes
    assert len(of(first, 'shape')) >= 5 and 'height' in written(first.figure) and of(second, 'shape')
    band, = of(third, 'band')
    np.testing.assert_allclose(np.sort([band['y1'], band['y2']], axis = 0), [[1, 2, 1], [2, 3, 2]])
    assert len(of(third, 'shape')) == 1


def test_panels_of_matplotlib_keep_their_grid_shared_axes_and_heading(plt):
    fig = plt.figure(figsize = (9, 6))
    grid = fig.add_gridspec(2, 3)
    wide, tall = fig.add_subplot(grid[0, :2]), fig.add_subplot(grid[:, 2])
    low = fig.add_subplot(grid[1, 0], sharex = wide)
    for ax, letter in ((wide, 'a'), (tall, 'b'), (low, 'c')):
        ax.plot([1, 2, 3], [2, 1, 3])
        ax.text(-0.1, 1.05, letter, transform = ax.transAxes, weight = 'bold')
    fig.suptitle('Heading\nand what it says')
    inner = tall.inset_axes([0.6, 0.6, 0.3, 0.3])
    inner.bar([0, 1], [1, 2])
    out = vc.from_matplotlib(fig)
    a, b, c, inset = out.axes
    assert [v._span for v in (a, b, c)] == [(1, 2), (2, 1), (1, 1)] and c._share['x'][0] is a
    said = written(out)
    assert all(f'|{s}|' in said for s in ('Heading', 'and what it says', 'a', 'b', 'c'))
    assert inset._inset is not None and of(inset, 'bars')


def test_a_second_y_axis_of_matplotlib_becomes_a_plot_under_the_first(plt):
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [1, 2, 3], 'b')
    ax.set(xlabel = 'Day', ylabel = 'Left')
    other = ax.twinx()
    other.plot([1, 2, 3], [300, 200, 100], 'r')
    other.set_ylabel('Right')
    first, second = vc.from_matplotlib(fig).axes
    said = written(first.figure)
    assert first.rect[1] > second.rect[1] + second.rect[3] and first._share['x'][0] is second._share['x'][0]
    assert said.count('Day') == said.count('Left') == said.count('Right') > 0
    assert shade(first, of(first, 'line')[0]) != shade(second, of(second, 'line')[0])


def test_scales_dates_and_directions_of_matplotlib_stay(plt):
    fig, axes = plt.subplots(2, 3, figsize = (12, 8))
    (log, sym, turned), (dated, flat, other) = axes
    log.loglog([1, 10, 1000], [1e-3, 1, 10])
    sym.plot([-1000, 0, 1e4], [1, 2, 3])
    sym.set_xscale('symlog', linthresh = 10)
    turned.plot([1, 2], [1, 2])
    turned.invert_yaxis()
    days = np.arange('2026-01-01', '2026-03-01', dtype = 'datetime64[D]')
    dated.plot(days, np.arange(59))
    flat.scatter([1, 2, 3], [1, 2, 3])
    flat.set_xticks([1, 2, 3], ['low', 'mid', 'high'])
    other.plot([0, 1], [0.1, 0.9])
    other.set_yscale('logit')
    with pytest.warns(UserWarning, match = 'a logit scale'):
        out = vc.from_matplotlib(fig)
    log, sym, turned, dated, flat, _ = out.axes
    said = written(out)
    assert (log._xscale, log._yscale, sym._xscale) == ('log', 'log', 'asinh')
    assert float(sym._xwarp[0](10.0)) == pytest.approx(math.asinh(1)) and turned._ty(1) > turned._ty(2)
    assert dated._dates['x'] and flat.xlabels == ['low', 'mid', 'high'] and '|mid|' in said


def test_polar_plots_of_matplotlib_stay_round(plt):
    _, ax = plt.subplots(subplot_kw = {'projection': 'polar'})
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    turn = np.linspace(0, 2 * np.pi, 9)
    ax.plot(turn, np.arange(9))
    ax.fill(turn, np.arange(9), alpha = 0.2)
    v, = vc.from_matplotlib(ax).axes
    v.figure.to_svg()
    assert v._polar and of(v, 'shape') and v.xlim[1] - v.xlim[0] == pytest.approx(2 * np.pi)


def test_texts_arrows_and_brackets_of_matplotlib_stay(plt):
    fig, ax = plt.subplots()
    ax.bar([0, 1, 2], [3, 5, 4])
    ax.plot([0, 0, 1, 1], [5.5, 5.7, 5.7, 5.5], c = 'k')
    ax.text(0.5, 5.75, '**', ha = 'center')
    ax.annotate('peak', (1, 5), (1.9, 5.4), arrowprops = dict(arrowstyle = '->'))
    ax.text(0.02, 0.9, 'n = 12', transform = ax.transAxes)
    fig.text(0.9, 0.02, 'preliminary', ha = 'right')
    v = vc.from_matplotlib(ax).axes[0]
    said = written(v.figure)
    assert all(s in said for s in ('**', 'peak', 'n = 12', 'preliminary'))
    assert list(v.figure.source_data()['Figure']['Comparisons']['Written']) == ['**']


def test_a_legend_keeps_its_headings(plt, tmp_path):
    fig, ax = vc.subplots()
    for k, s in enumerate(('Healthy', 'Tumor')):
        ax.scatter([k, k + 1], [1, 2], label = s)
    ax.legend('right', entries = {'Tissue': 'heading', 'Healthy': None, 'Tumor': None, 'Seen': 'heading', 'Yes': 'b2'})
    said = written(fig)
    assert said.index('Tissue') < said.index('Healthy') < said.index('Tumor') < said.index('Seen') < said.index('Yes')
    fig.save(tmp_path / 'f.svg')
    assert vc.open(tmp_path / 'f.svg').to_svg() == fig.to_svg()
    space = {}
    exec(fig.to_code(), space)
    assert space['fig'].to_svg() == fig.to_svg() and 'Tissue' in written(fig.in_palette('couture')).title()
    # Those of matplotlib and seaborn, over points, lines, and bars, and on the figure
    page, axes = plt.subplots(1, 3)
    axes[0].plot([1, 2], [1, 2], label = 'one')
    axes[0].legend(title = 'Series')
    kinds = axes[1].scatter([1, 2, 3], [1, 2, 3], c = [0, 1, 2], cmap = 'tab10')
    axes[1].legend(*kinds.legend_elements(), title = 'Cluster')
    axes[2].bar([0, 1], [1, 2], color = 'r', label = 'F')
    page.legend(*axes[2].get_legend_handles_labels(), title = 'Sex')
    said = written(vc.from_matplotlib(page))
    assert all(f'|{s}|' in said for s in ('Series', 'one', 'Cluster', '0', '1', '2', 'Sex', 'F'))


def test_a_dark_page_and_a_shared_color_bar_come_over(plt):
    with plt.style.context('dark_background'):
        fig, axes = plt.subplots(1, 2)
        axes[0].plot([1, 2], [1, 2], color = 'tab:blue')
        axes[1].bar([0, 1], [1, 2], color = 'w')
        axes[1].text(0, 1, 'faint', color = '0.5')
    v = vc.from_matplotlib(fig)
    assert np.allclose(of(v.axes[1], 'bars')[0]['rgb'], v.pal.color('ink'))
    with plt.style.context('dark_background'):
        fig, ax = plt.subplots()
        ax.bar([0, 1], [1, 2], color = 'w')
    v = vc.from_matplotlib(fig)
    assert shade(v.axes[0], of(v.axes[0], 'bars')[0]) == 'a1'
    fig, axes = plt.subplots(2, 2)
    for ax in axes.flat:
        drawn = ax.imshow(np.eye(3), vmin = 0, vmax = 1)
    fig.colorbar(drawn, ax = axes, label = 'Signal')
    v = vc.from_matplotlib(fig)
    assert [ax._cbar is not None for ax in v.axes] == [False, True, False, False] and '|Signal|' in written(v)
    # Cells are counted in whole numbers, also where matplotlib's ticks fall between them
    assert all(f'|{s}|' in written(v) for s in '012') and '0.5' not in written(v)
    # One of a scale that no plot shows is named as left out
    fig, ax = plt.subplots()
    ax.plot([1, 2], [1, 2])
    fig.colorbar(plt.cm.ScalarMappable(), ax = ax)
    with pytest.warns(UserWarning, match = 'a color bar'):
        vc.from_matplotlib(fig)


def test_groups_of_imported_boxes_keep_their_names(plt):
    sns, pd = pytest.importorskip('seaborn'), pytest.importorskip('pandas')
    def made(seed, draw = sns.boxplot):
        r = np.random.default_rng(seed)
        data = pd.DataFrame(dict(trait = np.repeat(['Fuc', 'Sia'], 20), share = r.normal(30, 8, 40),
                                 tissue = np.tile(['Healthy', 'Tumor'], 20)))
        plt.close('all')
        return vc.from_matplotlib(draw(data, x = 'trait', y = 'share', hue = 'tissue'))
    names = [f'{a}, {b}' for a in ('Fuc', 'Sia') for b in ('Healthy', 'Tumor')]
    old, new = made(0), made(1)
    assert [str(c) for c, _ in of(old.axes[0], 'box')[0]['groups']] == names
    assert all(f'|{s}|' in written(old) for s in ('Fuc', 'Sia', 'Healthy')) and 'Fuc, Healthy' not in written(old)
    tables = next(iter(old.source_data().values()))
    assert tables['Quartiles']['trait'] == names
    told = vc.compare(old, new)
    assert len(told) == 4 and all(any(n in s and 'median' in s for s in told) for n in names)
    assert not vc.compare(old, made(0))
    # Outlines without a median have none to compare
    assert of(made(0, sns.violinplot).axes[0], 'violin')[0]['groups'][1][0] == names[1]
    fig, ax = plt.subplots()
    ax.violinplot([[1.0, 2, 3, 4], [2.0, 3, 5]])
    assert not vc.compare(vc.from_matplotlib(fig), vc.from_matplotlib(fig))
    # Each by its category alone, where the color says the same, and by its place on an axis of numbers
    fig, axes = plt.subplots(1, 2)
    axes[0].boxplot([[1, 2, 3], [2, 3, 4]], tick_labels = ['a', 'b'])
    axes[1].boxplot([[1, 2, 3], [2, 3, 4]], positions = [1, 5])
    v = vc.from_matplotlib(fig).axes
    assert [[c for c, _ in of(ax, 'box')[0]['groups']] for ax in v] == [['a', 'b'], ['0', '1']]


def test_numbers_as_colors_in_seaborn_become_a_scale_with_its_bar(plt):
    sns, pd = pytest.importorskip('seaborn'), pytest.importorskip('pandas')
    data = pd.DataFrame(dict(x = np.arange(40.0), y = np.arange(40.0), dose = np.linspace(0, 10, 40)))
    v = vc.from_matplotlib(sns.scatterplot(data, x = 'x', y = 'y', hue = 'dose')).axes[0]
    assert v._cbar['label'] == 'dose' and 'dose' in written(v.figure) and not v.legend_items
    rgb = np.concatenate([np.atleast_2d(a['rgb']) for a in of(v, 'points')])
    assert len(np.unique(np.round(rgb, 2), axis = 0)) > 10


def test_colors_of_matplotlib_become_shades_that_hold_throughout_the_figure(plt):
    fig, axes = plt.subplots(1, 2)
    for ax in axes:
        for k, c in enumerate(('tab:red', 'tab:blue', 'gray')):
            ax.plot([0, 1], [k, k + 1], c = c, lw = 3)
    axes[1].plot([0, 1], [5, 5], c = 'tab:green')
    first, second = vc.from_matplotlib(fig).axes
    told = [shade(first, a) for a in of(first, 'line')]
    assert told == [shade(second, a) for a in of(second, 'line')][:3] and len(set(told)) == 3 and told[2] == 'muted'
    given = vc.from_matplotlib(fig, 'poster', colors = {'tab:red': 'a2'}).axes[0]
    assert shade(given, of(given, 'line')[0]) == 'a2'
    kept = vc.from_matplotlib(fig, colors = 'keep').axes[0]
    np.testing.assert_allclose(of(kept, 'line')[0]['rgb'], (0.839, 0.153, 0.157), atol = 0.01)


def test_color_maps_of_matplotlib_stay_ramps_and_categories_stay_apart(plt):
    fig, axes = plt.subplots(1, 3, figsize = (12, 4))
    for i in range(12):
        axes[0].plot([0, 1], [i, i + 1], c = plt.cm.viridis(i / 11))
    drawn = axes[1].scatter(np.arange(9), np.arange(9), c = np.arange(9) % 3, cmap = 'tab10')
    axes[1].legend(*drawn.legend_elements())
    axes[2].scatter(np.arange(9), np.arange(9), c = np.arange(9), cmap = 'coolwarm')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        ramps, kinds, scale = vc.from_matplotlib(fig, 'aura').axes
    light = [_oklch(a['rgb'])[0] for a in of(ramps, 'line')]
    assert len(light) == 12 and np.all(np.diff(light) > 0)
    assert len({tuple(np.round(c, 3)) for a in of(kinds, 'points') for c in np.atleast_2d(a['rgb'])}) == 3
    ends = _oklch(np.atleast_2d(of(scale, 'points')[0]['rgb'])[0]), _oklch(np.atleast_2d(of(scale, 'points')[-1][
        'rgb'])[-1])
    assert abs(math.remainder(ends[0][2] - ends[1][2], 2 * math.pi)) > 0.5


def test_a_clustermap_of_seaborn_keeps_its_trees(plt):
    sns = pytest.importorskip('seaborn')
    m = np.random.default_rng(0).normal(size = (8, 6))
    grid = sns.clustermap(m, figsize = (6, 6))
    out = vc.from_matplotlib(grid)
    heat = next(v for v in out.axes if of(v, 'heat'))
    np.testing.assert_allclose(of(heat, 'heat')[0]['m'], grid.data2d)
    heights = sorted(round(float(max(v)), 9) for ax in out.axes for a in of(ax, 'dendro') for v in a['dc'])
    assert heights == sorted(np.round(np.r_[grid.dendrogram_row.linkage[:, 2], grid.dendrogram_col.linkage[:, 2]], 9))


def test_a_figure_of_matplotlib_is_left_as_it_was_and_the_new_one_is_any_other(plt, tmp_path):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 2, figsize = (8, 7), sharex = 'col')
    axes[0, 0].scatter(rng.random(30), rng.random(30), c = rng.random(30), s = 60 * rng.random(30))
    axes[0, 1].errorbar([1, 2, 3], [1, 3, 2], yerr = 0.3, fmt = 'o-', label = 'one')
    axes[0, 1].legend(title = 'Series')
    axes[1, 0].stackplot(np.linspace(0, 1, 5), rng.random((3, 5)))
    axes[1, 1].stem([1, 2, 3], [3, 1, 2])
    def drawn():
        held = BytesIO()
        fig.savefig(held, format = 'png', metadata = {'Software': None})
        return held.getvalue()
    drawn()
    before = drawn()
    out = vc.from_matplotlib(fig)
    assert drawn() == before
    svg = out.to_svg()
    assert svg == out.to_svg() == vc.from_matplotlib(fig).to_svg()
    out.save(tmp_path / 'f.svg')
    assert vc.open(tmp_path / 'f.svg').to_svg() == svg
    space = {}
    exec(out.to_code(), space)
    assert space['fig'].to_svg() == svg
    assert out.in_palette('ember-dark').axes[0].pal.is_dark and len(out.to_pptx()) > 1000 and out.source_data()


def test_what_of_matplotlib_is_left_out_is_named(plt):
    fig, axes = plt.subplots(1, 2)
    axes[0].plot([1, 2], [1, 2])
    axes[0].quiver([1], [1], [1], [1])
    axes[1].set_title('Second')
    axes[1].plot([1, 2], [1, 2])
    axes[1].table([['1']])
    with pytest.warns(UserWarning, match = 'left out in axes 1: arrows of a quiver plot; in Second: a table'):
        vc.from_matplotlib(fig)
    _, ax = plt.subplots()
    ax.pie([1, 2, 3])
    with pytest.raises(ValueError, match = 'a pie chart'):
        vc.from_matplotlib(ax)
    for wrong, kwargs in ((3, {}), (fig, {'colors': 'all'})):
        with pytest.raises(ValueError):
            vc.from_matplotlib(wrong, **kwargs)


def test_the_page_of_a_matplotlib_figure_takes_a_size_and_the_current_figure(plt):
    plt.figure(figsize = (6, 3))
    plt.plot([1, 2, 3])
    assert vc.from_matplotlib(figsize = (180, 90), unit = 'mm').width == pytest.approx(180 * 72 / 25.4)
    large = vc.from_matplotlib()
    assert large.width > 6 * 72 and large.width / large.height == pytest.approx(2)


def test_lines_with_guides_censored_marks_and_light_repeats_of_matplotlib(plt):
    fig, axes = plt.subplots(1, 3)
    t, s = np.arange(6.0), np.linspace(1, 0.2, 6)
    axes[0].step(t, s, where = 'post', color = 'C0', label = 'low')
    axes[0].plot(t[::2], s[::2], '|', color = 'C0')
    for k in range(4):
        axes[1].plot(t, s + k, color = 'lightgray')
    axes[1].plot(t, s + 1.5, color = 'C3', label = 'mean')
    axes[2].plot(t, s, color = 'C0')
    axes[2].axhline(0.5, color = '0.9')
    survival, repeats, guide = vc.from_matplotlib(fig).axes
    sticks, = of(survival, 'vsegs')
    np.testing.assert_allclose(sticks['x'], t[::2])
    assert not of(survival, 'points') and np.ptp(sticks['y1'] - sticks['y0']) < 1e-9
    assert [shade(repeats, a) for a in of(repeats, 'line')] == ['a3'] * 4 + ['b1']
    assert np.allclose(of(guide, 'hline')[0]['rgb'], guide.pal.color('faint'))


def test_arrows_of_matplotlib_keep_their_heads_bends_and_ends(plt):
    _, ax = plt.subplots()
    ax.plot([0, 10], [0, 10])
    ax.annotate('', xy = (5, 2), xytext = (3, 2), arrowprops = dict(arrowstyle = '<->'))
    ax.annotate('', xy = (5, 4), xytext = (3, 4), arrowprops = dict(arrowstyle = '<-'))
    ax.annotate('', xy = (5, 6), xytext = (3, 6), arrowprops = dict(arrowstyle = '-', connectionstyle = 'arc3,rad=0.2'))
    ax.annotate('peak', xy = (5, 8), xytext = (3, 8), arrowprops = dict(arrowstyle = '->'))
    v = vc.from_matplotlib(ax).axes[0]
    both, back, plain = (c[2:] for c in v.figure._calls if c[1] == 'arrow')
    assert both[1]['both'] and 'both' not in back[1] and plain[1]['head'] == 0.0 and plain[1]['bend']
    assert (back[0][0], back[0][2]) == (5.0, 3.0)
    (said, end), given = next(c[2:] for c in v.figure._calls if c[1] == 'annotate')
    assert (said, end) == ('peak', (5.0, 8.0)) and given['offset'][0] < -40


def test_an_aspect_of_matplotlib_stays(plt):
    fig, axes = plt.subplots(1, 3, figsize = (12, 4))
    x = np.linspace(0, 1, 20)
    for ax in axes:
        ax.plot(x, x ** 0.3)
    axes[0].set(xlim = (0, 1), ylim = (0, 1), aspect = 'equal')
    axes[1].set_box_aspect(1)
    roc, square, free = vc.from_matplotlib(fig).axes
    roc.figure.to_svg()
    for ax in (roc, square):
        assert ax.rect[2] == pytest.approx(ax.rect[3])
    assert free.rect[2] != pytest.approx(free.rect[3])


def test_scales_of_matplotlib_keep_their_middle_and_colors_of_lines(plt):
    from matplotlib.collections import LineCollection
    fig, axes = plt.subplots(1, 3)
    for ax, kwargs in zip(axes, (dict(cmap = 'viridis'), dict(cmap = 'coolwarm', vmin = -1, vmax = 3))):
        drawn = ax.imshow(np.linspace(-1, 3, 12).reshape(3, 4), **kwargs)
        fig.colorbar(drawn, ax = ax)
    path = np.column_stack([np.arange(5), np.arange(5)]).astype(float)
    lines = LineCollection(np.stack([path[:-1], path[1:]], axis = 1), array = np.array([0, 1, np.nan, 3.0]),
                           cmap = 'viridis', lw = 3)
    axes[2].add_collection(lines)
    axes[2].set(xlim = (0, 4), ylim = (0, 4))
    one, two, third = vc.from_matplotlib(fig).axes[:3]
    assert one._scale['cmap'] in ('sequential', 'sequential_r') and two._scale['cmap'] == 'diverging'
    given = [c[3] for c in two.figure._calls if c[1] == 'heatmap'][1]
    assert given['center'] == pytest.approx(1.0, abs = 0.05)
    # The piece without a value is left out, and every other has the color that its value has on the scale
    assert len(of(third, 'line')) == 3 and len({tuple(a['rgb']) for a in of(third, 'line')}) == 3


def test_what_stands_on_points_of_matplotlib_is_readable_and_names_stay_beside_theirs(plt):
    _, axes = plt.subplots(1, 2)
    axes[0].scatter([0, 1, 2], [0, 1, 0], s = 900, color = ['navy', 'lightblue', 'navy'])
    for x, y, s in ((0, 0, 'A'), (1, 1, 'B'), (2, 0, 'C')):
        axes[0].text(x, y, s, ha = 'center', va = 'center')
    axes[1].scatter([0, 1, 2], [0, 1, 0])
    for x, y, s in ((0, 0, 'TP53'), (1, 1, 'MYC'), (2, 0, 'KRAS')):
        axes[1].text(x + 0.02, y + 0.02, s)
    nodes, names = vc.from_matplotlib(axes[0].figure).axes
    assert [a['s'] for a in of(nodes, 'text')] == ['A', 'B', 'C']
    light = [_oklch(a['rgb'])[0] for a in of(nodes, 'text')]
    assert light[0] == light[2] and abs(light[0] - light[1]) > 0.3
    beside = [c for c in names.figure._calls if c[0] is names and c[1] == 'annotate']
    assert [c[2] for c in beside] == [('TP53', (0.0, 0.0)), ('MYC', (1.0, 1.0)), ('KRAS', (2.0, 0.0))]
    assert all(c[3]['spread'] == 'free' for c in beside)


def test_notes_on_dates_and_categories_of_matplotlib_keep_their_place(plt):
    pd = pytest.importorskip('pandas')
    _, axes = plt.subplots(1, 2)
    days = pd.date_range('2024-01-01', periods = 30)
    axes[0].plot(days, np.arange(30))
    axes[0].text(days[10], 20, 'low')
    axes[0].annotate('event', (days[20], 20), xytext = (days[5], 25), arrowprops = dict(arrowstyle = '->'))
    axes[1].bar(['a', 'b', 'c'], [1, 2, 3])
    axes[1].text('b', 2.6, '**', ha = 'center')
    dated, named = vc.from_matplotlib(axes[0].figure).axes
    note = next(a for a in of(dated, 'text') if a['s'] == 'low')
    day = of(dated, 'line')[0]['x']
    assert note['x'] == pytest.approx(day[10]) and of(dated, 'arrow')[0]['x1'] == pytest.approx(day[20])
    assert next(a for a in of(named, 'text') if '**' in a['s'])['x'] == 1.0


def test_open_markers_beside_filled_ones_of_matplotlib_are_lighter(plt):
    _, ax = plt.subplots()
    ax.scatter([1, 2], [1, 2], color = 'C0', label = 'treated')
    ax.scatter([1, 2], [2, 1], facecolors = 'none', edgecolors = 'C0', label = 'control')
    v = vc.from_matplotlib(ax).axes[0]
    filled, hollow = (_oklch(np.ravel(a['rgb'])[:3])[0] for a in of(v, 'points'))
    assert hollow > filled + 0.05


def test_sizes_of_matplotlib_bring_a_legend_of_sizes_with_their_unit(plt):
    _, ax = plt.subplots()
    drawn = ax.scatter(np.arange(20), np.arange(20), s = np.linspace(10, 200, 20), color = 'C0')
    shown = [plt.scatter([], [], s = s, color = 'gray') for s in (20, 100, 200)]
    ax.legend(shown, ['10%', '50%', '100%'], title = 'fraction')
    said = written(vc.from_matplotlib(ax))
    assert drawn is not None and 'fraction (%)' in said and '10%' not in said


def test_one_band_is_an_area_and_one_violin_a_violin(plt):
    _, axes = plt.subplots(1, 2)
    x = np.linspace(1, 50, 40)
    axes[0].fill_between(x, -5 / np.sqrt(x), 5 / np.sqrt(x), color = 'lightgray')
    axes[0].scatter(x, np.sin(x))
    axes[1].violinplot(np.random.default_rng(0).normal(size = 100))
    funnel, violin = vc.from_matplotlib(axes[0].figure).axes
    assert of(violin, 'violin') and not of(funnel, 'violin')
    # In light gray, it lies behind the points as a band does
    assert of(funnel, 'band')[0]['alpha'] <= 0.22


def test_spaces_in_polar_plots_close_and_go_the_short_way():
    fig, axes = vc.subplots(1, 3, figsize = (9, 3))
    for ax in axes:
        ax.set_polar(360)
    axes[0].plot([330, 350, 10, 30], [2, 3, 4, 5])
    axes[1].fill([0, 120, 240], [1, 1, 1])
    axes[2].plot(list(range(0, 360, 60)) + [0], [1, 2, 3, 1, 2, 3, 1])
    page = np.abs(pixels(fig, 144).astype(int) - 255).max(axis = 2)
    def dark(ax, angle, radius):
        """How dark the page gets around a place of polar axes, which start at their top and run clockwise."""
        x, y, w, h = ax.rect
        turn = math.radians(angle)
        at = x + w / 2 + radius * w / 2 * math.sin(turn), y + h / 2 + radius * w / 2 * math.cos(turn)
        col, row = (int(2 * v) for v in (at[0], fig.height - at[1]))
        return page[row - 3:row + 4, col - 3:col + 4].max()
    top = [ax.ylim[1] for ax in axes]
    # Over the top from 350 to 10 degrees, not back around through 180, and a triangle closed between its corners
    assert dark(axes[0], 0, 3.5 / top[0]) > 120 > dark(axes[0], 180, 3.5 / top[0])
    assert min(dark(axes[1], v, 0.9 / top[1] if v % 120 == 0 else 0.4 / top[1]) for v in range(0, 360, 60)) > 60
    assert dark(axes[2], 330, 2.0 / top[2]) > 120


def test_a_radar_chart_runs_straight_from_name_to_name(tmp_path):
    def radar(straight = None):
        fig, ax = vc.subplots(figsize = (4, 4))
        names = ['speed', 'power', 'range', 'cost', 'mass']
        ax.plot(names, [3, 4, 5, 2, 3], label = 'A', marker = True)
        ax.set_polar(straight = straight)
        return fig
    fig = radar()
    assert fig.to_svg() == radar(True).to_svg() != radar(False).to_svg()
    assert all(s in written(fig) for s in ('speed', 'power', 'range', 'cost', 'mass'))
    space = {}
    exec(radar(False).to_code(), space)
    assert space['fig'].to_svg() == radar(False).to_svg() == vc.open(radar(False).save(tmp_path / 'r.svg')).to_svg()


def test_an_arrow_points_both_ways():
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.arrow(0, 0, 1, 1)
    once = pixels(fig)
    ax.arrow(0, 0, 1, 1, both = True)
    assert not np.array_equal(once, pixels(fig))
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.arrow(0, 0, 1, 0, both = True)
    ax.set(xlim = (-0.5, 1.5), ylim = (-1, 1), xticks = [], yticks = [])
    page = np.abs(pixels(fig, 144).astype(int) - 255).sum(axis = 2) > 90
    rows = np.flatnonzero(page.any(axis = 1))
    wide = page[rows.min():rows.max() + 1]
    # As tall at its start as at its end
    cols = np.flatnonzero(wide.any(axis = 0))
    ends = [wide[:, c].sum(axis = 0).max() for c in (cols[:12], cols[-12:])]
    assert ends[0] == pytest.approx(ends[1], abs = 1)


@pytest.mark.parametrize('name', NAMES)
def test_a_place_on_a_scale_is_a_color_and_follows_the_palette(name):
    pal = get_palette(name)
    assert np.allclose(pal.color('sequential:0.7'), pal.sequential(0.7))
    assert np.allclose(pal.color('sequential_r:0.25'), pal.sequential_r(0.25))
    assert np.allclose(pal.color('diverging:1'), pal.diverging(1.0))
    for wrong in ('sequential:1.2', 'diverging:', 'sequential:x'):
        with pytest.raises(ValueError, match = 'a place on a scale'):
            pal.color(wrong)


def test_an_aspect_makes_units_as_long_on_both_axes(tmp_path):
    def drawn(aspect, **given):
        fig, ax = vc.subplots(figsize = (6, 3))
        ax.scatter([0, 1, 2, 3], [0, 1, 0, 1])
        ax.set(xlim = (0, 4), ylim = (0, 1), **given)
        ax.set_aspect(aspect)
        return fig
    fig = drawn('equal')
    fig.to_svg()
    x, y, w, h = fig.axes[0].rect
    assert w / 4 == pytest.approx(h) and fig.to_svg() == fig.to_svg()
    twice = drawn(2)
    twice.to_svg()
    assert twice.axes[0].rect[3] == pytest.approx(twice.axes[0].rect[2] / 4 * 2)
    space = {}
    exec(fig.to_code(), space)
    assert space['fig'].to_svg() == fig.to_svg() == vc.open(fig.save(tmp_path / 'a.svg')).to_svg()
    assert drawn('auto').to_svg() != fig.to_svg()
    for wrong in ('square', 0, -1, np.nan):
        with pytest.raises(ValueError, match = 'aspect'):
            drawn(wrong)


def frame(rows = 90):
    pd = pytest.importorskip('pandas')
    rng = np.random.default_rng(0)
    return pd.DataFrame(dict(group = np.repeat(['A', 'B', 'C'], rows // 3), site = np.tile(['P', 'Q'], rows // 2),
                             x = rng.normal(5, 1, rows), y = rng.normal(9, 2, rows), v = rng.gamma(3, 1, rows)))


def test_an_order_names_its_groups_by_value_or_date_and_has_to_match_one():
    pd = pytest.importorskip('pandas')
    data = pd.DataFrame(dict(k = [1.0, 2.0, 2.0], day = pd.to_datetime(['2024-01-01', '2024-02-01', '2024-02-01']),
                             v = [5.0, 6.0, 7.0]))
    for x, order in (('k', [2, 1]), ('day', ['2024-02-01', '2024-01-01'])):
        _, ax = vc.subplots()
        ax.boxplot(data, x = x, y = 'v', order = order)
        assert [len(v) for v in of(ax, 'box')[0]['values']] == [2, 1]
    _, ax = vc.subplots()
    with pytest.raises(ValueError, match = 'order'):
        ax.boxplot(data, x = 'k', y = 'v', order = ['a', 'b'])


def test_an_order_takes_every_list_given_for_the_bars_along():
    fig, ax = vc.subplots()
    ax.bar(['a', 'b', 'c'], [1, 2, 3], width = [0.2, 0.4, 0.6], bottom = [10, 20, 30], order = ['c', 'a', 'b'])
    bars, = of(ax, 'bars')
    for key, known in (('h', [3, 1, 2]), ('w', [0.6, 0.2, 0.4]), ('b', [30, 10, 20])):
        np.testing.assert_allclose(bars[key], known)


@pytest.mark.parametrize('kind', ('boxplot', 'stripplot', 'violinplot', 'barplot', 'pointplot', 'scatter'))
def test_a_facet_lists_its_hue_groups_once(kind):
    data = frame()
    fig, _ = vc.facet(data, kind, col = 'site', x = 'x' if kind == 'scatter' else 'group', y = 'v', hue = 'group' if (
        kind == 'scatter') else 'site')
    said = written(fig)
    # Once for the legend, and where the panels are of the same groups, once more for a panel's title
    assert said.count('|C|' if kind == 'scatter' else '|Q|') == said.count('|v|') * (1 if kind == 'scatter' else 2)


def test_links_of_a_schematic_take_their_labels_from_a_dict():
    links = {('Cells', 'Lysis'): 'buffer', ('Lysis', 'MS'): 'inject'}
    fig, _ = vc.schematic(['Cells', 'Lysis', 'MS'], links = links)
    assert all(f'|{s}|' in written(fig) for s in ('buffer', 'inject'))
    assert fig.to_svg() == vc.schematic(['Cells', 'Lysis', 'MS'], links = [(*k, v) for k, v in links.items()])[
        0].to_svg()


def test_counts_get_no_tick_at_a_half():
    def ticks(values, **given):
        fig, ax = vc.subplots(figsize = (5, 4))
        ax.bar(['a', 'b', 'c'], values, **given)
        fig.to_svg()
        return ax.yticks
    assert all(v == int(v) for v in ticks([1, 2, 3]))
    assert any(v != int(v) for v in ticks([1, 2.5, 3])) and any(v != int(v) for v in ticks([1, 2, 3], yerr = 0.2))
    fig, _ = vc.upset({'A': [1, 2, 3], 'B': [2, 3, 4], 'C': [1, 2]})
    fig.to_svg()
    assert all(v == int(v) for ax in fig.axes for v in ax.yticks)


def test_source_data_is_told_by_what_the_reader_sees():
    data = frame()
    fig, ax = vc.subplots()
    ax.boxplot({'a': [1, 2, 3.0], 'b': [2, 3, 4.0]})
    ax.set_xticks([0, 1], ['Ctrl', 'KO'])
    assert any('Ctrl' in [*t, *(v for column in t.values() for v in column)] for t in fig.source_data()[
        'Figure'].values())
    fig, axes = vc.subplots(ncols = 2)
    axes[0].hist(y = data.v)
    axes[1].kdeplot(y = data.v)
    for ax in axes:
        ax.set_ylabel('Mass')
    assert all(any('Mass' in head for table in tables.values() for head in table) for tables in
               fig.source_data().values())


def test_numbers_of_numpy_are_numbers_in_a_workbook(tmp_path):
    fig, ax = vc.subplots()
    ax.scatter(np.array([1, 2], np.int64), np.array([1.5, 2.5], np.float32))
    ax.bracket(1, 2, np.float64(0.03))
    fig.source_data().save(tmp_path / 's.xlsx')
    sheet = zipfile.ZipFile(tmp_path / 's.xlsx').read('xl/worksheets/sheet1.xml').decode()
    assert 'np.' not in sheet and '<v>1.5</v>' in sheet


def test_every_page_of_a_tiff_is_read_with_its_scale():
    image = pytest.importorskip('PIL.Image')
    held = BytesIO()
    pages = [image.fromarray(np.full((40, 60, 3), v, np.uint8)) for v in (10, 120, 240)]
    pages[0].save(held, 'TIFF', save_all = True, append_images = pages[1:], compression = 'jpeg',
                  description = 'ImageJ=1.53\nunit=micron\nimages=3\n', resolution = (2.0, 2.0))
    for i, v in enumerate((10, 120, 240)):
        read = pictures.read(held.getvalue(), page = i)
        assert abs(int(read.pixels[5, 5, 0]) - v) < 6
        assert read.pixel_size == pytest.approx((0.5, 'µm')) if isinstance(read.pixel_size, (int, float)) else (
            read.pixel_size)


def test_a_color_that_a_png_leaves_out_is_clear():
    image = pytest.importorskip('PIL.Image')
    pixels = np.zeros((5, 5, 3), np.uint8)
    pixels[2, 2] = 200
    for drawn, key in ((pixels, (0, 0, 0)), (pixels[:, :, 0], 0)):
        held = BytesIO()
        image.fromarray(drawn).save(held, 'PNG', transparency = key)
        read = pictures.read(held.getvalue()).pixels
        assert read[0, 0, -1] == 0 and read[2, 2, -1] == 255 and read[2, 2, 0] == 200


def test_damaged_files_and_numbers_out_of_range_say_what_is_wrong(tmp_path):
    image = pytest.importorskip('PIL.Image')
    noise = image.fromarray(np.random.default_rng(0).integers(0, 255, (60, 60, 3), np.uint8))
    for kind, kept in (('PNG', 2000), ('JPEG', 200), ('TIFF', 200)):
        held = BytesIO()
        noise.save(held, kind)
        path = tmp_path / f'cut.{kind.lower()}'
        path.write_bytes(held.getvalue()[:kept])
        with pytest.raises(ValueError, match = 'damaged or cut short'):
            vc.picture(path)
    for wrong in (np.full((4, 4, 3), 150.0), np.full((4, 4, 3), 300)):
        with pytest.raises(ValueError):
            vc.picture(wrong)
    _, ax = vc.picture(np.zeros((9, 9), np.uint8), pixel_size = 1.0)
    with pytest.raises(ValueError, match = 'A scale bar is as long as'):
        ax.scale_bar('20 µm')
    with pytest.raises(ValueError, match = 'scale'):
        ax.set_yscale('log')


def test_an_svg_of_another_program_keeps_its_font_percents_and_inherited_colors():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100"><style>.t{font: bold 20px Georgia}</style>'
           '<rect x="5" y="5" width="40" height="40" fill="red" opacity="50%"/><g fill="#00f" stroke="green">'
           '<rect x="55" y="5" width="40" height="40" fill="inherit" stroke-width="0"/></g>'
           '<text x="50%" y="80%" class="t" text-anchor="middle">Centered</text></svg>')
    fig, ax = vc.subplots(figsize = (4, 2))
    ax.picture(svg)
    page = pixels(fig)
    flat = page.reshape(-1, 3).astype(int)
    assert (np.abs(flat - [255, 127, 127]).max(axis = 1) < 6).sum() > 100
    assert (np.abs(flat - [0, 0, 255]).max(axis = 1) < 6).sum() > 100
    # No outline is as wide as 0, and the text stands in the middle of the lower half
    assert not (np.abs(flat - [0, 128, 0]).max(axis = 1) < 30).any()
    assert (page[int(page.shape[0] * 0.6):, :].sum(axis = 2) < 200).any()


def test_headings_take_their_room_from_the_page_and_not_from_a_thin_row():
    pd = pytest.importorskip('pandas')
    rng = np.random.default_rng(0)
    heat = pd.DataFrame(rng.normal(0, 1, (9, 6)), [f'gene {i}' for i in range(9)], [f's{i}' for i in range(6)])
    plain, _ = vc.subplots()
    plain.axes[0].scatter([1, 2, 3], [1, 3, 2])
    for height in (80, 110):
        page = vc.compose([plain, vc.clustermap(heat)[0]], unit = 'mm', figsize = (183, height))
        page.to_svg()
        assert page.height == pytest.approx(height * 72 / 25.4)
    fig, axes = vc.subplots(2, 1, figsize = (5, 6), height_ratios = [1, 9])
    for ax in axes:
        ax.plot([1, 2], [1, 2])
    fig.to_svg()
    before = fig.height
    fig.panel(axes, 'Head', 'sub')
    fig.to_svg()
    assert fig.height < 1.15 * before


def test_every_set_of_an_upset_plot_keeps_its_name_on_a_narrow_page():
    sets = {f'Method {i}': np.random.default_rng(i).choice(60, 30, False) for i in range(6)}
    for medium in ('nature-1', 'phone'):
        fig = vc.upset(sets)[0].for_medium(medium)
        assert all(f'|{s}|' in written(fig) for s in sets)


def test_a_page_without_room_for_its_plots_says_so():
    def small():
        fig, ax = vc.subplots(figsize = (4, 3))
        ax.scatter([1, 2, 3], [1, 3, 2])
        ax.set(xlabel = 'x', ylabel = 'y', title = 'T')
        return fig
    page = vc.compose([[small(), small()] for _ in range(3)], medium = 'slide')
    assert any('No room for the plot in panel c' in s for s in page.check())
    assert not any('No room' in s for s in vc.compose([small(), small()], medium = 'slide').check())


def test_a_medium_keeps_the_proportions_from_before_any_other(tmp_path):
    fig, ax = vc.subplots(figsize = (4, 4))
    ax.scatter([1, 2, 3], [1, 3, 2])
    for path in (('slide', 'nature-1'), ('phone', 'slide', 'nature-1')):
        page = fig
        for medium in path:
            page = page.for_medium(medium)
        assert page._base == fig.for_medium('nature-1')._base
    again = vc.open(page.save(tmp_path / 'm.svg'))
    assert again.for_medium('slide')._base == fig.for_medium('slide')._base
    assert page.for_medium('nature-1')._base == page._base and page.for_medium('nature-1').to_svg() == page.to_svg()


def test_an_axis_of_numbers_keeps_two_of_them_on_a_narrow_page():
    fig, axes = vc.facet(frame(), 'scatter', col = 'group', x = 'x', y = 'y', title = 'Facets', subtitle = 'by group')
    page = fig.for_medium('nature-1')
    page.to_svg()
    assert len(page.axes[0].yticks) > 1


@pytest.mark.parametrize('name', NAMES)
def test_a_schematic_on_a_page_of_its_own_size_has_it_in_any_palette(name, tmp_path):
    def drawn(palette):
        return vc.schematic(['Collect', 'Digest', 'Measure', 'Analyze'], palette = palette)[0]
    own = drawn(name)
    assert drawn('lumen').in_palette(name).to_svg() == own.to_svg()
    assert vc.open(drawn('lumen').save(tmp_path / 's.svg')).in_palette(name).to_svg() == own.to_svg()


def test_compare_tells_of_headings_texts_sizes_and_shared_axes():
    def drawn(heading = 'H', sub = '', at = 0.5, tint = 'ink', size = None, emphasis = None, **given):
        fig, axes = vc.subplots(1, 2, figsize = (6, 3), **given)
        axes[0].bar(['a', 'b'], [1, 2])
        axes[1].plot([1, 2], [3, 4])
        axes[0].set_xlabel('x', size = size)
        axes[0].set_xticks(emphasis = emphasis)
        fig.panel(axes[0], heading, sub)
        fig.text(at, 0.5, 'hey', color = tint)
        return fig
    assert vc.compare(drawn(), drawn()) == []
    for given, said in ((dict(heading = 'Z'), 'heading'), (dict(sub = 's'), 'subtitle'), (dict(at = 0.7), 'placed'),
                        (dict(tint = 'b1'), 'color'), (dict(size = 20), "x axis's name"), (
                            dict(emphasis = {'a': 'b1'}), 'bold x tick labels'), (dict(sharey = True), 'shared now'), (
                                dict(width_ratios = [1, 3]), 'widths of the columns')):
        found = vc.compare(drawn(), drawn(**given))
        assert found and said in ' '.join(found), (given, found)


def test_one_table_serves_a_facet_beside_a_plot_of_the_whole():
    data = frame()
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.boxplot(data, x = 'group', y = 'v')
    page = vc.compose([fig, vc.facet(data, 'boxplot', col = 'site', x = 'group', y = 'v')[0]])
    new = page.with_data(data.assign(v = data.v + 1))
    assert len(new.axes) == 3
    for ax, was in zip(new.axes, page.axes):
        for a, b in zip(of(ax, 'box')[0]['values'], of(was, 'box')[0]['values']):
            np.testing.assert_allclose(a, np.array(b) + 1)


def test_letters_go_on_past_z():
    figs = [vc.subplots(figsize = (1, 1))[0] for _ in range(28)]
    for fig in figs:
        fig.axes[0].plot([1, 2], [1, 2])
    page = vc.compose([figs[i:i + 7] for i in range(0, 28, 7)])
    assert [t['s'] for t in page._texts][-3:] == ['z', 'aa', 'ab']


def test_a_subtitle_needs_no_title():
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.scatter([1, 2], [1, 2])
    fig.suptitle('', 'Only a subtitle')
    assert '|Only a subtitle|' in written(fig)


def test_wrong_kinds_of_arguments_of_a_figure_raise_at_the_call():
    data = frame()
    fig, ax = vc.subplots()
    ax.scatter([1, 2], [1, 2])
    for call in (lambda: fig.text(0.5, 0.5, 'x', rotation = 'vertical'), lambda: fig.text(0.5, 0.5, 'x', size = '9'),
                 lambda: fig.text(np.nan, 0.5, 'x'), lambda: fig.text(0.5, 0.5, 'x', size = -1),
                 lambda: ax.text(1, 1, 'x', size = '9'), lambda: ax.annotate('x', (1, 1), rotation = 'vertical'),
                 lambda: fig.add_subplot(2, 2, 2.0), lambda: fig.add_subplot(1, 1, 1),
                 lambda: vc.facet(None, 'scatter', col = 'a'), lambda: vc.facet(data[:0], 'scatter', col = 'group',
                                                                                x = 'x', y = 'y'),
                 lambda: vc.jointplot(data, 'group', 'v'), lambda: vc.subplots(figsize = 5)):
        with pytest.raises(ValueError):
            call()


def part_of(fig, **given):
    return next(e for e in fig.elements() if all(getattr(e, k) == v for k, v in given.items()))


def test_changes_of_one_tick_label_add_up_in_any_order():
    fig, ax = vc.subplots(figsize = (4, 3))
    ax.bar(['a', 'b', 'c'], [1, 2, 3])
    e = part_of(fig, kind = 'xtick', key = 'b')
    for changes in (dict(rotation = 30, text = 'B'), dict(text = 'B', rotation = 30)):
        new = fig.edit(e, **changes)
        assert new.axes[0]._xrot == 30 and '|B|' in written(new)
        assert new.with_data(fig).axes[0]._xrot == 30 and '|B|' in written(new.with_data(fig))


def test_entries_of_a_legend_for_two_plots_change_their_own():
    fig, axes = vc.subplots(1, 2, figsize = (6, 3))
    axes[0].plot([1, 2], [1, 2], label = 'alpha')
    axes[1].plot([1, 2], [2, 1], label = 'beta')
    fig.legend('right')
    e = part_of(fig, kind = 'legend', key = 'alpha')
    new = fig.edit(e, text = 'ALPHA')
    assert [i[0] for i in new.axes[0].legend_items] == ['ALPHA'] and '|beta|' in written(new)
    assert '|ALPHA|' in written(new.with_data(fig))


def test_what_the_editor_offers_has_an_effect():
    circles, ax = vc.subplots()
    ax.venn({'A': range(9), 'B': range(5, 14)})
    from viscose.figure import Element
    assert not {'xlim', 'xscale', 'grid'} & {*circles.properties(Element('axes', 0))}
    plain, ax = vc.subplots()
    ax.plot([1, 2], [1, 2])
    assert {'xlim', 'xscale', 'grid'} <= {*plain.properties(Element('axes', 0))}
    flow, _ = vc.schematic(['A', 'B', 'C'])
    with pytest.raises(ValueError, match = 'already'):
        flow.edit(part_of(flow, kind = 'step', key = 'A'), text = 'B')


def test_a_drawing_over_anothers_point_counts_as_tangled():
    from viscose.axes import _spread_glyphs
    wall = [(60, y, 1000.0) for y in range(2, 40, 4)]
    first, second = (2, 2, 40, 36, 0, 20), (46, 15, 10, 10, 40, 20)
    corners, leaders, tangles = _spread_glyphs([first, second], (100, 40), wall)
    # The first drawing has room only over the second's point, which no leader tells
    assert corners[0][0] < 40 < corners[0][0] + 40 and leaders == [None, None] and tangles == 1
    assert _spread_glyphs([(2, 2, 30, 36, 0, 20), second], (100, 40), wall)[2] == 0


@pytest.mark.parametrize('dark', [False, True])
def test_every_palette_stacks_a_field_in_its_own_manner(dark):
    xy, drawings = _cloud(6000), {}
    for name in NAMES:
        pal = get_palette(name).dark() if dark else get_palette(name)
        fig, ax = vc.subplots(figsize = (3, 3), palette = pal)
        ax.scatter(xy[:, 0], xy[:, 1], s = 12)
        ops = fig.display_list()
        fills = [op for op in ops if op.get('even_odd') and op['fill']]
        assert len(fills) == marks.CROWD_BANDS
        # Whatever a band lies on leaves its shade alone, which stands for its density, and the outermost see-through
        assert [op['fill_alpha'] for op in fills] == [*marks.CROWD_VEIL, 1.0, 1.0, 1.0]
        assert len({op['fill_rgb'] for op in fills}) == marks.CROWD_BANDS
        # A slide and an interactive page lay the same layers, soft edges without a shadow among them
        n = max(i for i, op in enumerate(ops) if op.get('even_odd')) + 1
        assert [{k: v for k, v in op.items() if k not in vc.figure.TAGS + ('tier', )} for op in fig._shapes()][
            :n] == ops[:n]
        drawings[name] = (pal.field, len(ops))
    assert len({field for field, _ in drawings.values()}) == len(NAMES)


def test_a_palette_that_asks_for_nothing_keeps_a_flat_field_and_no_light():
    from dataclasses import replace
    own = replace(get_palette('aura'), name = 'plain', field = 'flat', light = 0.0)
    xy = _cloud(6000)
    fig, ax = vc.subplots(figsize = (3, 3), palette = own)
    ax.scatter(xy[:, 0], xy[:, 1], s = 12)
    bands = [op for op in fig.display_list() if op.get('even_odd')]
    assert all(op['stroke_rgb'] == own.color('paper') for op in bands)
    assert not [op for op in fig.display_list() if op.get('grain') and op['kind'] == 'path']
    assert own.shine == own.dark().shine == 0.0 and get_palette('aura').shine == 0.0 < get_palette('aura').dark().shine
    with pytest.raises(ValueError, match = 'field'):
        replace(own, field = 'hatched')


def test_points_and_lines_shine_on_a_dark_page_and_bars_keep_their_look():
    from dataclasses import replace
    dark = get_palette('lumen').dark()
    dim = replace(dark, light = 0.0)
    def around(pal, draw):
        fig, ax = vc.subplots(figsize = (3, 3), palette = pal)
        draw(ax)
        ax.off()
        return fig.to_rgba(72)[..., :3].astype(float)
    line = lambda ax: ax.plot([0, 1], [0, 1], lw = 4)
    lit, unlit = around(dark, line), around(dim, line)
    # The light takes the line's own hue, reaches past it, and darkens nothing
    assert (lit - unlit).max() > 20 and (lit - unlit).min() > -12 and ((lit - unlit).max(2) > 3).mean() > 0.05
    bars = lambda ax: ax.bar(['a', 'b'], [1, 2])
    assert np.array_equal(around(dark, bars), around(dim, bars))
    # PowerPoint draws it as its own glow, once per mark, and only on a dark page
    slides = []
    for pal in (dark, dim, get_palette('lumen')):
        fig, ax = vc.subplots(figsize = (3, 3), palette = pal)
        line(ax)
        with zipfile.ZipFile(BytesIO(fig.to_pptx())) as z:
            slides.append(z.read('ppt/slides/slide1.xml').decode())
    assert [s.count('<a:glow ') for s in slides] == [1, 0, 0]
    # Couture's light page casts no shadow, and its dark one shines, each in its own theme of one SVG
    fig, ax = vc.subplots(figsize = (3, 3), palette = 'couture')
    line(ax)
    assert '<image' not in fig.to_svg() and fig.to_svg(themes = True).count('<image') == 1


def test_confidence_bands_show_three_steps_unless_told_otherwise():
    t = np.repeat([0.0, 1.0, 2.0], 6)
    y = t + np.random.default_rng(1).normal(size = 18)
    def band(**given):
        ax = vc.subplots()[1].lineplot(x = t, y = y, **given)
        return drawn(ax, 'band')[0], ax
    a, ax = band()
    inner = [v for step in a['within'] for v in step]
    assert len(a['within']) == 2 and 'with 50, 80, and 95% confidence intervals' in ax.figure.alt_text
    # Each step lies within the one before, around the mean
    mean = [y[t == v].mean() for v in (0.0, 1.0, 2.0)]
    for low, high in zip([a['y1'], *inner[::2]], [*inner[::2], mean]):
        assert np.all(np.asarray(low) < high)
    for given, widest, steps in ((('ci', 95), a, 0), (('ci', (80, 95)), a, 1)):
        b = band(errorbar = given)[0]
        assert np.allclose(b['y1'], widest['y1']) and len(b['within']) == steps
    assert not band(errorbar = 'sem')[0]['within'] and not band(errorbar = 'sd')[0]['within']
    with pytest.raises(ValueError):
        band(errorbar = ('ci', (50, 120)))
    fig = ax.figure
    assert '50, 80, and 95% confidence intervals' in fig.legend_text(n = 'cells')
    table = next(v for k, v in fig.source_data()['Figure'].items() if k.startswith('Mean'))
    assert table['50% CI, lower'] == pytest.approx(a['within'][1][0])
    # The steps lie over each other, so that each is as deep as the last and the widest keeps the band's own tint
    fills = [op for op in fig.display_list() if op['kind'] == 'path' and op['fill'] and op['fill_alpha'] < 1.0]
    assert len(fills) == 3 and len({op['fill_rgb'] for op in fills}) == 1
    fit = drawn(vc.subplots()[1].regplot(x = t, y = y), 'band')[0]
    # Five values give a median no 95% interval, so none is drawn and the alt text names none
    ax = vc.subplots()[1].lineplot(x = t[np.arange(18) % 6 < 5], y = y[np.arange(18) % 6 < 5],
                                   estimator = 'median')
    assert not drawn(ax, 'band') and 'interval' not in ax.figure.alt_text
    assert len(fit['within']) == 2 and fit['within'][1][0][0] > fit['within'][0][0][0] > fit['y1'][0]


def test_a_band_takes_steps_of_its_own():
    x = np.arange(4.0)
    fig, ax = vc.subplots()
    ax.fill_between(x, [x - 2, x - 1], [x + 2, x + 1], label = 'fan')
    a = drawn(ax, 'band')[0]
    assert np.array_equal(a['y1'], x - 2) and np.array_equal(a['within'][0][1], x + 1)
    bands = fig.source_data()['Figure']['Bands']
    assert bands['Lower, step 2'] == [*x - 1] and bands['Upper'] == [*x + 2]
    spelled = {}
    exec(fig.to_code(), spelled)
    assert spelled['fig'].to_svg() == fig.to_svg() and fig.with_data(fig).to_svg() == fig.to_svg()
    opaque = vc.subplots()[1].fill_between(x, [x - 2, x - 1], [x + 2, x + 1], alpha = 1.0).figure
    assert all(op['fill_alpha'] < 1.0 for op in opaque.display_list() if op.get('mark'))
    with pytest.raises(ValueError, match = 'widest in'):
        ax.fill_between(x, [x - 1, x - 2], [x + 1, x + 2])
    with pytest.raises(ValueError, match = 'as many'):
        ax.fill_between(x, [x - 2, x - 1], [x + 2])


def test_a_line_takes_the_colors_of_a_value_along_its_way(tmp_path):
    t = np.linspace(0, 6, 80)
    fig, ax = vc.subplots(figsize = (4, 3), palette = 'lumen')
    ax.plot(t, np.sin(t), c = t, label = 'Voltage')
    ax.colorbar('Time (s)')
    ax.legend()
    strokes = [op['stroke_rgb'] for op in fig.display_list() if op['kind'] == 'path' and op['stroke']
               and op.get('mark')]
    assert len(set(strokes)) > 20
    assert fig.source_data()['Figure']['Lines']['Time (s)'] == [*t] and 'Color, Time (s)' in fig.legend_text()
    fig.save(tmp_path / 'a.svg')
    spelled = {}
    exec(fig.to_code(), spelled)
    assert vc.open(tmp_path / 'a.svg').to_svg() == spelled['fig'].to_svg() == fig.to_svg()
    assert fig.in_palette('ember').to_png(40) != fig.to_png(40)
    # Limits by hand, a gap, and a column by name
    table = pytest.importorskip('pandas').DataFrame({'x': t, 'y': np.cos(t), 'heat': np.where(t == t[9], np.nan, t)})
    ax = vc.subplots()[1].plot(table, x = 'x', y = 'y', c = 'heat', vmin = 0, vmax = 12, marker = True)
    ax.figure.to_pdf()
    for given, said in ((dict(c = t, dash = '--'), 'solid'), (dict(c = t[:5]), 'one number per point'),
                        (dict(c = t, cmap = 'nope'), 'nope')):
        with pytest.raises(ValueError, match = said):
            vc.subplots()[1].plot(t, t, **given)
    with pytest.raises(ValueError, match = 'one line'):
        vc.subplots()[1].plot(in_long_form(), x = 'x', y = 'y', hue = 'state', c = 'mass')


@pytest.mark.parametrize('kind', ['plot', 'scatter'])
def test_a_color_bar_of_dates_shows_dates(kind, tmp_path):
    x, days = np.arange(8.0), np.datetime64('2026-01-01') + 9 * np.arange(8)
    fig, axes = vc.subplots(1, 2, figsize = (8, 3))
    getattr(axes[0], kind)(x, x, c = days, vmin = np.datetime64('2025-12-20'))
    axes[0].colorbar('Day')
    axes[1].off()
    axes[1].colorbar('Day', loc = 'fill', source = axes[0])
    told = [op['text'] for op in fig.display_list() if op['kind'] == 'text']
    # Beside the bar on one line, and under it with the year below the day
    assert 'Jan 1, 2026' in told and told.count('Jan 15') == 2 and '2026' in told and not any('10^' in v for v in told)
    fig.save(tmp_path / 'a.svg')
    assert vc.open(tmp_path / 'a.svg').to_svg() == fig.to_svg()
    with pytest.raises(ValueError, match = 'vmin and vmax'):
        getattr(axes[0], kind)(x, x, c = x, vmin = 'low')


def test_a_color_bar_leaves_with_the_last_marks_on_its_scale():
    x = np.arange(5.0)
    fig, ax = vc.subplots()
    ax.scatter(x, x, c = x)
    ax.plot(x, x)
    ax.colorbar('Load')
    dots = next(e for e in fig.elements() if e.kind == 'marks' and fig._calls[e.call][1] == 'scatter')
    left = fig.edit(dots, shown = False)
    assert [name for _, name, _, _ in left._calls] == ['plot'] and 'Load' not in left.to_svg()


def test_names_are_found_in_a_title_as_whole_words():
    from viscose.text import spans
    names = ['High dose', 'dose', 'Control', 'IL-6']
    found = lambda text: [[(text.split('\n')[i][a:b], name) for a, b, name in line]
                          for i, line in enumerate(spans(text, names))]
    assert found('High-dose mice outlive controls') == [[('High-dose', 'High dose'), ('controls', 'Control')]]
    assert found('One dose of IL-6') == [[('dose', 'dose'), ('IL-6', 'IL-6')]]
    assert found('The high\ndose') == [[('high', 'High dose')], [('dose', 'High dose')]]
    assert found('Controlled overdoses') == [[]] and spans('Anything', []) == [[]]
    # A number is not found within another one
    assert spans('A dose of 50 beats 1.5, 5.5, and 2,5', ['5', '50']) == [[(10, 12, '50')]]
    assert spans('Dose 5, 50. Then 5.', ['5', '50']) == [[(5, 6, '5'), (8, 10, '50'), (17, 18, '5')]]


@pytest.mark.parametrize('palette', NAMES)
def test_a_title_that_names_the_series_is_their_legend(palette):
    def draw(loc = 'title'):
        fig, ax = vc.subplots(figsize = (6, 4), palette = palette)
        fig.suptitle('High dose outlasts low dose', 'While the vehicle does nothing')
        for k, name in enumerate(('High dose', 'Low dose', 'Vehicle', 'Sham')):
            ax.plot([0, 1, 2], [k, k + 1, k], label = name)
        ax.legend(loc)
        return fig, ax
    fig, ax = draw()
    told = lambda f: [op['text'].lower().strip() for op in f.display_list() if op['kind'] == 'text']
    said = {}
    for op in fig._canvas(hover = True).ops:
        if op['kind'] == 'text' and op.get('series'):
            said.setdefault(op['series'], set()).add(tuple(op['fill_rgb']))
    # Three stand in the title and the line under it, and only the fourth is written beside its line
    assert set(said) == {'High dose', 'Low dose', 'Vehicle', 'Sham'} and len(set(map(frozenset, said.values()))) == 4
    assert [told(fig).count(v) for v in ('high dose', 'low dose', 'vehicle', 'sham')] == [1, 1, 1, 1]
    assert told(draw('direct')[0]).count('high dose') == 1 and 'outlasts' not in told(draw('direct')[0])
    spelled = {}
    exec(fig.to_code(), spelled)
    assert spelled['fig'].to_svg() == fig.to_svg()
    with zipfile.ZipFile(BytesIO(fig.to_pptx())) as z:
        slide = z.read('ppt/slides/slide1.xml').decode()
    assert '<a:t>High dose</a:t>' in slide


def test_a_figures_title_names_the_series_of_every_panel():
    fig, axes = vc.subplots(1, 2, figsize = (7, 3))
    fig.suptitle('Tumor above healthy')
    for ax in axes:
        ax.plot([0, 1], [1, 2], label = 'Tumor')
        ax.plot([0, 1], [0, 1], label = 'Healthy')
    assert fig.legend('title') is fig
    told = [op['text'].lower().strip() for op in fig.display_list() if op['kind'] == 'text']
    assert told.count('tumor') == told.count('healthy') == 1
    with pytest.raises(ValueError, match = 'entries'):
        fig.legend('title', entries = ['Tumor'])


def test_a_title_stands_for_all_marks_of_a_series():
    x = np.arange(5.0)
    for shades, beside in ((('a0', 'a0'), 0), (('a0', 'b0'), 1)):
        fig, ax = vc.subplots()
        ax.scatter(x, x, label = 'Drug', color = shades[0])
        ax.plot(x, x, label = 'Drug', color = shades[1])
        ax.set_title('Drug works')
        ax.legend('title')
        # In another color than the title's word, they keep their own label
        assert sum(op['kind'] == 'text' and op['text'] == 'Drug' for op in fig.display_list()) == 1 + beside


@pytest.mark.parametrize('how', ['rise', 'pour'])
def test_marks_enter_bare_axes_and_end_as_the_figure_stands(how, tmp_path):
    from viscose import motion
    fig, axes = vc.subplots(1, 3, figsize = (8, 3), palette = 'aura')
    axes[0].bar(['a', 'b'], [3, -2])
    axes[1].plot([0, 1, 2], [0, 2, 1], label = 'line', marker = True)
    axes[1].legend()
    axes[2].scatter([1, 2, 3], [1, 3, 2])
    film = motion._Film([fig], how)
    bare, full = film.states
    assert set(bare) < set(full) and not any(op.get('mark') for op in bare.values())
    assert set(film.entries[1]) == set(full) - set(bare)
    for entry in film.entries[1].values():
        assert 0.0 <= entry[2] < entry[3] <= 1.0
    # A bar grows from zero, one below it downward
    bars = [motion._extent([op]) for name, op in full.items() if 'bar' in name and op.get('mark')]
    starts = [motion._extent([film.entries[1][name][0]]) for name, op in full.items() if 'bar' in name
              and op.get('mark')]
    assert len(bars) == 2
    for (_, low, _, high), (_, a, _, b) in zip(bars, starts):
        assert b - a < 0.02 * (high - low) and low - 1 <= a <= high + 1
    points = [(motion._extent([v[0]])[1], motion._extent([v[1]])[1]) for k, v in film.entries[1].items()
              if 'points' in k and v[1].get('scope', ' ')[0] == 'a2']
    assert points and all(a < b if how == 'rise' else a > b for a, b in points)
    # The last frame is the figure, and the first its axes
    last = film.frame(0, 1, 1.0, 50)
    assert np.abs(last.astype(float) - pixels(fig, 50)).mean() < 1.0
    assert np.array_equal(film.frame(0, 1, 0.0, 50), film.frame(0, 0, 0.0, 50))
    svg = vc.animate([fig], tmp_path / 'a.svg', how = how).read_text(encoding = 'utf-8')
    assert 'repeatCount="indefinite"' in svg and ElementTree.fromstring(svg) is not None
    page = vc.animate([fig], tmp_path / 'a.html', how = how, step = True).read_text(encoding = 'utf-8')
    assert 'pauseAnimations' in page
    png = vc.animate([fig], tmp_path / 'a.png', how = how, dpi = 30, fps = 6, transition = 0.4)
    assert png.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'


def test_points_enter_whole_and_with_the_line_they_came_with():
    from viscose import motion
    x = np.arange(6.0)
    def times(draw, kind = 'points'):
        fig, ax = vc.subplots(palette = 'lumen')
        draw(ax)
        ax.set_xlim(0, 30)
        entries = motion._Film([fig], 'rise').entries[1].values()
        return sorted((round(float(motion._extent([v[1]])[0]), 0), float(v[2])) for v in entries if
                      str(v[1].get('artist')).startswith(kind))
    # All layers of a named point fly together
    named = times(lambda ax: ax.scatter([5, 15, 25], [1, 2, 3], names = ['A1', 'B2', 'C3']))
    for spot in {x for x, _ in named}:
        near = [t for x, t in named if abs(x - spot) < 9]
        assert len(near) > 2 and max(near) - min(near) < 0.02
    # Markers wait for their line, over the whole time that it takes, in one color or along a scale
    for given in ({}, {'c': x}, {'label': 'Dose'}):
        starts = [t for _, t in times(lambda ax: ax.plot(x, x, marker = True, **given))]
        assert all(b > a - 0.02 for a, b in zip(starts, starts[1:])) and starts[0] < 0.25 and 0.55 < starts[-1] <= 0.8
    # Points of a call of their own fly in by themselves
    assert max(t for _, t in times(lambda ax: ax.plot(x, x).scatter(x, x))) < 0.5


def test_an_entrance_shows_all_of_a_text_and_goes_back_from_the_last_figure():
    from viscose import motion
    far = lambda a, b: int((np.abs(a.astype(int) - b) > 24).any(-1).sum())
    fig, ax = vc.subplots(figsize = (8, 3))
    ax.protein('MKTAYIAKQR' * 30, domains = [(20, 120, 'Ig-like')],
               sites = {k: f'Phospho-S{k}' for k in range(40, 90, 8)})
    film = motion._Film([fig], 'rise')
    assert far(film.frame(1, 1, 0.0, 60), film.frame(0, 1, 0.99999, 60)) < 20
    def growth(n):
        fig, ax = vc.subplots(figsize = (4, 3))
        ax.plot(np.arange(n), np.arange(n) ** 1.5, label = 'Growth')
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 35)
        return fig
    film = motion._Film([growth(5), growth(11)], 'rise')
    assert far(film.frame(2, 2, 0.0, 60), film.frame(2, 0, 0.001, 60)) < 20


def test_a_build_up_lets_each_steps_marks_enter(tmp_path):
    from viscose import motion
    steps = _lines().build('series')
    film = motion._Film(steps, 'rise')
    assert len(film.states) == len(steps) + 1 and all(film.entries[1:])
    # What a step brings enters with that step alone
    seen = [name for entries in film.entries for name in entries]
    assert len(seen) == len(set(seen))
    assert vc.animate(steps, tmp_path / 'a.svg', how = 'rise', loop = False).stat().st_size
