title: Palettes
group: Start here
order: 2
lead: Six looks, each with its own colors, type, axes, and effects, and how to make one of your own.
api: vc.set_palette, vc.register_palette, vc.dark_mode, fig.in_palette
---
Pick another palette at the top of this page, and every figure in these docs changes with it. In your code it is one word.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(8)
day = np.arange(1, 13)
fig, (left, right) = vc.subplots(1, 2, figsize = (10, 4.6), palette = 'lumen',
                                 width_ratios = [3, 2])
fig.suptitle('Same data, same code', 'Only the palette changes')
for name, rate in {'Wild type': 0.42, 'Rescue': 0.3, 'Knockout': 0.12}.items():
    left.plot(day, 100 / (1 + 30 * np.exp(-rate * day * 1.6)) + rng.normal(0, 1.2, day.size),
              label = name, marker = True)
left.legend()
left.set(xlabel = 'Day', ylabel = 'Confluence (%)')
right.bar(['Wild type', 'Rescue', 'Knockout'], [92, 81, 23], yerr = [5, 7, 4], number = True)
right.set_ylabel('Lectin signal')
```

| | Colors | What it does |
|---|---|---|
| `lumen` | Peacock and marigold | Gradients run through the marks, points are glossy spheres, lines glow, and density terraces catch the light on their rims |
| `couture` | Plum and gold | Hairline axes held away from the data, needle bars, density maps inked like a survey map, large light titles, and small capitals |
| `poster` | Forest and vermilion | Heavy rounded axes, big bold type, and solid marks cut apart by white gaps |
| `aura` | Burgundy and teal | Marks float on soft shadows in their own color, with no axis lines |
| `relief` | Slate and sunflower | Every mark is cut out and stands on a slab of its darker shade |
| `ember` | Fire and ice | Marks heat from yellow to crimson the higher they reach |

`vc.set_palette('aura')` sets the default for every figure that follows, and `fig.in_palette('aura')` gives a finished figure in another one.

## Eight shades

Each palette has two hues in four shades, from dark to pale. Name them wherever a color goes, and the figure keeps working in every palette.

<div class="shades"><span style="background:var(--vc-a0)">a0</span><span style="background:var(--vc-a1)">a1</span><span style="background:var(--vc-a2)">a2</span><span style="background:var(--vc-a3)">a3</span><span style="background:var(--vc-b0)">b0</span><span style="background:var(--vc-b1)">b1</span><span style="background:var(--vc-b2)">b2</span><span style="background:var(--vc-b3)">b3</span></div>

```python
ax.plot(x, y, color = 'a1')
ax.bar(names, heights, color = ['a1', 'b1', 'muted'])
ax.scatter(x, y, color = 'sequential:0.7')
```

`'a1.5'` lies between two shades. `'ink'`, `'muted'`, `'faint'`, and `'paper'` are the colors of text, guides, and the page. Hex codes and CSS names work too, and stay the same in every palette.

For groups of groups, `fig.pal.groups(3, 2)` gives three shades of one hue and two of the other.

## One of your own

Two hues, three text colors, and whichever effects you like.

```python figure own
import numpy as np
import viscose as vc

vc.register_palette(vc.Palette('midnight', ['#14213D', '#27477E', '#5C85C5', '#C4D5EE'],
                               ['#8F5B00', '#D08C00', '#F2B83B', '#FBE5B0'], '#14213D',
                               '#5A6478', '#E6EAF1', point = 'sphere', bar = 'deep',
                               bar_round = 5, shadow = 0.4))
rng = np.random.default_rng(4)
fig, (left, right) = vc.subplots(1, 2, figsize = (9, 4.2), palette = 'midnight')
for name, x, y, color in (('Healthy', 0, 0, 'a1'), ('Tumor', 3, 1.6, 'b1')):
    left.scatter(rng.normal(x, 1, 60), rng.normal(y, 0.9, 60), s = 46, color = color,
                 label = name)
left.legend()
right.bar(['Core 1', 'Core 2', 'Core 3', 'Core 4'], [62, 41, 24, 9])
```

`field` says how the bands of a density map lie on each other (`'flat'`, `'cut'`, `'line'`, `'slab'`, `'shade'`, `'lit'`, or `'glow'`), and `light` how strongly points and lines shine on the palette's dark page. A palette can also hold a house or journal font (`font`), a true minus sign (`minus`), tighter gaps for six-point type (`spacing`), and color scales of its own (`sequential_stops`, `diverging_stops`). [Every setting](../api/palettes.html#palette) has a default that leaves the figure as it is.

## Dark pages

Every palette has a dark version, yours included. Each color keeps its hue and mirrors its lightness, so what stood out on white stands out on the dark page. In Lumen, Couture, Aura, and Ember, points and lines give off light there, brighter where they crowd.

```python
fig, ax = vc.subplots(palette = 'lumen-dark')     # one figure
vc.dark_mode()                                    # every figure that follows
vc.dark_mode(paper = '#1E1E1E')                   # on your app's own background
```

Turn this page dark at the top right to see them. [On the web](web.html) tells how one SVG carries both.

## Every reader, every press

viscose checks each text and mark against the page with APCA, and the colors that tell groups apart as readers with protanopia, deuteranopia, and tritanopia see them. A shade that falls short takes the nearest shade of its own hue that passes, and `fig.adjusted` lists each change.
