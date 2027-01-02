title: Names, notes, and guides
group: Figures
order: 1
lead: Text beside what it names, instead of a key that readers look up.
api: ax.legend, ax.annotate, ax.bracket, ax.highlight, vc.stars
---
## Legends

`ax.legend()` writes each name at its line, its points, or its bars, in their color. `'right'`, `'below'`, `'above'`, or a corner such as `'upper left'` list them instead.

```python figure
import numpy as np
import viscose as vc

t = np.linspace(0, 10, 200)
fig, (left, right) = vc.subplots(1, 2, figsize = (10, 4.4), palette = 'lumen', sharey = True)
for ax, loc in ((left, 'direct'), (right, 'above')):
    for name, rate in {'ST6GAL1': 0.9, 'FUT8': 0.45, 'B4GALT1': 0.2}.items():
        ax.plot(t, 1 - np.exp(-rate * t), label = name)
    ax.legend(loc)
    ax.set_xlabel('Time (h)')
left.set_ylabel('Product')
```

## A title that is the legend

With `'title'`, each name that stands in a title takes its series' color, so the sentence that says what the figure shows also says which line is which. Names count in the plural and in any case, and series that no title names keep their labels.

```python figure
import numpy as np
import viscose as vc

t = np.linspace(0, 48, 160)
fig, ax = vc.subplots(figsize = (7.5, 4.8), palette = 'lumen')
fig.suptitle('High dose outlasts low dose', 'Untreated controls stay flat')
ax.plot(t, 0.1 + 0.85 * (1 - np.exp(-t / 9)), color = 'b1', label = 'High dose')
ax.plot(t, 0.1 + 0.075 * t * np.exp(-t / 14), color = 'a1', label = 'Low dose')
ax.plot(t, 0.1 + 0.02 * np.sin(t / 7), color = 'a2', label = 'Control')
ax.legend('title')
ax.set(xlabel = 'Time (h)', ylabel = 'Response')
```

`fig.legend('title')` does this for every panel at once.

## Picking entries

`entries` picks, orders, and groups what a legend lists, as in `ax.legend('right', entries = {'Tissue': 'heading', 'Healthy': None, 'Tumor': None})`, and `fig.legend` makes one for the whole page.

## Notes

`ax.annotate` puts text at a point, moved by `offset`. With `spread = True`, notes move apart exactly as little as it takes, each joined to its point where it had to move.

```python figure
import numpy as np
import viscose as vc

time = np.linspace(8, 30, 1500)
peaks = {'Man5': (12.1, 52), 'G0F': (15.0, 100), 'G1F': (16.1, 74), "G1F'": (16.5, 41),
         'G2F': (17.7, 38), 'G1FS1': (18.4, 16), 'G2FS1': (20.3, 29), 'G2FS2': (23.2, 18)}
signal = sum(h * np.exp(-0.5 * ((time - at) / 0.13) ** 2) for at, h in peaks.values())
fig, ax = vc.subplots(figsize = (9, 4.6), palette = 'lumen')
ax.plot(time, signal, color = 'a1', lw = 1.6)
for name, (at, height) in peaks.items():
    ax.annotate(name, (at, height), offset = (0, 5), ha = 'center', va = 'bottom',
                spread = True)
ax.set_ylim(0, 112)
ax.set(xlabel = 'Retention time (min)', ylabel = 'Fluorescence (%)')
```

For a scatter plot, `names` and `annotate` do this in one call, as on a [volcano plot](../charts/volcano.html).

## Brackets and stars

`ax.bracket` joins two groups by their names, above everything drawn there. With hue, a group is a pair, `('Core 2', 'Tumor')`. `vc.stars` turns p-values into stars.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(6)
signal = {'Wild type': rng.normal(10, 1.4, 14), 'Rescue': rng.normal(9.4, 1.5, 14),
          'Knockout': rng.normal(4.2, 1.2, 14)}
fig, ax = vc.subplots(figsize = (5.5, 5), palette = 'lumen')
ax.boxplot(signal)
ax.bracket('Wild type', 'Rescue', 'n.s.')
ax.bracket('Rescue', 'Knockout', vc.stars(0.0004))
ax.bracket('Wild type', 'Knockout', vc.stars(0.00002))
ax.set_ylabel('SNA binding')
```

## Focus

`highlight` keeps what it names in full shade, and everything else recedes toward the page, each in its own hue.

```python figure
import pandas as pd
import viscose as vc

milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
fig, ax = vc.subplots(figsize = (8, 4.8), palette = 'lumen')
for name, rows in milk.groupby('name'):
    means = rows.groupby('day').share.mean()
    ax.plot(means.index, means.values, label = name)
ax.highlight(["3'-SL"])
ax.legend()
ax.set(xlabel = 'Day of lactation', ylabel = 'Share (%)')
```

It names samples, groups, categories, and a heatmap's rows and columns alike, as `highlight = ['T3']` in most plots.

## Type

`_{sub}` and `^{super}` work in every text, and math goes between dollar signs, in the palette's font.

```python
ax.set_ylabel('CO_{2} (mg L^{-1})')
ax.set_title(r'$\Delta G$ ($\mathrm{kJ\,mol^{-1}}$)')
ax.plot(s, v, label = r'$v = \frac{V_{max}[S]}{K_m + [S]}$')
```

`\n` starts a line, and `width` in `annotate` and `text` breaks a text into lines on its own.
