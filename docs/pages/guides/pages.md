title: Several panels
group: Figures
order: 3
lead: Plots on one grid, with letters, headings, and one key, or finished figures composed into one.
api: vc.subplots, vc.subplot_mosaic, vc.compose, fig.panel, fig.legend
---
## On one grid

`vc.subplots` and `vc.subplot_mosaic` lay out a page. `fig.panel` letters and heads a panel of one or several plots, and `fig.legend` names every series once.

```python figure
import pandas as pd
import viscose as vc

traits = pd.read_csv('https://bojarlab.github.io/viscose/data/traits.csv')
glycans = pd.read_csv('https://bojarlab.github.io/viscose/data/changes.csv')
fig, axes = vc.subplot_mosaic('abc;ddd', figsize = (10, 8), palette = 'lumen')
for ax, trait in zip((axes['a'], axes['b'], axes['c']), ('Fucosylated', 'Sulfated', 'Core 2')):
    ax.boxplot(traits[traits.trait == trait], x = 'tissue', y = 'share', hue = 'tissue',
               legend = False)
    ax.set_ylabel(f'{trait} (%)')
axes['d'].bar(range(1, len(glycans) + 1), glycans.change,
              color = ['b1' if v < 0 else 'a1' for v in glycans.change])
axes['d'].axhline(0)
axes['d'].set(xlabel = 'O-glycan, by significance', ylabel = 'log_{2} fold change')
fig.panel([axes['a'], axes['b'], axes['c']], 'Tumors trade fucose for core 2',
          'Twelve patients, both tissues each')
fig.panel(axes['d'], 'Every glycan, tumor against healthy')
```

`sharex = True` and `sharey = 'row'` share limits, scales, and ticks, as in matplotlib. `width_ratios` and `height_ratios` divide the page.

## From finished figures

`vc.compose` draws finished figures anew as the panels of one page: in one palette, lined up at their edges, lettered in reading order, each under its title.

```python figure
import numpy as np
import pandas as pd
import viscose as vc

n_glycans = pd.read_csv('https://bojarlab.github.io/viscose/data/n_glycans.csv',
                        index_col = 'glycan')
tissue = pd.read_csv('https://bojarlab.github.io/viscose/data/colorectal.csv')
z = n_glycans.sub(n_glycans.mean(axis = 1), axis = 0).div(n_glycans.std(axis = 1), axis = 0)
z.index = [f'N-glycan {i + 1}' for i in range(len(z))]
pca, ax = vc.subplots(figsize = (5, 4.5))
pca.suptitle('Two tissues')
ax.scatter(tissue, x = 'PC1', y = 'PC2', hue = 'tissue', names = 'sample', s = 50)
ax.set(xlabel = 'PC1', ylabel = 'PC2')
bars, ax = vc.subplots(figsize = (5, 3.5))
bars.suptitle('More core 2')
ax.barplot(tissue, x = 'tissue', y = 'Core 2', hue = 'tissue', names = 'sample')
ax.set_ylabel('Core 2 (%)')
heat, _ = vc.clustermap(z, title = 'N-glycans, clustered', colorbar_label = 'z-score')
fig = vc.compose([[pca, heat], [bars, heat]], figsize = (11, 8), palette = 'lumen')
```

Files work as well as figures, since every PDF, SVG, PNG, EPS, TIFF, and slide that viscose saves carries its figure. So do a TIFF from the microscope, a PNG, or an SVG from another program.

```python
fig = vc.compose([['volcano.pdf', 'motifs.pdf'], ['blot.tif', 'scheme.svg']],
                 medium = 'nature-2')
```

## Axes placed by hand

On a page in millimeters, `add_axes` takes a panel's left, top, width, and height, as a drawing program does.

```python
fig = vc.Figure(183, 120, unit = 'mm', palette = 'couture')
ax = fig.add_axes((20, 12, 60, 40), unit = 'mm')
fig.letter(4, 4, 'a', 'A heading')
```
