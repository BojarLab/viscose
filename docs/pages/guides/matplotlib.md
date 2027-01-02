title: Coming from matplotlib and seaborn
group: Start here
order: 3
lead: One line turns the figures you have into viscose ones, and most of the calls you know stay the same.
api: vc.from_matplotlib, fig.to_code
---
## The figures you have

`vc.from_matplotlib` takes a finished figure or its axes, from whatever draws with matplotlib: your scripts, seaborn, pandas, or a package that hands you its axes. Drag the line to compare.

```python figure matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import viscose as vc

traits = pd.read_csv('https://bojarlab.github.io/viscose/data/traits.csv')
glycans = pd.read_csv('https://bojarlab.github.io/viscose/data/changes.csv')
plot, (left, right) = plt.subplots(1, 2, figsize = (10, 4.6), layout = 'constrained')
sns.boxplot(traits, x = 'trait', y = 'share', hue = 'tissue', ax = left)
sns.scatterplot(glycans, x = 'change', y = 'significance', hue = 'direction', ax = right)
right.axhline(1.3, color = 'gray', linestyle = '--')
left.set(title = 'O-glycan traits', xlabel = '', ylabel = 'Share (%)')
right.set(title = 'Changes in tumors', xlabel = r'$\log_2$ fold change',
          ylabel = r'$-\log_{10}$ adjusted p')
fig = vc.from_matplotlib(plot, palette = 'lumen')
```

Lines, points, bars, boxes, violins, heatmaps, clustermaps, contours, text, legends, and color bars come over as viscose's own, with their scales, limits, and dates. Each color becomes one shade of the palette throughout the page. `colors = {'tab:red': 'b1'}` picks a shade yourself, and `colors = 'keep'` keeps the originals.

The result is a figure like any other. It changes palette, goes to PowerPoint with text you can edit, and `fig.to_code()` writes the viscose script that draws it.

## The calls you know

The words are matplotlib's and seaborn's wherever they have one. What follows lists what differs, and what you no longer need.

### Figures

| matplotlib | viscose |
|---|---|
| `plt.subplots(2, 3, figsize = (9, 6))` | `vc.subplots(2, 3, figsize = (9, 6))` |
| `plt.subplot_mosaic('ab;cc')` | `vc.subplot_mosaic('ab;cc')` |
| `plt.style.use(...)`, `plt.rcParams`, `sns.set_theme()` | `vc.set_palette('aura')` |
| `fig.tight_layout()`, `layout = 'constrained'` | Nothing: the page is always laid out |
| `fig.savefig('a.png', dpi = 300, bbox_inches = 'tight')` | `fig.save('a.png', dpi = 300)` |
| `plt.show()` | `fig.show()` |
| `plt.close()` | Nothing: no figure is open |
| `plt.title(...)`, `plt.xlabel(...)` | `ax.set(title = ..., xlabel = ...)` |

### Plots

| matplotlib and seaborn | viscose |
|---|---|
| `ax.plot(x, y, 'o--')` | `ax.plot(x, y, marker = True, dash = (4, 2))` |
| `ax.scatter(x, y, c = v)`, `plt.colorbar(...)` | `ax.scatter(x, y, c = v)`, `ax.colorbar('Name')` |
| `sns.scatterplot(df, x = ..., y = ..., hue = ...)` | `ax.scatter(df, x = ..., y = ..., hue = ...)` |
| `ax.bar(x, a)`, `ax.bar(x, b, bottom = a)` | `ax.stacked_bar(x, np.c_[a, b], labels = ['A', 'B'])` |
| `sns.histplot` | `ax.hist` |
| `sns.swarmplot` | `ax.stripplot(..., swarm = True)` |
| `sns.boxplot`, `violinplot`, `stripplot`, `barplot`, `pointplot`, `lineplot`, `regplot`, `kdeplot`, `ecdfplot` | The same names, as methods of `ax` |
| `sns.heatmap(df, annot = True, center = 0)` | `ax.heatmap(df, annot = True, center = 0)` |
| `sns.clustermap(df, z_score = 0)` | `vc.clustermap(z)`, of the scores you worked out |
| `sns.jointplot(df, x = ..., y = ...)` | `vc.jointplot(df, x = ..., y = ...)` |
| `sns.FacetGrid`, `sns.relplot`, `sns.catplot` | `vc.facet(df, 'boxplot', col = ...)` |

### Everything around them

| matplotlib and friends | viscose |
|---|---|
| `ax.legend(loc = 'best')` | `ax.legend()` names each series where it is, and `ax.legend('right')` lists them |
| `ax.annotate(s, xy, xytext = ..., arrowprops = ...)` | `ax.annotate(s, xy, spread = True)` |
| `adjust_text(texts)` | `ax.scatter(..., names = names, annotate = hits)` |
| `Annotator(...)` of statannotations | `ax.bracket('WT', 'KO', vc.stars(p))` |
| `ax.tick_params(axis = 'x', labelrotation = 45)` | Nothing: names that would collide turn, thin, or wrap |
| `sns.despine()` | Nothing, or `ax.set_spines(left = False)` |
| `inset_axes`, `mark_inset` | `ax.inset(xlim = (20, 25))` |
| `mdates.AutoDateLocator()`, `fig.autofmt_xdate()` | Nothing: dates are read and labeled as dates |
| `ax.xaxis.set_major_formatter(...)` | `ax.set_xticks(fmt = '{:.0%}')` |
| `GridSpec`, `fig.add_axes` in fractions | `vc.subplots(width_ratios = ...)`, `fig.add_axes((20, 10, 60, 40), unit = 'mm')` |
