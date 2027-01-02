title: Dot plot
group: Matrices
order: 4
lead: Two numbers per cell, one as the dot's size and one as its color.
api: ax.scatter, ax.colorbar
instead: `sc.pl.dotplot`, and `sns.scatterplot` with `size` and `hue` on categories
---
Names work as positions on either axis, so a dot plot is a scatter plot of two categories.

```python figure
import numpy as np
import viscose as vc

cells = ['Goblet', 'Enterocyte', 'Paneth', 'Tuft', 'Macrophage', 'T cell']
genes = ['FUT8', 'FUT2', 'ST6GAL1', 'ST3GAL4', 'B4GALT1', 'GCNT3', 'C1GALT1']
rng = np.random.default_rng(12)
level = rng.gamma(1.6, 0.9, (len(genes), len(cells)))
level[1, 0] = level[5, 0] = level[6, 0] = 4.8
fig, ax = vc.subplots(figsize = (7.5, 5.5), palette = 'lumen')
fig.suptitle('Glycosyltransferases in the gut', 'Simulated expression')
ax.scatter(x = np.tile(cells, len(genes)), y = np.repeat(genes, len(cells)), c = level.ravel(),
           size = np.round(100 * level / (level + 1.2)).ravel(), sizes = (20, 320),
           size_label = 'Cells (%)')
ax.colorbar('Mean expression')
ax.margins(0.12)
```
