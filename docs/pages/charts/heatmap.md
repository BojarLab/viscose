title: Heatmap
group: Matrices
order: 1
lead: A table as colors, on scales that run through the palette's own hues.
api: ax.heatmap, vc.stars
instead: `plt.imshow`, `plt.pcolormesh`, and `sns.heatmap`
---
A DataFrame brings its own labels. Values around a center, such as z-scores and fold changes, run from one hue to the other.

```python figure
import pandas as pd
import viscose as vc

traits = pd.read_csv('https://bojarlab.github.io/viscose/data/traits.csv')
table = traits.pivot(index = 'trait', columns = 'sample', values = 'share')
table = table[[f'{tissue}{i}' for tissue in 'CT' for i in range(1, 13)]]
z = table.sub(table.mean(axis = 1), axis = 0).div(table.std(axis = 1), axis = 0)
fig, ax = vc.subplots(figsize = (8.5, 3.6), palette = 'lumen')
ax.heatmap(z, colorbar = True, colorbar_label = 'z-score', show_all = True)
```

## Values in the cells

`annot = True` writes each value, in the shade that reads on its cell. `annot` also takes a table of texts, such as the stars that `vc.stars` makes of p-values. `cmap = 'sequential'` runs from light to dark, for amounts.

```python figure
import pandas as pd
import viscose as vc

samples = pd.read_csv('https://bojarlab.github.io/viscose/data/colorectal.csv')
r = samples[['Sialylated', 'Fucosylated', 'Sulfated', 'Core 2', 'Core 3']].corr()
fig, ax = vc.subplots(figsize = (6, 5), palette = 'lumen')
ax.heatmap(r, annot = True, vmin = -1, vmax = 1, colorbar = True,
           colorbar_label = "Pearson's r")
```

For trees along the sides, see the [clustermap](clustermap.html).
