title: Scatter plot
group: Points and lines
order: 1
lead: Points in the plane, colored, shaped, and sized by your data, with each group named right where it lies.
api: ax.scatter, ax.legend, ax.colorbar
instead: `plt.scatter` and `sns.scatterplot`
---
`hue` colors the points by a column. Where the groups hold together, each is named beside its points, in its own color, and no legend makes the reader look away. `names` says who a point is: nothing is drawn, but the name shows under the mouse.

```python figure
import pandas as pd
import viscose as vc

samples = pd.read_csv('https://bojarlab.github.io/viscose/data/colorectal.csv')
fig, ax = vc.subplots(figsize = (7, 5), palette = 'lumen')
fig.suptitle('Colorectal O-glycomes', '12 tumors and the healthy tissue beside them')
ax.scatter(samples, x = 'PC1', y = 'PC2', hue = 'tissue', names = 'sample', s = 70)
ax.set(xlabel = 'PC1 (34%)', ylabel = 'PC2 (11%)')
```

## Three columns at once

`style` picks the marker and `size` the area. Shapes and sizes get a legend, headed by `style_label` and `size_label`.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(3)
stage = np.repeat(['Healthy', 'Early', 'Late'], 50)
x = rng.normal(np.repeat([-1.6, 0.2, 1.8], 50), 0.8)
y = rng.normal(np.repeat([0.5, -0.8, 0.8], 50), 0.7)
fig, ax = vc.subplots(figsize = (7.5, 5), palette = 'lumen')
ax.scatter(x, y, hue = stage, style = rng.choice(['Serum', 'Tissue'], 150),
           size = rng.random(150) * 10, hue_label = 'Stage', style_label = 'Source',
           size_label = 'Abundance')
ax.set(xlabel = 'PC1', ylabel = 'PC2')
```

## Color as a number

`c` takes a value per point and runs through the palette's own scale. `colorbar` shows it.

```python figure
import pandas as pd
import viscose as vc

samples = pd.read_csv('https://bojarlab.github.io/viscose/data/colorectal.csv')
fig, ax = vc.subplots(figsize = (7, 5), palette = 'lumen')
ax.scatter(samples, x = 'Fucosylated', y = 'Sulfated', c = 'Sialylated', s = 90,
           names = 'sample')
ax.colorbar('Sialylated (%)')
ax.set(xlabel = 'Fucosylated (%)', ylabel = 'Sulfated (%)')
```

## 100,000 points

Where points pile up past telling them apart, a map of their density takes over, in terraces of the color's own shades, and every outlier stays a point. Each palette stacks them its own way: as paper over soft shadows, on slabs, behind ink, or glowing. It happens by itself; `density = False` keeps every point.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(3)
cells = np.vstack([rng.normal(0, 1, (50000, 2)) @ [[1, 0.6], [0, 0.8]],
                   rng.normal(0, 0.5, (50000, 2)) + [2.5, -1.5]])
fig, ax = vc.subplots(figsize = (6.5, 5), palette = 'lumen')
ax.scatter(cells[:, 0], cells[:, 1], s = 12)
ax.set(xlabel = 'UMAP 1', ylabel = 'UMAP 2')
```
